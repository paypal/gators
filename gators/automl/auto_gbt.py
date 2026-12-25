# SPDX-License-Identifier: Apache-2.0
"""Automatic preprocessing, tuning and training of gradient-boosted trees."""

import importlib
import inspect
import itertools
import math
import time
import warnings
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, Any, ClassVar, Literal, cast

import numpy as np
import polars as pl
from joblib import effective_n_jobs
from pydantic import ConfigDict, Field, PrivateAttr
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    log_loss,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, ParameterSampler, StratifiedKFold
from sklearn.utils.metaestimators import available_if

from ..encoders import LabelEncoder
from ..pipeline.model_handoff import ModelHandoff
from ..pipeline.pipeline import Pipeline
from ..transformer._base_transformer import _as_target, _BaseTransformer
from ._task import Task, infer_task
from .feature_planner import FeaturePlanner, _accepted

# Libraries, in the order in which the search tries them.
_LIBRARIES = ("xgboost", "lightgbm")
# Metrics of each task: XGBoost name, LightGBM name, and whether a higher value is better. The
# first is the default. The names only stop the boosting: some differ in their definition between
# the libraries, so `_validation_score` compares the trials.
_METRICS: dict[str, dict[str, tuple[str, str, bool]]] = {
    "binary": {
        "logloss": ("logloss", "binary_logloss", False),
        "auc": ("auc", "auc", True),
        "aucpr": ("aucpr", "average_precision", True),
        "error": ("error", "binary_error", False),
    },
    "multiclass": {
        "logloss": ("mlogloss", "multi_logloss", False),
        "auc": ("auc", "auc_mu", True),
        "error": ("merror", "multi_error", False),
    },
    "regression": {
        "rmse": ("rmse", "rmse", False),
        "mae": ("mae", "l1", False),
        "mape": ("mape", "mape", False),
    },
}
_OBJECTIVES = {
    "xgboost": {
        "binary": "binary:logistic",
        "multiclass": "multi:softprob",
        "regression": "reg:squarederror",
        "mae": "reg:absoluteerror",
    },
    "lightgbm": {
        "binary": "binary",
        "multiclass": "multiclass",
        "regression": "regression",
        "mae": "regression_l1",
    },
}
# First trial of each library: moderate values that work on most tabular data.
_FIRST_TRIAL: dict[str, dict[str, Any]] = {
    "xgboost": {
        "learning_rate": 0.1,
        "max_depth": 6,
        "min_child_weight": 1.0,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
    },
    "lightgbm": {
        "learning_rate": 0.1,
        "num_leaves": 31,
        "min_child_samples": 20,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
    },
}
# Range of each parameter of the default search, and whether it is searched on a log scale.
# A low `min_child_weight` matters for classification: the hessian of a row tends to 0 as its
# prediction becomes certain, so a limit of 1 stops the trees early on nearly noiseless targets.
# LightGBM has a low limit by default, and grows trees by leaf, so `num_leaves` sets their size.
_RANGES: dict[str, dict[str, tuple[float, float, bool]]] = {
    "xgboost": {
        "learning_rate": (0.02, 0.3, True),
        "max_depth": (3, 10, False),
        "min_child_weight": (0.01, 50.0, True),
        "subsample": (0.5, 1.0, False),
        "colsample_bytree": (0.4, 1.0, False),
        "reg_lambda": (1e-2, 30.0, True),
        "reg_alpha": (1e-3, 10.0, True),
        "gamma": (1e-3, 5.0, True),
    },
    "lightgbm": {
        "learning_rate": (0.02, 0.3, True),
        "num_leaves": (7, 255, True),
        "min_child_samples": (2, 100, True),
        "subsample": (0.5, 1.0, False),
        "colsample_bytree": (0.4, 1.0, False),
        "reg_lambda": (1e-2, 30.0, True),
        "reg_alpha": (1e-3, 10.0, True),
    },
}
_INTEGERS = {"max_depth", "num_leaves", "min_child_samples"}
# Random trials before the search starts to refine the best setting.
_N_EXPLORE = 5
# Pair features are kept if they improve the first setting by more than this many standard errors
# of the differences between folds. Smaller gains rarely last, and the added columns slow each trial.
_MIN_PAIR_GAIN = 2.0
# Width of a refinement step, as a share of the range.
_STEP = 0.15
# Matrix cells that keep one thread busy. More threads slow down small data.
_CELLS_PER_THREAD = {"xgboost": 50_000, "lightgbm": 1_000_000}


def _draw(
    ranges: dict[str, tuple[float, float, bool]], best: dict[str, Any], rng: np.random.Generator
) -> dict[str, Any]:
    """Return a setting near ``best``; a parameter it lacks is drawn from the whole range."""
    params: dict[str, Any] = {}
    for name, (low, high, log) in ranges.items():
        if log:
            low, high = math.log(low), math.log(high)
        if name in best:
            center = math.log(best[name]) if log else best[name]
            value = float(np.clip(rng.normal(center, _STEP * (high - low)), low, high))
        else:
            value = float(rng.uniform(low, high))
        value = math.exp(value) if log else value
        params[name] = round(value) if name in _INTEGERS else value
    return params


def _import_libraries(model: str) -> dict[str, Any]:
    """Import the library ``model``, or all the installed ones for ``"auto"``."""
    libraries = {}
    for name in _LIBRARIES if model == "auto" else (model,):
        try:
            libraries[name] = importlib.import_module(name)
        except ImportError as exc:
            if model != "auto":
                raise ImportError(
                    f'AutoGBT requires {name}. Install it with: pip install "gators[automl]"'
                ) from exc
    if not libraries:
        raise ImportError(
            'AutoGBT requires xgboost or lightgbm. Install them with: pip install "gators[automl]"'
        )
    return libraries


def _validation_score(metric: str, y: np.ndarray, predicted: np.ndarray, weight: Any) -> float:
    """Score class probabilities, or numbers for a regression, the same way for any library."""
    if metric in ("rmse", "mae", "mape"):
        error = np.abs(predicted.astype(float) - y)
        if metric == "rmse":
            return math.sqrt(np.average(error**2, weights=weight))
        if metric == "mape":
            with np.errstate(divide="ignore", invalid="ignore"):
                error = error / np.abs(y)
        return float(np.average(error, weights=weight))
    # XGBoost returns float32: the same precision clips certain predictions the same way.
    predicted = predicted.astype(np.float32)
    classes = np.arange(predicted.shape[1])
    if metric == "error":
        return 1.0 - float(accuracy_score(y, predicted.argmax(axis=1), sample_weight=weight))
    if metric == "logloss":
        return float(log_loss(y, predicted, labels=classes, sample_weight=weight))
    if len(np.unique(y)) < len(classes):
        return math.nan
    if len(classes) > 2:
        return float(
            roc_auc_score(y, predicted, multi_class="ovr", average="weighted", sample_weight=weight)
        )
    scorer = roc_auc_score if metric == "auc" else average_precision_score
    return float(scorer(y, predicted[:, 1], sample_weight=weight))


def _is_classification(estimator: Any) -> bool:
    task = estimator._task or estimator.task
    return task in ("binary", "multiclass")


class AutoGBT(_BaseTransformer):
    """Preprocess, tune and train an XGBoost or LightGBM model from a raw Polars frame.

    ``fit`` infers the task, plans the preprocessing from the column dtypes
    (see ``FeaturePlanner``), tunes XGBoost and LightGBM by cross-validation with early stopping,
    then refits the preprocessing and the best model on all rows. The search tries a default
    setting of each library and a few random ones, and then alternates between small changes to
    the best setting and new random ones. It also tries each setting with or without features made
    of pairs of columns (see ``pair_features``).

    In each fold the preprocessing is fitted on the training rows only, and target encodings of
    those rows are out of fold, so the target does not leak into the scores.

    Parameters
    ----------
    task : {"auto", "binary", "multiclass", "regression"}, default="auto"
        Learning task. ``"auto"`` infers it from ``y``: two distinct values are binary, labels
        and integers with at most 20 distinct values are multiclass, and the rest is
        regression. Set it for an integer count or rating to be predicted as a number.
    model : {"auto", "xgboost", "lightgbm"}, default="auto"
        Library to tune. ``"auto"`` tunes every installed one in the same search and keeps the
        best model. Set it to get the same search on any machine.
    metric : str, default="auto"
        Metric of early stopping and model selection. Binary: ``"logloss"`` (default),
        ``"auc"``, ``"aucpr"``, ``"error"``. Multiclass: ``"logloss"`` (default), ``"auc"``,
        ``"error"``. Regression: ``"rmse"`` (default), ``"mae"``, ``"mape"``.
    n_trials : int, default=20
        Number of hyperparameter settings to try, all libraries included. The first one of each
        library is a fixed default setting.
    time_budget : float or None, default=None
        Seconds after which the search ends. A trial still running then is discarded, except the
        first one, which is always completed. The final refit comes on top, so ``fit`` can take
        longer.
    cv : int or splitter, default=5
        Number of shuffled folds, stratified for classification, or any scikit-learn splitter.
        Use ``TimeSeriesSplit`` for rows in time order, and ``GroupKFold`` with
        ``fit(groups=)`` when rows of one entity must stay together.
    max_estimators : int, default=2000
        Largest number of boosting rounds.
    early_stopping_rounds : int, default=50
        Rounds without improvement on the validation fold after which boosting stops.
    search_space : dict or None, default=None
        Parameters mapped to a list of values or a scipy distribution. It replaces the default
        space, and then every trial is a random draw from it. It needs ``model`` to name the
        library the parameters belong to.
    model_params : dict or None, default=None
        Fixed parameters, such as ``{"device": "cuda"}`` or ``{"scale_pos_weight": 10}``. They
        take precedence over the search. It needs ``model`` too.
    planner : FeaturePlanner or None, default=None
        Preprocessing options. Its ``task`` and ``pair_features`` are replaced by those of this
        estimator.
    pair_features : bool or "auto", default="auto"
        Whether to add differences, ratios and joint frequencies of pairs of columns (see
        ``FeaturePlanner``). ``"auto"`` lets the search decide by cross-validation: the default
        setting of the best library is tried with them, and they are kept for the later trials
        only if they clearly improve it on the folds. Otherwise that trial cannot be the best one,
        and comes last in ``leaderboard_``. With a ``search_space``, each trial draws the choice.
        They add up to 168 columns; False saves their time and memory on large data.
    random_state : int, default=0
        Seed of the folds, the search and the models.
    n_jobs : int, default=-1
        Largest number of threads; ``-1`` uses all cores. The folds of a trial run in parallel,
        and small data gets fewer threads, because more would slow the training down. The folds
        run one after another on a GPU or with XGBoost ``callbacks`` in ``model_params``.
    verbose : bool, default=False
        Print one line per trial.

    Examples
    --------
    >>> import polars as pl
    >>> from gators.automl import AutoGBT
    >>> X = pl.DataFrame({
    ...     "amount": [float(i % 50) for i in range(200)],
    ...     "plan": ["free", "pro", "team", "free"] * 50,
    ... })
    >>> y = pl.Series("churn", ["yes" if i % 50 > 25 else "no" for i in range(200)])
    >>> auto = AutoGBT(n_trials=2, cv=3).fit(X, y)
    >>> auto.task_
    'binary'
    >>> auto.predict(X.head(2)).tolist()
    ['no', 'no']
    >>> auto.leaderboard_.height
    2
    >>> auto.feature_importances_["feature"][0]
    'amount'

    Notes
    -----
    - Requires xgboost, lightgbm or both: ``pip install "gators[automl]"`` installs both.
    - ``best_score_`` is slightly optimistic, because the folds that score a trial also stop its
      boosting and select it. Keep a holdout set to report performance.
    - ``best_pipeline_`` is an ordinary ``Pipeline``. For classification its model predicts
      integer codes, whose labels are ``classes_``; ``AutoGBT.predict`` returns the labels.
    - Trees cannot extrapolate: a regression target with a trend needs to be detrended first.
    """

    # ``Pipeline`` gives this estimator the Polars frame, not a NumPy array.
    _takes_polars_frame: ClassVar[bool] = True
    # ``available_if`` descriptors, so ``hasattr(auto, "predict_proba")`` follows the task.
    model_config = ConfigDict(ignored_types=(type(available_if(bool)(len)),))

    task: Literal["auto", "binary", "multiclass", "regression"] = "auto"
    model: Literal["auto", "xgboost", "lightgbm"] = "auto"
    metric: Literal["auto", "logloss", "auc", "aucpr", "error", "rmse", "mae", "mape"] = "auto"
    n_trials: Annotated[int, Field(ge=1)] = 20
    time_budget: Annotated[float, Field(gt=0)] | None = None
    cv: Any = 5
    max_estimators: Annotated[int, Field(ge=1)] = 2000
    early_stopping_rounds: Annotated[int, Field(ge=1)] = 50
    search_space: dict[str, Any] | None = None
    model_params: dict[str, Any] | None = None
    planner: FeaturePlanner | None = None
    pair_features: bool | Literal["auto"] = "auto"
    random_state: int = 0
    n_jobs: int = -1
    verbose: bool = False
    _task: Task | None = PrivateAttr(default=None)
    _metric: str = PrivateAttr(default="")
    _label_encoder: LabelEncoder | None = PrivateAttr(default=None)
    _best_pipeline: Pipeline | None = PrivateAttr(default=None)
    _best_library: str = PrivateAttr(default="")
    _best_params: dict[str, Any] = PrivateAttr(default_factory=dict)
    _best_score: float = PrivateAttr(default=math.nan)
    _leaderboard: pl.DataFrame | None = PrivateAttr(default=None)
    _plan: pl.DataFrame | None = PrivateAttr(default=None)

    def model_post_init(self, __context: Any) -> None:
        """Check the options that depend on each other."""
        super().model_post_init(__context)
        if isinstance(self.cv, bool) or (isinstance(self.cv, int) and self.cv < 2):
            raise ValueError(f"cv must be an integer >= 2 or a splitter, got {self.cv!r}.")
        if not isinstance(self.cv, int) and not hasattr(self.cv, "get_n_splits"):
            raise TypeError(f"cv must be an integer or a splitter, got {type(self.cv).__name__}.")
        if self.model == "auto" and (self.search_space or self.model_params):
            raise ValueError(
                "search_space and model_params hold the parameters of one library: set model to "
                f"one of {list(_LIBRARIES)}."
            )
        reserved = {
            "n_estimators",
            "early_stopping_rounds",
            "eval_metric",
            "random_state",
            "n_jobs",
        }
        for option in ("search_space", "model_params"):
            if clash := sorted(reserved & set(getattr(self, option) or {})):
                raise ValueError(f"{option} cannot set {clash}: use the parameters of AutoGBT.")

    # Fitted attributes

    @property
    def task_(self) -> str:
        """Task the model was fitted for."""
        self.check_is_fitted()
        assert self._task is not None
        return self._task

    @property
    def metric_(self) -> str:
        """Metric that selected the model."""
        self.check_is_fitted()
        return self._metric

    @property
    def best_pipeline_(self) -> Pipeline:
        """Preprocessing and best model, fitted on all rows."""
        self.check_is_fitted()
        assert self._best_pipeline is not None
        return self._best_pipeline

    @property
    def best_model_(self) -> str:
        """Library of the best trial: ``"xgboost"`` or ``"lightgbm"``."""
        self.check_is_fitted()
        return self._best_library

    @property
    def best_params_(self) -> dict[str, Any]:
        """Parameters of the best trial, with its number of boosting rounds."""
        self.check_is_fitted()
        return dict(self._best_params)

    @property
    def best_score_(self) -> float:
        """Mean validation score of the best trial."""
        self.check_is_fitted()
        return self._best_score

    @property
    def leaderboard_(self) -> pl.DataFrame:
        """One row per trial, best first: library, scores, rounds, seconds, pairs, parameters."""
        self.check_is_fitted()
        assert self._leaderboard is not None
        return self._leaderboard

    @property
    def plan_(self) -> pl.DataFrame:
        """Role, transformers and reason for each input column (see ``FeaturePlanner``)."""
        self.check_is_fitted()
        assert self._plan is not None
        return self._plan

    @property
    def classes_(self) -> np.ndarray:
        """Class labels, in the column order of ``predict_proba``."""
        self.check_is_fitted()
        if self._label_encoder is None:
            raise AttributeError("A regression model has no classes_.")
        return self._label_encoder.classes_.to_numpy()

    @property
    def feature_importances_(self) -> pl.DataFrame:
        """Share of the total gain of each preprocessed feature, largest first."""
        pipeline = self.best_pipeline_
        gains = np.asarray(pipeline.steps[-1][1].feature_importances_, dtype=float)
        return pl.DataFrame(
            {
                "feature": pipeline.get_feature_names_out(),
                "importance": gains / (gains.sum() or 1.0),
            }
        ).sort("importance", descending=True, maintain_order=True)

    # Fit

    def fit(
        self, X: pl.DataFrame, y: Any = None, sample_weight: Any = None, groups: Any = None
    ) -> "AutoGBT":
        """Plan the preprocessing, tune the models and refit the best model on all rows.

        Parameters
        ----------
        X : pl.DataFrame or pl.LazyFrame
            Raw training features. A LazyFrame is collected.
        y : pl.Series or array-like
            Target, without missing values: labels of any dtype, or numbers.
        sample_weight : array-like or None, default=None
            One weight per row, used by the encoders, the model and the validation metric.
        groups : array-like or None, default=None
            One group per row, passed to the ``cv`` splitter.

        Returns
        -------
        AutoGBT
            The fitted instance.
        """
        libraries = _import_libraries(self.model)
        start = time.perf_counter()
        if not isinstance(X, pl.DataFrame):
            raise TypeError(f"AutoGBT: X must be a Polars frame, got {type(X).__name__}.")
        target = self._prepare_target(X, y)
        weight = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
        if weight is not None and weight.shape != (X.height,):
            raise ValueError("AutoGBT: sample_weight must have one weight per row of X.")

        plans = self._plan_preprocessing(X, target)
        splits = self._split(X, target, groups)
        # Keyed like `plans`. The matrices with pairs are only made if a trial needs them.
        folds: dict[bool, list[dict[str, Any]]] = {}
        trials: list[dict[str, Any]] = []
        higher = _METRICS[cast(str, self._task)][self._metric][2]
        end = math.inf if self.time_budget is None else start + self.time_budget
        for library, pairs, params in self._sample_params(
            list(libraries), list(plans), trials, higher
        ):
            if trials and time.perf_counter() > end:
                break
            if pairs not in folds:
                folds[pairs] = self._prepare_folds(X, target, weight, splits, plans[pairs][0])
            deadline = end if trials else math.inf
            trial = self._run_trial(
                libraries[library], library, len(trials), params, folds[pairs], deadline
            )
            if trial is None:
                break
            trials.append({**trial, "pair_features": pairs})
            if self.verbose:
                self._print_trial(trials[-1])

        scored = _eligible(trials)
        if not scored:
            raise ValueError(
                f"AutoGBT: no trial has a finite {self._metric}. A validation fold may hold a "
                "single class; use fewer or stratified folds."
            )
        best = _best_trial(scored, higher)
        self._best_score = best["mean_score"]
        self._best_library = best["model"]
        self._best_params = {**best["params"], "n_estimators": best["n_estimators"]}
        self._leaderboard = _leaderboard(trials, higher)

        model = self._make_model(
            libraries[self._best_library], self._best_library, best["params"], best["n_estimators"]
        )
        preprocessing, self._plan = plans[best["pair_features"]]
        width = folds[best["pair_features"]][0]["X"].shape[1]
        model.set_params(n_jobs=self._n_threads(self._best_library, X.height * width))
        self._best_pipeline = Pipeline(steps=[*clone(preprocessing).steps, ("model", model)])
        self._best_pipeline.fit(X, target, sample_weight=weight)
        return self

    def _prepare_target(self, X: pl.DataFrame, y: Any) -> pl.Series:
        """Check the target, set the task and the metric, and encode class labels."""
        if y is None:
            raise ValueError("AutoGBT.fit requires y.")
        y = _as_target(y)
        if not isinstance(y, pl.Series):
            raise TypeError(f"AutoGBT: y must be one-dimensional, got {type(y).__name__}.")
        if len(y) != X.height:
            raise ValueError(f"AutoGBT: X has {X.height} rows and y has {len(y)} values.")
        if y.null_count() or (y.dtype.is_float() and not y.is_finite().all()):
            raise ValueError("AutoGBT: y has missing or infinite values. Remove those rows first.")
        if y.n_unique() < 2:
            raise ValueError("AutoGBT: y has a single distinct value.")

        self._task = infer_task(y) if self.task == "auto" else self.task
        metrics = _METRICS[self._task]
        self._metric = next(iter(metrics)) if self.metric == "auto" else self.metric
        if self._metric not in metrics:
            raise ValueError(
                f"AutoGBT: metric {self.metric!r} is not available for a {self._task} task. "
                f"Use one of {list(metrics)}."
            )
        if self._task == "regression":
            self._label_encoder = None
            if not y.dtype.is_numeric():
                raise ValueError(f"AutoGBT: a regression target must be numeric, got {y.dtype}.")
            return y.cast(pl.Float64)
        self._label_encoder = LabelEncoder()
        codes = self._label_encoder.fit_transform(y)
        if self._task == "binary" and codes.max() != 1:
            raise ValueError(f"AutoGBT: a binary target has 2 classes, y has {codes.n_unique()}.")
        return codes

    def _plan_preprocessing(
        self, X: pl.DataFrame, y: pl.Series
    ) -> dict[bool, tuple[Pipeline, pl.DataFrame]]:
        """Return the unfitted steps and their plan, by whether they add pair features."""
        plans: dict[bool, tuple[Pipeline, pl.DataFrame]] = {}
        for pairs in (False, True) if self.pair_features == "auto" else (self.pair_features,):
            planner = clone(self.planner) if self.planner is not None else FeaturePlanner()
            planner.set_params(task=self._task, pair_features=pairs)
            steps = planner.build(X, y).steps
            if plans and len(steps) == len(plans[False][0].steps) - 1:
                break  # no columns to pair
            handoff = ("handoff", ModelHandoff(dtype="float32"))
            plans[pairs] = (Pipeline(steps=[*steps, handoff]), planner.plan_)
        return plans

    def _splitter(self, y: pl.Series) -> Any:
        """Return the splitter, with fewer folds if a class is too rare for ``cv`` of them."""
        if not isinstance(self.cv, int):
            return self.cv
        if self._task == "regression":
            return KFold(self.cv, shuffle=True, random_state=self.random_state)
        rarest = int(y.value_counts()["count"].min())  # type: ignore[arg-type]
        if rarest < 2:
            raise ValueError(
                "AutoGBT: a class has a single row, so it cannot be both trained on and "
                "validated. Merge or remove the rare classes."
            )
        if rarest < self.cv:
            warnings.warn(
                f"AutoGBT: the rarest class has {rarest} rows; using {rarest} folds instead of "
                f"{self.cv}.",
                UserWarning,
                stacklevel=4,
            )
        n_splits = min(self.cv, rarest)
        return StratifiedKFold(n_splits, shuffle=True, random_state=self.random_state)

    def _split(self, X: pl.DataFrame, y: pl.Series, groups: Any) -> list[tuple[Any, Any]]:
        """Return the rows of each fold, drawn once so that all trials share them."""
        labels = y.to_numpy()
        n_classes = 0 if self._task == "regression" else int(labels.max()) + 1
        splits = list(self._splitter(y).split(np.zeros((X.height, 1)), labels, groups))
        for train, _ in splits:
            if n_classes and len(np.unique(labels[train])) < n_classes:
                raise ValueError(
                    "AutoGBT: the training rows of a fold miss a class. Use a stratified `cv`, "
                    "fewer folds, or merge the rare classes."
                )
        return splits

    def _prepare_folds(
        self,
        X: pl.DataFrame,
        y: pl.Series,
        weight: Any,
        splits: list[tuple[Any, Any]],
        preprocessing: Pipeline,
    ) -> list[dict[str, Any]]:
        """Preprocess each fold once; every trial then reuses the matrices."""
        labels = y.to_numpy()
        folds = []
        for train, valid in splits:
            steps = clone(preprocessing)
            w_train = None if weight is None else weight[train]
            X_train = steps.fit_transform(
                X[train], y[train], sample_weight=_accepted(steps, w_train)
            )
            folds.append(
                {
                    "X": X_train,
                    "y": labels[train],
                    "sample_weight": w_train,
                    "X_valid": steps.transform(X[valid]),
                    "y_valid": labels[valid],
                    "weight_valid": None if weight is None else weight[valid],
                }
            )
        return folds

    def _sample_params(
        self,
        libraries: list[str],
        choices: list[bool],
        trials: list[dict[str, Any]],
        higher: bool,
    ) -> Iterator[tuple[str, bool, dict[str, Any]]]:
        """Yield the library, whether to pair columns, and the setting of each trial.

        ``choices`` holds the possible values of the second one, and ``trials`` the results so far.
        """
        fixed = set(self.model_params or {})
        if self.search_space is not None:
            space = {k: v for k, v in self.search_space.items() if k not in fixed}
            if len(choices) > 1:
                space["pair_features"] = choices
            n_random = self.n_trials
            if all(isinstance(values, (list, tuple)) for values in space.values()):
                n_random = min(n_random, math.prod(len(values) for values in space.values()))
            for params in ParameterSampler(space, n_random, random_state=self.random_state):
                pairs = bool(params.pop("pair_features", choices[0]))
                yield (
                    libraries[0],
                    pairs,
                    {k: v.item() if isinstance(v, np.generic) else v for k, v in params.items()},
                )
            return

        def best_trial() -> dict[str, Any] | None:
            scored = _eligible(trials)
            return _best_trial(scored, higher) if scored else None

        def first(library: str) -> dict[str, Any]:
            return {k: v for k, v in _FIRST_TRIAL[library].items() if k not in fixed}

        for library in libraries[: self.n_trials]:
            yield library, choices[0], first(library)
        n_left = self.n_trials - len(libraries)
        pairs = choices[0]
        if len(choices) > 1 and n_left > 0:
            best = best_trial()
            library = best["model"] if best else libraries[0]
            yield library, choices[1], first(library)
            n_left -= 1
            pairs = best is None or _clear_gain(best["scores"], trials[-1]["scores"], higher)
            trials[-1]["rejected"] = not pairs
        ranges = {
            library: {k: v for k, v in _RANGES[library].items() if k not in fixed}
            for library in libraries
        }
        rng = np.random.default_rng(self.random_state)
        turns = itertools.cycle(libraries)
        for i in range(n_left):
            best = best_trial()
            if best and i >= _N_EXPLORE and (i - _N_EXPLORE) % 2 == 0:
                yield best["model"], pairs, _draw(ranges[best["model"]], best["params"], rng)
            else:
                library = next(turns)
                yield library, pairs, _draw(ranges[library], {}, rng)

    def _n_threads(self, library: str, cells: int, n_parallel: int = 1) -> int:
        """Return the threads of a ``library`` model for a matrix of ``cells`` values."""
        available = effective_n_jobs(self.n_jobs or -1) // n_parallel
        return max(1, min(available, 1 + cells // _CELLS_PER_THREAD[library]))

    def _make_model(
        self, module: Any, library: str, params: dict[str, Any], n_estimators: int
    ) -> Any:
        """Return an unfitted model of ``library``."""
        task = cast(str, self._task)
        prefix = "XGB" if library == "xgboost" else "LGBM"
        cls = getattr(module, prefix + ("Regressor" if task == "regression" else "Classifier"))
        defaults: dict[str, Any] = {
            "objective": _OBJECTIVES[library]["mae" if self._metric == "mae" else task],
            "random_state": self.random_state,
            "n_jobs": self.n_jobs,
        }
        if library == "xgboost":
            defaults |= {"tree_method": "hist", "eval_metric": _METRICS[task][self._metric][0]}
        else:
            # LightGBM ignores `subsample` without a frequency.
            defaults |= {
                "subsample_freq": 1,
                "importance_type": "gain",
                "deterministic": True,
                "verbosity": -1,
            }
            if "force_col_wise" not in (self.model_params or {}):
                # Otherwise LightGBM times both layouts, and the choice can change the result.
                defaults["force_row_wise"] = True
        return cls(**{**defaults, **params, **(self.model_params or {})}, n_estimators=n_estimators)

    def _fit_fold(
        self, module: Any, library: str, model: Any, fold: dict[str, Any], deadline: float
    ) -> int:
        """Fit ``model`` with early stopping, or until ``deadline``; return its best round."""
        eval_set: dict[str, Any] = {"eval_set": [(fold["X_valid"], fold["y_valid"])]}
        w_valid = None if fold["weight_valid"] is None else [fold["weight_valid"]]
        if library == "xgboost":

            class Deadline(module.callback.TrainingCallback):  # type: ignore[misc]
                def after_iteration(self, model: Any, epoch: int, evals_log: Any) -> bool:
                    return time.perf_counter() > deadline

            model.set_params(early_stopping_rounds=self.early_stopping_rounds)
            if math.isfinite(deadline):
                model.set_params(callbacks=[*(model.callbacks or []), Deadline()])
            model.fit(
                fold["X"],
                fold["y"],
                sample_weight=fold["sample_weight"],
                sample_weight_eval_set=w_valid,
                verbose=False,
                **eval_set,
            )
            # The deadline may have stopped the model before its first evaluation.
            return 0 if time.perf_counter() > deadline else model.best_iteration + 1

        def stop_at_deadline(env: Any) -> None:
            if time.perf_counter() > deadline:
                raise module.callback.EarlyStopException(env.iteration, env.evaluation_result_list)

        if "eval_X" in inspect.signature(model.fit).parameters:
            # LightGBM deprecated `eval_set` in favour of these.
            eval_set = {"eval_X": fold["X_valid"], "eval_y": fold["y_valid"]}
        model.fit(
            fold["X"],
            fold["y"],
            sample_weight=fold["sample_weight"],
            eval_sample_weight=w_valid,
            eval_metric=_METRICS[cast(str, self._task)][self._metric][1],
            callbacks=[
                stop_at_deadline,
                module.early_stopping(
                    self.early_stopping_rounds, first_metric_only=True, verbose=False
                ),
            ],
            **eval_set,
        )
        return int(model.best_iteration_ or self.max_estimators)

    def _run_trial(
        self,
        module: Any,
        library: str,
        number: int,
        params: dict[str, Any],
        folds: list[dict[str, Any]],
        deadline: float,
    ) -> dict[str, Any] | None:
        """Cross-validate one setting with early stopping; ``None`` if the deadline passed."""
        start = time.perf_counter()
        options = {**params, **(self.model_params or {})}
        sequential = str(options.get("device") or "cpu") != "cpu" or options.get("callbacks")
        n_parallel = 1 if sequential else min(len(folds), effective_n_jobs(self.n_jobs or -1))

        def run(fold: dict[str, Any]) -> tuple[float, int]:
            model = self._make_model(module, library, params, self.max_estimators)
            model.set_params(n_jobs=self._n_threads(library, fold["X"].size, n_parallel))
            best_round = self._fit_fold(module, library, model, fold, deadline)
            if time.perf_counter() > deadline:
                return math.nan, 0
            predict = model.predict if self._task == "regression" else model.predict_proba
            score = _validation_score(
                self._metric, fold["y_valid"], predict(fold["X_valid"]), fold["weight_valid"]
            )
            return score, best_round

        with ThreadPoolExecutor(n_parallel) as pool:
            scores, rounds = zip(*pool.map(run, folds), strict=True)
        if time.perf_counter() > deadline:
            return None
        return {
            "trial": number,
            "model": library,
            "mean_score": float(np.mean(scores)),
            "std_score": float(np.std(scores)),
            "scores": scores,
            "n_estimators": max(1, round(float(np.mean(rounds)))),
            "seconds": time.perf_counter() - start,
            "params": params,
        }

    def _print_trial(self, trial: dict[str, Any]) -> None:
        """Print one line about a trial."""
        model = trial["model"] + (" + pairs" if trial["pair_features"] else "")
        print(
            f"[AutoGBT] trial {trial['trial'] + 1}/{self.n_trials} · {model} · {self._metric} "
            f"{trial['mean_score']:.5f} ± {trial['std_score']:.5f}  |  "
            f"{trial['n_estimators']} rounds  ({trial['seconds']:.1f}s)"
        )

    # Predict

    def predict(self, X: pl.DataFrame) -> np.ndarray:
        """Predict class labels, or numbers for a regression.

        Parameters
        ----------
        X : pl.DataFrame or pl.LazyFrame
            Raw features.

        Returns
        -------
        numpy.ndarray
            One prediction per row; class labels are those of ``y`` in ``fit``.
        """
        predicted = self.best_pipeline_.predict(X)
        if self._label_encoder is None:
            return predicted
        return self.classes_[predicted.astype(int)]

    @available_if(_is_classification)
    def predict_proba(self, X: pl.DataFrame) -> np.ndarray:
        """Predict class probabilities.

        Parameters
        ----------
        X : pl.DataFrame or pl.LazyFrame
            Raw features.

        Returns
        -------
        numpy.ndarray
            One row per row of ``X`` and one column per label of ``classes_``.
        """
        return self.best_pipeline_.predict_proba(X)

    def score(self, X: pl.DataFrame, y: Any, sample_weight: Any = None) -> float:
        """Return the accuracy, or R² for a regression.

        Parameters
        ----------
        X : pl.DataFrame or pl.LazyFrame
            Raw features.
        y : pl.Series or array-like
            True target.
        sample_weight : array-like or None, default=None
            One weight per row.

        Returns
        -------
        float
            Accuracy or coefficient of determination of the predictions.
        """
        metric = r2_score if self._label_encoder is None else accuracy_score
        predicted = self.predict(X)
        true = _as_target(y)
        true = true.to_numpy() if isinstance(true, pl.Series) else np.asarray(true)
        return float(metric(true, predicted, sample_weight=sample_weight))

    def to_onnx(self) -> Any:
        """Export the preprocessing and the best model as one ONNX graph.

        Needs ``pip install "gators[onnx]"``. Run the graph on raw rows with
        ``create_session`` and ``run_session`` of ``gators.onnx_converters``.

        Returns
        -------
        onnx.ModelProto
            For a classification its outputs are ``label``, the position of the predicted
            label in ``classes_``, and ``probabilities``; for a regression ``variable``.

        Raises
        ------
        OnnxNotSupportedError
            If a preprocessing step has no ONNX equivalent.

        Examples
        --------
        This example needs a fitted model and the ``onnx`` extra, so it is not run:

        >>> from gators.onnx_converters import create_session, run_session  # doctest: +SKIP
        >>> session = create_session(auto.to_onnx())  # doctest: +SKIP
        >>> run_session(session, X)["probabilities"]  # doctest: +SKIP
        """
        pipeline = self.best_pipeline_
        try:
            import onnxmltools
            from onnxmltools.convert.common.data_types import FloatTensorType

            from ..onnx_converters import pipeline_to_scoring_onnx
        except ImportError as exc:
            raise ImportError(
                'to_onnx needs onnxmltools. Install it with: pip install "gators[onnx]"'
            ) from exc

        preprocessing = pipeline[:-2]  # without the handoff to NumPy and the model
        columns = list(preprocessing.get_feature_names_out())
        options: dict[str, Any] = {
            "initial_types": [("input", FloatTensorType([None, len(columns)]))],
            "target_opset": 15,
        }
        if self.best_model_ == "xgboost":
            model = onnxmltools.convert_xgboost(pipeline.steps[-1][1], **options)
        else:
            model = onnxmltools.convert_lightgbm(pipeline.steps[-1][1], zipmap=False, **options)
        return pipeline_to_scoring_onnx(preprocessing, model, columns, nullable=True)

    def _compute_feature_names_out(self) -> list[str]:
        """Return the features the model receives."""
        return self.best_pipeline_.get_feature_names_out()

    def __sklearn_tags__(self) -> Any:
        """Return classifier or regressor tags, once the task is set or inferred."""
        from sklearn.utils import ClassifierTags, RegressorTags

        tags = super().__sklearn_tags__()
        tags.target_tags.required = True
        task = self._task or self.task
        if task == "regression":
            tags.estimator_type, tags.regressor_tags = "regressor", RegressorTags()
        elif task != "auto":
            tags.estimator_type = "classifier"
            tags.classifier_tags = ClassifierTags(multi_class=task == "multiclass")
        return tags


def _eligible(trials: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the trials that can be the best one."""
    return [t for t in trials if math.isfinite(t["mean_score"]) and not t.get("rejected")]


def _clear_gain(before: Sequence[float], after: Sequence[float], higher: bool) -> bool:
    """Whether the scores of the same folds improve by more than their noise."""
    gains = (np.asarray(after) - np.asarray(before)) * (1 if higher else -1)
    error = np.std(gains, ddof=1) / math.sqrt(len(gains)) if len(gains) > 1 else 0.0
    return bool(np.mean(gains) > _MIN_PAIR_GAIN * error)


def _best_trial(trials: list[dict[str, Any]], higher: bool) -> dict[str, Any]:
    return (max if higher else min)(trials, key=lambda t: t["mean_score"])


def _leaderboard(trials: list[dict[str, Any]], higher: bool) -> pl.DataFrame:
    """Return the trials as a frame, best first and rejected last."""
    hidden = {"params", "scores", "rejected"}
    rows = [{**{k: v for k, v in t.items() if k not in hidden}, **t["params"]} for t in trials]
    rejected = pl.Series([bool(t.get("rejected")) for t in trials], dtype=pl.Boolean)
    return pl.DataFrame(rows, infer_schema_length=None, strict=False).sort(
        rejected, "mean_score", descending=[False, higher], nulls_last=True, maintain_order=True
    )
