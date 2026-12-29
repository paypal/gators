# SPDX-License-Identifier: Apache-2.0
"""Automatic preprocessing, tuning and training of gradient-boosted trees."""

import functools
import importlib
import inspect
import itertools
import math
import time
import warnings
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from numbers import Integral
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
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    ParameterSampler,
    StratifiedGroupKFold,
    StratifiedKFold,
)
from sklearn.utils.metaestimators import available_if

from ..encoders import LabelEncoder
from ..feature_generation import ListFeatures
from ..pipeline.model_handoff import ModelHandoff
from ..pipeline.pipeline import Pipeline
from ..transformer._base_transformer import _as_target, _BaseTransformer
from ._stacking import Stacker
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
# Learning rate of these trials under a time budget: a good model in a third of the rounds.
_FAST_RATE = 0.3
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
# Other names that the libraries accept for the parameters that this module sets, searches or reads.
_ALIASES: dict[str, dict[str, str]] = {
    "xgboost": {
        "eta": "learning_rate",
        "alpha": "reg_alpha",
        "lambda": "reg_lambda",
        "min_split_loss": "gamma",
        "seed": "random_state",
        "nthread": "n_jobs",
        "num_boost_round": "n_estimators",
    },
    "lightgbm": {
        alias: name
        for name, aliases in {
            "learning_rate": ("eta", "shrinkage_rate"),
            "num_leaves": ("num_leaf", "max_leaves", "max_leaf", "max_leaf_nodes"),
            "min_child_samples": (
                "min_data_in_leaf",
                "min_data_per_leaf",
                "min_data",
                "min_samples_leaf",
            ),
            "subsample": ("bagging_fraction", "bagging", "sub_row"),
            "subsample_freq": ("bagging_freq",),
            "colsample_bytree": ("feature_fraction", "sub_feature"),
            "reg_lambda": ("lambda_l2", "lambda", "l2_regularization"),
            "reg_alpha": ("lambda_l1", "l1_regularization"),
            "objective": ("objective_type", "application", "app", "loss"),
            "boosting_type": ("boosting", "boost"),
            "is_unbalance": ("unbalance", "unbalanced_sets"),
            "monotone_constraints": ("mc", "monotone_constraint", "monotonic_cst"),
            "device": ("device_type",),
            "verbosity": ("verbose",),
            "random_state": ("seed", "random_seed"),
            "n_jobs": ("num_threads", "num_thread", "nthread", "nthreads"),
            "metric": ("metrics", "metric_types"),
            "early_stopping_rounds": (
                "early_stopping_round",
                "early_stopping",
                "n_iter_no_change",
            ),
            "n_estimators": (
                "num_iterations",
                "num_iteration",
                "n_iter",
                "num_tree",
                "num_trees",
                "num_round",
                "num_rounds",
                "nrounds",
                "num_boost_round",
                "max_iter",
            ),
        }.items()
        for alias in aliases
    },
}
_TRIAL_COLUMNS = (
    "trial",
    "model",
    "mean_score",
    "std_score",
    "n_folds",
    "n_estimators",
    "seconds",
)
# Random trials before the search starts to refine the best setting.
_N_EXPLORE = 5
# Settings that are tried side by side. The size does not follow the number of threads,
# so that the search gives the same result on any machine.
_BATCH = 8
# Best settings that a blend chooses its members from. More of them cost time and add little.
_N_CANDIDATES = 12
# Times a member is added to a blend; the best blend on the way is kept.
_N_PICKS = 12
# Validation rows of each fold that choose the members of a blend.
_BLEND_ROWS = 5_000
# Share of the time budget that the members of a blend may keep for their refit.
_BLEND_SHARE = 0.3
# Rounds of the trees that correct a blend: a first try, which most data does not pass, then all.
_STACK_ROUNDS = (50, 300)
_STACK_STEP = 10
# Largest number of validation rows for these trees, and of rows x features x classes.
_STACK_ROWS = 50_000
_STACK_CELLS = 20_000_000
# Share of the time budget that they may take.
_STACK_SHARE = 0.1
# Parameters of the user that a correction trained without them would undo.
_NOT_STACKED = {
    "class_weight",
    "interaction_constraints",
    "is_unbalance",
    "monotone_constraints",
    "objective",
    "scale_pos_weight",
}
# Pair features, and the correction of a blend, are kept if they improve the first setting, or the
# blend, by more than this many standard errors of the differences between folds. Smaller gains
# rarely last, and the added columns slow each trial.
_MIN_PAIR_GAIN = 2.0
# Under a time budget, the parts of one validation fold can stand in for the folds, if each of the
# `_N_PARTS` parts has this many rows.
_N_PARTS = 5
_PART_ROWS = 200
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
    the best setting and new random ones. It runs several settings side by side, each on
    all folds. It also decides whether to add features made of pairs of columns (see
    ``pair_features``). With ``ensemble_size`` above 1, the predictions are the weighted average
    of several of the models that the search tried.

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
        library is a fixed default setting. Each one is run on all folds, unless ``time_budget``
        runs out.
    time_budget : float or None, default=None
        Seconds that ``fit`` aims to take, refit included. The search starts with fast settings on
        a single fold, stops the models that would leave no time for the refit, and keeps them with
        the rounds they reached. The time of the refit is an estimate, and a first model is always
        trained, so ``fit`` can take longer on large data. The result depends on the machine.
    cv : int or splitter, default=5
        Number of shuffled folds, stratified for classification, or any scikit-learn splitter.
        With ``fit(groups=)``, a number also keeps the rows of each group in one fold. Use
        ``TimeSeriesSplit`` for rows in time order.
    max_estimators : int, default=2000
        Largest number of boosting rounds.
    early_stopping_rounds : int, default=50
        Rounds without improvement on the validation fold after which boosting stops, for a
        learning rate of 0.1 or less. Larger rates need proportionally fewer rounds, at least 10.
    search_space : dict or None, default=None
        Parameters mapped to a list of values or a scipy distribution. It replaces the default
        space, and then every trial is a random draw from it. It needs ``model`` to name the
        library the parameters belong to.
    model_params : dict or None, default=None
        Fixed parameters, such as ``{"device": "cuda"}`` or ``{"scale_pos_weight": 10}``. They
        take precedence over the search, also under another name of the library, such as ``eta``
        for ``learning_rate``. It needs ``model`` too.
    planner : FeaturePlanner or None, default=None
        Preprocessing options. Its ``task`` and ``pair_features`` are replaced by those of this
        estimator.
    pair_features : bool or "auto", default="auto"
        Whether to add differences, ratios and joint frequencies of pairs of columns (see
        ``FeaturePlanner``). ``"auto"`` lets the search decide: the default setting of
        the best library is tried with them on one fold, then on the others if it does better
        there, and they are kept for the later trials only if the gain is clear. Under a
        ``time_budget``, a clear gain across the parts of one large fold is enough. Otherwise that
        trial cannot be the best one, and comes last in ``leaderboard_``. With a ``search_space``,
        each trial draws the choice.
        They add up to 168 columns; False saves their time and memory on large data.
    ensemble_size : int, default=1
        Largest number of models to blend. Above 1, models are added to the best one, one at a
        time, as long as that improves the metric of the average prediction on the validation
        folds; each is refitted on all rows. Shallow trees trained on the validation predictions
        then correct the blend, but only if that clearly improves the metric across the folds (see
        ``stacked_``). It needs at least 3 folds, and is skipped if ``model_params`` or
        ``search_space`` sets the objective, class weights or constraints. A blend is often more
        accurate than its best model, but it takes longer to fit and to predict.
    random_state : int, default=0
        Seed of the folds, the search, the models and the default ``planner``.
    n_jobs : int, default=-1
        Largest number of threads; ``-1`` uses all cores. Folds and settings run in parallel,
        and small data gets fewer threads, because more would slow the training down. They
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
    - ``best_pipeline_``, ``best_params_``, ``best_score_`` and ``feature_importances_`` describe
      the best single model, also when the predictions come from a blend.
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
    ensemble_size: Annotated[int, Field(ge=1)] = 1
    random_state: Annotated[int, Field(ge=0, lt=2**32)] = 0
    n_jobs: int = -1
    verbose: bool = False
    _task: Task | None = PrivateAttr(default=None)
    _metric: str = PrivateAttr(default="")
    _label_encoder: LabelEncoder | None = PrivateAttr(default=None)
    _best_pipeline: Pipeline | None = PrivateAttr(default=None)
    # Weight and model of each member of the blend; the first one is the model of the pipeline.
    _members: list[tuple[float, Any]] = PrivateAttr(default_factory=list)
    _stacker: Stacker | None = PrivateAttr(default=None)
    _best_library: str = PrivateAttr(default="")
    _best_params: dict[str, Any] = PrivateAttr(default_factory=dict)
    _best_score: float = PrivateAttr(default=math.nan)
    _leaderboard: pl.DataFrame | None = PrivateAttr(default=None)
    _plan: pl.DataFrame | None = PrivateAttr(default=None)

    def model_post_init(self, __context: Any) -> None:
        """Check the options that depend on each other."""
        super().model_post_init(__context)
        if isinstance(self.cv, bool) or (isinstance(self.cv, Integral) and self.cv < 2):
            raise ValueError(f"cv must be an integer >= 2 or a splitter, got {self.cv!r}.")
        if not isinstance(self.cv, Integral) and not hasattr(self.cv, "get_n_splits"):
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
            "metric",
            "random_state",
            "n_jobs",
            # The other columns of the leaderboard.
            "pair_features",
            "weight",
            *_TRIAL_COLUMNS,
        }
        aliases = _ALIASES.get(self.model, {})
        for option in ("search_space", "model_params"):
            keys = getattr(self, option) or {}
            if clash := sorted(k for k in keys if aliases.get(k, k) in reserved):
                raise ValueError(f"{option} cannot set {clash}: use the parameters of AutoGBT.")
            self._named(option)

    def _named(self, option: Literal["search_space", "model_params"]) -> dict[str, Any]:
        """Return the parameters of ``option`` under the names that this module uses."""
        named: dict[str, Any] = {}
        for key, value in (getattr(self, option) or {}).items():
            name = _ALIASES.get(self.model, {}).get(key, key)
            if name in named:
                raise ValueError(f"{option} sets {name!r} twice, under two of its names.")
            named[name] = value
        return named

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
        """One row per trial: library, weight, scores, folds, rounds, seconds, pairs, parameters.

        The trials run on all folds come first, best first. Those that ``time_budget`` or the
        rejection of the pair features stopped earlier follow: their scores on fewer folds do not
        compare with the others. ``seconds`` adds up the folds, and
        ``weight`` is the share of the trial in the blend.
        """
        self.check_is_fitted()
        assert self._leaderboard is not None
        return self._leaderboard

    @property
    def stacked_(self) -> bool:
        """Whether shallow trees correct the predictions of the blend (see ``ensemble_size``)."""
        self.check_is_fitted()
        return self._stacker is not None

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
            One group per row, such as a customer. If ``cv`` is a number, the rows of a group stay
            in one fold; a splitter gets the groups and decides.

        Returns
        -------
        AutoGBT
            The fitted instance.
        """
        fitted = dict(self.__pydantic_private__ or {})
        try:
            self._search(X, y, sample_weight, groups)
        except BaseException:
            # A model that was already fitted still predicts.
            cast(dict[str, Any], self.__pydantic_private__).update(fitted)
            raise
        return self

    def _search(self, X: pl.DataFrame, y: Any, sample_weight: Any, groups: Any) -> None:
        """Search for the best model, then refit it on all rows."""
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
        # Keyed like `plans`, then by fold. They are only made when a trial needs them.
        folds: dict[bool, dict[int, dict[str, Any]]] = {pairs: {} for pairs in plans}

        def prepare(pairs: bool, i: int) -> dict[str, Any]:
            return self._prepare_fold(X, target, weight, splits[i], plans[pairs][0])

        trials: list[dict[str, Any]] = []
        higher = _METRICS[cast(str, self._task)][self._metric][2]
        end = math.inf if self.time_budget is None else start + self.time_budget
        everywhere = range(len(splits))
        n_started = 0  # Trials that the budget cuts short are dropped, but keep their number.
        for i, batch in enumerate(self._sample_batches(list(libraries), list(plans), trials)):
            new = [
                {"trial": n, "model": library, "pair_features": pairs, "params": params}
                for n, (library, pairs, params) in enumerate(batch, n_started)
            ]
            n_started += len(new)
            trials += new
            best = _best_trial(trials, higher)
            incumbent = [best] if best else []
            if i == 1 and self.search_space is None and len(plans) > 1 and best:
                self._try_pairs(libraries, best, new[0], everywhere, folds, prepare, trials, end)
            elif i == 0 and math.isfinite(end):
                # A usable model first. The other folds only matter if there is time to compare.
                self._run_trials(libraries, new, [0], folds, prepare, trials, end)
            else:
                self._run_trials(
                    libraries, incumbent + new, everywhere, folds, prepare, trials, end
                )
            trials[:] = [t for t in trials if "scores" in t]
            if self.ensemble_size == 1 and i:
                for result in (f for t in trials for f in t["folds"].values()):
                    result.pop("predicted", None)
            if self.verbose:
                for trial in new:
                    self._print_trial(trial)
            if time.perf_counter() > end - self._reserve(trials, higher):
                break

        best = _best_trial(trials, higher)
        if best is None:
            if self._metric == "mape":
                hint = " It is undefined where the target is 0: use 'mae' or 'rmse' instead."
            elif self._task == "regression":
                hint = ""
            else:
                hint = " A validation fold may miss a class; use fewer or stratified folds."
            raise ValueError(f"AutoGBT: no trial has a finite {self._metric}.{hint}")
        prepared = folds[best["pair_features"]]
        members = [(1.0, best)]
        stacker = None
        if self.ensemble_size > 1:
            members = _blend(
                trials,
                best,
                prepared,
                self._metric,
                higher,
                self.ensemble_size,
                lambda chosen: (
                    time.perf_counter() + self._refit_seconds(chosen) + self._stack_seconds() < end
                ),
            )
            latest = end - self._refit_seconds([trial for _, trial in members])
            stacker = self._fit_stacker(libraries, members, prepared, latest)
        for share, trial in members:
            trial["weight"] = share
        self._best_score = best["mean_score"]
        self._best_library = best["model"]
        steps, self._plan = plans[best["pair_features"]]
        self._refit(libraries, members, clone(steps), X, target, weight)
        self._stacker = stacker
        # Report the parameters under the names that `search_space` gives them.
        given = {_ALIASES.get(self.model, {}).get(k, k): k for k in self.search_space or {}}
        for trial in trials:
            params = cast(dict[str, Any], trial["params"])
            trial["params"] = {given.get(k, k): v for k, v in params.items()}
        self._best_params = {**best["params"], "n_estimators": best["n_estimators"]}
        self._leaderboard = _leaderboard(trials, higher)

    def _refit_seconds(self, trials: Sequence[dict[str, Any]]) -> float:
        """Estimate the seconds that a refit of ``trials`` side by side takes, from their folds."""
        n_parallel = 1 if self._is_sequential() else min(len(trials), self._n_workers())
        seconds = [
            t["refit_seconds"]
            * math.sqrt(
                t["refit_threads"]
                / max(1, min(t["refit_threads"], self._n_workers() // n_parallel))
            )
            for t in trials
            if "refit_seconds" in t
        ]
        if not seconds:
            return 0.0
        fitting = sum(seconds) if n_parallel == 1 else max(seconds)
        return fitting + max(t.get("preparation_seconds", 0.0) for t in trials)

    def _reserve(self, trials: list[dict[str, Any]], higher: bool) -> float:
        """Return the seconds of the time budget that the search must leave for the refit."""
        best = _best_trial(trials, higher)
        if self.time_budget is None or best is None:
            return 0.0
        single = self._refit_seconds([best])
        if self.ensemble_size == 1:
            return single
        sign = 1 if higher else -1
        ranked = sorted(
            (t for t in _eligible(trials) if t["pair_features"] == best["pair_features"]),
            key=lambda t: (t["n_folds"], sign * t["mean_score"]),
            reverse=True,
        )
        blend = self._refit_seconds(ranked[: self.ensemble_size])
        return max(single, min(blend, _BLEND_SHARE * self.time_budget)) + self._stack_seconds()

    def _stack_seconds(self) -> float:
        """Return the seconds of the time budget kept for the trees that correct a blend."""
        if self.time_budget is None or not self._can_stack():
            return 0.0
        return _STACK_SHARE * self.time_budget

    def _can_stack(self) -> bool:
        """Whether the parameters allow trees to correct the predictions."""
        chosen = {*self._named("model_params"), *self._named("search_space")}
        return self.ensemble_size > 1 and not chosen & _NOT_STACKED

    def _fit_stacker(
        self,
        libraries: dict[str, Any],
        members: list[tuple[float, dict[str, Any]]],
        folds: dict[int, dict[str, Any]],
        latest: float,
    ) -> Stacker | None:
        """Return shallow trees that correct the blend of ``members``, or ``None``.

        They learn from the validation predictions of the members. Trees fitted without a fold
        correct the predictions on it, which sets the number of rounds, and shows whether the gain
        is clear. They are dropped if they would not be ready at ``latest``.
        """
        indices = sorted(members[0][1]["folds"])
        if not self._can_stack() or len(indices) < 3:
            return None
        task = cast(str, self._task)
        higher = _METRICS[task][self._metric][2]
        width = members[0][1]["folds"][indices[0]]["predicted"].shape[-1]
        n_outputs = width if task == "multiclass" else 1
        n_rows = min(_STACK_ROWS, _STACK_CELLS // (len(members) * n_outputs**2))
        if not n_rows:
            return None  # too many classes
        step = math.ceil(sum(len(folds[i]["y_valid"]) for i in indices) / n_rows)
        rows, y = (
            np.concatenate([folds[i][key][::step] for i in indices]) for key in ("rows", "y_valid")
        )
        weight = None
        if folds[indices[0]]["weight_valid"] is not None:
            weight = np.concatenate([folds[i]["weight_valid"][::step] for i in indices])
        predictions = [
            np.concatenate([t["folds"][i]["predicted"][::step] for i in indices])
            for _, t in members
        ]
        blend = np.average(predictions, axis=0, weights=[share for share, _ in members])
        numbers = np.repeat(indices, [len(folds[i]["rows"][::step]) for i in indices])
        # With some splitters a row is validated in several folds.
        parts = [
            (~np.isin(rows, rows[numbers == i]), np.flatnonzero(numbers == i)) for i in indices
        ]
        if any(
            not train.any() or (task != "regression" and len(np.unique(y[train])) < width)
            for train, _ in parts
        ):
            return None

        library = next(iter(libraries))
        objective = _OBJECTIVES[library]["mae" if self._metric == "mae" else task]
        n_parallel = min(len(parts), self._n_workers())

        def fit(kept: Any, n_rounds: int, n_threads: int) -> Stacker:
            stacker = Stacker(libraries[library], task, objective, self.random_state)
            return stacker.fit(
                [p[kept] for p in predictions],
                blend[kept],
                y[kept],
                None if weight is None else weight[kept],
                n_rounds,
                n_threads,
            )

        def score(part: tuple[Any, Any], n_rounds: int) -> list[float]:
            """Score the blend, then its correction every few rounds, on one fold."""
            train, valid = part
            stacker = fit(train, n_rounds, self._n_workers() // n_parallel)
            inputs = [p[valid] for p in predictions], blend[valid]
            corrected = (
                stacker.predict(*inputs, n) for n in range(_STACK_STEP, n_rounds + 1, _STACK_STEP)
            )
            return [
                _validation_score(
                    self._metric, y[valid], p, None if weight is None else weight[valid]
                )
                for p in (inputs[1], *corrected)
            ]

        sign = 1 if higher else -1
        seconds = 0.0
        for previous, n_rounds in zip((0, *_STACK_ROUNDS), _STACK_ROUNDS, strict=False):
            # The final trees, on all rows, take about as long as those of the folds side by side.
            if (
                time.perf_counter() + (2 * seconds * n_rounds / previous if previous else 0)
                > latest
            ):
                return None
            start = time.perf_counter()
            with ThreadPoolExecutor(n_parallel) as pool:
                scores = np.array(list(pool.map(score, parts, [n_rounds] * len(parts))))
            seconds = time.perf_counter() - start
            means = sign * scores.mean(axis=0)
            top = int(means[1:].argmax()) + 1
            if not means[top] > means[0]:
                return None
        if not _clear_gain(scores[:, 0].tolist(), scores[:, top].tolist(), higher):
            return None
        if self.verbose:
            print(
                f"[AutoGBT] shallow trees on the blend · {self._metric} "
                f"{scores[:, 0].mean():.5f} -> {scores[:, top].mean():.5f}"
            )
        return fit(slice(None), top * _STACK_STEP, self._n_workers())

    def _refit(
        self,
        libraries: dict[str, Any],
        members: list[tuple[float, dict[str, Any]]],
        preprocessing: Pipeline,
        X: pl.DataFrame,
        y: pl.Series,
        weight: Any,
    ) -> None:
        """Fit the preprocessing once and the models of ``members`` side by side, on all rows."""
        accepted = _accepted(preprocessing, weight)
        matrix: Any = preprocessing.fit_transform(X, y, sample_weight=accepted)
        labels = y.to_numpy()
        n_parallel = 1 if self._is_sequential() else min(len(members), self._n_workers())

        def refit(trial: dict[str, Any]) -> Any:
            library = trial["model"]
            model = self._make_model(
                libraries[library], library, trial["params"], trial["n_estimators"]
            )
            model.set_params(n_jobs=self._n_threads(library, matrix.size, n_parallel))
            return model.fit(matrix, labels, sample_weight=weight)

        with ThreadPoolExecutor(n_parallel) as pool:
            models = list(pool.map(refit, [trial for _, trial in members]))
        self._members = [(share, m) for (share, _), m in zip(members, models, strict=True)]
        # All its steps are fitted, on these columns.
        pipeline = Pipeline(steps=[*preprocessing.steps, ("model", models[0])])
        pipeline._is_fitted = True
        pipeline._input_columns = list(preprocessing._input_columns)
        pipeline._input_dtypes = dict(preprocessing._input_dtypes)
        self._best_pipeline = pipeline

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
            planner = (
                clone(self.planner)
                if self.planner is not None
                else FeaturePlanner(random_state=self.random_state)
            )
            planner.set_params(task=self._task, pair_features=pairs)
            steps = planner.build(X, y).steps
            if plans and len(steps) == len(plans[False][0].steps) - 1:
                break  # no columns to pair
            handoff = ("handoff", ModelHandoff(dtype="float32"))
            plans[pairs] = (Pipeline(steps=[*steps, handoff]), planner.plan_)
        return plans

    def _splitter(self, y: pl.Series, groups: Any) -> Any:
        """Return the splitter, with fewer folds if a class is too rare for ``cv`` of them.

        With ``groups``, a class or a regression target needs as many groups as folds.
        """
        if not isinstance(self.cv, Integral):
            return self.cv
        is_regression = self._task == "regression"
        if is_regression and groups is None:
            return KFold(self.cv, shuffle=True, random_state=self.random_state)
        unit = "row" if groups is None else "group"
        subject = "the target" if is_regression else "the rarest class"
        labels = pl.repeat(0, len(y), eager=True) if is_regression else y
        if groups is not None:
            codes = np.unique(groups, return_inverse=True)[1]
            labels = pl.DataFrame({"y": labels, "group": codes}).unique()["y"]
        rarest = int(labels.value_counts()["count"].min())  # type: ignore[arg-type]
        if rarest < 2:
            what = "the target" if is_regression else "a class"
            advice = "" if is_regression else " Merge or remove the rare classes."
            raise ValueError(
                f"AutoGBT: {what} has a single {unit}, so it cannot be both trained on and "
                f"validated.{advice}"
            )
        if rarest < int(self.cv):
            warnings.warn(
                f"AutoGBT: {subject} has {rarest} {unit}s; using {rarest} folds instead of "
                f"{self.cv}.",
                UserWarning,
                stacklevel=4,
            )
        n_splits = min(int(self.cv), rarest)
        if is_regression:
            return GroupKFold(n_splits)
        splitter = StratifiedKFold if groups is None else StratifiedGroupKFold
        return splitter(n_splits, shuffle=True, random_state=self.random_state)

    def _split(self, X: pl.DataFrame, y: pl.Series, groups: Any) -> list[tuple[Any, Any]]:
        """Return the rows of each fold, drawn once so that all trials share them."""
        labels = y.to_numpy()
        n_classes = 0 if self._task == "regression" else int(labels.max()) + 1
        if groups is not None and isinstance(self.cv, Integral):
            groups = np.asarray(groups)
            if groups.dtype == object:
                groups = groups.astype(str)  # None cannot be sorted; it makes one group.
            if groups.shape != (X.height,):
                raise ValueError("AutoGBT: groups must have one group per row of X.")
        splitter = self._splitter(y, groups)
        splits = list(splitter.split(np.zeros((X.height, 1)), labels, groups))
        for train, _ in splits:
            if n_classes and len(np.unique(labels[train])) < n_classes:
                raise ValueError(
                    "AutoGBT: the training rows of a fold miss a class. Use a stratified `cv`, "
                    "fewer folds, or merge the rare classes."
                )
        return splits

    def _prepare_fold(
        self,
        X: pl.DataFrame,
        y: pl.Series,
        weight: Any,
        split: tuple[Any, Any],
        preprocessing: Pipeline,
    ) -> dict[str, Any]:
        """Preprocess a fold; every trial then reuses the matrices."""
        start = time.perf_counter()
        train, valid = split
        labels = y.to_numpy()
        steps = clone(preprocessing)
        w_train = None if weight is None else weight[train]
        X_train = steps.fit_transform(X[train], y[train], sample_weight=_accepted(steps, w_train))
        if not X_train.shape[1]:
            raise ValueError(
                "AutoGBT: every feature is constant on the training rows of a fold. Use more rows "
                "or fewer folds."
            )
        return {
            "rows": valid,
            "X": X_train,
            "y": labels[train],
            "sample_weight": w_train,
            "X_valid": steps.transform(X[valid]),
            "y_valid": labels[valid],
            "weight_valid": None if weight is None else weight[valid],
            # Rows of the refit for each row of this fold.
            "growth": X.height / len(train),
            "seconds": time.perf_counter() - start,
        }

    def _sample_batches(
        self, libraries: list[str], choices: list[bool], trials: list[dict[str, Any]]
    ) -> Iterator[list[tuple[str, bool, dict[str, Any]]]]:
        """Yield the settings to try side by side: library, whether to pair columns, parameters.

        ``choices`` holds the possible values of the second one, and ``trials`` the results so far.
        """
        higher = _METRICS[cast(str, self._task)][self._metric][2]
        fixed = set(self._named("model_params"))
        if self.search_space is not None:
            space = {k: v for k, v in self._named("search_space").items() if k not in fixed}
            if len(choices) > 1:
                space["pair_features"] = choices
            n_random = self.n_trials
            if not any(hasattr(values, "rvs") for values in space.values()):
                n_random = min(n_random, math.prod(len(values) for values in space.values()))
            settings = [
                (
                    libraries[0],
                    bool(params.pop("pair_features", choices[0])),
                    {k: v.item() if isinstance(v, np.generic) else v for k, v in params.items()},
                )
                for params in ParameterSampler(space, n_random, random_state=self.random_state)
            ]
            yield settings[:1]
            for i in range(1, len(settings), _BATCH):
                yield settings[i : i + _BATCH]
            return

        def first(library: str) -> dict[str, Any]:
            params = dict(_FIRST_TRIAL[library])
            if self.time_budget is not None:
                params["learning_rate"] = _FAST_RATE
            return {k: v for k, v in params.items() if k not in fixed}

        yield [(library, choices[0], first(library)) for library in libraries[: self.n_trials]]
        n_left = self.n_trials - len(libraries)
        pairs = choices[0]
        if len(choices) > 1 and n_left > 0:
            best = _best_trial(trials, higher)
            library = best["model"] if best else libraries[0]
            yield [(library, choices[1], first(library))]
            n_left -= 1
            paired = next((t for t in trials if t["pair_features"] == choices[1]), None)
            pairs = paired is not None and not paired.get("rejected", False)
        ranges = {
            library: {k: v for k, v in _RANGES[library].items() if k not in fixed}
            for library in libraries
        }
        rng = np.random.default_rng(self.random_state)
        turns = itertools.cycle(libraries)
        for start in range(0, n_left, _BATCH):
            best = _best_trial(trials, higher)
            batch = []
            for i in range(start, min(start + _BATCH, n_left)):
                if best and i >= _N_EXPLORE and (i - _N_EXPLORE) % 2 == 0:
                    library, near = best["model"], best["params"]
                else:
                    library, near = next(turns), {}
                batch.append((library, pairs, _draw(ranges[library], near, rng)))
            yield batch

    def _n_workers(self) -> int:
        """Return the largest number of threads."""
        return effective_n_jobs(self.n_jobs or -1)

    def _is_sequential(self) -> bool:
        """Whether the models must be trained one after another."""
        options = self._named("model_params")
        return bool(
            str(options.get("device") or "cpu") != "cpu"
            or options.get("callbacks")
            or "device" in self._named("search_space")
        )

    def _n_threads(self, library: str, cells: int, n_parallel: int = 1) -> int:
        """Return the threads of a ``library`` model for a matrix of ``cells`` values."""
        available = self._n_workers() // n_parallel
        return max(1, min(available, 1 + cells // _CELLS_PER_THREAD[library]))

    def _make_model(
        self, module: Any, library: str, params: dict[str, Any], n_estimators: int
    ) -> Any:
        """Return an unfitted model of ``library``."""
        task = cast(str, self._task)
        prefix = "XGB" if library == "xgboost" else "LGBM"
        fixed = self._named("model_params")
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
            if "force_col_wise" not in fixed:
                # Otherwise LightGBM times both layouts, and the choice can change the result.
                defaults["force_row_wise"] = True
        return cls(**{**defaults, **params, **fixed}, n_estimators=n_estimators)

    def _patience(self, params: dict[str, Any]) -> int:
        """Return the rounds without improvement that stop the boosting.

        Large steps reach the best round sooner, and need fewer rounds to show that it is past.
        """
        rate = params.get("learning_rate") or 0.1
        scaled = max(10, round(self.early_stopping_rounds * 0.1 / max(rate, 0.1)))
        return min(self.early_stopping_rounds, scaled)

    def _fit_fold(
        self, module: Any, library: str, model: Any, fold: dict[str, Any], deadline: float
    ) -> int:
        """Fit ``model`` with early stopping, or until ``deadline``; return its best round."""
        patience = self._patience(model.get_params())
        eval_set: dict[str, Any] = {"eval_set": [(fold["X_valid"], fold["y_valid"])]}
        w_valid = None if fold["weight_valid"] is None else [fold["weight_valid"]]
        if library == "xgboost":

            class Deadline(module.callback.TrainingCallback):  # type: ignore[misc]
                def after_iteration(self, model: Any, epoch: int, evals_log: Any) -> bool:
                    # Early stopping has not seen the round that this ends.
                    return epoch > 0 and time.perf_counter() > deadline

            model.set_params(early_stopping_rounds=patience)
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
            return int(model.best_iteration) + 1

        best: tuple[int, Any] = (0, None)
        is_dart = model.get_params().get("boosting_type") == "dart"

        def stop_at_deadline(env: Any) -> None:
            # The first metric is the one that early stopping follows. Later rounds of DART change
            # the earlier trees, so its best round cannot be recovered: keep the last one.
            nonlocal best
            _, _, value, higher, *_ = env.evaluation_result_list[0]
            top = best[1][0][2] if best[1] else None
            if top is None or is_dart or (value > top if higher else value < top):
                best = env.iteration, env.evaluation_result_list
            if time.perf_counter() > deadline:
                raise module.callback.EarlyStopException(*best)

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
                module.early_stopping(patience, first_metric_only=True, verbose=False),
            ],
            **eval_set,
        )
        return int(model.best_iteration_ or self.max_estimators)

    def _run_fold(
        self,
        module: Any,
        library: str,
        params: dict[str, Any],
        fold: dict[str, Any],
        n_parallel: int,
        deadline: float,
    ) -> dict[str, Any] | None:
        """Train a setting on one fold and score it; ``None`` if ``deadline`` is already past.

        A model that is still improving at ``deadline`` is scored with the rounds it has.
        """
        start = time.perf_counter()
        if start > deadline:
            return None
        model = self._make_model(module, library, params, self.max_estimators)
        model.set_params(n_jobs=self._n_threads(library, fold["X"].size, n_parallel))
        best_round = self._fit_fold(module, library, model, fold, deadline)
        n_rounds = best_round
        if time.perf_counter() < deadline:  # not cut short, so the last rounds were patience
            n_rounds = min(best_round + self._patience(model.get_params()), self.max_estimators)
        fitting = time.perf_counter() - start
        predict = model.predict if self._task == "regression" else model.predict_proba
        predicted = predict(fold["X_valid"])
        score = _validation_score(self._metric, fold["y_valid"], predicted, fold["weight_valid"])
        result = {"score": score, "rounds": best_round, "seconds": time.perf_counter() - start}
        # A refit has no rounds of patience.
        result["useful_seconds"] = fitting * best_round / max(n_rounds, 1)
        result["predicted"] = predicted.astype(np.float32)
        return result

    def _run_trials(
        self,
        libraries: dict[str, Any],
        trials: list[dict[str, Any]],
        indices: Sequence[int],
        folds: dict[bool, dict[int, dict[str, Any]]],
        prepare: Callable[[bool, int], dict[str, Any]],
        known: list[dict[str, Any]],
        end: float,
    ) -> None:
        """Run ``trials`` side by side on the folds ``indices``, and add the results to them.

        They stop early enough to refit the best of the ``known`` trials, or any of these, before
        ``end``. The first trial always gives a model.
        """
        limited = math.isfinite(end)
        higher = _METRICS[cast(str, self._task)][self._metric][2]
        latest = end - self._reserve(known, higher) if limited else math.inf
        jobs = [(t, i) for t in trials for i in indices if i not in t.get("folds", {})]
        n_workers = self._n_workers()

        missing = sorted(
            {(t["pair_features"], i) for t, i in jobs if i not in folds[t["pair_features"]]}
        )
        if limited and missing:
            # Without the time to preprocess a fold, there is none to train on it either.
            left = latest - time.perf_counter()
            missing = [
                (pairs, i)
                for pairs, i in missing
                if not folds[pairs] or min(f["seconds"] for f in folds[pairs].values()) < left
            ]
        if missing:
            with ThreadPoolExecutor(
                1 if self.n_jobs == 1 else min(len(missing), n_workers)
            ) as pool:
                made = pool.map(lambda key: prepare(*key), missing)
                for (pairs, i), fold in zip(missing, made, strict=True):
                    folds[pairs][i] = fold
        jobs = [(t, i) for t, i in jobs if i in folds[t["pair_features"]]]
        if not jobs:
            return
        n_parallel = 1 if self._is_sequential() else min(len(jobs), n_workers)
        # Read before the threads start, since the results change them.
        costs = {t["trial"]: self._refit_seconds([t]) for t in trials}

        def run(job: tuple[dict[str, Any], int]) -> dict[str, Any] | None:
            trial, i = job
            library, fold = trial["model"], folds[trial["pair_features"]][i]
            deadline = math.inf
            if limited:
                now = time.perf_counter()
                if costs[trial["trial"]]:
                    deadline = min(latest, end - costs[trial["trial"]])
                else:
                    # The refit takes `cost` seconds for each second of this training.
                    cost = self._refit_cost(library, fold, n_parallel)
                    spare = end - now - fold["seconds"] * fold["growth"]
                    deadline = min(latest, now + spare / (1 + cost))
                if trial["trial"] == 0 and "folds" not in trial:
                    deadline = max(deadline, now + 0.05, now + 0.1 * cast(float, self.time_budget))
            return self._run_fold(
                libraries[library], library, trial["params"], fold, n_parallel, deadline
            )

        with ThreadPoolExecutor(n_parallel) as pool:
            for (trial, i), result in zip(jobs, pool.map(run, jobs), strict=True):
                if result is not None:
                    fold = folds[trial["pair_features"]][i]
                    cost = self._refit_cost(trial["model"], fold, n_parallel)
                    result["refit_seconds"] = result["useful_seconds"] * cost
                    trial.setdefault("folds", {})[i] = result
        for trial in trials:
            if done := trial.get("folds"):
                results = [done[i] for i in sorted(done)]
                trial["scores"] = [r["score"] for r in results]
                trial["mean_score"] = float(np.mean(trial["scores"]))
                trial["std_score"] = float(np.std(trial["scores"]))
                trial["n_folds"] = len(results)
                rounds = float(np.mean([r["rounds"] for r in results]))
                trial["n_estimators"] = max(1, round(rounds))
                trial["seconds"] = sum(r["seconds"] for r in results)
                prepared = [folds[trial["pair_features"]][i] for i in done]
                cells = round(prepared[0]["X"].size * prepared[0]["growth"])
                trial["refit_seconds"] = float(np.mean([r["refit_seconds"] for r in results]))
                trial["refit_threads"] = self._n_threads(trial["model"], cells)
                trial["preparation_seconds"] = min(f["seconds"] * f["growth"] for f in prepared)

    def _try_pairs(
        self,
        libraries: dict[str, Any],
        plain: dict[str, Any],
        paired: dict[str, Any],
        everywhere: Sequence[int],
        folds: dict[bool, dict[int, dict[str, Any]]],
        prepare: Callable[[bool, int], dict[str, Any]],
        known: list[dict[str, Any]],
        end: float,
    ) -> None:
        """Run ``paired``, the trial ``plain`` with pair features, and mark it if it is rejected.

        One fold is enough to reject the pairs. A gain is confirmed on all folds, except under a
        time budget if it is clear on every part of a large fold.
        """
        higher = _METRICS[cast(str, self._task)][self._metric][2]
        i = min(plain["folds"])
        self._run_trials(libraries, [paired], [i], folds, prepare, known, end)
        if "scores" not in paired:
            return
        paired["rejected"] = True
        before, after = plain["folds"][i], paired["folds"][i]
        if not _clear_gain([before["score"]], [after["score"]], higher):
            return
        fold = folds[plain["pair_features"]][i]
        if math.isfinite(end) and len(fold["y_valid"]) >= _N_PARTS * _PART_ROWS:
            before_parts, after_parts = (
                [
                    _validation_score(
                        self._metric,
                        fold["y_valid"][k::_N_PARTS],
                        result["predicted"][k::_N_PARTS],
                        None if fold["weight_valid"] is None else fold["weight_valid"][k::_N_PARTS],
                    )
                    for k in range(_N_PARTS)
                ]
                for result in (before, after)
            )
            if _clear_gain(before_parts, after_parts, higher):
                paired["rejected"] = False
                return
        self._run_trials(libraries, [plain, paired], everywhere, folds, prepare, known, end)
        shared = sorted(plain["folds"].keys() & paired["folds"].keys())
        before, after = ([t["folds"][k]["score"] for k in shared] for t in (plain, paired))
        paired["rejected"] = len(shared) < 2 or not _clear_gain(before, after, higher)

    def _refit_cost(self, library: str, fold: dict[str, Any], n_parallel: int) -> float:
        """Estimate the seconds of a refit, on all threads, for each second of training on ``fold``.

        The time grows with the rows, and falls with the square root of the threads.
        """
        used = self._n_threads(library, fold["X"].size, n_parallel)
        available = self._n_threads(library, round(fold["X"].size * fold["growth"]))
        return float(fold["growth"] * math.sqrt(used / available))

    def _print_trial(self, trial: dict[str, Any]) -> None:
        """Print one line about a trial."""
        if "scores" not in trial:
            return
        model = trial["model"] + (" + pairs" if trial["pair_features"] else "")
        print(
            f"[AutoGBT] trial {trial['trial'] + 1}/{self.n_trials} · {model} · {self._metric} "
            f"{trial['mean_score']:.5f} ± {trial['std_score']:.5f} on {trial['n_folds']} fold(s)"
            f"  |  {trial['n_estimators']} rounds  ({trial['seconds']:.1f}s)"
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
        predicted: Any
        if self._is_empty(X):
            predicted = np.zeros(0)
        elif self._is_single():
            predicted = self.best_pipeline_.predict(X)
        else:
            predicted = self._predict_blend(X)
            if self._label_encoder is not None:
                predicted = predicted.argmax(axis=1)
        if self._label_encoder is None:
            return predicted
        return self.classes_[predicted.astype(int)]

    def _is_empty(self, X: pl.DataFrame | pl.LazyFrame) -> bool:
        """Whether ``X`` has no rows, which the libraries reject; its columns are still checked."""
        if not isinstance(X, (pl.DataFrame, pl.LazyFrame)):
            return False
        if X.lazy().select(pl.len()).collect().item():
            return False
        self.best_pipeline_[:-1].transform(X)
        return True

    def _is_single(self) -> bool:
        """Whether the predictions are those of the best pipeline."""
        return len(self._members) < 2 and self._stacker is None

    def _predict_blend(self, X: pl.DataFrame) -> np.ndarray:
        """Return the weighted mean of the predictions of all members, corrected if it helps."""
        matrix = self.best_pipeline_[:-1].transform(X)
        method = "predict" if self._label_encoder is None else "predict_proba"
        predictions = [getattr(model, method)(matrix) for _, model in self._members]
        shares = [share for share, _ in self._members]
        blend: np.ndarray = np.sum(
            [share * p for share, p in zip(shares, predictions, strict=True)], axis=0
        )
        return blend if self._stacker is None else self._stacker.predict(predictions, blend)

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
        if self._is_empty(X):
            return np.zeros((0, len(self.classes_)))
        if self._is_single():
            return self.best_pipeline_.predict_proba(X)
        return self._predict_blend(X)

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
        """Export the preprocessing and the best model, or the blend, as one ONNX graph.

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
            If a preprocessing step has no ONNX equivalent. This is the case of List columns:
            replace them before ``fit`` with the output of ``ListFeatures`` and, for lists of
            strings, ``MultiHotEncoder``.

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

            from ..onnx_converters import OnnxNotSupportedError, pipeline_to_scoring_onnx
        except ImportError as exc:
            raise ImportError(
                'to_onnx needs onnxmltools. Install it with: pip install "gators[onnx]"'
            ) from exc

        preprocessing = pipeline[:-2]  # without the handoff to NumPy and the model
        steps = [step for _, step in preprocessing.steps if isinstance(step, ListFeatures)]
        if lists := [column for step in steps for column in step._subset or []]:
            raise OnnxNotSupportedError(
                f"AutoGBT cannot export the list columns {lists}: ONNX Runtime does not take "
                "lists as tensors. Replace them before fit with the output of ListFeatures "
                "and, for lists of strings, MultiHotEncoder; then export the new model."
            )
        columns = list(preprocessing.get_feature_names_out())

        def convert(model: Any, width: int) -> Any:
            options: dict[str, Any] = {
                "initial_types": [("input", FloatTensorType([None, width]))],
                "target_opset": 15,
            }
            if type(model).__name__.startswith("XGB"):
                return onnxmltools.convert_xgboost(model, **options)
            return onnxmltools.convert_lightgbm(model, zipmap=False, **options)

        models = [convert(model, len(columns)) for _, model in self._members]
        correction = None
        if self._stacker is not None:
            trees = convert(self._stacker.model, self._stacker.model.n_features_in_)
            correction = functools.partial(self._stacker.onnx_nodes, trees)
        model = _average_onnx(models, [share for share, _ in self._members], correction)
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
    return [
        t for t in trials if math.isfinite(t.get("mean_score", math.nan)) and not t.get("rejected")
    ]


def _clear_gain(before: Sequence[float], after: Sequence[float], higher: bool) -> bool:
    """Whether the scores of the same folds improve by more than their noise."""
    gains = (np.asarray(after) - np.asarray(before)) * (1 if higher else -1)
    error = np.std(gains, ddof=1) / math.sqrt(len(gains)) if len(gains) > 1 else 0.0
    return bool(np.mean(gains) > _MIN_PAIR_GAIN * error)


def _best_trial(trials: list[dict[str, Any]], higher: bool) -> dict[str, Any] | None:
    """Return the best trial among those run on the most folds, or ``None``."""
    sign = 1 if higher else -1
    return max(
        _eligible(trials), key=lambda t: (t["n_folds"], sign * t["mean_score"]), default=None
    )


def _blend_sample(y: np.ndarray, weight: Any, n_classes: int) -> tuple[Any, Any]:
    """Return enough validation rows to weigh a few models, and their weights.

    The rows are evenly spaced, within each class for a classification, so that a rare class is not
    left out. The weights then make up for the larger share of the rare classes.
    """
    if len(y) < _BLEND_ROWS:
        return slice(None), weight
    if not n_classes:
        kept = slice(None, None, 1 + len(y) // _BLEND_ROWS)
        return kept, None if weight is None else weight[kept]
    counts = np.bincount(y, minlength=n_classes)
    steps = 1 + counts // max(1, _BLEND_ROWS // n_classes)
    rows = np.sort(np.concatenate([np.flatnonzero(y == k)[::step] for k, step in enumerate(steps)]))
    kept_counts = np.bincount(y[rows], minlength=n_classes)
    share = (counts / np.maximum(kept_counts, 1))[y[rows]]
    return rows, share if weight is None else share * weight[rows]


def _blend(
    trials: list[dict[str, Any]],
    best: dict[str, Any],
    folds: dict[int, dict[str, Any]],
    metric: str,
    higher: bool,
    size: int,
    fits: Callable[[list[dict[str, Any]]], bool] = lambda members: True,
) -> list[tuple[float, dict[str, Any]]]:
    """Return the weight and trial of each member of the blend, starting with ``best``.

    Greedy ensemble selection (Caruana et al., 2004): the trial that improves the validation score
    of the average the most is added, again and again, and its weight is how often it was. All
    members share the preprocessing of ``best``, so that it runs once at prediction time. A trial
    is only added while ``fits`` says that there is time to refit it with the others.
    """
    sign = 1 if higher else -1
    candidates = [
        t
        for t in _eligible(trials)
        if t["pair_features"] == best["pair_features"] and t["folds"].keys() == best["folds"].keys()
    ]
    candidates.sort(key=lambda t: sign * t["mean_score"], reverse=True)
    candidates = candidates[:_N_CANDIDATES]

    n_classes = (
        0
        if metric in ("rmse", "mae", "mape")
        else next(iter(best["folds"].values()))["predicted"].shape[1]
    )
    samples = {
        i: _blend_sample(folds[i]["y_valid"], folds[i]["weight_valid"], n_classes)
        for i in best["folds"]
    }
    rows = {i: kept for i, (kept, _) in samples.items()}
    weights = {i: weight for i, (_, weight) in samples.items()}
    true = {i: folds[i]["y_valid"][kept] for i, kept in rows.items()}
    by_number = {t["trial"]: t for t in candidates}

    def score(total: dict[int, Any], n: int) -> float:
        scores = [_validation_score(metric, true[i], p / n, weights[i]) for i, p in total.items()]
        return sign * float(np.mean(scores))

    total = {i: fold["predicted"][rows[i]] for i, fold in best["folds"].items()}
    picks = [best["trial"]]
    top, n_kept = score(total, 1), 1
    while len(picks) < _N_PICKS:
        options = []
        for trial in candidates:
            chosen = set(picks) | {trial["trial"]}
            if len(chosen) <= size and fits([by_number[n] for n in chosen]):
                added = {i: p + trial["folds"][i]["predicted"][rows[i]] for i, p in total.items()}
                options.append((score(added, len(picks) + 1), trial["trial"], added))
        if not options:
            break
        current, number, total = max(options, key=lambda option: option[0])
        picks.append(number)
        # Smaller gains are within the noise, and each member slows the predictions down.
        if current > top + 1e-4 * abs(top):
            top, n_kept = current, len(picks)
    picks = picks[:n_kept]
    return [(picks.count(n) / n_kept, by_number[n]) for n in dict.fromkeys(picks)]


def _average_onnx(
    models: list[Any],
    weights: list[float],
    correct: Callable[[list[str], str, str], tuple[list[Any], list[Any]]] | None = None,
) -> Any:
    """Return an ONNX model whose output is the weighted mean of the outputs of ``models``.

    ``correct`` gives the nodes and constants that turn the names of the outputs of the models, and
    of their mean, into the final output.
    """
    if len(models) == 1 and correct is None:
        return models[0]
    from onnx import TensorProto, compose, helper

    output = models[0].graph.output[-1].name  # after the label, for a classification
    source = models[0].graph.input[0]
    nodes, constants, scaled = [], [], []
    for i, (model, weight) in enumerate(zip(models, weights, strict=True)):
        prefix = f"member_{i}_"
        graph = compose.add_prefix(model, prefix).graph
        nodes.append(helper.make_node("Identity", [source.name], [graph.input[0].name]))
        nodes += graph.node
        constants += graph.initializer
        constants.append(helper.make_tensor(f"{prefix}weight", TensorProto.FLOAT, [], [weight]))
        scaled.append(f"{prefix}scaled")
        nodes.append(helper.make_node("Mul", [prefix + output, f"{prefix}weight"], scaled[-1:]))
    mean = output if correct is None else "blend"
    nodes.append(helper.make_node("Sum", scaled, [mean]))
    if correct is not None:
        members = [f"member_{i}_{output}" for i in range(len(models))]
        added, values = correct(members, mean, output)
        nodes += added
        constants += values
    if len(models[0].graph.output) > 1:
        label = models[0].graph.output[0].name
        nodes.append(helper.make_node("ArgMax", [output], [label], axis=1, keepdims=0))
    graph = helper.make_graph(
        nodes, "GatorsBlend", [source], list(models[0].graph.output), initializer=constants
    )
    return helper.make_model(graph, opset_imports=list(models[0].opset_import))


def _leaderboard(trials: list[dict[str, Any]], higher: bool) -> pl.DataFrame:
    """Return the trials as a frame: rejected last, then the most folds, then the best score."""
    rows = [
        {
            **{k: t[k] for k in _TRIAL_COLUMNS},
            "weight": t.get("weight", 0.0),
            "pair_features": t["pair_features"],
            **t["params"],
        }
        for t in trials
    ]
    rejected = pl.Series([bool(t.get("rejected")) for t in trials], dtype=pl.Boolean)
    return pl.DataFrame(rows, infer_schema_length=None, strict=False).sort(
        rejected,
        "n_folds",
        "mean_score",
        descending=[False, True, higher],
        nulls_last=True,
        maintain_order=True,
    )
