# SPDX-License-Identifier: Apache-2.0
"""
Pipeline for chaining Gators transformers.

This Pipeline class is designed specifically for Gators transformers that work
with Polars DataFrames. Unlike sklearn's Pipeline, it doesn't perform type
conversion or validation that can cause issues with Polars DataFrames.
"""

import time
from collections.abc import Callable
from typing import Any, ClassVar

import numpy as np
import polars as pl
from pydantic import ConfigDict, PrivateAttr
from sklearn.base import clone as _sklearn_clone
from sklearn.utils import get_tags
from sklearn.utils.metaestimators import available_if
from sklearn.utils.validation import has_fit_parameter

from ..imputers._indicator import indicator_columns
from ..transformer._base_transformer import _BaseTransformer, _RowFilterMixin
from ..transformer._base_transformer import _source_columns as _transformer_source_columns
from .model_handoff import ModelHandoff

# Below this many cells (rows x columns), ``transform`` runs each step eagerly: building
# and optimising one fused query costs more than the per-step copies it saves. Above it,
# the eager input runs as a single lazy query, about 2x faster on wide or long frames.
_FUSE_MIN_CELLS = 4_000_000


def _fusable(transformer: Any) -> bool:
    """Return True if ``transformer.transform`` accepts a LazyFrame."""
    return isinstance(transformer, _BaseTransformer)


def _step_stats(X: pl.DataFrame | pl.LazyFrame) -> str:
    """Return a compact stats string for a frame (used by verbose mode).

    A LazyFrame is not collected: only its column count is reported.
    """
    if isinstance(X, pl.LazyFrame):
        return f"lazy  cols={len(X.collect_schema())}"
    if not isinstance(X, pl.DataFrame):  # model input: NumPy array or Arrow table
        return f"rows={X.shape[0]}  cols={X.shape[1]}"
    n_nulls = sum(X.null_count().row(0))
    return f"rows={len(X)}  cols={len(X.columns)}  nulls={n_nulls}"


def _check_y_aligned(name: str, transformer: Any, X: Any, y: Any) -> None:
    """Raise if a step changed the number of rows of ``X`` without realigning ``y``."""
    if y is None or not isinstance(X, pl.DataFrame) or not hasattr(y, "__len__"):
        return
    if len(y) != X.height:
        raise ValueError(
            f"Pipeline step {name!r} ({type(transformer).__name__}) returned {X.height} rows "
            f"but y has {len(y)} values. A step that removes rows must implement "
            "`transform_x_y(X, y)` so the pipeline can realign y."
        )


def _step_transform_x_y(name: str, transformer: Any, X: Any, y: Any) -> tuple[Any, Any]:
    """Apply a fitted step to ``(X, y)``; steps without ``transform_x_y`` keep ``y``."""
    method = getattr(transformer, "transform_x_y", None)
    X_out, y_out = method(X, y) if method is not None else (transformer.transform(X), y)
    _check_y_aligned(name, transformer, X_out, y_out)
    return X_out, y_out


def _step_fit_transform_x_y(
    name: str, transformer: Any, X: Any, y: Any, params: dict[str, Any] | None = None
) -> tuple[Any, Any]:
    """Fit and apply a step to ``(X, y)``, honouring any custom ``fit_transform``."""
    params = params or {}
    method = getattr(transformer, "_fit_transform_x_y", None)
    if method is not None:
        X_out, y_out = method(X, y, **params)
    else:
        X_out, y_out = transformer.fit_transform(X, y=y, **params), y
    _check_y_aligned(name, transformer, X_out, y_out)
    return X_out, y_out


def _realign_weights(
    routed: dict[str, dict[str, Any]], name: str, transformer: Any, X_in: Any, X_out: Any
) -> None:
    """Keep, in the routed sample weights, the rows a fitted step kept.

    The kept rows are found by passing row numbers through ``transform_x_y`` as the target.
    """
    weighted = [
        (params, key)
        for params in routed.values()
        for key, value in params.items()
        if key.endswith("sample_weight") and value is not None
    ]
    if not weighted or not isinstance(X_out, pl.DataFrame) or X_out.height == X_in.height:
        return
    method = getattr(transformer, "transform_x_y", None)
    if method is None:
        raise ValueError(
            f"Pipeline step {name!r} ({type(transformer).__name__}) changed the number of rows. "
            "A step that removes rows must implement `transform_x_y(X, y)` so the pipeline can "
            "realign sample_weight."
        )
    kept = method(X_in, pl.int_range(X_in.height, eager=True))[1].to_numpy()
    for params, key in weighted:
        params[key] = np.asarray(params[key])[kept]


def _is_model(step: Any) -> bool:
    """Return True if ``step`` predicts and does not transform."""
    if isinstance(step, Pipeline):
        return step._model is not None
    return hasattr(step, "predict") and not hasattr(step, "transform")


def _takes_frame(model: Any) -> bool:
    """Return True if ``model`` is or wraps an estimator that needs the Polars frame."""
    if model is None:
        return False
    if isinstance(model, Pipeline) or getattr(model, "_takes_polars_frame", False):
        return True
    return _takes_frame(getattr(model, "regressor", None))


def _final_has(method: str) -> Callable[[Any], bool]:
    """Return a check that the last step of a pipeline has ``method``."""

    def check(pipeline: Any) -> bool:
        steps = pipeline.steps
        return bool(steps) and hasattr(steps[-1][1], method)

    return check


def _to_label_array(y: Any) -> Any:
    """Return the target as NumPy, which every model accepts."""
    return y.to_numpy() if isinstance(y, (pl.Series, pl.DataFrame)) else y


class Pipeline(_BaseTransformer):
    """
    Pipeline of transformers for Polars DataFrames.

    Sequentially applies a list of transforms. This is a lightweight alternative
    to sklearn.pipeline.Pipeline specifically designed for Gators transformers
    that work with Polars DataFrames.

    Parameters
    ----------
    steps : list[tuple[ str, Any]]
        List of (name, transform) tuples that are chained in the order they
        are specified. Each transform must implement fit and transform methods. The
        last step can be a model, with ``fit`` and ``predict`` instead.
    verbose : bool, default=False
        If True, emits a one-line summary per step to stdout showing the step
        name, row count, column count, total null count, and wall-clock time.
        When ``False`` there is zero measurement overhead.

    Notes
    -----
    **Steps that remove rows, and the target.** Row-removing steps
    (``DropDuplicateRows``, ``DropMissingRows``, ``OutlierTrimmer``) implement
    ``transform_x_y(X, y)``, which returns ``(X, y)`` with the same rows kept. The
    pipeline uses it to keep ``y`` aligned:

    - ``fit(X, y)`` and ``fit_transform(X, y)`` fit each step on the ``y`` realigned by
      the steps before it, so a supervised step placed after a row filter sees the
      matching target.
    - ``transform_x_y(X, y)`` applies the fitted steps and returns the transformed
      frame with the realigned target. Use it to get the training target that matches
      the transformed training frame.
    - ``transform(X)`` returns ``X`` only. Row-removing steps still remove rows, with
      the rule fitted at training time, as ``DropDuplicateRows`` always has. When every
      inference row needs a prediction, leave row-removing steps out of the inference
      pipeline.

    Steps without ``transform_x_y`` (for example sklearn transformers) leave ``y``
    unchanged. If such a step changes the number of rows while ``y`` is given, ``fit``,
    ``fit_transform`` and ``transform_x_y`` raise ``ValueError`` instead of silently
    misaligning ``y``.

    **A model as the last step.** With an estimator that has ``predict`` and no
    ``transform`` as last step, the pipeline is fitted, cross-validated and tuned as one
    estimator:

    - The model receives the output of the ``ModelHandoff`` step placed before it. Without
      one, the frame is converted by ``ModelHandoff()``, a float64 NumPy array.
    - ``fit`` trains the model on the ``fit_transform`` output of the steps before it, so
      ``LeaveOneOutEncoder`` and ``CatBoostEncoder`` hand over their training encoding.
    - ``predict``, ``predict_proba``, ``decision_function`` and ``score`` return or use one
      prediction per input row: row-removing steps apply to training rows only and are
      skipped. A null they would have removed reaches the model as NaN.
    - ``pipe[:-1]`` is the fitted preprocessing alone, with ``transform``.

    **Fit parameters.** ``fit(X, y, step__param=value)`` passes ``param`` to the ``fit`` of
    ``step``. ``fit(X, y, sample_weight=w)`` passes the weights to every step whose ``fit``
    accepts them, the model included; the other steps ignore them. Weights follow the rows
    kept by row-removing steps, like ``y``.

    The target itself is encoded outside the pipeline with
    ``gators.encoders.LabelEncoder`` (see its notes).

    Examples
    --------
    >>> import polars as pl
    >>> from gators.pipeline import Pipeline
    >>> from gators.imputers import NumericImputer, StringImputer
    >>> from gators.encoders import WOEEncoder
    >>>
    >>> X_train = pl.DataFrame({
    ...     "num_col": [1.0, None, 3.0, 4.0, 5.0, 6.0],
    ...     "cat_col": ["a", "b", None, "a", "b", "a"],
    ... })
    >>> y_train = pl.Series("y", [1, 0, 0, 1, 0, 1])
    >>> steps = [
    ...     ('numeric_imputer', NumericImputer(strategy='median')),
    ...     ('string_imputer', StringImputer(strategy='constant', value='MISSING')),
    ...     ('woe_encoder', WOEEncoder(subset=['cat_col']))
    ... ]
    >>> pipe = Pipeline(steps=steps)
    >>> _ = pipe.fit(X_train, y=y_train)
    >>> X_transformed = pipe.transform(X_train)
    >>> X_transformed.columns
    ['num_col', 'cat_col']

    With a model as the last step:

    >>> from sklearn.linear_model import LogisticRegression
    >>> clf = Pipeline(steps=steps + [('model', LogisticRegression())]).fit(X_train, y_train)
    >>> clf.predict(X_train).shape, clf.predict_proba(X_train).shape
    ((6,), (6, 2))
    """

    # ``available_if`` descriptors, so ``hasattr(pipe, "predict")`` follows the last step.
    model_config = ConfigDict(ignored_types=(type(available_if(bool)(len)),))

    steps: list[tuple[str, Any]]
    verbose: bool = False

    # Output names depend on the steps, which can be refitted or mutated in place.
    _cache_feature_names: ClassVar[bool] = False
    # Conversion applied before the model when no ModelHandoff step precedes it.
    _handoff: Any = PrivateAttr(default=None)

    def model_post_init(self, __context: Any) -> None:
        """Called after Pydantic model initialization to validate steps."""
        super().model_post_init(__context)
        self._validate_steps()

    def _validate_steps(self):
        """Validate that all steps have fit and transform methods.

        The last step can be a model instead, with ``fit`` and ``predict``.

        Raises
        ------
        TypeError
            If any transformer is missing fit or transform methods.
        """
        last = len(self.steps) - 1
        for i, (name, transformer) in enumerate(self.steps):
            if getattr(transformer, "_transforms_target", False):
                raise TypeError(
                    f"Step '{name}' ({type(transformer).__name__}) transforms the target y, "
                    "not X, and cannot be a Pipeline step. Encode y before fitting the "
                    "pipeline, e.g. `y_encoded = LabelEncoder().fit_transform(y)`."
                )
            if not hasattr(transformer, "fit"):
                raise TypeError(
                    f"All steps must have a 'fit' method. "
                    f"'{name}' (type {type(transformer)}) doesn't."
                )
            if _is_model(transformer):
                if i < last:
                    raise TypeError(
                        f"Step '{name}' ({type(transformer).__name__}) is a model, and only "
                        "the last step of a Pipeline can be one."
                    )
                continue
            if not hasattr(transformer, "transform"):
                raise TypeError(
                    f"All steps must have a 'transform' method. "
                    f"'{name}' (type {type(transformer)}) doesn't."
                )

    @property
    def _model(self) -> Any:
        """Final model, or None if the last step is a transformer."""
        return self.steps[-1][1] if self.steps and _is_model(self.steps[-1][1]) else None

    @property
    def named_steps(self):
        """Access steps by name.

        Returns
        -------
        dict
            Dictionary mapping step names to transformer instances.
        """
        return dict(self.steps)

    def __len__(self):
        """Return the length of the Pipeline.

        Returns
        -------
        int
            Number of steps in the pipeline.
        """
        return len(self.steps)

    def __getitem__(self, ind):
        """Return a step by index or slice.

        Parameters
        ----------
        ind : int or slice
            Index or slice to access steps.

        Returns
        -------
        TransformerMixin or Pipeline
            If index: returns the transformer at that position.
            If slice: returns a new Pipeline with the selected steps.
        """
        if isinstance(ind, slice):
            sliced = self.__class__(steps=self.steps[ind], verbose=self.verbose)
            # The steps are shared, so a slice from the first step is fitted as well.
            if self._is_fitted and self.steps[ind] == self.steps[: len(sliced.steps)]:
                sliced._is_fitted = True
                sliced._input_columns = list(self._input_columns)
                sliced._input_dtypes = dict(self._input_dtypes)
            return sliced
        name, transformer = self.steps[ind]
        return transformer

    def _required_columns(self) -> list[str] | None:
        """Return no columns: each step checks the columns it reads at transform."""
        return []

    def _route_fit_params(
        self, sample_weight: Any, fit_params: dict[str, Any]
    ) -> dict[str, dict[str, Any]]:
        """Return the fit parameters of each step, by step name."""
        routed: dict[str, dict[str, Any]] = {name: {} for name, _ in self.steps}
        for key, value in fit_params.items():
            name, separator, param = key.partition("__")
            if not separator or name not in routed:
                raise ValueError(
                    f"Pipeline.fit got an unknown fit parameter {key!r}. Name the step it is "
                    f"for, as 'step__parameter'. Steps: {list(routed)}."
                )
            routed[name][param] = value
        if sample_weight is not None:
            weighted = [n for n, step in self.steps if has_fit_parameter(step, "sample_weight")]
            if not weighted:
                raise ValueError("No step of the Pipeline accepts sample_weight in fit.")
            for name in weighted:
                routed[name].setdefault("sample_weight", sample_weight)
        return routed

    def _fit_model(self, X: Any, y: Any, params: dict[str, Any]) -> None:
        """Fit the final model on the preprocessed frame."""
        self._handoff = None
        if isinstance(X, pl.DataFrame) and not _takes_frame(self._model):
            self._handoff = ModelHandoff()
            X = self._handoff.fit(X).transform(X)
        self._model.fit(X, _to_label_array(y), **params)

    def fit(
        self,
        X: pl.DataFrame,
        y: pl.Series | None = None,
        sample_weight: Any = None,
        **fit_params: Any,
    ) -> "Pipeline":
        """Fit all transformers in the pipeline.

        Fits each transformer sequentially, transforming the data before
        fitting the next transformer. This ensures each transformer sees
        the output of the previous transformer. When a step removes rows,
        the next steps are fitted on ``y`` with the same rows removed.

        Parameters
        ----------
        X : pl.DataFrame or pl.LazyFrame
            Input DataFrame to fit. A LazyFrame is collected once, because fitting
            needs the data.
        y : pl.Series, default=None
            Target series for supervised transformers (e.g., WOEEncoder).
        sample_weight : array-like or None, default=None
            One weight per row of ``X``, passed to every step whose ``fit`` accepts it.
        **fit_params : Any
            Parameters for the ``fit`` of one step, named ``step__parameter``.

        Returns
        -------
        Pipeline
            The fitted pipeline instance.
        """
        routed = self._route_fit_params(sample_weight, fit_params)
        has_model = self._model is not None
        X_transformed = X

        for step_idx, (name, transformer) in enumerate(self.steps):
            if self.verbose:
                t0 = time.perf_counter()
                in_stats = _step_stats(X_transformed)

            params = routed.pop(name)
            X_in = X_transformed
            if step_idx == len(self.steps) - 1:
                if has_model:
                    self._fit_model(X_in, y, params)
                else:
                    transformer.fit(X_in, y=y, **params)
            else:
                if has_model:
                    # Train the model on the training-time output of the steps
                    X_transformed, y = _step_fit_transform_x_y(name, transformer, X_in, y, params)
                else:
                    transformer.fit(X_in, y=y, **params)
                    X_transformed, y = _step_transform_x_y(name, transformer, X_in, y)
                _realign_weights(routed, name, transformer, X_in, X_transformed)

            if self.verbose:
                elapsed = time.perf_counter() - t0
                print(
                    f"[Pipeline] fit   {step_idx + 1}/{len(self.steps)} · {name}"
                    f"  |  {in_stats}  ({elapsed:.3f}s)"
                )

        return self

    def transform(self, X: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame | pl.LazyFrame:
        """Transform data by applying all transformers in sequence.

        Parameters
        ----------
        X : pl.DataFrame or pl.LazyFrame
            Input frame to transform. A LazyFrame is passed lazily through every step,
            so the whole pipeline becomes one Polars query that runs on ``collect()``.
            Steps that need the data in memory (``KNNImputer``, ``IterativeImputer``)
            collect it at their position in the pipeline.

        Returns
        -------
        pl.DataFrame or pl.LazyFrame
            Transformed frame, of the same type as ``X``.

        Examples
        --------
        >>> import polars as pl
        >>> from gators.pipeline import Pipeline
        >>> from gators.imputers import NumericImputer
        >>> from gators.scalers import MinmaxScaler
        >>> X = pl.DataFrame({"a": [0.0, None, 4.0]})
        >>> pipe = Pipeline(
        ...     steps=[("impute", NumericImputer(strategy="mean")), ("scale", MinmaxScaler())]
        ... ).fit(X)
        >>> out = pipe.transform(X.lazy())
        >>> type(out).__name__, out.collect()["a"].to_list()
        ('LazyFrame', [0.0, 0.5, 1.0])
        """
        self._require_transform("transform")
        return self._run_steps(X, self.steps)

    def _require_transform(self, method: str) -> None:
        """Raise if the last step is a model, which has no transformed output."""
        if self._model is not None:
            raise AttributeError(
                f"Pipeline.{method} is not available: the last step "
                f"{self.steps[-1][0]!r} is a model. Use `pipe[:-1].{method}` for the "
                "preprocessed frame, or `predict`."
            )

    def _run_steps(self, X: Any, steps: list[tuple[str, Any]]) -> Any:
        """Apply fitted steps to ``X``, as one query when the frame is large."""
        if (
            not self.verbose
            and isinstance(X, pl.DataFrame)
            and X.height * X.width >= _FUSE_MIN_CELLS
        ):
            return self._transform_fused(X, steps)

        X_transformed = X

        for step_idx, (name, transformer) in enumerate(steps):
            if self.verbose:
                t0 = time.perf_counter()
                in_stats = _step_stats(X_transformed)

            X_transformed = transformer.transform(X_transformed)

            if self.verbose:
                elapsed = time.perf_counter() - t0
                out_stats = _step_stats(X_transformed)
                print(
                    f"[Pipeline] transform   {step_idx + 1}/{len(steps)} · {name}"
                    f"  |  in: {in_stats}  →  out: {out_stats}  ({elapsed:.3f}s)"
                )

        return X_transformed

    def _transform_fused(self, X: pl.DataFrame, steps: list[tuple[str, Any]]) -> Any:
        """Run the steps on a large eager frame as one lazy query and collect it once.

        Consecutive Gators steps share a single Polars query; a step that does not take a
        LazyFrame (for example an sklearn transformer) gets the collected frame.
        """
        X_transformed: Any = X.lazy()
        for _, transformer in steps:
            if isinstance(X_transformed, pl.LazyFrame) and not _fusable(transformer):
                X_transformed = X_transformed.collect()
            elif isinstance(X_transformed, pl.DataFrame) and _fusable(transformer):
                X_transformed = X_transformed.lazy()
            X_transformed = transformer.transform(X_transformed)
        if isinstance(X_transformed, pl.LazyFrame):
            X_transformed = X_transformed.collect()
        return X_transformed

    def _row_wise_steps(self) -> list[tuple[str, Any]]:
        """Return the preprocessing steps with the row-removing ones left out.

        Nested pipelines are expanded, so their row-removing steps are left out too.
        """
        steps: list[tuple[str, Any]] = []
        for name, step in self.steps[:-1] if self._model is not None else self.steps:
            if isinstance(step, Pipeline):
                steps.extend((f"{name}__{inner}", s) for inner, s in step._row_wise_steps())
            elif not isinstance(step, _RowFilterMixin):
                steps.append((name, step))
        return steps

    def _model_input(self, X: Any) -> Any:
        """Return the input of the last step, with one row per row of ``X``."""
        self.check_is_fitted()
        if self._model is not None:
            steps = self._row_wise_steps()
        else:  # the last step transforms and predicts, such as KMeans
            steps = self[:-1]._row_wise_steps()
        height = X.height if isinstance(X, pl.DataFrame) else None
        out = self._run_steps(X, steps)
        if self._handoff is not None:
            out = self._handoff.transform(out)
        elif isinstance(out, pl.LazyFrame):
            out = out.collect()
        if height is not None and out.shape[0] != height:
            raise ValueError(
                f"The preprocessing steps returned {out.shape[0]} rows for {height} input rows, "
                "so predictions cannot be matched to the input."
            )
        return out

    @available_if(_final_has("predict"))
    def predict(self, X: pl.DataFrame | pl.LazyFrame, **params: Any) -> Any:
        """Preprocess ``X`` and predict with the final model.

        Parameters
        ----------
        X : pl.DataFrame or pl.LazyFrame
            Input frame. Row-removing steps are skipped.
        **params : Any
            Extra arguments for the model's ``predict``.

        Returns
        -------
        numpy.ndarray
            One prediction per row of ``X``.
        """
        return self.steps[-1][1].predict(self._model_input(X), **params)

    @available_if(_final_has("predict_proba"))
    def predict_proba(self, X: pl.DataFrame | pl.LazyFrame, **params: Any) -> Any:
        """Preprocess ``X`` and return the class probabilities of the final model.

        Parameters
        ----------
        X : pl.DataFrame or pl.LazyFrame
            Input frame. Row-removing steps are skipped.
        **params : Any
            Extra arguments for the model's ``predict_proba``.

        Returns
        -------
        numpy.ndarray
            Array of shape (rows, classes), with the classes in the order of ``classes_``.
        """
        return self.steps[-1][1].predict_proba(self._model_input(X), **params)

    @available_if(_final_has("decision_function"))
    def decision_function(self, X: pl.DataFrame | pl.LazyFrame, **params: Any) -> Any:
        """Preprocess ``X`` and return the decision function of the final model.

        Parameters
        ----------
        X : pl.DataFrame or pl.LazyFrame
            Input frame. Row-removing steps are skipped.
        **params : Any
            Extra arguments for the model's ``decision_function``.

        Returns
        -------
        numpy.ndarray
            Confidence scores.
        """
        return self.steps[-1][1].decision_function(self._model_input(X), **params)

    @available_if(_final_has("score"))
    def score(
        self, X: pl.DataFrame | pl.LazyFrame, y: Any = None, sample_weight: Any = None
    ) -> float:
        """Preprocess ``X`` and return the score of the final model.

        Parameters
        ----------
        X : pl.DataFrame or pl.LazyFrame
            Input frame. Row-removing steps are skipped, so every row is scored.
        y : pl.Series, array-like or None, default=None
            True target.
        sample_weight : array-like or None, default=None
            Weights passed to the model's ``score``.

        Returns
        -------
        float
            Mean accuracy for a classifier, R² for a regressor.
        """
        params = {} if sample_weight is None else {"sample_weight": sample_weight}
        return self.steps[-1][1].score(self._model_input(X), _to_label_array(y), **params)

    @property
    def classes_(self) -> Any:
        """Class labels known to the final model."""
        return self.steps[-1][1].classes_

    def __sklearn_tags__(self) -> Any:
        """Return the tags of the final model, so sklearn sees a classifier or a regressor."""
        tags = super().__sklearn_tags__()
        if self._model is not None:
            model_tags = get_tags(self._model)
            tags.estimator_type = model_tags.estimator_type
            tags.classifier_tags = model_tags.classifier_tags
            tags.regressor_tags = model_tags.regressor_tags
            tags.target_tags = model_tags.target_tags
        return tags

    def _compute_feature_names_out(self) -> list[str]:
        """Return the output columns, or the columns the model receives."""
        if self._handoff is not None:
            return self._handoff.get_feature_names_out()
        steps = self.steps[:-1] if self._model is not None else self.steps
        if steps and isinstance(steps[-1][1], ModelHandoff):
            return steps[-1][1].get_feature_names_out()
        if self._model is not None:
            return self[:-1].get_feature_names_out()
        return super()._compute_feature_names_out()

    def transform_x_y(
        self, X: pl.DataFrame | pl.LazyFrame, y: Any = None
    ) -> tuple[pl.DataFrame | pl.LazyFrame, Any]:
        """Transform ``X`` through every step and return it with ``y`` realigned.

        Row-removing steps drop the same rows from ``y``; the other steps leave it
        unchanged.

        Parameters
        ----------
        X : pl.DataFrame or pl.LazyFrame
            Input DataFrame. A LazyFrame stays lazy through the steps that keep every
            row; a row-removing step collects it when ``y`` is given, because ``y`` is
            aligned by row position.
        y : pl.Series, array-like or None, default=None
            Target aligned with the rows of ``X``.

        Returns
        -------
        tuple[pl.DataFrame or pl.LazyFrame, Any]
            The transformed frame and the target for its rows.

        Raises
        ------
        NotFittedError
            If the pipeline has not been fitted yet.
        ValueError
            If a step without ``transform_x_y`` changes the number of rows.

        Examples
        --------
        >>> import polars as pl
        >>> from gators.pipeline import Pipeline
        >>> from gators.data_cleaning import DropDuplicateRows
        >>> X = pl.DataFrame({"a": [1, 1, 2]})
        >>> y = pl.Series("y", [0, 0, 1])
        >>> pipe = Pipeline(steps=[("dedup", DropDuplicateRows())]).fit(X, y)
        >>> Xt, yt = pipe.transform_x_y(X, y)
        >>> Xt["a"].to_list(), yt.to_list()
        ([1, 2], [0, 1])
        """
        self.check_is_fitted()
        self._require_transform("transform_x_y")
        X_transformed = X
        for step_idx, (name, transformer) in enumerate(self.steps):
            if self.verbose:
                t0 = time.perf_counter()
                in_stats = _step_stats(X_transformed)

            X_transformed, y = _step_transform_x_y(name, transformer, X_transformed, y)

            if self.verbose:
                elapsed = time.perf_counter() - t0
                out_stats = _step_stats(X_transformed)
                print(
                    f"[Pipeline] transform_x_y   {step_idx + 1}/{len(self.steps)} · {name}"
                    f"  |  in: {in_stats}  →  out: {out_stats}  ({elapsed:.3f}s)"
                )
        return X_transformed, y

    def inverse_transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Apply each step's ``inverse_transform`` in reverse order.

        Parameters
        ----------
        X : pl.DataFrame
            Output of ``transform``.

        Returns
        -------
        pl.DataFrame
            Frame mapped back through every step.

        Raises
        ------
        NotImplementedError
            If a step does not support ``inverse_transform``; the message names it.

        Examples
        --------
        >>> import polars as pl
        >>> from gators.pipeline import Pipeline
        >>> from gators.scalers import MinmaxScaler, StandardScaler
        >>> X = pl.DataFrame({"A": [1.0, 2.0, 3.0]})
        >>> pipe = Pipeline(steps=[("mm", MinmaxScaler()), ("std", StandardScaler())]).fit(X)
        >>> pipe.inverse_transform(pipe.transform(X))["A"].round(6).to_list()
        [1.0, 2.0, 3.0]
        """
        if isinstance(X, pl.LazyFrame):
            X = X.collect()
        for name, transformer in reversed(self.steps):
            inverse = getattr(transformer, "inverse_transform", None)
            if inverse is None:
                raise NotImplementedError(
                    f"Pipeline step {name!r} ({type(transformer).__name__}) does not "
                    "support inverse_transform."
                )
            try:
                X = inverse(X)
            except NotImplementedError as exc:
                raise NotImplementedError(
                    f"Pipeline step {name!r} ({type(transformer).__name__}) does not "
                    f"support inverse_transform: {exc}"
                ) from exc
        return X

    def fit_transform(
        self,
        X: pl.DataFrame | pl.LazyFrame,
        y: pl.Series | None = None,
        sample_weight: Any = None,
        **fit_params: Any,
    ) -> pl.DataFrame | pl.LazyFrame:
        """Fit all transformers and transform the data.

        Fits and transforms each transformer sequentially. This is more
        efficient than calling fit() followed by transform() separately.

        Parameters
        ----------
        X : pl.DataFrame or pl.LazyFrame
            Input DataFrame to fit and transform. A LazyFrame is collected once
            before fitting, and the result is returned as a LazyFrame.
        y : pl.Series, default=None
            Target series for supervised transformers.
        sample_weight : array-like or None, default=None
            One weight per row of ``X``, passed to every step whose ``fit`` accepts it.
        **fit_params : Any
            Parameters for the ``fit`` of one step, named ``step__parameter``.

        Returns
        -------
        pl.DataFrame or pl.LazyFrame
            Transformed frame, of the same type as ``X``. Steps after a row-removing
            step are fitted on the realigned ``y``; call ``transform_x_y(X, y)`` to get
            that target as well.
        """
        return self._fit_transform_x_y(X, y, sample_weight=sample_weight, **fit_params)[0]

    def _fit_transform_x_y(
        self,
        X: pl.DataFrame | pl.LazyFrame,
        y: Any = None,
        sample_weight: Any = None,
        **fit_params: Any,
    ) -> tuple[pl.DataFrame, Any]:
        """Fit and transform every step, threading the realigned ``y`` through them."""
        self._require_transform("fit_transform")
        routed = self._route_fit_params(sample_weight, fit_params)
        if isinstance(X, pl.LazyFrame):
            X = X.collect()
        X_transformed = X

        for step_idx, (name, transformer) in enumerate(self.steps):
            if self.verbose:
                t0 = time.perf_counter()
                in_stats = _step_stats(X_transformed)

            # Fit and transform the data, honouring any custom fit_transform
            X_in = X_transformed
            params = routed.pop(name)
            X_transformed, y = _step_fit_transform_x_y(name, transformer, X_in, y, params)
            _realign_weights(routed, name, transformer, X_in, X_transformed)

            if self.verbose:
                elapsed = time.perf_counter() - t0
                out_stats = _step_stats(X_transformed)
                print(
                    f"[Pipeline] fit+transform   {step_idx + 1}/{len(self.steps)} · {name}"
                    f"  |  in: {in_stats}  →  out: {out_stats}  ({elapsed:.3f}s)"
                )

        self._is_fitted = True
        if hasattr(X, "columns"):
            self._input_columns = list(X.columns)
            self._input_dtypes = dict(zip(X.columns, X.dtypes, strict=False))
        return X_transformed, y

    def get_params(self, deep: bool = True) -> dict:
        """Get parameters for this estimator.

        Parameters
        ----------
        deep : bool, default=True
            If True, returns parameters of all sub-estimators.
            If False, only returns pipeline-level parameters.

        Returns
        -------
        dict
            Parameter names mapped to their values. Nested parameters
            use double underscore notation (e.g., 'step_name__param').
        """
        if not deep:
            return {"steps": self.steps, "verbose": self.verbose}

        out = {"steps": self.steps, "verbose": self.verbose}

        for name, transformer in self.steps:
            # Get transformer parameters
            transformer_params = {}

            if hasattr(transformer, "get_params"):
                try:
                    # Try with deep parameter (gators/sklearn convention)
                    # A model also lists nested parameters, so they can be tuned
                    transformer_params = transformer.get_params(deep=_is_model(transformer))
                except TypeError:
                    # Transformer doesn't accept deep parameter
                    try:
                        transformer_params = transformer.get_params()
                    except Exception:
                        # get_params raises exception - skip this transformer
                        pass

            # Add transformer params with nested naming
            for key, value in transformer_params.items():
                out[f"{name}__{key}"] = value

        return out

    def clone(self) -> "Pipeline":
        """Return a new unfitted pipeline with the same hyperparameters.

        Each transformer is re-instantiated using only its public constructor
        parameters (obtained via ``get_params()``).  Private attributes that
        hold fitted state (e.g. ``_statistics``, ``mapping_``) are not copied,
        so the returned pipeline is guaranteed to be unfitted.

        This is the recommended alternative to ``copy.deepcopy`` for
        cross-validation workflows where you need multiple independent copies
        of the same pipeline configuration.

        Returns
        -------
        Pipeline
            A new, unfitted ``Pipeline`` instance with identical hyperparameters.

        Examples
        --------
        >>> from gators.pipeline import Pipeline
        >>> from gators.imputers import NumericImputer
        >>> from gators.scalers import StandardScaler

        >>> pipe = Pipeline(steps=[
        ...     ('impute', NumericImputer(strategy='median')),
        ...     ('scale', StandardScaler()),
        ... ])
        >>> pipe_clone = pipe.clone()
        >>> pipe_clone is pipe
        False
        >>> pipe_clone.named_steps['impute'] is pipe.named_steps['impute']
        False
        """
        cloned_steps = [
            (
                name,
                type(transformer)(**transformer.get_params())
                if isinstance(transformer, _BaseTransformer)
                and not isinstance(transformer, Pipeline)
                else _sklearn_clone(transformer),
            )
            for name, transformer in self.steps
        ]
        return Pipeline(steps=cloned_steps, verbose=self.verbose)

    def set_params(self, **params):
        """Set parameters for this estimator.

        Parameters
        ----------
        **params : dict
            Estimator parameters. Use double underscore notation for
            nested parameters (e.g., step_name__param_name=value).

        Returns
        -------
        Pipeline
            The pipeline instance.

        Raises
        ------
        ValueError
            If an invalid parameter name is provided.
        """
        if not params:
            return self

        valid_params = self.get_params(deep=True)
        nested_params = {}

        for key, value in params.items():
            if key not in valid_params:
                raise ValueError(
                    f"Invalid parameter {key} for estimator {self}. "
                    f"Valid parameters are: {list(valid_params.keys())}"
                )

            if "__" in key:
                # Handle nested parameters
                step_name, param_name = key.split("__", 1)
                if step_name not in nested_params:
                    nested_params[step_name] = {}
                nested_params[step_name][param_name] = value
            else:
                # Handle pipeline-level parameters
                setattr(self, key, value)

        # Set nested parameters
        for step_name, step_params in nested_params.items():
            transformer = self.named_steps[step_name]

            # Try using set_params method
            if hasattr(transformer, "set_params"):
                try:
                    transformer.set_params(**step_params)
                except (TypeError, AttributeError):
                    # Fall back to direct attribute setting
                    for param_name, param_value in step_params.items():
                        setattr(transformer, param_name, param_value)
            else:
                # Direct attribute setting for transformers without set_params
                for param_name, param_value in step_params.items():
                    setattr(transformer, param_name, param_value)

        return self

    def get_initial_features(self) -> list[str]:
        """Return the initial input columns that contribute to the pipeline output.

        Traces forward through each step's column evolution and then resolves
        which of the original input columns are actually needed, accounting for:

        - **Passthrough** columns that survive unchanged to the final output.
        - **Source** columns whose values were used to build new features (even
          if the source column itself was later dropped).
        - **Dropped** columns that neither survive nor produce any final output
          column — these are *excluded* from the result.

        The returned list preserves the original column order from the DataFrame
        passed to ``fit()``.

        Returns
        -------
        list[str]
            Initial input column names required to produce the current output.

        Raises
        ------
        NotFittedError
            If the pipeline has not been fitted yet.

        Examples
        --------
        >>> import polars as pl
        >>> from gators.pipeline import Pipeline
        >>> from gators.imputers import NumericImputer
        >>> from gators.data_cleaning import SelectColumns
        >>> from gators.scalers import StandardScaler

        >>> X = pl.DataFrame({"A": [1.0, None], "B": [2.0, 3.0], "C": [4.0, 5.0]})
        >>> pipe = Pipeline(steps=[
        ...     ("impute", NumericImputer(strategy="median")),
        ...     ("select", SelectColumns(subset=["A", "B"])),
        ...     ("scale",  StandardScaler()),
        ... ])
        >>> _ = pipe.fit(X)
        >>> pipe.get_initial_features()
        ['A', 'B']
        """
        self.check_is_fitted()

        from ..onnx_converters import get_output_columns as _get_output_columns

        # ── Phase 1: forward simulation ──────────────────────────────────────
        # Compute the column list at each step boundary [0=initial, 1=after step 0, …]
        col_at: list[list[str]] = [list(self._input_columns)]
        current = list(self._input_columns)
        for _, transformer in self.steps:
            current = _get_output_columns(transformer, current)
            col_at.append(current)

        # ── Phase 2: build column lineage (forward) ───────────────────────────
        # lineage[col] = set of initial input columns that contributed to col
        lineage: dict[str, set[str]] = {c: {c} for c in self._input_columns}

        for step_idx, (_, transformer) in enumerate(self.steps):
            col_map: dict[str, list[str]] = dict(getattr(transformer, "_column_mapping", {}) or {})
            # Reverse map: generated_name → source_name (for renamed/encoded cols)
            reverse: dict[str, str] = {v: k for k, values in col_map.items() for v in values}
            reverse.update(indicator_columns(transformer))
            # Collect all column names this transformer uses as source inputs
            subset: list[str] = _transformer_source_columns(transformer)

            new_lineage: dict[str, set[str]] = {}
            for out_col in col_at[step_idx + 1]:
                if out_col in lineage:
                    # Passthrough: column existed before this step
                    new_lineage[out_col] = lineage[out_col]
                elif out_col in reverse and reverse[out_col] in lineage:
                    # Renamed / encoded: inherits lineage of its source column
                    new_lineage[out_col] = lineage[reverse[out_col]]
                else:
                    # New column from a feature generator: collect lineage of
                    # all source columns in subset (conservative union)
                    src: set[str] = set()
                    for s in subset:
                        if s in lineage:
                            src.update(lineage[s])
                    new_lineage[out_col] = src

            lineage = new_lineage

        # ── Phase 3: collect required initial columns ─────────────────────────
        needed: set[str] = set()
        for sources in lineage.values():
            needed.update(sources)

        return [c for c in self._input_columns if c in needed]

    def trim_to(self, output_cols: list[str]) -> "Pipeline":
        """Return a minimal fitted Pipeline that produces exactly ``output_cols``.

        Walks backward from the desired output, keeping only steps that either
        create or operate inplace on at least one requested column.  Steps that
        exclusively produce columns absent from ``output_cols`` are dropped.
        A final model step is left out.

        The returned pipeline is already fitted (the individual transformers
        carry their learned state); it can be called with ``transform()``
        immediately.  Its input schema is identical to the original pipeline's
        input schema — the caller is responsible for providing all original
        input columns.

        Parameters
        ----------
        output_cols : list[str]
            Column names to retain in the output.  Every element must appear in
            the full pipeline's output.

        Returns
        -------
        Pipeline
            A new, fitted ``Pipeline`` with redundant steps removed.

        Raises
        ------
        NotFittedError
            If the pipeline has not been fitted yet.
        ValueError
            If any element of ``output_cols`` is not produced by the pipeline.

        Examples
        --------
        >>> import polars as pl
        >>> from gators.pipeline import Pipeline
        >>> from gators.imputers import NumericImputer
        >>> from gators.scalers import StandardScaler
        >>> from gators.feature_generation import PolynomialFeatures

        >>> X = pl.DataFrame({"A": [1.0, 2.0], "B": [3.0, 4.0], "C": [5.0, 6.0]})
        >>> pipe = Pipeline(steps=[
        ...     ("imp",   NumericImputer(strategy="mean")),
        ...     ("poly",  PolynomialFeatures(subset=["A", "B", "C"], degree=2)),
        ...     ("scale", StandardScaler()),
        ... ])
        >>> _ = pipe.fit(X)
        >>> trimmed = pipe.trim_to(["A", "B", "C"])
        >>> [name for name, _ in trimmed.steps]
        ['imp', 'scale']
        """
        self.check_is_fitted()

        from ..onnx_converters import get_output_columns as _goc

        # Forward simulation: column set at each boundary
        col_at: list[list[str]] = [list(self._input_columns)]
        cur = list(self._input_columns)
        for _, t in self.steps:
            cur = _goc(t, cur)
            col_at.append(cur)

        unknown = set(output_cols) - set(col_at[-1])
        if unknown:
            raise ValueError(f"Columns not produced by this pipeline: {sorted(unknown)}")

        needed: set[str] = set(output_cols)
        keep_indices: list[int] = []

        for i in range(len(self.steps) - 1, -1, -1):
            _, transformer = self.steps[i]
            before = set(col_at[i])
            after = set(col_at[i + 1])
            new_cols = after - before
            subset_cols = set(_transformer_source_columns(transformer))

            if new_cols & needed:
                # Step creates columns we need → keep; its source cols become needed.
                # Only propagate passthrough cols that originate from the pipeline
                # input (not from other column-adding steps we may later drop).
                passthrough = (before - new_cols) & (set(self._input_columns) | subset_cols)
                keep_indices.append(i)
                needed = (needed - new_cols) | subset_cols | passthrough
            elif (
                not new_cols - set(indicator_columns(transformer)) and subset_cols & needed & before
            ):
                # Step modifies values inplace on needed columns — no new dependencies
                keep_indices.append(i)

        # Forward-simulate through the TRIMMED steps to get the narrowed column
        # set at each step boundary (different from the original col_at because
        # dropped steps no longer add intermediate columns).
        sorted_keep = sorted(keep_indices)
        trimmed_cols: list[list[str]] = [list(self._input_columns)]
        cur = list(self._input_columns)
        for i in sorted_keep:
            cur = _goc(self.steps[i][1], cur)
            trimmed_cols.append(cur)

        # Deepcopy kept transformers and restrict their subset/mappings to
        # columns actually available in the trimmed context.
        import copy

        narrowed: list[tuple[str, Any]] = []
        for j, i in enumerate(sorted_keep):
            name, transformer = self.steps[i]
            available = set(trimmed_cols[j])  # cols before step i in trimmed pipeline
            orig_subset = set(getattr(transformer, "_subset", None) or [])
            t = copy.deepcopy(transformer)

            if getattr(t, "_subset", None):
                t._subset = [c for c in t._subset if c in available]
            # The step now receives only the trimmed pipeline's columns at this point,
            # so its fitted schema (checked at transform) is narrowed to match.
            if isinstance(t, _BaseTransformer):
                t._input_columns = [c for c in t._input_columns if c in available]
                t._input_dtypes = {c: d for c, d in t._input_dtypes.items() if c in available}
            new_subset = set(getattr(t, "_subset", None) or [])

            # Restrict column-keyed fitted dicts to available columns — but only when
            # a dict is actually keyed by subset column names (e.g. WOEEncoder's
            # _column_mapping). Feature generators (RowStatisticsFeatures, HHIFeatures,
            # GeneralizedRatioFeatures, …) key these dicts by synthetic group names
            # instead, so pruning by column availability would wipe them out entirely.
            for attr in (
                "_offset",
                "_scale",
                "_statistics",
                "_median",
                "_clip_bounds",
                "_column_mapping",
                "_bins",
                "_labels",
            ):
                val = getattr(t, attr, None)
                if isinstance(val, dict) and set(val) <= orig_subset:
                    setattr(t, attr, {k: v for k, v in val.items() if k in new_subset})

            narrowed.append((name, t))

        new_pipe = Pipeline(steps=narrowed, verbose=self.verbose)
        new_pipe._is_fitted = True
        new_pipe._input_columns = list(self._input_columns)
        new_pipe._input_dtypes = dict(self._input_dtypes)
        return new_pipe
