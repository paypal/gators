# SPDX-License-Identifier: Apache-2.0
import functools
import pickle
import warnings
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal, TypeAlias, cast

import numpy as np
import polars as pl
import polars.selectors as cs
from pydantic import BaseModel, ConfigDict, PlainValidator, PrivateAttr
from sklearn.base import BaseEstimator, TransformerMixin, clone

from ..exceptions import NotFittedError, SchemaError
from ._serialization import read_json, write_json


def _file_format(path: str | Path, format: str | None) -> str:
    """Return the persistence format of ``path``: explicit, or from its extension."""
    if format is None:
        return "json" if Path(path).suffix.lower() == ".json" else "pickle"
    if format not in ("pickle", "json"):
        raise ValueError(f"format must be 'pickle' or 'json', got {format!r}.")
    return format


def _validate_selector(value: Any) -> Any:
    if cs.is_selector(value):
        return value
    raise ValueError(
        "expected a list of column names or a polars selector "
        "(for example `polars.selectors.numeric()`), "
        f"got {type(value).__name__}"
    )


Selector: TypeAlias = Annotated[Any, PlainValidator(_validate_selector)]
"""A ``polars.selectors`` selector, such as ``cs.numeric() - cs.by_name("id")``."""


def _as_target(y: Any) -> Any:
    """Return a 1-D array-like target as a ``pl.Series``; leave anything else unchanged.

    sklearn tools such as ``GridSearchCV`` and ``cross_val_score`` pass ``y`` as a
    NumPy array (or the pandas Series they were given), while the supervised
    transformers compute on a ``pl.Series``.
    """
    if isinstance(y, (list, tuple)) or (isinstance(y, np.ndarray) and y.ndim == 1):
        return pl.Series("y", y)
    if type(y).__module__.partition(".")[0] == "pandas" and getattr(y, "ndim", None) == 1:
        return pl.Series(str(y.name) if y.name is not None else "y", y.to_numpy())
    return y


def _with_target(args: tuple, kw: dict) -> tuple[tuple, dict]:
    """Apply ``_as_target`` to the ``y`` argument of ``fit(X, y)`` / ``fit_transform(X, y)``."""
    if len(args) > 1:
        return (args[0], _as_target(args[1]), *args[2:]), kw
    if "y" in kw:
        return args, {**kw, "y": _as_target(kw["y"])}
    return args, kw


ColumnSelection: TypeAlias = list[str] | Selector
"""Type of ``subset``: a list of column names, or a polars selector.

A selector picks columns by dtype or by name pattern (``cs.float()``,
``cs.starts_with("amt_")``, ``cs.matches("^amt_.*$")``, ``cs.numeric() - cs.by_name("id")``).
It is expanded against the columns of the frame passed to ``fit``; the expanded names are
available after fitting as ``subset_``.
"""


def _schema(X: Any) -> Any:
    """Return the schema of an eager or lazy frame without collecting it."""
    return X.collect_schema() if isinstance(X, pl.LazyFrame) else X.schema


def _first_row(X: pl.DataFrame | pl.LazyFrame, exprs: list[pl.Expr]) -> tuple[Any, ...]:
    """Evaluate aggregate expressions on ``X`` and return the single result row.

    A LazyFrame runs only this small query (Polars reads just the columns the expressions
    use), so a ``transform`` can make a data-dependent check, such as rejecting unseen
    categories, and still return a lazy result.
    """
    out = X.select(exprs)
    if isinstance(out, pl.LazyFrame):
        out = out.collect()
    return out.row(0)


def _like(X: pl.DataFrame | pl.LazyFrame, other: pl.DataFrame) -> pl.DataFrame | pl.LazyFrame:
    """Return ``other`` as a LazyFrame when ``X`` is lazy, so the two can be joined."""
    return other.lazy() if isinstance(X, pl.LazyFrame) else other


def _keep_all_rows() -> pl.Expr:
    """Return a Boolean expression that is True on every row (a no-op row filter)."""
    return pl.repeat(True, pl.len(), dtype=pl.Boolean)


def _dtypes_match(expected: Any, actual: Any) -> bool:
    """Return True if a column fitted as ``expected`` may be transformed as ``actual``."""
    return bool(expected == actual) or expected == pl.Null or actual == pl.Null


# Private attributes holding values derived from the fitted state. Any other attribute
# write (a refit, ``set_params``, ``Pipeline.trim_to`` narrowing a step) clears them.
_CACHE_ATTRS = ("_schema_cache", "_feature_names_cache")
# Attributes whose writes never change what the caches are derived from.
_NO_INVALIDATE = frozenset((*_CACHE_ATTRS, "_in_fit"))


def _cached(transformer: Any, name: str) -> Any:
    """Return a cache entry, or None if unset (also for objects unpickled from older
    versions, whose private state lacks the cache attributes)."""
    private = transformer.__pydantic_private__
    return private.get(name) if private else None


def _store(transformer: Any, name: str, value: Any) -> None:
    """Set a cache entry without triggering cache invalidation."""
    transformer.__pydantic_private__[name] = value


def _frame_key(X: Any) -> tuple[Any, ...]:
    """Return a hashable, cheap-to-build key identifying the schema of ``X``.

    For a DataFrame this reads column names and dtypes directly, about twice as fast
    as building ``X.schema``.
    """
    if isinstance(X, pl.LazyFrame):
        schema = X.collect_schema()
        return (tuple(schema.names()), tuple(schema.dtypes()))
    return (tuple(X.columns), tuple(X.dtypes))


def _source_columns(transformer: Any) -> list[str]:
    """Return every column name a transformer reads from.

    Most transformers expose their inputs via ``subset``, but feature generators
    such as ``GeneralizedRatioFeatures``, ``HHIFeatures`` and
    ``RowStatisticsFeatures`` key their source columns under different attribute
    names (``column_groups``, ``numerator_columns``/``denominator_columns``)
    instead. Both lineage tracing (``get_initial_features``) and step pruning
    (``trim_to``) need this full set to avoid dropping/ignoring columns those
    generators still depend on.
    """
    cols: list[str] = list(getattr(transformer, "_subset", None) or [])
    for op in getattr(transformer, "operations", None) or []:
        if isinstance(op, dict) and "column" in op:
            cols.append(op["column"])
    by = getattr(transformer, "by", None)
    # A string ``by`` is a delimiter (``Split``), not a column name.
    if not isinstance(by, str):
        cols.extend(_column_names(by))
    group_by = getattr(transformer, "group_by_column", None)
    if isinstance(group_by, str):
        cols.append(group_by)
    for attr in ("column_pairs", "column_groups", "numerator_columns", "denominator_columns"):
        cols.extend(_column_names(getattr(transformer, attr, None)))
    return cols


def _column_names(value: Any) -> list[str]:
    """Flatten a column-naming parameter (a name, or nested lists/tuples/dict values)."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, (list, tuple)):
        return [name for item in value for name in _column_names(item)]
    return []


class _BaseTransformer(BaseModel, BaseEstimator, TransformerMixin):  # type: ignore[misc]
    """
    Base class for all transformers in the gators library.

    This class provides common functionality for all transformers.

    Lazy execution: ``transform`` accepts a ``pl.LazyFrame`` and returns a
    ``pl.LazyFrame``, so a fitted transformer or ``Pipeline`` adds its steps to the
    query plan and Polars optimises and runs them on ``collect()`` (or
    ``collect(engine="streaming")``, ``sink_parquet``). ``fit`` needs the data, so it
    collects a LazyFrame once. ``fit_transform`` collects too and returns its result as
    a LazyFrame.

    """

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    # Whether ``transform`` builds its output from Polars expressions alone, so it can run
    # on a LazyFrame. Transformers whose ``transform`` needs the data in memory (numpy
    # based ones such as ``KNNImputer``) set it to False: a LazyFrame is then collected,
    # transformed and returned as a LazyFrame again.
    _lazy_transform: ClassVar[bool] = True

    _is_fitted: bool = PrivateAttr(default=False)
    _input_columns: list[str] = PrivateAttr(default_factory=list)
    _input_dtypes: dict[str, Any] = PrivateAttr(default_factory=dict)
    # Declared by fit() for columns the transformer creates or changes; columns absent
    # from this dict keep their _input_dtypes (pass-through). Consumed by ONNX export
    # to determine output tensor types without needing a real transform() call.
    _output_dtypes: dict[str, Any] = PrivateAttr(default_factory=dict)
    # Columns resolved from the user's ``subset`` at fit time. ``subset`` itself is never
    # modified by ``fit``, so ``get_params``/``clone`` return what the user passed and a
    # refit on a frame with other columns re-resolves. ``fit`` starts from a copy of
    # ``subset`` (a selector is expanded to column names, ``None`` stays ``None``) and
    # transformers write their auto-detected columns here.
    _subset: Any = PrivateAttr(default=None)
    _in_fit: bool = PrivateAttr(default=False)
    # Per-fit caches, cleared by any other attribute write (see ``__setattr__``).
    # ``_schema_cache``: (required (column, dtype) pairs, key of the last frame that
    # passed ``_validate_schema``). ``_feature_names_cache``: tuple of output names.
    _schema_cache: Any = PrivateAttr(default=None)
    _feature_names_cache: Any = PrivateAttr(default=None)

    # Whether ``get_feature_names_out`` may be cached per fit. Composite transformers
    # whose output depends on mutable children (``Pipeline.steps``) set it to False.
    _cache_feature_names: ClassVar[bool] = True

    def __setattr__(self, name: str, value: Any) -> None:
        """Set an attribute and drop the per-fit caches derived from the old state."""
        if name not in _NO_INVALIDATE:
            private = self.__pydantic_private__
            if private:
                for attr in _CACHE_ATTRS:
                    if private.get(attr) is not None:
                        private[attr] = None
        super().__setattr__(name, value)

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)

        if "fit" in cls.__dict__:
            original_fit = cls.__dict__["fit"]

            @functools.wraps(original_fit)
            def wrapped_fit(self: Any, *args: Any, **kw: Any) -> Any:
                args, kw = _with_target(args, kw)
                X = args[0] if args else kw.get("X")
                if isinstance(X, pl.LazyFrame):
                    X = X.collect()
                    args = (X, *args[1:]) if args else args
                    if not args:
                        kw = {**kw, "X": X}
                # Resolve subset only in the outermost fit, so a subclass fit that calls
                # super().fit() after setting _subset is not reset.
                outer = not self._in_fit
                if outer:
                    self._subset = self._resolve_subset(X)
                    self._in_fit = True
                try:
                    result = original_fit(self, *args, **kw)
                finally:
                    if outer:
                        self._in_fit = False
                self._is_fitted = True
                if X is not None and hasattr(X, "columns"):
                    self._input_columns = list(X.columns)
                    self._input_dtypes = dict(zip(X.columns, X.dtypes, strict=False))
                return result

            cls.fit = wrapped_fit

        if "transform" in cls.__dict__:
            original_transform = cls.__dict__["transform"]

            @functools.wraps(original_transform)
            def wrapped_transform(self: Any, *args: Any, **kw: Any) -> Any:
                self.check_is_fitted()
                X = args[0] if args else kw.get("X")
                lazy = isinstance(X, pl.LazyFrame)
                if lazy and not type(self)._lazy_transform:
                    X = cast(pl.LazyFrame, X).collect()
                    if args:
                        args = (X, *args[1:])
                    else:
                        kw = {**kw, "X": X}
                # A transform called from inside fit sees the frame being fitted, not the
                # schema recorded by a previous fit, so it is not validated.
                if not self._in_fit:
                    self._validate_schema(X)
                result = original_transform(self, *args, **kw)
                if lazy and isinstance(result, pl.DataFrame):
                    result = result.lazy()
                return result

            cls.transform = wrapped_transform

        if "fit_transform" in cls.__dict__:
            original_fit_transform = cls.__dict__["fit_transform"]

            @functools.wraps(original_fit_transform)
            def wrapped_fit_transform(self: Any, *args: Any, **kw: Any) -> Any:
                args, kw = _with_target(args, kw)
                X = args[0] if args else kw.get("X")
                if not isinstance(X, pl.LazyFrame):
                    return original_fit_transform(self, *args, **kw)
                X = X.collect()
                if args:
                    args = (X, *args[1:])
                else:
                    kw = {**kw, "X": X}
                result = original_fit_transform(self, *args, **kw)
                return result.lazy() if isinstance(result, pl.DataFrame) else result

            cls.fit_transform = wrapped_fit_transform  # type: ignore[method-assign]

        if "inverse_transform" in cls.__dict__:
            original_inv = cls.__dict__["inverse_transform"]

            @functools.wraps(original_inv)
            def wrapped_inverse(self: Any, *args: Any, **kw: Any) -> Any:
                self.check_is_fitted()
                return original_inv(self, *args, **kw)

            cls.inverse_transform = wrapped_inverse  # type: ignore[method-assign]

    def _resolve_subset(self, X: Any) -> Any:
        """Return the starting value of ``_subset`` for a fit on ``X``.

        ``None`` stays ``None`` (the transformer auto-detects its columns), a list is
        copied, and a polars selector is expanded against the columns of ``X``.

        Raises
        ------
        ValueError
            If ``subset`` is a selector that matches no column of ``X``.
        """
        if "subset" not in type(self).model_fields:
            return None
        subset = self.subset  # type: ignore[attr-defined]
        if subset is None:
            return None
        if cs.is_selector(subset):
            if X is None or not hasattr(X, "schema"):
                raise TypeError(
                    f"{type(self).__name__}: a selector subset needs a polars DataFrame in fit."
                )
            columns = list(cs.expand_selector(X, subset))
            if not columns:
                raise ValueError(
                    f"{type(self).__name__}: subset selector {subset!r} matched no columns "
                    f"of the input frame (columns: {list(X.columns)})."
                )
            return columns
        return list(subset)

    @property
    def subset_(self) -> Any:
        """Columns the fitted transformer works on, as resolved from ``subset`` by ``fit``.

        Raises
        ------
        NotFittedError
            If the transformer has not been fitted yet.
        """
        self.check_is_fitted()
        return None if self._subset is None else list(self._subset)

    def _required_columns(self) -> list[str] | None:
        """Return the fitted columns ``transform`` reads, or None for all of them.

        Defaults to the transformer's source columns (``subset_`` plus column-naming
        parameters such as ``by`` or ``column_pairs``). Transformers with no such
        columns require every column seen by ``fit``.
        """
        fitted = set(self._input_columns)
        return [c for c in _source_columns(self) if c in fitted] or None

    def _validate_schema(self, X: Any) -> None:
        """Check that ``X`` has the columns ``transform`` reads, with their fitted dtype.

        A LazyFrame is checked against its resolved schema; no data is read.

        The checked columns are those returned by ``_required_columns``. Extra columns
        and a different column order are accepted: extra columns pass through untouched
        and columns are looked up by name. A column that was all-null (``pl.Null``) on
        either side matches any dtype.

        Raises
        ------
        SchemaError
            If a fitted column is missing from ``X`` or arrives with another dtype.
        """
        if not isinstance(X, (pl.DataFrame, pl.LazyFrame)):
            return
        # Fast path: the required columns are computed once per fit, and a frame with
        # the same schema as the last one that passed is accepted without re-checking.
        cache = _cached(self, "_schema_cache")
        key = _frame_key(X)
        if cache is not None:
            if cache[1] == key:
                return
            checks = cache[0]
        else:
            if not self._input_dtypes:
                return
            required = self._required_columns()
            if required is None:
                required = self._input_columns
            checks = tuple((c, self._input_dtypes.get(c)) for c in dict.fromkeys(required))
        schema = dict(zip(*key, strict=True))
        missing = [c for c, _ in checks if c not in schema]
        if missing:
            raise SchemaError(
                f"{type(self).__name__}: columns seen in fit are missing from the input "
                f"frame: {missing}. Use `align_schema(X, fill_missing=True)` to add them "
                "as null columns."
            )
        mismatched = [
            f"{c!r} (fit: {expected}, transform: {schema[c]})"
            for c, expected in checks
            if expected is not None and not _dtypes_match(expected, schema[c])
        ]
        if mismatched:
            raise SchemaError(
                f"{type(self).__name__}: columns have a different dtype than in fit: "
                f"{', '.join(mismatched)}. Use `align_schema(X)` to cast them back."
            )
        _store(self, "_schema_cache", (checks, key))

    def align_schema(
        self, X: pl.DataFrame | pl.LazyFrame, *, fill_missing: bool = False
    ) -> pl.DataFrame | pl.LazyFrame:
        """Return ``X`` aligned to the schema seen by ``fit``.

        Keeps the fitted columns in their fitted order, drops any other column, and
        casts each column whose dtype changed back to its fitted dtype. Use it on an
        inference frame whose schema drifted before calling ``transform``.

        Parameters
        ----------
        X : pl.DataFrame or pl.LazyFrame
            Frame to align. A LazyFrame stays lazy: the columns are checked against its
            schema, and a failed cast raises when the result is collected.
        fill_missing : bool, default=False
            If True, add each missing fitted column as an all-null column of its fitted
            dtype. If False, a missing column raises ``SchemaError``.

        Returns
        -------
        pl.DataFrame or pl.LazyFrame
            Frame with exactly the fitted columns, order and dtypes, of the same type
            as ``X``.

        Raises
        ------
        NotFittedError
            If the transformer has not been fitted yet.
        SchemaError
            If a fitted column is missing and ``fill_missing`` is False, or a column
            cannot be cast to its fitted dtype.

        Examples
        --------
        >>> import polars as pl
        >>> from gators.scalers import StandardScaler
        >>> scaler = StandardScaler().fit(pl.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]}))
        >>> X_new = pl.DataFrame({"b": [5, 6], "extra": ["x", "y"], "a": [1, 2]})
        >>> scaler.align_schema(X_new).columns
        ['a', 'b']
        """
        self.check_is_fitted()
        schema = _schema(X)
        missing = [c for c in self._input_columns if c not in schema]
        if missing and not fill_missing:
            raise SchemaError(
                f"{type(self).__name__}: columns seen in fit are missing from the input "
                f"frame: {missing}. Pass fill_missing=True to add them as null columns."
            )
        exprs: list[pl.Expr] = []
        for c in self._input_columns:
            dtype = self._input_dtypes.get(c)
            if c not in schema:
                exprs.append(pl.lit(None, dtype=dtype).alias(c))
            elif dtype is None or _dtypes_match(dtype, schema[c]):
                exprs.append(pl.col(c))
            else:
                exprs.append(pl.col(c).cast(dtype, strict=True))
        if isinstance(X, pl.LazyFrame):
            return X.select(exprs)
        try:
            return X.select(exprs)
        except (pl.exceptions.InvalidOperationError, pl.exceptions.ComputeError) as exc:
            raise SchemaError(
                f"{type(self).__name__}: could not cast the input frame to the fitted dtypes: {exc}"
            ) from exc

    def __sklearn_is_fitted__(self) -> bool:
        """Tell ``sklearn.utils.validation.check_is_fitted`` whether ``fit`` has run."""
        return self._is_fitted

    def __sklearn_clone__(self) -> "_BaseTransformer":
        """Return an unfitted copy built from this transformer's parameters.

        sklearn's default ``clone`` checks that each parameter passed to the
        constructor is stored as the same object, which Pydantic breaks by
        copying lists, tuples and dicts on validation. This rebuilds the
        transformer from deep copies of its parameters instead (sklearn >= 1.3).
        """
        params = {k: clone(v, safe=False) for k, v in self.get_params(deep=False).items()}
        return type(self)(**params)

    def check_is_fitted(self) -> None:
        """Raise NotFittedError if the transformer has not been fitted yet.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called on this instance.
        """
        if not self._is_fitted:
            raise NotFittedError(
                f"This {type(self).__name__} instance is not fitted yet. "
                "Call 'fit' before 'transform'."
            )

    def get_feature_names_out(self, input_features: Any = None) -> list[str]:
        """Return output column names after transformation.

        The names are those ``transform`` produces on a frame with the fitted input
        schema: ``transform`` is run once on an empty frame with the columns and dtypes
        seen by ``fit``. If that fails, the names are derived from ``_column_mapping``
        (each source column maps to a *list* of generated column names) or, for feature
        selectors, from ``selected_features_``.

        Parameters
        ----------
        input_features : array-like of str or None, default=None
            Accepted for compatibility with ``sklearn.pipeline.Pipeline``. If given, it
            must equal the columns seen by ``fit``.

        Returns
        -------
        list[str]
            Column names of the transformed DataFrame.

        Raises
        ------
        NotFittedError
            If the transformer has not been fitted yet.
        ValueError
            If ``input_features`` differs from the columns seen by ``fit``.

        Examples
        --------
        >>> import polars as pl
        >>> from gators.data_cleaning import DropColumns
        >>> X = pl.DataFrame({"a": [1, 2], "b": [3, 4]})
        >>> DropColumns(subset=["a"]).fit(X).get_feature_names_out()
        ['b']
        """
        self.check_is_fitted()
        if input_features is not None and list(input_features) != list(self._input_columns):
            raise ValueError(
                f"{type(self).__name__}: input_features {list(input_features)} differ from "
                f"the columns seen in fit {list(self._input_columns)}."
            )
        cache_names = type(self)._cache_feature_names
        if cache_names and (cached := _cached(self, "_feature_names_cache")) is not None:
            return list(cached)
        names = self._compute_feature_names_out()
        if cache_names:
            _store(self, "_feature_names_cache", tuple(names))
        return names

    def _compute_feature_names_out(self) -> list[str]:
        """Return the output column names, uncached (see ``get_feature_names_out``)."""
        names = self._probe_feature_names_out()
        if names is not None:
            return names

        # Feature selectors expose _selected_features
        selected = getattr(self, "_selected_features", None)
        if selected is not None:
            return list(selected)

        col_map: dict[str, list[str]] = dict(getattr(self, "_column_mapping", None) or {})

        if not col_map:
            return list(self._input_columns)

        inplace: bool = getattr(self, "inplace", False)
        drop_columns: bool = getattr(self, "drop_columns", True)
        new_cols = [name for names in col_map.values() for name in names]

        if inplace:
            return list(self._input_columns)

        if drop_columns:
            dropped = set(col_map)
            return [c for c in self._input_columns if c not in dropped] + new_cols

        return list(self._input_columns) + new_cols

    def _probe_feature_names_out(self) -> list[str] | None:
        """Return the columns ``transform`` outputs on an empty frame of the fitted schema.

        Returns None when there is no recorded schema or ``transform`` fails on the
        empty frame, so the caller can fall back to the declared column mapping.
        """
        if not self._input_dtypes or not hasattr(self, "transform"):
            return None
        # sklearn's ``set_output`` wrapper names its container columns by calling
        # ``get_feature_names_out``, which would re-enter this probe without end, so the
        # probe runs with the output container forced to the default (no wrapping).
        state = self.__dict__
        had_config = "_sklearn_output_config" in state
        saved = state.get("_sklearn_output_config")
        state["_sklearn_output_config"] = {**(saved or {}), "transform": "default"}
        try:
            empty = pl.DataFrame(schema=self._input_dtypes)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                out = self.transform(empty)
        except Exception:  # noqa: BLE001 - any failure falls back to the mapping
            return None
        finally:
            if had_config:
                state["_sklearn_output_config"] = saved
            else:
                del state["_sklearn_output_config"]
        return list(out.columns) if isinstance(out, pl.DataFrame) else None

    def inverse_transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Reverse the transformation.

        Raises
        ------
        NotImplementedError
            Always, unless overridden by a subclass.
        """
        raise NotImplementedError(f"{type(self).__name__} does not support inverse_transform.")

    def save(self, path: str | Path, format: Literal["pickle", "json"] | None = None) -> None:
        """Save the fitted transformer to a file.

        Parameters
        ----------
        path : str or Path
            Destination file path.
        format : {'pickle', 'json'}, default=None
            ``'json'`` writes the parameters and the fitted state as data, with a format
            version, so that the file can be loaded without running code from it and by a
            later version of gators. ``'pickle'`` also holds Python functions and models of
            other libraries. By default, ``'json'`` for a path that ends in ``.json`` and
            ``'pickle'`` for any other path.

        Raises
        ------
        SerializationError
            If ``format='json'`` and the transformer holds a value without a JSON form, such
            as a Python function or a scikit-learn model.
        """
        if _file_format(path, format) == "json":
            write_json(self, path)
            return
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(
        cls, path: str | Path, format: Literal["pickle", "json"] | None = None
    ) -> "_BaseTransformer":
        """Load a transformer from a file written by :meth:`save`.

        A pickle file can run any code when it is loaded: load only one that you trust. A path
        that ends in ``.json`` is never read as pickle unless ``format='pickle'``.

        Parameters
        ----------
        path : str or Path
            Source file path.
        format : {'pickle', 'json'}, default=None
            Format of the file. By default, ``'json'`` for a path that ends in ``.json`` and
            ``'pickle'`` for any other path.

        Returns
        -------
        _BaseTransformer
            The loaded transformer instance.

        Raises
        ------
        SerializationError
            If a JSON file is not valid, or comes from a newer format version.
        """
        if _file_format(path, format) == "json":
            return cast("_BaseTransformer", read_json(path))
        with open(path, "rb") as f:
            return cast("_BaseTransformer", pickle.load(f))  # noqa: S301

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Initialize transformer with clear error message for positional arguments.

        Raises
        ------
        TypeError
            If positional arguments are provided instead of keyword arguments.
        """
        if args:
            raise TypeError(
                f"{self.__class__.__name__}() does not accept positional arguments. "
                "Use keyword arguments instead:\n"
                f"  {self.__class__.__name__}(param1=value1, param2=value2)  # Correct\n"
                f"  {self.__class__.__name__}(value1, value2)                # Wrong - raises this error"
            )
        super().__init__(**kwargs)

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Get parameters for this estimator.

        This overrides sklearn's BaseEstimator.get_params() to work with
        Pydantic models instead of relying on __init__ signature introspection.

        Parameters
        ----------
        deep : bool, default=True
            Not used for Pydantic models (included for sklearn compatibility).

        Returns
        -------
        dict
            Parameter names mapped to their values.
        """
        # Return all Pydantic model fields
        return {key: getattr(self, key) for key in self.__class__.model_fields.keys()}

    def set_params(self, **params: Any) -> "_BaseTransformer":
        """Set parameters for this estimator.

        This overrides sklearn's BaseEstimator.set_params() to work with
        Pydantic models.

        Parameters
        ----------
        **params : dict
            Estimator parameters.

        Returns
        -------
        self
            The estimator instance.

        Raises
        ------
        ValueError
            If an invalid parameter name is provided.
        """
        valid_params = set(self.__class__.model_fields.keys())

        for key, value in params.items():
            if key not in valid_params:
                raise ValueError(
                    f"Invalid parameter {key} for estimator {self.__class__.__name__}. "
                    f"Valid parameters are: {sorted(valid_params)}"
                )
            setattr(self, key, value)

        return self

    def fit_transform(
        self, X: pl.DataFrame | pl.LazyFrame, y: pl.Series | None = None, **fit_params: Any
    ) -> pl.DataFrame | pl.LazyFrame:
        """Fit to data, then transform it.

        Parameters
        ----------
        X : pl.DataFrame or pl.LazyFrame
            Input DataFrame. A LazyFrame is collected once, because ``fit`` needs the
            data; the result is then returned as a LazyFrame.
        y : pl.Series or None, default=None
            Target series for supervised transformers.
        **fit_params : Any
            Extra arguments for ``fit``, such as ``sample_weight`` where it is supported.

        Returns
        -------
        pl.DataFrame or pl.LazyFrame
            Transformed frame, of the same type as ``X``.
        """
        if isinstance(X, pl.LazyFrame):
            out = self.fit_transform(X.collect(), y, **fit_params)
            return out.lazy() if isinstance(out, pl.DataFrame) else out
        return cast(pl.DataFrame, self.fit(X, y, **fit_params).transform(X))

    def transform_x_y(
        self, X: pl.DataFrame | pl.LazyFrame, y: Any = None
    ) -> tuple[pl.DataFrame | pl.LazyFrame, Any]:
        """Transform ``X`` and return it with ``y`` realigned to the kept rows.

        This is the library's ``y``-aware convention. Transformers that keep every row
        (the default) return ``(self.transform(X), y)`` with ``y`` unchanged; row-removing
        transformers (``DropDuplicateRows``, ``DropMissingRows``, ``OutlierTrimmer``)
        drop the same rows from ``X`` and ``y``. ``Pipeline`` uses it to thread ``y``
        through its steps.

        Parameters
        ----------
        X : pl.DataFrame or pl.LazyFrame
            Input DataFrame. A LazyFrame stays lazy unless the transformer removes rows
            and ``y`` is given: ``y`` is aligned by row position, so ``X`` is collected.
        y : pl.Series, array-like or None, default=None
            Target aligned with the rows of ``X``.

        Returns
        -------
        tuple[pl.DataFrame or pl.LazyFrame, Any]
            The transformed frame and the target for its rows.

        Examples
        --------
        >>> import polars as pl
        >>> from gators.scalers import MinmaxScaler
        >>> X = pl.DataFrame({"a": [0.0, 2.0]})
        >>> Xt, yt = MinmaxScaler().fit(X).transform_x_y(X, pl.Series([0, 1]))
        >>> Xt["a"].to_list(), yt.to_list()
        ([0.0, 1.0], [0, 1])
        """
        return self.transform(X), y

    def _fit_transform_x_y(
        self, X: pl.DataFrame, y: Any = None, **fit_params: Any
    ) -> tuple[pl.DataFrame, Any]:
        """Fit on ``(X, y)``, then return ``transform_x_y`` output.

        Defaults to ``fit_transform`` (which some transformers override, such as
        leave-one-out style encoders) with ``y`` unchanged. Row-removing transformers
        and ``Pipeline`` override it so ``Pipeline.fit_transform`` realigns ``y``.
        """
        return cast(pl.DataFrame, self.fit_transform(X, y, **fit_params)), y


def _filter_target(y: Any, mask: pl.Series) -> Any:
    """Return the rows of ``y`` where ``mask`` is True (``y`` may be a Series or array-like)."""
    if y is None:
        return None
    if isinstance(y, pl.Series):
        return y.filter(mask)
    if isinstance(y, pl.DataFrame):
        return y.filter(mask)
    return y[mask.to_numpy()]


class _RowFilterMixin:
    """Mixin for transformers that remove rows of ``X``.

    Subclasses implement ``_keep_expr(schema)``, returning a Boolean ``pl.Expr`` (True
    keeps the row), and define ``transform`` as
    ``X.filter(self._keep_expr(_schema(X)))`` so the base class wraps it with the fit
    check and schema validation, and it runs on a LazyFrame. The mixin then provides
    ``transform_x_y``, which drops the same rows from ``y``, and the fit-time hook used
    by ``Pipeline.fit_transform``.

    Place it before ``_BaseTransformer`` in the bases:
    ``class DropMissingRows(_RowFilterMixin, _BaseTransformer)``.
    """

    def _keep_expr(self, schema: Any) -> pl.Expr:  # pragma: no cover - abstract
        raise NotImplementedError

    def transform_x_y(
        self, X: pl.DataFrame | pl.LazyFrame, y: Any = None
    ) -> tuple[pl.DataFrame | pl.LazyFrame, Any]:
        """Drop rows of ``X`` and return them with the same rows of ``y``.

        Parameters
        ----------
        X : pl.DataFrame or pl.LazyFrame
            Input DataFrame. A LazyFrame is collected when ``y`` is given, because
            ``y`` is aligned by row position; without ``y`` it stays lazy.
        y : pl.Series, array-like or None, default=None
            Target aligned with the rows of ``X``.

        Returns
        -------
        tuple[pl.DataFrame or pl.LazyFrame, Any]
            The kept rows of ``X`` and of ``y`` (``None`` if ``y`` is ``None``).

        Raises
        ------
        NotFittedError
            If the transformer has not been fitted yet.
        ValueError
            If ``y`` does not have one value per row of ``X``.
        """
        if y is None and isinstance(X, pl.LazyFrame):
            return self.transform(X), None  # type: ignore[attr-defined]
        self.check_is_fitted()  # type: ignore[attr-defined]
        if isinstance(X, pl.LazyFrame):
            X = X.collect()
        if not self._in_fit:  # type: ignore[attr-defined]
            self._validate_schema(X)  # type: ignore[attr-defined]
        if y is not None and len(y) != X.height:
            raise ValueError(
                f"{type(self).__name__}: y has {len(y)} values but X has {X.height} rows."
            )
        mask = X.select(self._keep_expr(X.schema).alias("keep")).to_series()
        return X.filter(mask), _filter_target(y, mask)

    def _fit_transform_x_y(
        self, X: pl.DataFrame, y: Any = None, **fit_params: Any
    ) -> tuple[pl.DataFrame, Any]:
        """Fit on ``(X, y)``, then drop the same rows from ``X`` and ``y``."""
        self.fit(X, y, **fit_params)  # type: ignore[attr-defined]
        X_out, y_out = self.transform_x_y(X, y)
        return cast(pl.DataFrame, X_out), y_out
