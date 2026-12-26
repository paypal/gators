# SPDX-License-Identifier: Apache-2.0
import re
from typing import Any, Literal

import polars as pl
from pydantic import PositiveFloat, PositiveInt, PrivateAttr

from ..transformer._base_transformer import ColumnSelection, _BaseTransformer, _schema
from ..transformer._weights import WEIGHT, weighted_rows
from ._base_encoder import (
    COUNT,
    OUTPUT_DTYPES,
    HandleMissing,
    HandleUnknown,
    InverseTables,
    OutputDType,
    _count_threshold,
    _inverse_encoding,
    _per_column,
    _validate_categories,
)

_norm_col = re.compile(r"_{3,}")
_MISSING = "MISSING__"


class OneHotEncoder(_BaseTransformer):
    """
    One-hot encodes categorical values.

    Parameters
    ----------
    subset : list[str], polars selector or None, default=None
        List of string columns to encode. If None, all string columns are selected.
    column_categories : dict[str, list[str]], default=None
        Pre-defined categories for each column. If None, categories are inferred from data during fit.
    min_count : PositiveInt | PositiveFloat, default=1
        Minimum count threshold for encoding categories. If >= 1, treated as absolute count; if < 1, treated as frequency.
    drop_columns : bool, default=True
        Whether to drop the original columns after encoding.
    handle_unknown : {"value", "error", "null"}, default="value"
        How to encode categories without an indicator column: categories not seen
        during ``fit`` and categories dropped by ``min_count``. ``"value"`` sets every
        indicator of the row to ``unknown_value``, ``"error"`` raises a ``ValueError``
        in ``transform`` and ``"null"`` sets them to null.
    unknown_value : float or None, default=None
        Indicator value for unknown categories when ``handle_unknown="value"``. ``None``
        means ``0.0`` (all indicators off).
    handle_missing : {"category", "value", "error", "null"}, default="category"
        How to encode nulls. ``"category"`` encodes null as the category
        ``MISSING__``, with its own indicator column. ``"value"`` sets every indicator
        of the row to ``missing_value``, ``"error"`` raises a ``ValueError`` in
        ``transform`` and ``"null"`` sets them to null. Except with ``"category"``,
        nulls are not learned as a category.
    missing_value : float or None, default=None
        Indicator value for nulls when ``handle_missing="value"``. ``None`` uses the
        ``handle_unknown="value"`` encoding.
    dtype : str, default="float64"
        Data type of the indicator columns: "float64", "float32", "int8", "int16",
        "int32", "int64", "uint8", "uint16", "uint32", "uint64" or "boolean".
        ``"uint8"`` or ``"boolean"`` cut memory on wide frames.
    drop : {"first", "if_binary"}, dict[str, str] or None, default=None
        Category whose indicator column is left out, so a row of that category is
        all zeros. ``"first"`` drops the first category of every column (the most
        frequent one when learned, the first listed when given in
        ``column_categories``), ``"if_binary"`` does the same only for columns with
        exactly two categories, and a dict maps a column to the category to drop.
        Use it to avoid collinear indicators in linear models.
    max_categories : PositiveInt or None, default=None
        Keep at most this many categories per column, the most frequent ones (ties
        broken by category). Other categories are encoded as unknown. Applies after
        ``min_count`` and only to learned categories, not to ``column_categories``.

    Examples
    --------
    Basic usage:

    >>> from gators.encoders import OneHotEncoder
    >>> import polars as pl
    >>> X = pl.DataFrame({
    ...     "A": ["foo", "bar", "foo", "bar", "baz"],
    ...     "B": ["one", "one", "two", "two", "one"],
    ... })
    >>> encoder = OneHotEncoder()
    >>> encoder.fit(X)
    OneHotEncoder(...)
    >>> transformed_X = encoder.transform(X)
    >>> print(transformed_X)
    shape: (5, 5)
    ┌────────┬────────┬────────┬────────┬────────┐
    │ A__foo ┆ A__bar ┆ A__baz ┆ B__one ┆ B__two │
    │ ---    ┆ ---    ┆ ---    ┆ ---    ┆ ---    │
    │ f64    ┆ f64    ┆ f64    ┆ f64    ┆ f64    │
    ╞════════╪════════╪════════╪════════╪════════╡
    │ 1.0    ┆ 0.0    ┆ 0.0    ┆ 1.0    ┆ 0.0    │
    │ 0.0    ┆ 1.0    ┆ 0.0    ┆ 1.0    ┆ 0.0    │
    │ 1.0    ┆ 0.0    ┆ 0.0    ┆ 0.0    ┆ 1.0    │
    │ 0.0    ┆ 1.0    ┆ 0.0    ┆ 0.0    ┆ 1.0    │
    │ 0.0    ┆ 0.0    ┆ 1.0    ┆ 1.0    ┆ 0.0    │
    └────────┴────────┴────────┴────────┴────────┘

    Drop columns:

    >>> encoder = OneHotEncoder(drop_columns=True)
    >>> encoder.fit(X)
    OneHotEncoder(...)
    >>> transformed_X = encoder.transform(X)
    >>> print(transformed_X)
    shape: (5, 5)
    ┌────────┬────────┬────────┬────────┬────────┐
    │ A__foo ┆ A__bar ┆ A__baz ┆ B__one ┆ B__two │
    │ ---    ┆ ---    ┆ ---    ┆ ---    ┆ ---    │
    │ f64    ┆ f64    ┆ f64    ┆ f64    ┆ f64    │
    ╞════════╪════════╪════════╪════════╪════════╡
    │ 1.0    ┆ 0.0    ┆ 0.0    ┆ 1.0    ┆ 0.0    │
    │ 0.0    ┆ 1.0    ┆ 0.0    ┆ 1.0    ┆ 0.0    │
    │ 1.0    ┆ 0.0    ┆ 0.0    ┆ 0.0    ┆ 1.0    │
    │ 0.0    ┆ 1.0    ┆ 0.0    ┆ 0.0    ┆ 1.0    │
    │ 0.0    ┆ 0.0    ┆ 1.0    ┆ 1.0    ┆ 0.0    │
    └────────┴────────┴────────┴────────┴────────┘

    Subset of columns:

    >>> encoder = OneHotEncoder(subset=["A"])
    >>> encoder.fit(X)
    OneHotEncoder(...)
    >>> transformed_X = encoder.transform(X)
    >>> print(transformed_X)
    shape: (5, 4)
    ┌─────┬────────┬────────┬────────┐
    │ B   ┆ A__foo ┆ A__bar ┆ A__baz │
    │ --- ┆ ---    ┆ ---    ┆ ---    │
    │ str ┆ f64    ┆ f64    ┆ f64    │
    ╞═════╪════════╪════════╪════════╡
    │ one ┆ 1.0    ┆ 0.0    ┆ 0.0    │
    │ one ┆ 0.0    ┆ 1.0    ┆ 0.0    │
    │ two ┆ 1.0    ┆ 0.0    ┆ 0.0    │
    │ two ┆ 0.0    ┆ 1.0    ┆ 0.0    │
    │ one ┆ 0.0    ┆ 0.0    ┆ 1.0    │
    └─────┴────────┴────────┴────────┘

    """

    subset: ColumnSelection | None = None
    column_categories: dict[str, list[str]] | None = None
    min_count: PositiveInt | PositiveFloat = 1
    drop_columns: bool = True
    handle_unknown: HandleUnknown = "value"
    unknown_value: float | None = None
    handle_missing: HandleMissing = "category"
    missing_value: float | None = None
    dtype: OutputDType = "float64"
    drop: Literal["first", "if_binary"] | dict[str, str] | None = None
    max_categories: PositiveInt | None = None
    _column_mapping: dict[str, list[str]] = PrivateAttr(default_factory=dict)
    # Categories used by transform: a copy of ``column_categories`` when given, otherwise
    # learned by fit. Kept apart from the parameter so a refit learns them again.
    _column_categories: dict[str, list[str]] = PrivateAttr(default_factory=dict)
    # Category left without an indicator column, per column (``drop``).
    _dropped_categories: dict[str, str] = PrivateAttr(default_factory=dict)

    _CAT_DTYPES = {pl.String, pl.Categorical, pl.Enum}

    @property
    def column_categories_(self) -> dict[str, list[str]]:
        """Categories encoded for each column, as given or learned by ``fit``."""
        self.check_is_fitted()
        return {col: list(cats) for col, cats in self._column_categories.items()}

    @property
    def dropped_categories_(self) -> dict[str, str]:
        """Category without an indicator column for each column that has one (``drop``)."""
        self.check_is_fitted()
        return dict(self._dropped_categories)

    def _set_column_mapping(self) -> None:
        """Resolve ``drop`` and name the indicator column of every kept category."""
        self._dropped_categories = {}
        if isinstance(self.drop, dict):
            for col, cat in self.drop.items():
                if cat not in self._column_categories.get(col, []):
                    raise ValueError(
                        f"drop: category {cat!r} is not among the categories of column {col!r}."
                    )
            self._dropped_categories = dict(self.drop)
        elif self.drop is not None:
            self._dropped_categories = {
                col: cats[0]
                for col, cats in self._column_categories.items()
                if cats and (self.drop == "first" or len(cats) == 2)
            }
        self._column_mapping = {
            col: [_norm_col.sub("__", f"{col}__{cat}") for cat in self._indicator_categories(col)]
            for col in self._column_categories
        }
        self._set_output_dtypes()

    def _indicator_categories(self, col: str) -> list[str]:
        """Return the categories of ``col`` that have an indicator column, in order."""
        dropped = self._dropped_categories.get(col)
        return [cat for cat in self._column_categories[col] if cat != dropped]

    def fit(
        self, X: pl.DataFrame, y: pl.Series | None = None, sample_weight: Any = None
    ) -> "OneHotEncoder":
        """Fit the transformer by identifying categories for one-hot encoding.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame with string columns.
        y : pl.Series, default=None
            Target series (not used, present for sklearn compatibility).
        sample_weight : array-like of float, default=None
            One non-negative weight per row; a row of weight 0 is ignored. If None, every
            row counts equally. A ``min_count`` above 1
            is then compared with the total weight of a category.

        Returns
        -------
        OneHotEncoder
            The fitted transformer instance.
        """
        weights = None
        if sample_weight is not None:
            X, y, weights = weighted_rows(X, y, sample_weight)
        if self.column_categories:
            self._column_categories = {
                col: list(cats) for col, cats in self.column_categories.items()
            }
            # dict preserves insertion order; a set here would make column order (and
            # therefore output column order) nondeterministic across runs.
            self._subset = list(self._column_categories.keys())
            self._set_column_mapping()
            return self

        if not self._subset:
            self._subset = [
                col for col, dtype in X.schema.items() if dtype.base_type() in self._CAT_DTYPES
            ]

        missing_as_category = self.handle_missing == "category"
        n = float(weights.sum()) if weights is not None else len(X)
        count = pl.len()
        if weights is not None:
            X = X.with_columns(weights)
            count = pl.col(WEIGHT).sum()
        threshold = _count_threshold(self.min_count, n)

        def query(lf: pl.LazyFrame, col: str) -> pl.LazyFrame:
            key = pl.col(col)
            if missing_as_category:
                # Categorical/Enum columns cannot hold the placeholder: fill as strings.
                if X.schema[col].base_type() in (pl.Categorical, pl.Enum):
                    key = key.cast(pl.String)
                key = key.fill_null(_MISSING)
            out = (
                lf.group_by(key, maintain_order=True)
                .agg(count.alias(COUNT))
                .filter(pl.col(COUNT) >= threshold)
            )
            if not missing_as_category:
                out = out.drop_nulls(col)
            if self.max_categories is None:
                # Most frequent first; ties keep their order of first appearance.
                return out.sort(COUNT, descending=True, maintain_order=True)
            return out.sort([COUNT, col], descending=[True, False], nulls_last=True).head(
                self.max_categories
            )

        self._column_categories = {
            col: d[col].to_list()
            for col, d in zip(self._subset, _per_column(X, self._subset, query), strict=True)
        }

        self._set_column_mapping()
        return self

    def _set_output_dtypes(self) -> None:
        """Declare ``dtype`` for every generated one-hot indicator column."""
        # Reuses the names already normalized in _column_mapping instead of
        # recomputing the same regex substitution a second time.
        self._output_dtypes = {
            name: OUTPUT_DTYPES[self.dtype]
            for names in (self._column_mapping or {}).values()
            for name in names
        }

    def _unknown_fill(self) -> float | None:
        """Return the indicator value of unknown categories (``None`` for null)."""
        if self.handle_unknown == "null":
            return None
        return 0.0 if self.unknown_value is None else self.unknown_value

    def _missing_fill(self) -> float | None:
        """Return the indicator value of nulls under ``handle_missing`` "value" or "null"."""
        if self.handle_missing == "null":
            return None
        if self.missing_value is not None:
            return self.missing_value
        return 0.0 if self.unknown_value is None else self.unknown_value

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Transform the input DataFrame by applying one-hot encoding to categorical columns.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame with string columns.

        Returns
        -------
        pl.DataFrame
            DataFrame with one-hot encoded columns (one binary column per category).

        Raises
        ------
        ValueError
            If ``handle_unknown="error"`` and ``X`` has unknown categories, or
            ``handle_missing="error"`` and ``X`` has nulls in an encoded column.
        """
        if not self._column_categories:
            return X  # pragma: no cover

        missing_as_category = self.handle_missing == "category"
        _validate_categories(
            type(self).__name__,
            X,
            {
                col: [None if missing_as_category and c == _MISSING else c for c in cats]
                for col, cats in self._column_categories.items()
            },
            self.handle_unknown,
            self.handle_missing,
        )

        cols_to_encode = list(self._column_categories.keys())
        # Only Categorical/Enum columns need an explicit cast to String before to_dummies;
        # casting an already-String column is a no-op that still costs a full pass, so it's
        # skipped for the common case (subset columns are already strings).
        schema = _schema(X)
        needs_string_cast = {
            col for col in cols_to_encode if schema[col].base_type() in (pl.Categorical, pl.Enum)
        }
        if isinstance(X, pl.LazyFrame):
            return self._transform_lazy(X, needs_string_cast)

        # Use native Polars to_dummies - single efficient call
        X_str = X.select(
            [
                pl.col(c).cast(pl.String) if c in needs_string_cast else pl.col(c)
                for c in cols_to_encode
            ]
        )
        # With handle_missing="category", nulls map to the "MISSING__" category learned in
        # fit(), not Polars' own null handling.
        X_encode = (
            X_str.with_columns([pl.col(c).fill_null(_MISSING) for c in cols_to_encode])
            if missing_as_category
            else X_str
        )
        dummies = X_encode.to_dummies(separator="__")
        # Normalize 3+ consecutive underscores to __ (e.g. col____MISSING__ → col____MISSING__ → col__MISSING__)
        dummies = dummies.rename({c: _norm_col.sub("__", c) for c in dummies.columns})

        # Reuse the names already normalized in fit()'s _column_mapping instead of
        # recomputing the same regex substitution again here.
        expected_cols = [name for names in self._column_mapping.values() for name in names]

        # Materialize dummies.columns into a set ONCE. Checking `c in dummies.columns`
        # inside a loop (the previous approach) re-materializes the list *and* does an
        # O(n) scan on every iteration, making category lookups O(cardinality^2); at
        # cardinality=1000 that dominates the whole transform (see benchmarks/README.md,
        # "Extended benchmark matrix" -- this was the root cause of the reported
        # OneHotEncoder regression at high cardinality).
        dummies_cols = set(dummies.columns)
        missing_cols = [c for c in expected_cols if c not in dummies_cols]
        if missing_cols:
            dummies = dummies.with_columns([pl.lit(0.0).alias(c) for c in missing_cols])

        # Single pass: reorder to column_categories order (plain names -- cheap, no
        # per-column expression objects) and drop any unseen-category dummy columns
        # (anything not in expected_cols) at once; cast is a single bulk DataFrame.cast
        # call rather than one pl.col(c).cast(...) expression per category, which
        # profiling showed was a meaningful share of Python-side overhead at high
        # cardinality (building/parsing 1,000+ expression objects vs. one cast call).
        dtype = OUTPUT_DTYPES[self.dtype]
        dummies = dummies.select(expected_cols).cast(dtype)

        overrides = self._override_exprs(X_str.columns)
        if overrides:
            dummies = X_str.hstack(dummies).select(overrides)

        X = X.hstack(dummies)

        # Drop original columns if requested
        if self.drop_columns and self._subset:
            X = X.drop(self._subset)

        return X

    def _transform_lazy(self, X: pl.LazyFrame, needs_string_cast: set[str]) -> pl.LazyFrame:
        """Return ``transform`` on a LazyFrame, with one expression per indicator column.

        ``to_dummies`` needs the data, so the indicators are built from the categories
        learned in ``fit`` instead: a row is 1 where the column equals the category. Rows
        with an unknown category are all zeros, as with ``to_dummies``, before the
        ``handle_unknown`` and ``handle_missing`` overrides.
        """
        missing_as_category = self.handle_missing == "category"
        dtype = OUTPUT_DTYPES[self.dtype]
        sources: dict[str, pl.Expr] = {}
        indicators: dict[str, pl.Expr] = {}
        for col in self._column_categories:
            src = pl.col(col).cast(pl.String) if col in needs_string_cast else pl.col(col)
            sources[col] = src
            if missing_as_category:
                src = src.fill_null(_MISSING)
            for cat, name in zip(
                self._indicator_categories(col), self._column_mapping[col], strict=True
            ):
                indicators[name] = (src == cat).fill_null(False).cast(dtype)
        exprs = self._override_exprs(
            list(self._column_categories), indicators=indicators, sources=sources
        ) or [expr.alias(name) for name, expr in indicators.items()]
        X = X.with_columns(exprs)
        if self.drop_columns and self._subset:
            X = X.drop(self._subset)
        return X

    def _override_exprs(
        self,
        columns: list[str],
        indicators: dict[str, pl.Expr] | None = None,
        sources: dict[str, pl.Expr] | None = None,
    ) -> list[pl.Expr]:
        """Return indicator expressions for unknown and missing rows, or [] if none differ.

        Each expression reads the source column (as String) and its indicator column.
        Without overrides, ``to_dummies`` already encodes unknown categories as all
        zeros, which is the default ``handle_unknown="value"`` encoding. ``indicators``
        and ``sources`` replace the indicator and source columns by expressions (the
        lazy path, which has no dummy columns to read).
        """
        unknown_fill = self._unknown_fill()
        override_unknown = unknown_fill != 0.0
        override_missing = self.handle_missing in ("value", "null")
        if not (override_unknown or override_missing):
            return []
        missing_as_category = self.handle_missing == "category"
        dtype = OUTPUT_DTYPES[self.dtype]
        exprs: list[pl.Expr] = []
        for col in columns:
            cats = self._column_categories[col]
            src = sources[col] if sources is not None else pl.col(col)
            known = [c for c in cats if not (missing_as_category and c == _MISSING)]
            is_unknown = src.is_not_null() & ~src.is_in(known)
            if missing_as_category and _MISSING not in cats:
                is_unknown = is_unknown | src.is_null()
            conditions: list[tuple[pl.Expr, float | None]] = []
            if override_missing:
                conditions.append((src.is_null(), self._missing_fill()))
            if override_unknown:
                conditions.append((is_unknown, unknown_fill))
            (first_cond, first_value), *rest = conditions
            for name in self._column_mapping[col]:
                chain: Any = pl.when(first_cond).then(pl.lit(first_value).cast(dtype))
                for cond, value in rest:
                    chain = chain.when(cond).then(pl.lit(value).cast(dtype))
                base = indicators[name] if indicators is not None else pl.col(name)
                exprs.append(chain.otherwise(base).alias(name))
        return exprs

    def inverse_transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Map indicator columns back to the original categories.

        A row with one indicator set to 1 (and the others 0) gets that category; with a
        dropped category (``drop``), all-zero rows get the dropped category. Any other
        row (all zeros without ``drop``, i.e. an unknown category, an ``unknown_value``
        or ``missing_value`` encoding, or a null indicator) becomes null, as in
        ``sklearn.preprocessing.OneHotEncoder`` with unknown categories ignored. The
        missing-value category of ``handle_missing="category"`` inverts to null. The
        category is written to the original column name with its fitted dtype; when
        ``drop_columns=False`` the original column is still in ``X`` and the indicator
        columns are just dropped.

        Parameters
        ----------
        X : pl.DataFrame
            Output of ``transform``.

        Returns
        -------
        pl.DataFrame
            Frame with the indicator columns mapped back to categories.

        Examples
        --------
        >>> import polars as pl
        >>> from gators.encoders import OneHotEncoder
        >>> X = pl.DataFrame({"A": ["a", "b", None]})
        >>> enc = OneHotEncoder(drop="first").fit(X)
        >>> enc.inverse_transform(enc.transform(X))["A"].to_list()
        ['a', 'b', None]
        """
        if not self._column_categories:
            return X
        tables: InverseTables = {}
        for col, cats in self._column_categories.items():
            kept = self._indicator_categories(col)
            tables[col] = (
                self._column_mapping[col],
                {
                    None if cat == _MISSING else cat: tuple(1.0 if cat == k else 0.0 for k in kept)
                    for cat in cats
                },
            )
        return _inverse_encoding(self, X, tables, self.dtype)
