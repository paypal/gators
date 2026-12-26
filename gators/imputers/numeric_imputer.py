# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import math
from typing import Annotated, Any, Literal

import polars as pl
from pydantic import Field, PrivateAttr

from ..transformer._base_transformer import ColumnSelection, _BaseTransformer, _schema
from ..transformer._weights import (
    WEIGHT,
    weighted_mean,
    weighted_mode,
    weighted_quantiles,
    weighted_rows,
    weighted_var,
)
from ._indicator import declare_indicators, indicator_exprs

# Strategies whose fill value is a number, which cannot fill a temporal column.
_NO_TEMPORAL_STRATEGIES = frozenset({"constant", "zero", "one", "gaussian_tail", "iqr_tail"})

# Default distance from the centre, in standard deviations or IQRs, for the tail strategies.
_DEFAULT_FOLD = {"gaussian_tail": 3.0, "iqr_tail": 1.5}


def _keep_temporal_dtype(expr: pl.Expr, dtype: pl.DataType) -> pl.Expr:
    """Cast a statistic back to a temporal column's dtype (mean of a Date is a Datetime)."""
    return expr.cast(dtype) if dtype.is_temporal() else expr


def _clean_stat(val: Any, dtype: pl.DataType) -> Any:
    """Replace a missing statistic (all-null column) by 0, or by None for temporal columns."""
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return None if dtype.is_temporal() else 0
    return val


# Strategies whose statistic depends on the weights ("min" and "max" only see which rows count).
_WEIGHTED_STRATEGIES = {"mean", "median", "most_frequent", "gaussian_tail", "iqr_tail"}


class NumericImputer(_BaseTransformer):
    """
    Impute missing values in numeric columns using various strategies.

    Parameters
    ----------
    strategy : Literal['constant', 'most_frequent', 'median', 'mean', 'min', 'max', 'forward', 'backward', 'zero', 'one']
        Strategy to use for imputing missing values.

        - 'constant': Fill missing values with `value`
        - 'most_frequent': Fill with the most frequent value in each column
        - 'median': Fill with the median of each column
        - 'mean': Fill with the mean of each column
        - 'min': Fill with the minimum value in each column
        - 'max': Fill with the maximum value in each column
        - 'forward': Fill with the previous non-null value (forward fill)
        - 'backward': Fill with the next non-null value (backward fill)
        - 'interpolate': Fill by interpolating between the neighbouring non-null
          values, in row order or along the column ``by``. Leading and trailing
          missing values have only one neighbour and stay null; chain another
          imputer to fill them. Like 'forward' and 'backward', the fill depends on
          the other rows of the batch being transformed.
        - 'zero': Fill missing values with 0
        - 'one': Fill missing values with 1
        - 'gaussian_tail': Fill with a value at the end of the distribution,
          ``mean + fold * std`` (``tail='right'``) or ``mean - fold * std`` (``tail='left'``)
        - 'iqr_tail': Fill with an IQR fence, ``Q3 + fold * IQR`` (``tail='right'``)
          or ``Q1 - fold * IQR`` (``tail='left'``)

        The tail strategies keep missingness visible to the model by filling
        with a value outside the bulk of the observed data.
    subset : list[str], polars selector or None, default=None
        List of numeric columns to impute. If None, all numeric columns are selected
        (integer, float and decimal; Categorical, Enum, String, Boolean and temporal
        columns are left out). Temporal columns (Date, Datetime, Duration, Time) can be
        named explicitly: they keep their dtype and support every strategy except
        'constant', 'zero' and 'one'.
    value : int | float, default=0
        Value to use when strategy is 'constant'.
    interpolation : Literal['linear', 'nearest'], default='linear'
        Interpolation method for the 'interpolate' strategy. Integer columns are
        rounded back to their dtype after linear interpolation.
    by : str or None, default=None
        Column giving the x-axis for the 'interpolate' strategy (for example a
        timestamp), so gaps are filled in proportion to the distance between rows.
        It need not be sorted. Only linear interpolation of non-temporal columns is
        supported along ``by``. When ``subset=None`` this column is not imputed.
        Ignored by the other strategies.
    tail : Literal['right', 'left'], default='right'
        Which end of the distribution the tail strategies fill with.
    fold : float or None, default=None
        Distance from the centre for the tail strategies: the number of standard
        deviations for 'gaussian_tail' (default 3) or of IQRs for 'iqr_tail'
        (default 1.5). Must be positive. Ignored by the other strategies.
    inplace : bool, default=True
        If True, impute values in the original columns.
        If False, create new columns with suffix '__impute_{strategy}'.
    drop_columns : bool, default=True
        If inplace=False, whether to drop the original columns after imputation.
        Ignored when inplace=True.
    add_indicator : bool, default=False
        If ``True``, also add a ``{col}__is_null`` column per imputed column: 1.0 where
        the value was missing before the imputation, 0.0 elsewhere. NaN counts as missing.

    Examples
    --------
    >>> import polars as pl
    >>> from gators.imputers import NumericImputer

    >>> # Sample DataFrame
    >>> X = pl.DataFrame({
    ...     'A': [1.0, 2.0, None, 4.0],
    ...     'B': [5.0, None, 7.0, 8.0],
    ...     'C': [None, 2.0, 3.0, 4.0]
    ... })

    >>> # Impute using the mean strategy
    >>> imputer = NumericImputer(strategy='mean', inplace=False)
    >>> imputer.fit(X)
    NumericImputer(strategy='mean', subset=None, value=0.0, tail='right', fold=None, interpolation='linear', by=None, drop_columns=True, inplace=False, add_indicator=False)
    >>> transformed_X = imputer.transform(X)
    >>> print(transformed_X)
    shape: (4, 3)
    ┌────────────────┬────────────────┬────────────────┐
    │ A__impute_mean ┆ B__impute_mean ┆ C__impute_mean │
    │ ---            ┆ ---            ┆ ---            │
    │ f64            ┆ f64            ┆ f64            │
    ╞════════════════╪════════════════╪════════════════╡
    │ 1.0            ┆ 5.0            ┆ 3.0            │
    │ 2.0            ┆ 6.666667       ┆ 2.0            │
    │ 2.333333       ┆ 7.0            ┆ 3.0            │
    │ 4.0            ┆ 8.0            ┆ 4.0            │
    └────────────────┴────────────────┴────────────────┘

    >>> # Impute using a constant value
    >>> imputer_constant = NumericImputer(strategy='constant', value=0, inplace=False)
    >>> imputer_constant.fit(X)
    NumericImputer(strategy='constant', subset=None, value=0, tail='right', fold=None, interpolation='linear', by=None, drop_columns=True, inplace=False, add_indicator=False)
    >>> transformed_X_constant = imputer_constant.transform(X)
    >>> print(transformed_X_constant)
    shape: (4, 3)
    ┌────────────────────┬────────────────────┬────────────────────┐
    │ A__impute_constant ┆ B__impute_constant ┆ C__impute_constant │
    │ ---                ┆ ---                ┆ ---                │
    │ f64                ┆ f64                ┆ f64                │
    ╞════════════════════╪════════════════════╪════════════════════╡
    │ 1.0                ┆ 5.0                ┆ 0.0                │
    │ 2.0                ┆ 0.0                ┆ 2.0                │
    │ 0.0                ┆ 7.0                ┆ 3.0                │
    │ 4.0                ┆ 8.0                ┆ 4.0                │
    └────────────────────┴────────────────────┴────────────────────┘

    >>> # Impute with drop_columns=False
    >>> imputer_no_drop = NumericImputer(strategy='mean', drop_columns=False, inplace=False)
    >>> imputer_no_drop.fit(X)
    NumericImputer(strategy='mean', subset=None, value=0.0, tail='right', fold=None, interpolation='linear', by=None, drop_columns=False, inplace=False, add_indicator=False)
    >>> transformed_X_no_drop = imputer_no_drop.transform(X)
    >>> print(transformed_X_no_drop)
    shape: (4, 6)
    ┌──────┬──────┬──────┬────────────────┬────────────────┬────────────────┐
    │ A    ┆ B    ┆ C    ┆ A__impute_mean ┆ B__impute_mean ┆ C__impute_mean │
    │ ---  ┆ ---  ┆ ---  ┆ ---            ┆ ---            ┆ ---            │
    │ f64  ┆ f64  ┆ f64  ┆ f64            ┆ f64            ┆ f64            │
    ╞══════╪══════╪══════╪════════════════╪════════════════╪════════════════╡
    │ 1.0  ┆ 5.0  ┆ null ┆ 1.0            ┆ 5.0            ┆ 3.0            │
    │ 2.0  ┆ null ┆ 2.0  ┆ 2.0            ┆ 6.666667       ┆ 2.0            │
    │ null ┆ 7.0  ┆ 3.0  ┆ 2.333333       ┆ 7.0            ┆ 3.0            │
    │ 4.0  ┆ 8.0  ┆ 4.0  ┆ 4.0            ┆ 8.0            ┆ 4.0            │
    └──────┴──────┴──────┴────────────────┴────────────────┴────────────────┘

    >>> # Impute with a subset of columns
    >>> imputer_subset = NumericImputer(strategy='mean', subset=['A'], inplace=False)
    >>> imputer_subset.fit(X)
    NumericImputer(strategy='mean', subset=['A'], value=0.0, tail='right', fold=None, interpolation='linear', by=None, drop_columns=True, inplace=False, add_indicator=False)
    >>> transformed_X_subset = imputer_subset.transform(X)
    >>> print(transformed_X_subset)
    shape: (4, 3)
    ┌──────┬──────┬────────────────┐
    │ B    ┆ C    ┆ A__impute_mean │
    │ ---  ┆ ---  ┆ ---            │
    │ f64  ┆ f64  ┆ f64            │
    ╞══════╪══════╪════════════════╡
    │ 5.0  ┆ null ┆ 1.0            │
    │ null ┆ 2.0  ┆ 2.0            │
    │ 7.0  ┆ 3.0  ┆ 2.333333       │
    │ 8.0  ┆ 4.0  ┆ 4.0            │
    └──────┴──────┴────────────────┘
    """

    strategy: Literal[
        "constant",
        "most_frequent",
        "median",
        "mean",
        "min",
        "max",
        "forward",
        "backward",
        "interpolate",
        "zero",
        "one",
        "gaussian_tail",
        "iqr_tail",
    ]
    subset: ColumnSelection | None = None
    value: int | float = 0.0
    tail: Literal["right", "left"] = "right"
    fold: Annotated[float, Field(gt=0)] | None = None
    interpolation: Literal["linear", "nearest"] = "linear"
    by: str | None = None
    drop_columns: bool = True
    inplace: bool = True
    add_indicator: bool = False
    _statistics: dict[str, Any] = PrivateAttr(default_factory=dict)
    _column_mapping: dict[str, list[str]] = PrivateAttr(default_factory=dict)

    def fit(
        self, X: pl.DataFrame, y: pl.Series | None = None, sample_weight: Any = None
    ) -> NumericImputer:
        """Fit the transformer by computing imputation statistics.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame with numeric columns.
        y : pl.Series, default=None
            Target series (not used, present for sklearn compatibility).
        sample_weight : array-like of float, default=None
            One non-negative weight per row; a row of weight 0 is ignored. If None, every
            row counts equally.

        Returns
        -------
        NumericImputer
            The fitted transformer instance.
        """
        weights = None
        if sample_weight is not None:
            X, y, weights = weighted_rows(X, y, sample_weight)
        interpolate_by = self.strategy == "interpolate" and self.by is not None
        if interpolate_by and self.by not in X.columns:
            raise ValueError(f"NumericImputer: `by` column '{self.by}' is not in the input frame.")
        if not self._subset:
            self._subset = [
                col
                for col, dtype in X.schema.items()
                if dtype.is_numeric() and not (interpolate_by and col == self.by)
            ]
        temporal = [col for col in self._subset if X.schema[col].is_temporal()]
        if interpolate_by and (self.interpolation != "linear" or temporal):
            raise ValueError(
                "NumericImputer: interpolation along `by` supports only "
                "interpolation='linear' on non-temporal columns."
            )
        if temporal and self.strategy in _NO_TEMPORAL_STRATEGIES:
            raise ValueError(
                f"NumericImputer: strategy='{self.strategy}' cannot fill the temporal "
                f"columns {temporal}. Use 'median', 'mean', 'min', 'max', 'most_frequent', "
                f"'forward', 'backward' or 'interpolate' for them."
            )
        if not self.inplace:
            self._column_mapping = {col: [f"{col}__impute_{self.strategy}"] for col in self._subset}
            self._output_dtypes = {
                new: X.schema[old] for old, news in self._column_mapping.items() for new in news
            }

        def _without_nan(c: str) -> pl.Expr:
            # NaN is imputed, so it must not enter the statistics either.
            return pl.col(c).fill_nan(None) if X.schema[c].is_float() else pl.col(c)

        # Only compute statistics for strategies that need them
        if self.strategy == "constant":
            self._statistics = dict.fromkeys(self._subset, self.value)
        elif weights is not None and self.strategy in _WEIGHTED_STRATEGIES:
            self._statistics = self._weighted_statistics(X, weights)
        elif self.strategy == "median":
            # Compute all medians in single pass
            median_results = X.select(
                [_keep_temporal_dtype(_without_nan(c).median(), X.schema[c]) for c in self._subset]
            ).row(0)
            self._statistics = {
                col: _clean_stat(val, X.schema[col])
                for col, val in zip(self._subset, median_results, strict=False)
            }
        elif self.strategy in ("mean", "min", "max"):
            results = X.select(
                [
                    _keep_temporal_dtype(getattr(_without_nan(c), self.strategy)(), X.schema[c])
                    for c in self._subset
                ]
            ).row(0)
            self._statistics = {
                col: _clean_stat(val, X.schema[col])
                for col, val in zip(self._subset, results, strict=False)
            }
        elif self.strategy in _DEFAULT_FOLD:
            self._statistics = self._tail_statistics(X)
        elif self.strategy == "most_frequent":
            # All modes in one pass; ties go to the smallest value.
            def _observed(c: str) -> pl.Expr:
                expr = pl.col(c).drop_nulls()
                return expr.drop_nans() if X.schema[c].is_float() else expr

            modes = (
                X.select([_observed(c).mode().min().alias(c) for c in self._subset]).row(0)
                if self._subset
                else ()
            )
            self._statistics = {
                col: val if val is not None else _clean_stat(None, X.schema[col])
                for col, val in zip(self._subset, modes, strict=True)
            }
        # No statistics needed for forward, backward, zero, one

        declare_indicators(self)
        return self

    def _interpolate_expr(self, col: str, dtype: pl.DataType) -> pl.Expr:
        """Interpolate ``col`` and cast the result back to its original dtype."""
        expr = pl.col(col)
        if dtype.is_float():
            expr = expr.fill_nan(None)
        elif dtype.is_integer():
            expr = expr.cast(pl.Float64)
        if self.by is not None:
            expr = expr.interpolate_by(self.by)
        else:
            expr = expr.interpolate(method=self.interpolation)
        if dtype.is_integer():
            expr = expr.round()
        return expr.cast(dtype)

    def _weighted_statistics(self, X: pl.DataFrame, weights: pl.Series) -> dict[str, Any]:
        """Weighted counterpart of the mean, median, most_frequent and tail statistics."""
        stats: dict[str, Any] = {}
        sign = 1.0 if self.tail == "right" else -1.0
        for col in self._subset:
            values = X[col].fill_nan(None) if X.schema[col].is_float() else X[col]
            dtype = X.schema[col]
            stat: Any
            if self.strategy == "most_frequent":
                stat = weighted_mode(values, weights)
            else:
                present = pl.DataFrame({"x": values.to_physical(), WEIGHT: weights}).drop_nulls("x")
                fold = self.fold if self.fold is not None else _DEFAULT_FOLD.get(self.strategy, 0.0)
                x, n = pl.col("x"), len(present)
                if not n:
                    stat = None
                elif self.strategy in ("mean", "gaussian_tail"):
                    stat, var = present.select(m=weighted_mean(x), v=weighted_var(x)).row(0)
                    if self.strategy == "gaussian_tail":
                        # n / (n - 1), with n the number of rows, keeps the result
                        # independent of the scale of the weights.
                        stat += sign * fold * math.sqrt(var * n / max(n - 1, 1))
                else:
                    q25, q50, q75 = weighted_quantiles(
                        present["x"], present[WEIGHT], [0.25, 0.5, 0.75]
                    ).tolist()
                    if self.strategy == "median":
                        stat = q50
                    else:
                        stat = (q75 if self.tail == "right" else q25) + sign * fold * (q75 - q25)
                if stat is not None and dtype.is_temporal():
                    stat = pl.Series([int(stat)]).cast(dtype).item()
            stats[col] = _clean_stat(stat, dtype)
        return stats

    def _tail_statistics(self, X: pl.DataFrame) -> dict[str, Any]:
        """Compute the end-of-tail fill value of every column in a single pass."""
        fold = self.fold if self.fold is not None else _DEFAULT_FOLD[self.strategy]
        sign = 1.0 if self.tail == "right" else -1.0
        cols = self._subset

        def _col(c: str) -> pl.Expr:  # NaN counts as missing, not as an observed value
            return pl.col(c).fill_nan(None) if X.schema[c].is_float() else pl.col(c)

        if self.strategy == "gaussian_tail":
            centre = [_col(c).mean() for c in cols]
            spread = [_col(c).std() for c in cols]
        else:
            q = 0.75 if self.tail == "right" else 0.25
            centre = [_col(c).quantile(q) for c in cols]
            spread = [_col(c).quantile(0.75) - _col(c).quantile(0.25) for c in cols]
        row = X.select(
            [e.alias(f"c{i}") for i, e in enumerate(centre)]
            + [e.alias(f"s{i}") for i, e in enumerate(spread)]
        ).row(0)
        n = len(cols)
        stats: dict[str, Any] = {}
        for i, col in enumerate(cols):
            c, sp = row[i], row[n + i]
            if c is None:  # all-null column
                stats[col] = 0
            else:
                stats[col] = float(c) + sign * fold * float(sp or 0.0)
        return stats

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Transform the input DataFrame by imputing missing values in numeric columns.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame with numeric columns containing null values.

        Returns
        -------
        pl.DataFrame
            DataFrame with imputed numeric columns.
        """
        schema = _schema(X)
        if self._subset is None:
            return X  # pragma: no cover
        _float_dtypes = {pl.Float32, pl.Float64}
        # Build all transformations at once based on strategy
        if self.strategy == "interpolate":
            columns = self._subset if self.inplace else list(self._column_mapping)
            aliases = columns if self.inplace else [new for [new] in self._column_mapping.values()]
            transformations = [
                self._interpolate_expr(col, schema[col]).alias(alias)
                for col, alias in zip(columns, aliases, strict=True)
            ]
        elif self.strategy in ["forward", "backward", "zero", "one"]:
            if self.inplace:
                transformations = [
                    (
                        pl.col(col).fill_nan(None) if schema[col] in _float_dtypes else pl.col(col)
                    ).fill_null(strategy=self.strategy)  # type: ignore[arg-type]
                    for col in self._subset
                ]
            else:
                transformations = [
                    (pl.col(col).fill_nan(None) if schema[col] in _float_dtypes else pl.col(col))
                    .fill_null(strategy=self.strategy)
                    .alias(new)  # type: ignore[arg-type]
                    for col, [new] in self._column_mapping.items()
                ]
        else:
            # Use pre-computed statistics (constant, median, most_frequent, mean, min, max).
            # For integer columns: round the stat to an int so the original dtype is preserved
            # (median/mean always compute a Float64 result even for integer input).
            _int_dtypes = {
                pl.Int8,
                pl.Int16,
                pl.Int32,
                pl.Int64,
                pl.UInt8,
                pl.UInt16,
                pl.UInt32,
                pl.UInt64,
            }
            _round_for_int = {
                "mean",
                "min",
                "max",
                "constant",
                "most_frequent",
                "median",
                "gaussian_tail",
                "iqr_tail",
            }

            def _stat_expr(col: str) -> pl.Expr:
                stat = self._statistics[col]
                dtype = schema[col]
                if stat is None:  # temporal column with no observed value
                    return pl.col(col)
                if dtype.is_temporal():
                    return pl.col(col).fill_null(pl.lit(stat, dtype=dtype))
                if dtype in _int_dtypes and self.strategy in _round_for_int:
                    stat = int(round(stat))
                expr = pl.col(col)
                if dtype in _float_dtypes:
                    expr = expr.fill_nan(stat)
                return expr.fill_null(stat)

            if self.inplace:
                transformations = [_stat_expr(col) for col in self._subset]
            else:
                transformations = [
                    _stat_expr(col).alias(new) for col, [new] in self._column_mapping.items()
                ]

        X = X.with_columns(transformations + indicator_exprs(self, schema))

        if not self.inplace and self.drop_columns and self._subset is not None:
            return X.drop(self._subset)
        return X
