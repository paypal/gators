# SPDX-License-Identifier: Apache-2.0
import math
from typing import Any, Literal

import polars as pl
from pydantic import PrivateAttr

from ..transformer._base_transformer import ColumnSelection, _BaseTransformer, _schema
from ..transformer._weights import WEIGHT, weighted_mean, weighted_quantiles, weighted_rows
from ._indicator import declare_indicators, indicator_exprs


class GroupByImputer(_BaseTransformer):
    """
    Impute missing values in numeric columns by grouping with a categorical column
    and filling with the median or mean of each group.

    Parameters
    ----------
    group_by_column : str
        The categorical column to group by for computing group-wise statistics.
    strategy : Literal['median', 'mean']
        Strategy to use for imputing missing values within each group.

        - 'median': Fill with the median of each group
        - 'mean': Fill with the mean of each group
    subset : list[str], polars selector or None, default=None
        List of numeric columns to impute. If None, all numeric columns (except group_by_column) are selected.
    inplace : bool, default=True
        If True, impute values in the original columns.
        If False, create new columns with suffix '__impute_groupby_{strategy}'.
    drop_columns : bool, default=True
        If inplace=False, whether to drop the original columns after imputation.
        Ignored when inplace=True.
    add_indicator : bool, default=False
        If ``True``, also add a ``{col}__is_null`` column per imputed column: 1.0 where
        the value was missing before the imputation, 0.0 elsewhere. NaN counts as missing.

    Examples
    --------
    >>> import polars as pl
    >>> from gators.imputers import GroupByImputer

    >>> # Sample DataFrame
    >>> X = pl.DataFrame({
    ...     'district': ['A', 'A', 'B', 'B', 'C'],
    ...     'value1': [1.0, None, 3.0, 4.0, None],
    ...     'value2': [10.0, 20.0, None, 40.0, 50.0]
    ... })

    >>> # Impute using group median
    >>> imputer = GroupByImputer(group_by_column='district', strategy='median', inplace=False)
    >>> imputer.fit(X)
    GroupByImputer(group_by_column='district', strategy='median', subset=None, drop_columns=True, inplace=False, add_indicator=False)
    >>> transformed_X = imputer.transform(X)
    >>> print(transformed_X)
    shape: (5, 3)
    ┌──────────┬───────────────────────────────┬───────────────────────────────┐
    │ district ┆ value1__impute_groupby_median ┆ value2__impute_groupby_median │
    │ ---      ┆ ---                           ┆ ---                           │
    │ str      ┆ f64                           ┆ f64                           │
    ╞══════════╪═══════════════════════════════╪═══════════════════════════════╡
    │ A        ┆ 1.0                           ┆ 10.0                          │
    │ A        ┆ 1.0                           ┆ 20.0                          │
    │ B        ┆ 3.0                           ┆ 40.0                          │
    │ B        ┆ 4.0                           ┆ 40.0                          │
    │ C        ┆ null                          ┆ 50.0                          │
    └──────────┴───────────────────────────────┴───────────────────────────────┘

    >>> # Impute using group mean with inplace=True
    >>> imputer_inplace = GroupByImputer(
    ...     group_by_column='district',
    ...     strategy='mean',
    ...     inplace=True
    ... )
    >>> imputer_inplace.fit(X)
    GroupByImputer(group_by_column='district', strategy='mean', subset=None, drop_columns=True, inplace=True, add_indicator=False)
    >>> transformed_X_inplace = imputer_inplace.transform(X)
    >>> print(transformed_X_inplace)
    shape: (5, 3)
    ┌──────────┬────────┬────────┐
    │ district ┆ value1 ┆ value2 │
    │ ---      ┆ ---    ┆ ---    │
    │ str      ┆ f64    ┆ f64    │
    ╞══════════╪════════╪════════╡
    │ A        ┆ 1.0    ┆ 10.0   │
    │ A        ┆ 1.0    ┆ 20.0   │
    │ B        ┆ 3.0    ┆ 40.0   │
    │ B        ┆ 4.0    ┆ 40.0   │
    │ C        ┆ null   ┆ 50.0   │
    └──────────┴────────┴────────┘
    """

    group_by_column: str
    strategy: Literal["median", "mean"]
    subset: ColumnSelection | None = None
    drop_columns: bool = True
    inplace: bool = True
    add_indicator: bool = False
    _statistics: dict[str, dict[str, int | float]] = PrivateAttr(default_factory=dict)
    _column_mapping: dict[str, list[str]] = PrivateAttr(default_factory=dict)

    def fit(
        self, X: pl.DataFrame, y: pl.Series | None = None, sample_weight: Any = None
    ) -> "GroupByImputer":
        """Fit the transformer by computing group-wise imputation statistics.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame with numeric columns and a grouping column.
        y : pl.Series, default=None
            Target series (not used, present for sklearn compatibility).
        sample_weight : array-like of float, default=None
            One non-negative weight per row; a row of weight 0 is ignored. If None, every
            row counts equally.

        Returns
        -------
        GroupByImputer
            The fitted transformer instance.
        """
        weights = None
        if sample_weight is not None:
            X, y, weights = weighted_rows(X, y, sample_weight)
        if not self._subset:
            # Auto-detect numeric columns
            self._subset = [
                col
                for col, dtype in X.schema.items()
                if dtype.is_numeric() and col != self.group_by_column
            ]

        if not self.inplace:
            self._column_mapping = {
                col: [f"{col}__impute_groupby_{self.strategy}"] for col in self._subset
            }
            self._output_dtypes = {
                new: X.schema[old] for old, news in self._column_mapping.items() for new in news
            }

        # Compute group statistics for all columns in a single group_by pass
        def _weighted_median(columns: Any) -> float | None:
            value = float(weighted_quantiles(columns[0], columns[1], [0.5])[0])
            return None if math.isnan(value) else value

        def agg_fn(expr: pl.Expr) -> pl.Expr:
            if weights is None:
                return expr.median() if self.strategy == "median" else expr.mean()
            if self.strategy == "mean":
                return weighted_mean(expr)
            return pl.map_groups(
                [expr, pl.col(WEIGHT)],
                _weighted_median,
                return_dtype=pl.Float64,
                returns_scalar=True,
            )

        if weights is not None:
            X = X.with_columns(weights)
        group_stats = X.group_by(self.group_by_column).agg(
            [agg_fn(pl.col(col)).alias(col) for col in self._subset]
        )
        groups = group_stats[self.group_by_column].to_list()
        # median()/mean() always return Float64; round back to int for integer columns
        # so the imputed dtype matches the original column dtype.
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
        col_dtypes = dict(zip(X.columns, X.dtypes, strict=False))
        for col in self._subset:
            values = group_stats[col].to_list()
            if col_dtypes.get(col) in _int_dtypes:
                values = [None if v is None else int(round(v)) for v in values]
            self._statistics[col] = dict(zip(groups, values, strict=False))

        declare_indicators(self)
        return self

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Transform the input DataFrame by imputing missing values using group-wise statistics.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame with numeric columns containing null values and a grouping column.

        Returns
        -------
        pl.DataFrame
            DataFrame with imputed numeric columns based on group statistics.
        """
        if self._subset is None:
            return X  # pragma: no cover

        # Look up each column's group statistic with replace_strict rather than a join: a
        # lookup keeps the row order (a join on a LazyFrame does not). A null group, or
        # one unseen during fit(), gets no statistic and stays null.
        transformations = []
        for col in self._subset:
            stats = {k: v for k, v in self._statistics[col].items() if k is not None}
            values = pl.Series(list(stats.values()))
            group_stat = pl.col(self.group_by_column).replace_strict(
                list(stats.keys()), values, default=None, return_dtype=values.dtype
            )
            name = col if self.inplace else self._column_mapping[col][0]
            transformations.append(pl.col(col).fill_null(group_stat).alias(name))

        # Apply all transformations at once
        X = X.with_columns(transformations + indicator_exprs(self, _schema(X)))

        if not self.inplace and self.drop_columns and self._subset is not None:
            return X.drop(self._subset)

        return X
