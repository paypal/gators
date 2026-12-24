# SPDX-License-Identifier: Apache-2.0
from typing import Any, Literal

import polars as pl
from pydantic import PrivateAttr

from ..transformer._base_transformer import ColumnSelection, _BaseTransformer, _schema
from ..transformer._weights import weighted_mode, weighted_rows
from ._indicator import declare_indicators, indicator_exprs


class BooleanImputer(_BaseTransformer):
    """
    Imputes missing values in boolean columns using a specified strategy.

    Parameters
    ----------
    strategy : Literal["constant", "most_frequent"]
        Strategy to use for imputing missing values.

        - "constant": Fill with a constant value specified by `value`
        - "most_frequent": Fill with the mode (most frequent value)
    subset : list[str], polars selector or None, default=None
        List of boolean columns to impute. If None, all boolean columns are selected.
    value : bool, default=False
        Value to use when strategy is 'constant'.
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
    >>> from gators.imputers import BooleanImputer

    >>> # Sample data
    >>> X =pl.DataFrame({
    ...     'A': [True, False, None, True, None],
    ...     'B': [False, None, True, None, False]
    ... })

    >>> # Impute with 'most_frequent' strategy
    >>> imputer = BooleanImputer(strategy="most_frequent", inplace=False)
    >>> _ = imputer.fit(X)
    >>> transformed_X =imputer.transform(X)
    >>> print(transformed_X)
    shape: (5, 2)
    ┌─────────────────────────┬─────────────────────────┐
    │ A__impute_most_frequent ┆ B__impute_most_frequent │
    │ ---                     ┆ ---                     │
    │ bool                    ┆ bool                    │
    ╞═════════════════════════╪═════════════════════════╡
    │ true                    ┆ false                   │
    │ false                   ┆ false                   │
    │ true                    ┆ true                    │
    │ true                    ┆ false                   │
    │ true                    ┆ false                   │
    └─────────────────────────┴─────────────────────────┘

    >>> # Impute with 'constant' strategy
    >>> from gators.imputers import BooleanImputer
    >>> imputer = BooleanImputer(strategy="constant", value=False, drop_columns=False, inplace=False)
    >>> _ = imputer.fit(X)
    >>> transformed_X =imputer.transform(X)
    >>> print(transformed_X)
    shape: (5, 4)
    ┌───────┬───────┬────────────────────┬────────────────────┐
    │ A     ┆ B     ┆ A__impute_constant ┆ B__impute_constant │
    │ ---   ┆ ---   ┆ ---                ┆ ---                │
    │ bool  ┆ bool  ┆ bool               ┆ bool               │
    ╞═══════╪═══════╪════════════════════╪════════════════════╡
    │ true  ┆ false ┆ true               ┆ false              │
    │ false ┆ null  ┆ false              ┆ false              │
    │ null  ┆ true  ┆ false              ┆ true               │
    │ true  ┆ null  ┆ true               ┆ false              │
    │ null  ┆ false ┆ false              ┆ false              │
    └───────┴───────┴────────────────────┴────────────────────┘

    >>> # Impute with columns specified
    >>> from gators.imputers import BooleanImputer
    >>> imputer = BooleanImputer(strategy="constant", value=True, subset=['B'], drop_columns=False, inplace=False)
    >>> _ = imputer.fit(X)
    >>> transformed_X =imputer.transform(X)
    >>> print(transformed_X)
    shape: (5, 3)
    ┌───────┬───────┬────────────────────┐
    │ A     ┆ B     ┆ B__impute_constant │
    │ ---   ┆ ---   ┆ ---                │
    │ bool  ┆ bool  ┆ bool               │
    ╞═══════╪═══════╪════════════════════╡
    │ true  ┆ false ┆ false              │
    │ false ┆ null  ┆ true               │
    │ null  ┆ true  ┆ true               │
    │ true  ┆ null  ┆ true               │
    │ null  ┆ false ┆ false              │
    └───────┴───────┴────────────────────┘
    """

    strategy: Literal["constant", "most_frequent"]
    subset: ColumnSelection | None = None
    value: bool = False
    drop_columns: bool = True
    inplace: bool = True
    add_indicator: bool = False
    _statistics: dict[str, bool] = PrivateAttr(default_factory=dict)
    _column_mapping: dict[str, list[str]] = PrivateAttr(default_factory=dict)

    def fit(
        self, X: pl.DataFrame, y: pl.Series | None = None, sample_weight: Any = None
    ) -> "BooleanImputer":
        """Fit the transformer by computing imputation statistics.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame with boolean columns.
        y : pl.Series, default=None
            Target series (not used, present for sklearn compatibility).
        sample_weight : array-like of float, default=None
            One non-negative weight per row; a row of weight 0 is ignored. If None, every
            row counts equally.

        Returns
        -------
        BooleanImputer
            The fitted transformer instance.
        """
        weights = None
        if sample_weight is not None:
            X, y, weights = weighted_rows(X, y, sample_weight)
        if not self._subset:
            self._subset = [
                col
                for col, dtype in zip(X.columns, X.dtypes, strict=False)
                if dtype in [pl.Boolean]
            ]
        if not self.inplace:
            self._column_mapping = {col: [f"{col}__impute_{self.strategy}"] for col in self._subset}
            self._output_dtypes = {
                new: X.schema[old] for old, news in self._column_mapping.items() for new in news
            }
        if self.strategy == "constant":
            self._statistics = dict.fromkeys(self._subset, bool(self.value))
        else:  # most_frequent: all modes in one pass; a tie or an all-null column gives False
            modes: tuple[Any, ...] = (
                tuple(weighted_mode(X[c], weights) for c in self._subset)
                if weights is not None
                else X.select(
                    [pl.col(c).drop_nulls().mode().min().alias(c) for c in self._subset]
                ).row(0)
                if self._subset
                else ()
            )
            self._statistics = {
                col: bool(val) if val is not None else False
                for col, val in zip(self._subset, modes, strict=True)
            }
        declare_indicators(self)
        return self

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Transform the input DataFrame by imputing missing values in boolean columns.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame with boolean columns containing null values.

        Returns
        -------
        pl.DataFrame
            DataFrame with imputed boolean columns.
        """
        if self._subset is None:
            return X  # pragma: no cover

        indicators = indicator_exprs(self, _schema(X))
        if self.inplace:
            transformations = [pl.col(col).fill_null(val) for col, val in self._statistics.items()]
            return X.with_columns(transformations + indicators)

        transformations = [
            pl.col(col).fill_null(self._statistics[col]).alias(new)
            for col, [new] in self._column_mapping.items()
        ]
        X = X.with_columns(transformations + indicators)
        if self.drop_columns:
            return X.drop(self._subset)
        return X
