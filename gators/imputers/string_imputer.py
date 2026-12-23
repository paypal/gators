# SPDX-License-Identifier: Apache-2.0
from typing import Literal

import polars as pl
from pydantic import PrivateAttr

from ..transformer._base_transformer import ColumnSelection, _BaseTransformer


class StringImputer(_BaseTransformer):
    """
    Impute missing values in string columns of a Polars DataFrame.

    Parameters
    ----------
    strategy : Literal['constant', 'most_frequent']
        Strategy to use for imputing missing values.

        - "constant": Fill with a constant value specified by `value`
        - "most_frequent": Fill with the mode (most frequent value)
    subset : list[str], polars selector or None, default=None
        List of string columns to impute. If None, all String, Categorical and Enum
        columns are selected. Column dtypes are preserved.
    value : str, default='__NULL__'
        Value to use when strategy is 'constant'. For an Enum column the fill value
        must be one of its categories, otherwise ``fit`` raises a ``ValueError``.
    inplace : bool, default=True
        If True, impute values in the original columns.
        If False, create new columns with suffix '__impute_{strategy}'.
    drop_columns : bool, default=True
        If inplace=False, whether to drop the original columns after imputation.
        Ignored when inplace=True.

    Examples
    --------
    >>> import polars as pl
    >>> from gators.imputers import StringImputer
    >>> X = pl.DataFrame({
    ...     'col1': ['a', None, 'b', None],
    ...     'col2': ['cat', 'dog', 'mouse', None],
    ...     'col3': ['Paris', 'London', 'Berlin', '']
    ... })
    >>> imputer = StringImputer(strategy='most_frequent', inplace=False)
    >>> imputer.fit(X)
    StringImputer(strategy='most_frequent', subset=None, value='__NULL__', drop_columns=True, inplace=False)
    >>> X_imputed = imputer.transform(X)
    >>> print(X_imputed)
    shape: (4, 3)
    ┌────────────────────────────┬────────────────────────────┬────────────────────────────┐
    │ col1__impute_most_frequent ┆ col2__impute_most_frequent ┆ col3__impute_most_frequent │
    │ ---                        ┆ ---                        ┆ ---                        │
    │ str                        ┆ str                        ┆ str                        │
    ╞════════════════════════════╪════════════════════════════╪════════════════════════════╡
    │ a                          ┆ cat                        ┆ Paris                      │
    │ a                          ┆ dog                        ┆ London                     │
    │ b                          ┆ mouse                      ┆ Berlin                     │
    │ a                          ┆ cat                        ┆                            │
    └────────────────────────────┴────────────────────────────┴────────────────────────────┘

    >>> imputer = StringImputer(strategy='most_frequent', drop_columns=False, inplace=False)
    >>> X_imputed = imputer.fit_transform(X)
    >>> print(X_imputed)
    shape: (4, 6)
    ┌──────┬───────┬────────┬────────────────────────┬────────────────────────┬────────────────────────┐
    │ col1 ┆ col2  ┆ col3   ┆ col1__impute_most_freq ┆ col2__impute_most_freq ┆ col3__impute_most_freq │
    │ ---  ┆ ---   ┆ ---    ┆ uent                   ┆ uent                   ┆ uent                   │
    │ str  ┆ str   ┆ str    ┆ ---                    ┆ ---                    ┆ ---                    │
    │      ┆       ┆        ┆ str                    ┆ str                    ┆ str                    │
    ╞══════╪═══════╪════════╪════════════════════════╪════════════════════════╪════════════════════════╡
    │ a    ┆ cat   ┆ Paris  ┆ a                      ┆ cat                    ┆ Paris                  │
    │ null ┆ dog   ┆ London ┆ a                      ┆ dog                    ┆ London                 │
    │ b    ┆ mouse ┆ Berlin ┆ b                      ┆ mouse                  ┆ Berlin                 │
    │ null ┆ null  ┆        ┆ a                      ┆ cat                    ┆                        │
    └──────┴───────┴────────┴────────────────────────┴────────────────────────┴────────────────────────┘
    """

    strategy: Literal["constant", "most_frequent"]
    subset: ColumnSelection | None = None
    value: str = "__NULL__"
    drop_columns: bool = True
    inplace: bool = True
    _statistics: dict[str, str] = PrivateAttr(default_factory=dict)
    _column_mapping: dict[str, list[str]] = PrivateAttr(default_factory=dict)

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> "StringImputer":
        """Fit the transformer by computing imputation statistics.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame with string columns.
        y : pl.Series, default=None
            Target series (not used, present for sklearn compatibility).

        Returns
        -------
        StringImputer
            The fitted transformer instance.
        """
        if not self._subset:
            self._subset = [
                col
                for col, dtype in X.schema.items()
                if dtype == pl.String or isinstance(dtype, (pl.Categorical, pl.Enum))
            ]
        if not self.inplace:
            self._column_mapping = {col: [f"{col}__impute_{self.strategy}"] for col in self._subset}
            self._output_dtypes = {
                new: X.schema[old] for old, news in self._column_mapping.items() for new in news
            }

        if self.strategy == "constant":
            self._statistics = dict.fromkeys(self._subset, self.value)
        else:  # most_frequent
            # Handle ties by taking the smallest value (alphabetically); Categorical and
            # Enum columns are compared as strings, not by their physical encoding.
            # All modes are computed in one pass.
            modes = (
                X.select(
                    [
                        pl.col(c).drop_nulls().cast(pl.String).mode().min().alias(c)
                        for c in self._subset
                    ]
                ).row(0)
                if self._subset
                else ()
            )
            self._statistics = {
                col: val if val is not None else self.value
                for col, val in zip(self._subset, modes, strict=True)
            }
        for col in self._subset:
            dtype = X.schema[col]
            if isinstance(dtype, pl.Enum) and self._statistics[col] not in dtype.categories:
                raise ValueError(
                    f"StringImputer: fill value {self._statistics[col]!r} is not a category "
                    f"of the Enum column '{col}' ({dtype.categories.to_list()}). Pass a "
                    f"`value` that is one of its categories."
                )
        return self

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Transform the input DataFrame by imputing missing values in string columns.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame with string columns containing null values.

        Returns
        -------
        pl.DataFrame
            DataFrame with imputed string columns.
        """
        if self._subset is None:
            return X  # pragma: no cover

        if self.inplace:
            transformations = [pl.col(col).fill_null(val) for col, val in self._statistics.items()]
            return X.with_columns(transformations)

        transformations = [
            pl.col(col).fill_null(self._statistics[col]).alias(new)
            for col, [new] in self._column_mapping.items()
        ]
        X = X.with_columns(transformations)
        if self.drop_columns:
            return X.drop(self._subset)
        return X
