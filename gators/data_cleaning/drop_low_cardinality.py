# SPDX-License-Identifier: Apache-2.0
from typing import Annotated

import polars as pl
from pydantic import Field, PrivateAttr

from ..transformer._base_transformer import ColumnSelection, _BaseTransformer


class DropLowCardinality(_BaseTransformer):
    """
    Drops columns with low cardinality.

    Parameters
    ----------
    min_count : int
        Minimum number of unique values for a column to be retained. Must be >= 1.
        Columns with unique count < min_count will be dropped.
    subset : list[str], polars selector or None, default=None
        List of columns to check for low cardinality. If None, all string, boolean, and categorical columns are checked.

    Examples
    --------
    >>> import polars as pl
    >>> from gators.data_cleaning import DropLowCardinality
    >>> X = pl.DataFrame({
    ...     "col1": ["a", "a", "b", "c"],
    ...     "col2": ["x", "x", "x", "x"],
    ...     "col3": [1, 2, 3, 4]
    ... })

    With ``subset=None``, every string, boolean and categorical column is checked:

    >>> transformer = DropLowCardinality(min_count=2)
    >>> _ = transformer.fit(X)
    >>> print(transformer.transform(X))
    shape: (4, 2)
    ┌──────┬──────┐
    │ col1 ┆ col3 │
    │ ---  ┆ ---  │
    │ str  ┆ i64  │
    ╞══════╪══════╡
    │ a    ┆ 1    │
    │ a    ┆ 2    │
    │ b    ┆ 3    │
    │ c    ┆ 4    │
    └──────┴──────┘

    With a subset, only those columns are checked:

    >>> transformer = DropLowCardinality(min_count=2, subset=["col1"])
    >>> _ = transformer.fit(X)
    >>> print(transformer.transform(X))
    shape: (4, 3)
    ┌──────┬──────┬──────┐
    │ col1 ┆ col2 ┆ col3 │
    │ ---  ┆ ---  ┆ ---  │
    │ str  ┆ str  ┆ i64  │
    ╞══════╪══════╪══════╡
    │ a    ┆ x    ┆ 1    │
    │ a    ┆ x    ┆ 2    │
    │ b    ┆ x    ┆ 3    │
    │ c    ┆ x    ┆ 4    │
    └──────┴──────┴──────┘
    """

    min_count: Annotated[int, Field(ge=1)]
    subset: ColumnSelection | None = None
    _to_drop: list[str] = PrivateAttr(default_factory=list)

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> "DropLowCardinality":
        """Fit the transformer by identifying columns with low cardinality.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame.
        y : pl.Series, default=None
            Target series (not used, present for sklearn compatibility).

        Returns
        -------
        DropLowCardinality
            The fitted transformer instance.
        """
        if not self._subset:
            self._subset = [
                col for col, dtype in X.schema.items() if dtype in [pl.String, pl.Boolean, pl.Enum]
            ]

        if not self._subset:
            self._to_drop = []
            return self

        counts = X[self._subset].with_columns(pl.all().n_unique()).row(0, named=True)
        self._to_drop = [col for col, val in counts.items() if val < self.min_count]
        return self

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Transform the DataFrame by dropping low cardinality columns.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame to transform.

        Returns
        -------
        pl.DataFrame
            DataFrame with low-cardinality columns removed.
        """
        return X.drop(self._to_drop)
