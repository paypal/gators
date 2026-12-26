# SPDX-License-Identifier: Apache-2.0
from typing import Annotated

import polars as pl
from pydantic import Field, PrivateAttr

from ..transformer._base_transformer import ColumnSelection, _BaseTransformer


class DropHighNaNRatio(_BaseTransformer):
    """
    Drops columns with a high ratio of NaN values.

    Parameters
    ----------
    max_ratio : float
        Maximum allowed ratio of NaN values (0.0-1.0). Columns with NaN ratio >= max_ratio will be dropped.
    subset : list[str], polars selector or None, default=None
        List of columns to check for high NaN ratio. If None, all columns are checked.

    Examples
    --------
    >>> import polars as pl
    >>> from gators.data_cleaning import DropHighNaNRatio
    >>> X = pl.DataFrame({
    ...     "col1": ["a", None, "b", "c"],
    ...     "col2": ["x", "x", "x", None],
    ...     "col3": [1, 2, None, None]
    ... })

    With ``subset=None`` every column is checked; ``col3`` is half null:

    >>> transformer = DropHighNaNRatio(max_ratio=0.5)
    >>> _ = transformer.fit(X)
    >>> print(transformer.transform(X))
    shape: (4, 2)
    ┌──────┬──────┐
    │ col1 ┆ col2 │
    │ ---  ┆ ---  │
    │ str  ┆ str  │
    ╞══════╪══════╡
    │ a    ┆ x    │
    │ null ┆ x    │
    │ b    ┆ x    │
    │ c    ┆ null │
    └──────┴──────┘

    With a subset, only those columns can be dropped:

    >>> transformer = DropHighNaNRatio(max_ratio=0.25, subset=["col2"])
    >>> _ = transformer.fit(X)
    >>> print(transformer.transform(X))
    shape: (4, 2)
    ┌──────┬──────┐
    │ col1 ┆ col3 │
    │ ---  ┆ ---  │
    │ str  ┆ i64  │
    ╞══════╪══════╡
    │ a    ┆ 1    │
    │ null ┆ 2    │
    │ b    ┆ null │
    │ c    ┆ null │
    └──────┴──────┘
    """

    max_ratio: Annotated[float, Field(ge=0.0, le=1.0)]
    subset: ColumnSelection | None = None
    _to_drop: list[str] = PrivateAttr(default_factory=list)

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> "DropHighNaNRatio":
        """Fit the transformer by identifying columns with high NaN ratios.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame.
        y : pl.Series, default=None
            Target series (not used, present for sklearn compatibility).

        Returns
        -------
        DropHighNaNRatio
            The fitted transformer instance.
        """
        if not self._subset:
            self._subset = list(X.columns)
        if X.height == 0:
            # No rows, no evidence about missingness: drop nothing.
            self._to_drop = []
            return self
        # null_count is stored metadata: no per-row work.
        null_counts = X.select(pl.col(self._subset).null_count()).row(0, named=True)
        self._to_drop = [
            col for col, n_null in null_counts.items() if n_null / X.height >= self.max_ratio
        ]
        return self

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Transform the DataFrame by dropping columns with high NaN ratios.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame to transform.

        Returns
        -------
        pl.DataFrame
            DataFrame with high-NaN columns removed.
        """
        return X.drop(self._to_drop)
