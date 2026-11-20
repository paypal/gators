# SPDX-License-Identifier: Apache-2.0
from typing import Annotated

import polars as pl
from pydantic import Field, PrivateAttr

from ..transformer._base_transformer import ColumnSelection, _BaseTransformer


class VarianceFilter(_BaseTransformer):
    """
    Removes numerical columns with a low variance.

    Parameters
    ----------
    subset : list[str], polars selector or None, default=None
        List of numeric columns to check for variance. If None, all numeric columns are checked.
    min_std_dev : float
        Minimum standard deviation threshold. Columns with std <= min_std_dev will be dropped. Must be >= 0.0.

    Examples
    --------
    Initialize and use ``VarianceFilter``.

    Example with all numeric columns:

    >>> import polars as pl
    >>> from gators.data_cleaning import VarianceFilter
    >>> X = pl.DataFrame({
    ...     "feature1": [1, 2, 3, 4],
    ...     "feature2": [0.5, 0.5, 0.5, 0.5],  # Low variance
    ...     "feature3": [5, 6, 7, 8],
    ...     "label": [0, 1, 0, 1]
    ... })
    >>> transformer = VarianceFilter(min_std_dev=0.1)
    >>> _ = transformer.fit(X)
    >>> transformed_X = transformer.transform(X)
    >>> print(transformed_X)
    shape: (4, 3)
    ┌──────────┬──────────┬───────┐
    │ feature1 ┆ feature3 ┆ label │
    │ ---      ┆ ---      ┆ ---   │
    │ i64      ┆ i64      ┆ i64   │
    ╞══════════╪══════════╪═══════╡
    │ 1        ┆ 5        ┆ 0     │
    │ 2        ┆ 6        ┆ 1     │
    │ 3        ┆ 7        ┆ 0     │
    │ 4        ┆ 8        ┆ 1     │
    └──────────┴──────────┴───────┘

    Example with specific columns:

    >>> X = pl.DataFrame({
    ...     "feature1": [1, 2, 3, 4],
    ...     "feature2": [0.5, 0.5, 0.5, 0.5],
    ...     "feature3": [5, 6, 7, 8],
    ...     "label": [0, 1, 0, 1]
    ... })
    >>> transformer = VarianceFilter(subset=['feature1', 'feature3'], min_std_dev=0.1)
    >>> _ = transformer.fit(X)
    >>> transformed_X = transformer.transform(X)
    >>> print(transformed_X)
    shape: (4, 4)
    ┌──────────┬──────────┬──────────┬───────┐
    │ feature1 ┆ feature2 ┆ feature3 ┆ label │
    │ ---      ┆ ---      ┆ ---      ┆ ---   │
    │ i64      ┆ f64      ┆ i64      ┆ i64   │
    ╞══════════╪══════════╪══════════╪═══════╡
    │ 1        ┆ 0.5      ┆ 5        ┆ 0     │
    │ 2        ┆ 0.5      ┆ 6        ┆ 1     │
    │ 3        ┆ 0.5      ┆ 7        ┆ 0     │
    │ 4        ┆ 0.5      ┆ 8        ┆ 1     │
    └──────────┴──────────┴──────────┴───────┘

    """

    subset: ColumnSelection | None = None
    min_std_dev: Annotated[float, Field(ge=0.0)]
    _to_drop: list[str] = PrivateAttr(default_factory=list)
    _column_mapping: dict[str, list[str]] = PrivateAttr(default_factory=dict)
    _std_devs: dict[str, float] = PrivateAttr(default_factory=dict)

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> "VarianceFilter":
        """Fit the transformer by identifying low-variance columns.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame with numeric columns.
        y : pl.Series, default=None
            Target series (not used, present for sklearn compatibility).

        Returns
        -------
        VarianceFilter
            The fitted transformer instance.
        """
        if not self._subset:
            self._subset = [
                col for col, dtype in X.schema.items() if dtype not in [pl.String, pl.Boolean]
            ]

        self._std_devs = X.select(self._subset).std().row(0, named=True)
        self._to_drop = [
            col
            for col, ratio in self._std_devs.items()
            if ratio is not None and ratio <= self.min_std_dev
        ]
        return self

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Transform the DataFrame by dropping low-variance columns.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame to transform.

        Returns
        -------
        pl.DataFrame
            DataFrame with low-variance columns removed.
        """
        if not self._to_drop:
            return X
        return X.drop(self._to_drop)
