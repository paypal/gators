# SPDX-License-Identifier: Apache-2.0
from math import isnan
from typing import Any

import numpy as np
import polars as pl

from ..transformer._weights import weighted_quantiles, weighted_rows
from ._base_discretizer import _BaseDiscretizer, deduplicate_bins, generate_labels


def compute_equal_size_bins(
    X: pl.DataFrame,
    num_bins: int,
    subset: list[str] | None = None,
    weights: pl.Series | None = None,
) -> dict[str, list[float]]:
    """
    Discretizes numerical variables using an equal size bins.

    Parameters
    ----------
    X : pl.DataFrame
        Input DataFrame containing the data to discretize.
    num_bins : int
        Number of bins to divide each numeric column into.
    subset : list[str], default=None
        List of column names to compute bins for. If None, uses all columns in X.

    Returns
    -------
    dict[str, list[float]]
        Dictionary where keys are column names and values are lists of bin edges.

    Examples
    --------
    >>> import polars as pl
    >>> from gators.discretizers.equal_size_discretizer import compute_equal_size_bins
    >>> X = pl.DataFrame({
    ...     'A': [0.1, 0.2, 0.3, 0.4],
    ...     'B': [10, 20, 30, 40]
    ... })
    >>> bins = compute_equal_size_bins(X, num_bins=3)
    >>> print(bins)
    {'A': [0.2, 0.3], 'B': [20.0, 30.0]}
    """
    cols_to_process = subset if subset is not None else X.columns
    percentiles = np.linspace(0, 1, num_bins + 1)[1:-1].tolist()
    if not percentiles or not cols_to_process:
        return {col: [] for col in cols_to_process}

    # One list-valued quantile per column: polars sorts each column once (in parallel)
    # instead of once per percentile.
    row: Any
    if weights is None:
        row = X.select([pl.col(c).quantile(percentiles) for c in cols_to_process]).row(0)
    else:
        row = [weighted_quantiles(X[c], weights, percentiles).tolist() for c in cols_to_process]

    # Drop NaN/None values and keep the unique edges in ascending order
    return {
        col: sorted({b for b in values if b is not None and not isnan(b)})
        for col, values in zip(cols_to_process, row, strict=True)
    }


class EqualSizeDiscretizer(_BaseDiscretizer):
    """
    Equal-size discretizer.

    Parameters
    ----------
    subset : list[str], default=None
        List of column names to discretize. If None, all numeric columns are used.
    num_bins : PositiveInt, default=5
        Number of bins to divide each numeric column into.
    rounding : PositiveInt, default=3
        Decimal places to round bin edges for labels.
    drop_columns : bool, default=True
        If True, drops original columns after discretizing.

    Examples
    --------
    >>> from gators.discretizers import EqualSizeDiscretizer
    >>> import polars as pl
    >>> X = pl.DataFrame({
    ...     'A': [0.1, 0.2, 0.2, 0.4],
    ...     'B': [10, 20, 30, 40]
    ... })
    >>> discretizer = EqualSizeDiscretizer(num_bins=3, drop_columns=True, inplace=False)
    >>> discretizer.subset=['A', 'B']
    >>> _ = discretizer.fit(X)
    >>> transformed = discretizer.transform(X)
    >>> print(transformed)
    shape: (4, 2)
    ┌────────────────────┬────────────────────┐
    │ A__discretize_size ┆ B__discretize_size │
    │ ---                ┆ ---                │
    │ str                ┆ str                │
    ╞════════════════════╪════════════════════╡
    │ (-inf,0.2]         ┆ (-inf,20.0]        │
    │ (-inf,0.2]         ┆ (-inf,20.0]        │
    │ (-inf,0.2]         ┆ (20.0,30.0]        │
    │ (0.2,inf)          ┆ (30.0,inf)         │
    └────────────────────┴────────────────────┘

    >>> discretizer.drop_columns = False
    >>> transformed = discretizer.transform(X)
    >>> print(transformed)
    shape: (4, 4)
    ┌─────┬─────┬────────────────────┬────────────────────┐
    │ A   ┆ B   ┆ A__discretize_size ┆ B__discretize_size │
    │ --- ┆ --- ┆ ---                ┆ ---                │
    │ f64 ┆ i64 ┆ str                ┆ str                │
    ╞═════╪═════╪════════════════════╪════════════════════╡
    │ 0.1 ┆ 10  ┆ (-inf,0.2]         ┆ (-inf,20.0]        │
    │ 0.2 ┆ 20  ┆ (-inf,0.2]         ┆ (-inf,20.0]        │
    │ 0.2 ┆ 30  ┆ (-inf,0.2]         ┆ (20.0,30.0]        │
    │ 0.4 ┆ 40  ┆ (0.2,inf)          ┆ (30.0,inf)         │
    └─────┴─────┴────────────────────┴────────────────────┘

    >>> discretizer.subset = None
    >>> _ = discretizer.fit(X)
    >>> transformed = discretizer.transform(X)
    >>> print(transformed)
    shape: (4, 4)
    ┌─────┬─────┬────────────────────┬────────────────────┐
    │ A   ┆ B   ┆ A__discretize_size ┆ B__discretize_size │
    │ --- ┆ --- ┆ ---                ┆ ---                │
    │ f64 ┆ i64 ┆ str                ┆ str                │
    ╞═════╪═════╪════════════════════╪════════════════════╡
    │ 0.1 ┆ 10  ┆ (-inf,0.2]         ┆ (-inf,20.0]        │
    │ 0.2 ┆ 20  ┆ (-inf,0.2]         ┆ (-inf,20.0]        │
    │ 0.2 ┆ 30  ┆ (-inf,0.2]         ┆ (20.0,30.0]        │
    │ 0.4 ┆ 40  ┆ (0.2,inf)          ┆ (30.0,inf)         │
    └─────┴─────┴────────────────────┴────────────────────┘

    >>> discretizer.subset=['A']
    >>> _ = discretizer.fit(X)
    >>> transformed = discretizer.transform(X)
    >>> print(transformed)
    shape: (4, 3)
    ┌─────┬─────┬────────────────────┐
    │ A   ┆ B   ┆ A__discretize_size │
    │ --- ┆ --- ┆ ---                │
    │ f64 ┆ i64 ┆ str                │
    ╞═════╪═════╪════════════════════╡
    │ 0.1 ┆ 10  ┆ (-inf,0.2]         │
    │ 0.2 ┆ 20  ┆ (-inf,0.2]         │
    │ 0.2 ┆ 30  ┆ (-inf,0.2]         │
    │ 0.4 ┆ 40  ┆ (0.2,inf)          │
    └─────┴─────┴────────────────────┘
    """

    def fit(
        self, X: pl.DataFrame, y: pl.Series | None = None, sample_weight: Any = None
    ) -> "EqualSizeDiscretizer":
        """Fit the discretizer by computing equal-size (quantile-based) bin boundaries.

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
        EqualSizeDiscretizer
            The fitted discretizer instance.
        """
        weights = None
        if sample_weight is not None:
            X, y, weights = weighted_rows(X, y, sample_weight)
        # Auto-detect numeric columns if not specified
        if not self._subset:
            self._subset = [
                col
                for col, dtype in zip(X.columns, X.dtypes, strict=False)
                if dtype in [pl.Float64, pl.Int64, pl.Float32, pl.Int32]
            ]

        # Compute bins - pass subset to avoid creating intermediate DataFrame
        self._bins = compute_equal_size_bins(X, self.num_bins, self._subset, weights)
        self._bins = deduplicate_bins(self._bins, self.rounding)

        # Generate labels with proper rounding
        self._labels = generate_labels(self._bins, self.rounding)

        # Convert to numeric labels if requested
        if self.as_numerics:
            self._labels = {
                col: [str(v) for v in range(len(vals))] for col, vals in self._labels.items()
            }

        # Set column mapping for non-inplace mode
        if not self.inplace:
            self._column_mapping = {col: [f"{col}__discretize_size"] for col in self._subset}

        self._finalize_fit(X)
        return self
