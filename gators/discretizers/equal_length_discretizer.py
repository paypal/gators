# SPDX-License-Identifier: Apache-2.0
import numpy as np
import polars as pl

from ._base_discretizer import _BaseDiscretizer, deduplicate_bins, generate_labels


def compute_equal_length_bins(
    X: pl.DataFrame, num_bins: int, subset: list[str] | None = None
) -> dict[str, list[float]]:
    """
    Computes equal-length bins for discretization.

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
    >>> from gators.discretizers.equal_length_discretizer import compute_equal_length_bins
    >>> X = pl.DataFrame({
    ...     'A': [0.1, 0.2, 0.3, 0.4],
    ...     'B': [10, 20, 30, 40]
    ... })
    >>> bins = compute_equal_length_bins(X, num_bins=3)
    >>> {col: [round(edge, 6) for edge in edges] for col, edges in bins.items()}
    {'A': [0.2, 0.3], 'B': [20.0, 30.0]}
    """
    cols_to_process = subset if subset is not None else X.columns

    # Build all min/max expressions in a single pass - avoid list concatenation
    expressions = []
    for col_name in cols_to_process:
        expressions.append(pl.col(col_name).min().alias(f"{col_name}_min"))
        expressions.append(pl.col(col_name).max().alias(f"{col_name}_max"))

    # Single select operation to get all min/max values
    min_max = X.select(expressions).to_dict(as_series=False)

    # Compute bins using numpy's efficient linspace
    bins = {}
    for col in cols_to_process:
        col_min = min_max[f"{col}_min"][0]
        col_max = min_max[f"{col}_max"][0]
        bins[col] = np.linspace(col_min, col_max, num_bins + 1)[1:-1].tolist()

    return bins


class EqualLengthDiscretizer(_BaseDiscretizer):
    """
    Discretizes numerical variables using equal-length bins.

    Creates bins with equal width (range) by dividing the data range into
    num_bins intervals of equal length. Good for uniformly distributed data.

    Parameters
    ----------
    subset : list[str], default=None
        List of numeric column names to discretize. If None, all numeric columns are selected.
    num_bins : PositiveInt, default=5
        Number of equal-length bins to create.
    rounding : PositiveInt, default=3
        Decimal places to round bin edges for labels.
    inplace : bool, default=True
        If True, replace original columns with discretized values.
        If False, create new columns with suffix '__discretize_length'.
    drop_columns : bool, default=True
        If inplace=False, whether to drop the original columns after discretizing.
        Ignored when inplace=True.
    as_numerics : bool, default=False
        If True, create numeric labels (0, 1, 2, ...) instead of interval strings.

    Examples
    --------
    >>> from gators.discretizers import EqualLengthDiscretizer
    >>> import polars as pl
    >>> X = pl.DataFrame({
    ...     'A': [0.1, 0.2, 0.2, 0.4],
    ...     'B': [10, 20, 30, 40]
    ... })
    >>> discretizer = EqualLengthDiscretizer(num_bins=3, drop_columns=True, inplace=False)
    >>> discretizer.subset=['A', 'B']
    >>> _ = discretizer.fit(X)
    >>> transformed = discretizer.transform(X)
    >>> print(transformed)
    shape: (4, 2)
    ┌──────────────────────┬──────────────────────┐
    │ A__discretize_length ┆ B__discretize_length │
    │ ---                  ┆ ---                  │
    │ str                  ┆ str                  │
    ╞══════════════════════╪══════════════════════╡
    │ (-inf,0.2]           ┆ (-inf,20.0]          │
    │ (-inf,0.2]           ┆ (-inf,20.0]          │
    │ (-inf,0.2]           ┆ (20.0,30.0]          │
    │ (0.3,inf)            ┆ (30.0,inf)           │
    └──────────────────────┴──────────────────────┘

    >>> discretizer.drop_columns = False
    >>> transformed = discretizer.transform(X)
    >>> print(transformed)
    shape: (4, 4)
    ┌─────┬─────┬──────────────────────┬──────────────────────┐
    │ A   ┆ B   ┆ A__discretize_length ┆ B__discretize_length │
    │ --- ┆ --- ┆ ---                  ┆ ---                  │
    │ f64 ┆ i64 ┆ str                  ┆ str                  │
    ╞═════╪═════╪══════════════════════╪══════════════════════╡
    │ 0.1 ┆ 10  ┆ (-inf,0.2]           ┆ (-inf,20.0]          │
    │ 0.2 ┆ 20  ┆ (-inf,0.2]           ┆ (-inf,20.0]          │
    │ 0.2 ┆ 30  ┆ (-inf,0.2]           ┆ (20.0,30.0]          │
    │ 0.4 ┆ 40  ┆ (0.3,inf)            ┆ (30.0,inf)           │
    └─────┴─────┴──────────────────────┴──────────────────────┘

    >>> discretizer.subset = None
    >>> _ = discretizer.fit(X)
    >>> transformed = discretizer.transform(X)
    >>> print(transformed)
    shape: (4, 4)
    ┌─────┬─────┬──────────────────────┬──────────────────────┐
    │ A   ┆ B   ┆ A__discretize_length ┆ B__discretize_length │
    │ --- ┆ --- ┆ ---                  ┆ ---                  │
    │ f64 ┆ i64 ┆ str                  ┆ str                  │
    ╞═════╪═════╪══════════════════════╪══════════════════════╡
    │ 0.1 ┆ 10  ┆ (-inf,0.2]           ┆ (-inf,20.0]          │
    │ 0.2 ┆ 20  ┆ (-inf,0.2]           ┆ (-inf,20.0]          │
    │ 0.2 ┆ 30  ┆ (-inf,0.2]           ┆ (20.0,30.0]          │
    │ 0.4 ┆ 40  ┆ (0.3,inf)            ┆ (30.0,inf)           │
    └─────┴─────┴──────────────────────┴──────────────────────┘

    >>> discretizer.subset=['A']
    >>> _ = discretizer.fit(X)
    >>> transformed = discretizer.transform(X)
    >>> print(transformed)
    shape: (4, 3)
    ┌─────┬─────┬──────────────────────┐
    │ A   ┆ B   ┆ A__discretize_length │
    │ --- ┆ --- ┆ ---                  │
    │ f64 ┆ i64 ┆ str                  │
    ╞═════╪═════╪══════════════════════╡
    │ 0.1 ┆ 10  ┆ (-inf,0.2]           │
    │ 0.2 ┆ 20  ┆ (-inf,0.2]           │
    │ 0.2 ┆ 30  ┆ (-inf,0.2]           │
    │ 0.4 ┆ 40  ┆ (0.3,inf)            │
    └─────┴─────┴──────────────────────┘
    """

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> "EqualLengthDiscretizer":
        """Fit the discretizer by computing equal-length bin boundaries.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame with numeric columns.
        y : pl.Series, default=None
            Target series (not used, present for sklearn compatibility).

        Returns
        -------
        EqualLengthDiscretizer
            The fitted discretizer instance.
        """
        # Auto-detect numeric columns if not specified
        if not self._subset:
            self._subset = [
                col
                for col, dtype in zip(X.columns, X.dtypes, strict=False)
                if dtype in [pl.Float64, pl.Int64, pl.Float32, pl.Int32]
            ]

        # Compute bins - pass subset to avoid creating intermediate DataFrame
        self._bins = compute_equal_length_bins(X, self.num_bins, subset=self._subset)
        self._bins = deduplicate_bins(self._bins, self.rounding)

        # Generate labels
        self._labels = generate_labels(self._bins, self.rounding)

        # Convert to numeric labels if requested
        if self.as_numerics:
            self._labels = {
                col: [str(v) for v in range(len(vals))] for col, vals in self._labels.items()
            }

        # Set column mapping for non-inplace mode
        if not self.inplace:
            self._column_mapping = {col: [f"{col}__discretize_length"] for col in self._subset}

        self._finalize_fit(X)
        return self
