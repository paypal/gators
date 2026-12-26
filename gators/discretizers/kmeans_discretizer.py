# SPDX-License-Identifier: Apache-2.0
from typing import Any

import numpy as np
import polars as pl
from pydantic import PrivateAttr, field_validator

from ..transformer._weights import WEIGHT, weighted_rows
from ._base_discretizer import _BaseDiscretizer, deduplicate_bins, generate_labels

# k-means++ seeding runs on at most this many points; Lloyd's iterations use every point.
_SEEDING_SAMPLE_SIZE = 10_000
# Up to this many distinct values, the globally optimal clustering is computed exactly.
_MAX_DISTINCT_FOR_EXACT = 1024


def _optimal_kmeans_1d(values: np.ndarray, weights: np.ndarray, k: int) -> np.ndarray:
    """Globally optimal 1-D k-means of weighted distinct sorted values (dynamic program).

    ``best[j]`` holds the least inertia of ``values[:j + 1]`` split into the clusters so far;
    adding a cluster ``values[i:j + 1]`` costs ``cost[i, j]``. ``O(k m^2)`` for ``m`` values.
    """
    m = len(values)
    w = np.concatenate(([0.0], np.cumsum(weights)))
    s1 = np.concatenate(([0.0], np.cumsum(weights * values)))
    s2 = np.concatenate(([0.0], np.cumsum(weights * values**2)))
    i, j = np.triu_indices(m)
    cost = np.full((m, m), np.inf)
    span_w = w[j + 1] - w[i]
    span_s1 = s1[j + 1] - s1[i]
    cost[i, j] = np.maximum(s2[j + 1] - s2[i] - span_s1**2 / span_w, 0.0)

    best = cost[0].copy()
    starts = []  # starts[c][j]: first index of the last cluster in the best split of [0, j]
    for _ in range(1, k):
        # Last cluster starts at i >= 1, after the best split of values[:i].
        total = best[:-1, None] + cost[1:]
        arg = np.argmin(total, axis=0)
        starts.append(arg + 1)
        best = total[arg, np.arange(m)]

    # Walk the split back from the last value.
    bounds = [m]
    end = m - 1
    for arg in reversed(starts):
        start = int(arg[end])
        bounds.append(start)
        end = start - 1
    bounds.append(0)
    bounds = bounds[::-1]
    return np.array(
        [
            (s1[b] - s1[a]) / (w[b] - w[a])
            for a, b in zip(bounds[:-1], bounds[1:], strict=False)
            if b > a
        ]
    )


def _kmeans_plus_plus(x: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Pick ``k`` distinct seeds from ``x`` with k-means++ (D² weighting)."""
    seeds = [x[rng.integers(len(x))]]
    dist = (x - seeds[0]) ** 2
    for _ in range(1, k):
        total = dist.sum()
        if total <= 0:
            break
        seeds.append(x[rng.choice(len(x), p=dist / total)])
        dist = np.minimum(dist, (x - seeds[-1]) ** 2)
    return np.unique(seeds)


def kmeans_1d(
    x: np.ndarray,
    n_clusters: int,
    max_iter: int = 300,
    n_init: int = 10,
    random_state: int | None = None,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Cluster sorted 1-D data with Lloyd's algorithm and return the sorted centroids.

    In one dimension every cluster is a contiguous run of the sorted data, so with
    prefix sums an assignment step is ``n_clusters - 1`` binary searches and an update
    step is ``O(n_clusters)``: each iteration is ``O(n_clusters log n)`` instead of
    ``O(n_clusters n)``. Like ``sklearn.cluster.KMeans`` it runs ``n_init`` k-means++
    seedings and keeps the run with the lowest inertia, but each run iterates to an
    exact fixed point instead of stopping at a tolerance. With at most 1024 distinct
    values, the globally optimal clustering is computed exactly by dynamic programming
    instead.

    Parameters
    ----------
    x : np.ndarray
        Sorted Float64 values without NaN, with at least ``n_clusters`` distinct values.
    n_clusters : int
        Number of clusters.
    max_iter : int, default=300
        Maximum number of Lloyd iterations per run.
    n_init : int, default=10
        Number of k-means++ seedings.
    random_state : int, default=None
        Seed of the k-means++ seedings.

    Returns
    -------
    np.ndarray
        Sorted centroids of the non-empty clusters.

    Examples
    --------
    >>> import numpy as np
    >>> from gators.discretizers.kmeans_discretizer import kmeans_1d
    >>> x = np.array([1.0, 2.0, 3.0, 10.0, 11.0, 12.0])
    >>> kmeans_1d(x, n_clusters=2, random_state=0).tolist()
    [2.0, 11.0]
    """
    n = len(x)
    # cum_w[i]: total weight of the first i points.
    cum_w = (
        np.arange(n + 1, dtype=np.float64)
        if weights is None
        else np.concatenate(([0.0], np.cumsum(weights)))
    )
    is_new = np.concatenate(([True], np.diff(x) > 0))
    if np.count_nonzero(is_new) <= _MAX_DISTINCT_FOR_EXACT:
        first = np.flatnonzero(is_new)
        counts = np.diff(cum_w[np.concatenate((first, [n]))])
        shift = x[n // 2]
        return _optimal_kmeans_1d(x[first] - shift, counts, n_clusters) + shift
    rng = np.random.default_rng(random_state)
    # Center before the prefix sums to limit cancellation in the inertia.
    shift = x[n // 2]
    xc = x - shift
    wx = xc if weights is None else weights * xc
    s1 = np.concatenate(([0.0], np.cumsum(wx)))
    s2 = np.concatenate(([0.0], np.cumsum(wx * xc)))
    if weights is not None:
        sample = xc[rng.choice(n, _SEEDING_SAMPLE_SIZE, p=weights / weights.sum())]
    else:
        sample = xc if n <= _SEEDING_SAMPLE_SIZE else xc[rng.choice(n, _SEEDING_SAMPLE_SIZE)]

    best_centroids, best_inertia = np.empty(0), np.inf
    for _ in range(n_init):
        centroids = _kmeans_plus_plus(sample, n_clusters, rng)
        if len(centroids) < n_clusters:
            # The sample missed rare values: seed from the distinct values instead.
            distinct = xc[is_new]
            centroids = _kmeans_plus_plus(distinct, n_clusters, rng)
        cuts = None
        for _ in range(max_iter):
            # Each point joins its nearest centroid: split the sorted data at midpoints.
            new_cuts = np.searchsorted(xc, (centroids[:-1] + centroids[1:]) / 2, side="right")
            if cuts is not None and np.array_equal(new_cuts, cuts):
                break
            cuts = new_cuts
            bounds = np.concatenate(([0], cuts, [n]))
            counts = np.diff(cum_w[bounds])
            sums = np.diff(s1[bounds])
            # Means of consecutive runs stay sorted; an empty cluster keeps its centroid.
            centroids = np.where(counts > 0, sums / np.where(counts > 0, counts, 1.0), centroids)
        bounds = np.concatenate(
            ([0], np.searchsorted(xc, (centroids[:-1] + centroids[1:]) / 2, side="right"), [n])
        )
        counts = np.diff(cum_w[bounds])
        filled = counts > 0
        sums = np.diff(s1[bounds])[filled]
        inertia = float(np.sum(np.diff(s2[bounds])[filled] - sums**2 / counts[filled]))
        if inertia < best_inertia:
            best_centroids, best_inertia = centroids[filled], inertia
    return np.unique(best_centroids) + shift


class KMeansDiscretizer(_BaseDiscretizer):
    """
    Clustering-based discretizer using k-means to find natural data clusters.

    Uses k-means clustering to identify natural groupings in the data, creating
    bins based on cluster boundaries. This is more effective than equal-length
    binning for non-uniform distributions as it groups similar values together.

    Parameters
    ----------
    subset : list[str], default=None
        List of numeric column names to discretize. If None, all numeric columns are selected.
    num_bins : PositiveInt, default=5
        Number of clusters (bins) to create using k-means.
    rounding : PositiveInt, default=3
        Decimal places to round bin edges for labels.
    inplace : bool, default=True
        If True, replace original columns with discretized values.
        If False, create new columns with suffix '__dic_kmeans'.
    drop_columns : bool, default=True
        If inplace=False, whether to drop the original columns after discretizing.
        Ignored when inplace=True.
    as_numerics : bool, default=False
        If True, create numeric labels (0, 1, 2, ...) instead of interval strings.
    random_state : int, default=None
        Random state for reproducibility of k-means clustering.
    max_iter : int, default=300
        Maximum number of iterations for k-means algorithm.
    n_init : int, default=10
        Number of times k-means will be run with different centroid seeds.

    Examples
    --------
    **Example: Non-uniform distribution clustering**

    >>> from gators.discretizers import KMeansDiscretizer
    >>> import polars as pl
    >>> X = pl.DataFrame({
    ...     'price': [10, 12, 15, 18, 100, 105, 110, 500, 520, 550],
    ...     'quantity': [1, 2, 3, 4, 5, 10, 12, 15, 20, 25]
    ... })
    >>> discretizer = KMeansDiscretizer(
    ...     subset=['price', 'quantity'],
    ...     num_bins=3,
    ...     drop_columns=True,
    ...     inplace=False,
    ...     random_state=42
    ... )
    >>> _ = discretizer.fit(X)
    >>> transformed = discretizer.transform(X)
    >>> print(transformed)
    shape: (10, 2)
    ┌───────────────────┬──────────────────────┐
    │ price__dic_kmeans ┆ quantity__dic_kmeans │
    │ ---               ┆ ---                  │
    │ str               ┆ str                  │
    ╞═══════════════════╪══════════════════════╡
    │ (-inf,59.375]     ┆ (-inf,7.667]         │
    │ (-inf,59.375]     ┆ (-inf,7.667]         │
    │ (-inf,59.375]     ┆ (-inf,7.667]         │
    │ (-inf,59.375]     ┆ (-inf,7.667]         │
    │ (59.375,314.167]  ┆ (-inf,7.667]         │
    │ (59.375,314.167]  ┆ (7.667,17.417]       │
    │ (59.375,314.167]  ┆ (7.667,17.417]       │
    │ (314.167,inf)     ┆ (7.667,17.417]       │
    │ (314.167,inf)     ┆ (17.417,inf)         │
    │ (314.167,inf)     ┆ (17.417,inf)         │
    └───────────────────┴──────────────────────┘

    K-means groups similar values: [10-18], [100-110], [500-550].
    This is more meaningful than equal-length bins like [10-190], [190-370], [370-550].

    >>> discretizer.drop_columns = False
    >>> transformed = discretizer.transform(X)
    >>> print(transformed)
    shape: (10, 4)
    ┌───────┬──────────┬───────────────────┬──────────────────────┐
    │ price ┆ quantity ┆ price__dic_kmeans ┆ quantity__dic_kmeans │
    │ ---   ┆ ---      ┆ ---               ┆ ---                  │
    │ i64   ┆ i64      ┆ str               ┆ str                  │
    ╞═══════╪══════════╪═══════════════════╪══════════════════════╡
    │ 10    ┆ 1        ┆ (-inf,59.375]     ┆ (-inf,7.667]         │
    │ 12    ┆ 2        ┆ (-inf,59.375]     ┆ (-inf,7.667]         │
    │ 15    ┆ 3        ┆ (-inf,59.375]     ┆ (-inf,7.667]         │
    │ 18    ┆ 4        ┆ (-inf,59.375]     ┆ (-inf,7.667]         │
    │ 100   ┆ 5        ┆ (59.375,314.167]  ┆ (-inf,7.667]         │
    │ 105   ┆ 10       ┆ (59.375,314.167]  ┆ (7.667,17.417]       │
    │ 110   ┆ 12       ┆ (59.375,314.167]  ┆ (7.667,17.417]       │
    │ 500   ┆ 15       ┆ (314.167,inf)     ┆ (7.667,17.417]       │
    │ 520   ┆ 20       ┆ (314.167,inf)     ┆ (17.417,inf)         │
    │ 550   ┆ 25       ┆ (314.167,inf)     ┆ (17.417,inf)         │
    └───────┴──────────┴───────────────────┴──────────────────────┘
    """

    random_state: int | None = None
    max_iter: int = 300
    n_init: int = 10
    _centroids: dict[str, np.ndarray] = PrivateAttr(default_factory=dict)

    @field_validator("max_iter")
    def check_max_iter(cls, max_iter):
        if max_iter < 1:
            raise ValueError("max_iter must be at least 1")
        return max_iter

    @field_validator("n_init")
    def check_n_init(cls, n_init):
        if n_init < 1:
            raise ValueError("n_init must be at least 1")
        return n_init

    def fit(
        self, X: pl.DataFrame, y: pl.Series | None = None, sample_weight: Any = None
    ) -> "KMeansDiscretizer":
        """Fit the discretizer by learning cluster boundaries using k-means.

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
        KMeansDiscretizer
            The fitted discretizer instance.
        """
        weights = None
        if sample_weight is not None:
            X, y, weights = weighted_rows(X, y, sample_weight)
        # Auto-detect numeric columns if not specified
        if not self._subset:
            self._subset = [
                col
                for col, dtype in X.schema.items()
                if dtype in [pl.Float32, pl.Float64, pl.Int32, pl.Int64, pl.UInt32, pl.UInt64]
            ]

        # Sort every column once, in parallel. Nulls and NaNs are left out of the clustering
        # (they stay null after transform).
        self._bins = {}
        self._centroids = {}
        values = {col: pl.col(col).cast(pl.Float64).fill_nan(None) for col in self._subset}
        if weights is not None:
            X = X.with_columns(weights)
        sorted_cols = X.select(
            [expr.drop_nulls().sort().implode() for expr in values.values()]
            + [
                pl.col(WEIGHT)
                .sort_by(expr)
                .filter(expr.sort().is_not_null())
                .implode()
                .alias(f"{WEIGHT}{col}")
                for col, expr in values.items()
                if weights is not None
            ]
        )
        for col in self._subset:
            x = sorted_cols.get_column(col)[0].to_numpy()
            w = None if weights is None else sorted_cols[f"{WEIGHT}{col}"][0].to_numpy()
            n_unique = int(np.count_nonzero(np.diff(x))) + 1 if len(x) else 0

            # Ensure we don't request more clusters than unique values
            n_clusters = min(self.num_bins, n_unique)
            if n_clusters < 2:
                # Not enough unique values to create meaningful bins
                self._bins[col] = []
                self._centroids[col] = np.unique(x)
                continue

            centroids = kmeans_1d(
                x,
                n_clusters,
                max_iter=self.max_iter,
                n_init=self.n_init,
                random_state=self.random_state,
                weights=w,
            )
            self._centroids[col] = centroids
            # Bin boundaries sit at the midpoints between adjacent centroids
            self._bins[col] = ((centroids[:-1] + centroids[1:]) / 2).tolist()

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
            self._column_mapping = {col: [f"{col}__dic_kmeans"] for col in self._subset}

        self._finalize_fit(X)
        return self
