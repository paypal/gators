# SPDX-License-Identifier: Apache-2.0
import heapq
from typing import Any, cast

import numpy as np
import polars as pl
from pydantic import PositiveInt, field_validator

from ..transformer._weights import WEIGHT, weighted_rows
from ._base_discretizer import _BaseDiscretizer, deduplicate_bins, generate_labels

_MAX_BINS = 256
_EDGE_SAMPLE_SIZE = 200_000
_GRID_SIZE = 1 << 16
_MIN_GRID_SHARE = 0.75
_MAX_DIRECT_CLASSES = 1024


def best_first_splits(
    counts: np.ndarray,
    sums: np.ndarray,
    max_leaves: int,
    min_samples_leaf: int,
    rows: np.ndarray | None = None,
) -> list[int]:
    """Grow a best-first tree over the ordered bins of a feature histogram.

    The gain of a split is the decrease of the squared error summed over the target
    columns: with one-hot class columns this is the Gini decrease, and with one
    continuous column it is the variance decrease. This is the split criterion of
    histogram gradient boosting for its first tree, without the depth limit, so the
    tree has exactly ``max_leaves`` leaves unless no split with a positive gain
    respects ``min_samples_leaf``.

    Parameters
    ----------
    counts : np.ndarray
        Number of samples in each histogram bin, in ascending feature order.
    sums : np.ndarray
        Target sums of shape ``(len(counts), k)`` for each bin.
    max_leaves : int
        Maximum number of leaves, i.e. of discretized bins.
    min_samples_leaf : int
        Minimum number of samples in each leaf.

    Returns
    -------
    list[int]
        Sorted histogram bin indices ``j``: each split separates bins ``<= j``
        from bins ``> j``.

    Examples
    --------
    >>> import numpy as np
    >>> counts = np.ones(8)
    >>> sums = np.array([[0.0], [0.0], [0.0], [1.0], [1.0], [1.0], [5.0], [5.0]])
    >>> best_first_splits(counts, sums, max_leaves=3, min_samples_leaf=1)
    [2, 5]
    """
    if counts.size < 2 or max_leaves < 2:
        return []
    # Boundary b sits after the first b bins; prefix values at boundaries 0..len(counts).
    positions = np.concatenate(([0.0], np.cumsum(counts)))
    row_positions = positions if rows is None else np.concatenate(([0.0], np.cumsum(rows)))
    prefix = np.concatenate((np.zeros((1, sums.shape[1])), np.cumsum(sums, axis=0)))
    tolerance = 1e-12 * max(float(np.abs(prefix[-1]).sum()), 1.0)

    def best_split(lo: int, hi: int) -> tuple[float, int]:
        """Return the gain and boundary of the best split of boundaries [lo, hi]."""
        mid = np.arange(lo + 1, hi)
        n_left = positions[mid] - positions[lo]
        n_right = positions[hi] - positions[mid]
        valid = (row_positions[mid] - row_positions[lo] >= min_samples_leaf) & (
            row_positions[hi] - row_positions[mid] >= min_samples_leaf
        )
        if not valid.any():
            return 0.0, -1
        mid, n_left, n_right = mid[valid], n_left[valid], n_right[valid]
        s_left = prefix[mid] - prefix[lo]
        s_right = prefix[hi] - prefix[mid]
        s_all = prefix[hi] - prefix[lo]
        gain = (
            (s_left**2).sum(axis=1) / n_left
            + (s_right**2).sum(axis=1) / n_right
            - (s_all**2).sum() / (positions[hi] - positions[lo])
        )
        best = int(np.argmax(gain))
        return float(gain[best]), int(mid[best])

    heap: list[tuple[float, int, int, int]] = []

    def push(lo: int, hi: int) -> None:
        gain, split = best_split(lo, hi)
        if split >= 0 and gain > tolerance:
            heapq.heappush(heap, (-gain, lo, hi, split))

    push(0, counts.size)
    splits: list[int] = []
    while heap and len(splits) < max_leaves - 1:
        _, lo, hi, split = heapq.heappop(heap)
        splits.append(split - 1)
        push(lo, split)
        push(split, hi)
    return sorted(splits)


def _encode_target(y: pl.Series, task: str) -> tuple[pl.Series, int]:
    """Encode the target as a float for regression or as class codes otherwise.

    Integer and boolean targets with a small range are shifted by their minimum,
    which avoids a rank; unused codes in the range are harmless since empty classes
    add nothing to the gain.

    Parameters
    ----------
    y : pl.Series
        Target values.
    task : str
        ``"classification"`` or ``"regression"``.

    Returns
    -------
    tuple[pl.Series, int]
        The encoded target, with nulls for missing values, and the number of
        target columns of the histogram.
    """
    if task == "regression":
        return y.cast(pl.Float64).fill_nan(None), 1
    if y.dtype.is_integer() or y.dtype == pl.Boolean:
        codes = y.cast(pl.Int64)
        low, high = cast(int | None, codes.min()), cast(int | None, codes.max())
        if low is None or high is None:
            return codes, 1
        if high - low < _MAX_DIRECT_CLASSES:
            return codes - low, high - low + 1
    if y.dtype.is_float():
        y = y.fill_nan(None)
    codes = (y.rank("dense") - 1).cast(pl.Int64)
    return codes, max(int(codes.max() or 0) + 1, 1)  # type: ignore[arg-type]


class _Histogram:
    """Map a column to the bins of its histogram and its splits back to thresholds.

    Bin ``j`` of the ``n`` sorted points holds the values above point ``j - 1`` up
    to point ``j``, and bin ``n`` the values above the last point. When the points
    fall in distinct cells of a uniform grid, a lookup table over the grid gives the
    bin of each value with a subtraction, a multiplication and a gather instead of
    a binary search. The grid spans the column's range when that separates the
    points, which needs no clipping, and else the points' range with clipping;
    quantile bins then end at cell boundaries. When no grid separates the points,
    such as with heavy tails, a binary search gives the bins.

    Parameters
    ----------
    column : pl.Expr
        The column as Float64.
    points : np.ndarray
        Sorted points: the distinct values if ``exact``, otherwise quantiles.
    low, high : float or None
        Minimum and maximum of the column.
    exact : bool
        Whether the points are all the distinct values of the column.
    stride : int
        Step between the codes of consecutive bins: ``index`` gives ``bin * stride``
        so that a class code in ``[0, stride)`` can be added to it.
    """

    def __init__(
        self,
        column: pl.Expr,
        points: np.ndarray,
        low: float | None,
        high: float | None,
        exact: bool,
        stride: int,
    ) -> None:
        self._exact = exact
        # Codes stay below (_MAX_BINS + 1) * stride: 16 bits when they fit.
        wide = (_MAX_BINS + 1) * stride > 1 << 16
        self.dtype = pl.UInt32 if wide else pl.UInt16
        # An all-missing column has no points and no range; it never reaches the grids.
        low = np.nan if low is None else low
        high = np.nan if high is None else high
        # Value of each bin for the midpoints between exact bins; bin n is above.
        self._values = np.append(points, max(high, points[-1]) if points.size else [])
        if exact and points.size < 2:
            self.index, self.n_bins, self._cuts = pl.lit(0, dtype=self.dtype), 1, points
            return
        for start, stop, clip in ((low, high, False), (points[0], points[-1], True)):
            if not (np.isfinite(start) and np.isfinite(stop) and stop > start):
                continue
            # The last point falls in cell _GRID_SIZE - 2, leaving cell _GRID_SIZE - 1,
            # the largest UInt16, for the clipped values above it.
            scale = (_GRID_SIZE - 2) / (stop - start)
            cells = np.floor((points - start) * scale).astype(np.int64)
            if exact and not bool((np.diff(cells) > 0).all()):
                continue
            cells = np.unique(cells)
            if cells.size < _MIN_GRID_SHARE * points.size:
                continue
            # The bin of a cell is the number of point cells below it.
            sizes = np.diff(np.concatenate(([-1], cells, [_GRID_SIZE - 1])))
            table = np.repeat(np.arange(cells.size + 1) * stride, sizes)
            cell = (column - start) * scale
            if clip:
                cell = cell.clip(0, _GRID_SIZE - 1)
            # NaN and null map to a null cell, which the gather keeps null.
            self.index = pl.lit(pl.Series(table, dtype=self.dtype)).gather(
                cell.cast(pl.UInt16, strict=False)
            )
            self.n_bins = cells.size + 1
            self._cuts = start + (cells + 1) / scale
            return
        values = column.fill_nan(None)
        index = pl.lit(pl.Series(points)).search_sorted(values, side="left")
        self.index = pl.when(values.is_not_null()).then(index.cast(self.dtype) * stride)
        self.n_bins = points.size + 1
        self._cuts = points

    def thresholds(self, used: np.ndarray, splits: np.ndarray) -> np.ndarray:
        """Return the threshold of each split between the used bins ``<= j`` and ``> j``."""
        left = used[splits]
        if self._exact:
            # Between two distinct values the threshold is their midpoint.
            return (self._values[left] + self._values[used[splits + 1]]) / 2
        return self._cuts[left]


class TreeBasedDiscretizer(_BaseDiscretizer):
    """
    Supervised discretizer using decision tree splits for optimal bin boundaries.

    Finds bin boundaries that maximize information gain or reduce variance by
    using decision tree split points. This is particularly effective for tree-based
    models as bins align with natural decision boundaries in the data.

    Each column gets a best-first tree grown on a 256-bin histogram of the feature,
    the split search of histogram gradient boosting, without any external dependency.
    Rows where the feature or the target is missing are ignored.

    Parameters
    ----------
    subset : list[str], default=None
        List of numeric column names to discretize. If None, all numeric columns are selected.
    num_bins : PositiveInt, default=5
        Maximum number of bins to create. Actual number may be less if tree finds fewer
        optimal splits.
    rounding : PositiveInt, default=3
        Decimal places to round bin edges for labels.
    inplace : bool, default=True
        If True, replace original columns with discretized values.
        If False, create new columns with suffix '__dic_tree'.
    drop_columns : bool, default=True
        If inplace=False, whether to drop the original columns after discretizing.
        Ignored when inplace=True.
    as_numerics : bool, default=False
        If True, create numeric labels (0, 1, 2, ...) instead of interval strings.
    task : str, default='classification'
        Type of supervised learning task: 'classification' or 'regression'.
        Classification splits on the Gini impurity of all classes at once; regression
        splits on the variance of the target.
    min_samples_leaf : int, default=10
        Minimum number of samples required in each leaf node.
        Controls the granularity of binning (higher = fewer, coarser bins).
    random_state : int, default=None
        Kept for backward compatibility; the fit is deterministic and ignores it.

    Examples
    --------
    **Example 1: Classification task**

    >>> from gators.discretizers import TreeBasedDiscretizer
    >>> import polars as pl
    >>> X = pl.DataFrame({
    ...     'age': [25, 30, 35, 40, 45, 50, 55, 60, 65, 70],
    ...     'income': [30000, 35000, 40000, 50000, 55000, 60000, 70000, 75000, 80000, 90000],
    ...     'target': [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    ... })
    >>> discretizer = TreeBasedDiscretizer(
    ...     subset=['age', 'income'],
    ...     num_bins=3,
    ...     task='classification',
    ...     drop_columns=True,
    ...     inplace=False
    ... )
    >>> _ = discretizer.fit(X.drop('target'), X['target'])
    >>> transformed = discretizer.transform(X.drop('target'))
    >>> print(transformed)
    shape: (10, 2)
    ┌───────────────┬──────────────────┐
    │ age__dic_tree ┆ income__dic_tree │
    │ ---           ┆ ---              │
    │ str           ┆ str              │
    ╞═══════════════╪══════════════════╡
    │ (-inf,47.5]   ┆ (-inf,60000.0]   │
    │ (-inf,47.5]   ┆ (-inf,60000.0]   │
    │ (-inf,47.5]   ┆ (-inf,60000.0]   │
    │ (-inf,47.5]   ┆ (-inf,60000.0]   │
    │ (-inf,47.5]   ┆ (-inf,60000.0]   │
    │ (47.5,inf)    ┆ (-inf,60000.0]   │
    │ (47.5,inf)    ┆ (60000.0,inf)    │
    │ (47.5,inf)    ┆ (60000.0,inf)    │
    │ (47.5,inf)    ┆ (60000.0,inf)    │
    │ (47.5,inf)    ┆ (60000.0,inf)    │
    └───────────────┴──────────────────┘

    **Example 2: Regression task**

    >>> X_reg = pl.DataFrame({
    ...     'feature1': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
    ...     'target': [10, 15, 18, 25, 30, 35, 42, 50]
    ... })
    >>> discretizer_reg = TreeBasedDiscretizer(
    ...     subset=['feature1'],
    ...     num_bins=4,
    ...     task='regression'
    ... )
    >>> _ = discretizer_reg.fit(X_reg.drop('target'), X_reg['target'])
    >>> transformed = discretizer_reg.transform(X_reg.drop('target'))
    """

    task: str = "classification"
    min_samples_leaf: PositiveInt = 10
    random_state: int | None = None

    @field_validator("task")
    def check_task(cls, task):
        if task not in ["classification", "regression"]:
            raise ValueError("task must be 'classification' or 'regression'")
        return task

    @field_validator("min_samples_leaf")
    def check_min_samples_leaf(cls, min_samples_leaf):
        if min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be at least 1")
        return min_samples_leaf

    def fit(
        self, X: pl.DataFrame, y: pl.Series | None = None, sample_weight: Any = None
    ) -> "TreeBasedDiscretizer":
        """Fit the discretizer by learning optimal splits from decision tree.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame with numeric columns.
        y : pl.Series
            Target values (binary for classification, continuous for regression).
            Required for TreeBasedDiscretizer.
        sample_weight : array-like of float, default=None
            One non-negative weight per row; a row of weight 0 is ignored. If None, every
            row counts equally. ``min_samples_leaf`` always counts rows, not weights.

        Returns
        -------
        TreeBasedDiscretizer
            The fitted discretizer instance.

        Raises
        ------
        ValueError
            If y is None.
        """
        if y is None:
            raise ValueError(
                "TreeBasedDiscretizer requires a target variable 'y' for fitting. "
                "Please provide y when calling fit() or fit_transform(), e.g., "
                "discretizer.fit(X, y=y_train) or pipeline.fit_transform(X, y=y_train)"
            )

        if not isinstance(y, pl.Series):
            y = pl.Series("__target__", np.asarray(y))
        weights = None
        if sample_weight is not None:
            X, y, weights = weighted_rows(X, y, sample_weight)
        if not self._subset:
            self._subset = [
                col
                for col, dtype in X.schema.items()
                if dtype in [pl.Float32, pl.Float64, pl.Int32, pl.Int64, pl.UInt32, pl.UInt64]
            ]

        columns = self._subset
        target, n_targets = _encode_target(y, self.task)
        target_name = "__gators_target__"

        # Histogram points: the distinct values when there are at most 256 of them,
        # otherwise 255 quantiles, both read from a row sample as LightGBM does.
        values = {col: pl.col(col).cast(pl.Float64).fill_nan(None) for col in columns}
        step = max(X.height // _EDGE_SAMPLE_SIZE, 1)
        stats = X.select(
            [pl.col(col).cast(pl.Float64).min().alias(f"{col}__min") for col in columns]
            + [pl.col(col).cast(pl.Float64).max().alias(f"{col}__max") for col in columns]
            + [
                values[col].gather_every(step).drop_nulls().sort().implode().alias(col)
                for col in columns
            ]
        )
        bounds = stats.select(pl.exclude(columns)).row(0)
        n_cols = len(columns)
        histograms = {}
        for i, col in enumerate(columns):
            sample = stats.get_column(col)[0].to_numpy()
            last = np.flatnonzero(sample[1:] != sample[:-1])
            if last.size < _MAX_BINS:
                points, exact = np.append(sample[last], sample[-1:]), True
            else:
                # "lower" quantiles: each is a sample value.
                rank = (np.arange(1, _MAX_BINS) * (sample.size - 1)) // _MAX_BINS
                points, exact = np.unique(sample[rank]), False
            histograms[col] = _Histogram(
                pl.col(col).cast(pl.Float64),
                points,
                bounds[i],
                bounds[n_cols + i],
                exact,
                1 if self.task == "regression" else n_targets,
            )

        # Count each (bin, class) code, or each bin with its target sum, in one
        # parallel pass: one grouped query per column, collected together.
        if self.task != "regression" and histograms:
            # The class code is added to the bin code, so it takes the same type.
            target = target.cast(histograms[columns[0]].dtype)
        frame = X.lazy().with_columns(target.alias(target_name))
        target_col = pl.col(target_name)
        kept: list[str] = []
        size = pl.len()
        if weights is not None:
            frame = frame.with_columns(weights)
            kept, size = [WEIGHT], pl.col(WEIGHT).sum()
            if self.task == "regression":
                target_col = target_col * pl.col(WEIGHT)
        sizes = [size.alias("count"), pl.len().alias("rows")]
        if self.task == "regression":
            queries = [
                frame.select(histograms[col].index.alias("code"), target_col.alias("y"), *kept)
                .drop_nulls()
                .group_by("code")
                .agg(*sizes, pl.col("y").sum())
                for col in columns
            ]
        else:
            queries = [
                frame.select((histograms[col].index + target_col).alias("code"), *kept)
                .drop_nulls()
                .group_by("code")
                .agg(sizes)
                for col in columns
            ]
        grouped = pl.collect_all(queries)

        self._bins = {}
        for i, col in enumerate(columns):
            histogram = histograms[col]
            code = grouped[i].get_column("code").to_numpy()
            count = grouped[i].get_column("count").to_numpy()
            n_bins = histogram.n_bins
            if self.task == "regression":
                counts = np.bincount(code, weights=count, minlength=n_bins)
                sums = np.bincount(
                    code, weights=grouped[i].get_column("y").to_numpy(), minlength=n_bins
                )[:, None]
            else:
                sums = np.bincount(code, weights=count, minlength=n_bins * n_targets).reshape(
                    n_bins, -1
                )
                counts = sums.sum(axis=1)
                code = code // n_targets
            rows = np.bincount(
                code, weights=grouped[i].get_column("rows").to_numpy(), minlength=n_bins
            )
            used = np.flatnonzero(counts)
            splits = np.asarray(
                best_first_splits(
                    counts[used], sums[used], self.num_bins, self.min_samples_leaf, rows[used]
                ),
                dtype=int,
            )
            self._bins[col] = histogram.thresholds(used, splits).tolist()
            low, high = bounds[i], bounds[n_cols + i]
            if not splits.size and low is not None and low < high:
                # No useful split: keep the historical midpoint fallback.
                self._bins[col] = [(low + high) / 2]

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
            self._column_mapping = {col: [f"{col}__dic_tree"] for col in self._subset}

        self._finalize_fit(X, ranges=bounds)
        return self
