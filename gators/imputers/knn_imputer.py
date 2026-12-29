# SPDX-License-Identifier: Apache-2.0
from typing import ClassVar, Literal

import numpy as np
import polars as pl
from pydantic import PositiveInt, PrivateAttr
from scipy.spatial import cKDTree

from ..transformer._base_transformer import ColumnSelection, _BaseTransformer
from ._indicator import declare_indicators, indicator_exprs

_NUMERIC_DTYPES = frozenset(
    {
        pl.Int8,
        pl.Int16,
        pl.Int32,
        pl.Int64,
        pl.UInt8,
        pl.UInt16,
        pl.UInt32,
        pl.UInt64,
        pl.Float32,
        pl.Float64,
    }
)

_INT_DTYPES = frozenset(
    {pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64}
)


class KNNImputer(_BaseTransformer):
    """Impute missing values using K-Nearest Neighbors.

    For each row with missing values, finds the ``n_neighbors`` closest rows in
    the training set (using Euclidean distance over the non-null numeric
    columns) and fills the missing values with the mean (``weights='uniform'``)
    or inverse-distance-weighted mean (``weights='distance'``) of those
    neighbors' values.

    1. **Fit**: retain all training rows that are complete (no null or NaN) in
       both ``subset`` and the feature columns; store them in ``_train_df_`` as
       the reference pool.  Compute per-column medians as a global fallback.
    2. **Transform**: rows with no nulls in ``subset`` pass through unchanged.
       Every other row is compared with the pool on the feature columns *it*
       has (a null or NaN feature is skipped), with the distance
       ``sqrt(sum of squared differences / n_available_features)``.  Rows
       sharing the same available features share one KD-tree over the pool, so
       the search costs ``O(n_rows * log(n_pool))`` rather than a full
       cross-join.  A row with no available feature gets the global median.
       This matches the ONNX export of the imputer.

    .. note::
        KNN distance is scale-sensitive.  Consider adding a
        :class:`~gators.scalers.StandardScaler` (or similar) before this
        imputer when columns have very different magnitudes.

    Parameters
    ----------
    n_neighbors : int, default=5
        Number of nearest neighbors to use for imputation.
    subset : list[str], polars selector or None, default=None
        Numeric columns to impute.  If ``None``, all numeric columns that
        contain at least one null in the training data are selected
        automatically.
    weights : {'uniform', 'distance'}, default='uniform'
        Weight function applied when aggregating neighbor values.

        - ``'uniform'``: all neighbors contribute equally (plain mean).
        - ``'distance'``: neighbors are weighted by ``1 / (d + ε)`` so that
          closer neighbors have a stronger influence.
    add_indicator : bool, default=False
        If ``True``, also add a ``{col}__is_null`` column per imputed column: 1.0 where
        the value was missing before the imputation, 0.0 elsewhere. NaN counts as missing.

    Attributes
    ----------
    _train_df_ : pl.DataFrame
        Complete training rows used as the KNN reference pool.
    _global_stats_ : dict[str, float]
        Per-column median fallback values, used when no feature columns are
        available to compute distances.
    _feature_cols_ : list[str]
        Numeric columns (not in ``subset``) used to compute pairwise distances.

    Examples
    --------
    >>> import polars as pl
    >>> from gators.imputers import KNNImputer

    >>> X = pl.DataFrame({
    ...     "age":    [25.0, 30.0, 35.0, 40.0, None],
    ...     "salary": [50.0, 60.0, 70.0, 80.0, 75.0],
    ... })
    >>> imputer = KNNImputer(n_neighbors=2, subset=["age"])
    >>> imputer.fit(X)
    KNNImputer(n_neighbors=2, subset=['age'], weights='uniform', inplace=True, drop_columns=True, add_indicator=False)
    >>> imputer.transform(X)
    shape: (5, 2)
    ┌──────┬────────┐
    │ age  ┆ salary │
    │ ---  ┆ ---    │
    │ f64  ┆ f64    │
    ╞══════╪════════╡
    │ 25.0 ┆ 50.0   │
    │ 30.0 ┆ 60.0   │
    │ 35.0 ┆ 70.0   │
    │ 40.0 ┆ 80.0   │
    │ 37.5 ┆ 75.0   │
    └──────┴────────┘
    """

    # transform searches the fitted rows with numpy: a LazyFrame is collected first.
    _lazy_transform: ClassVar[bool] = False

    n_neighbors: PositiveInt = 5
    subset: ColumnSelection | None = None
    weights: Literal["uniform", "distance"] = "uniform"
    inplace: bool = True
    drop_columns: bool = True
    add_indicator: bool = False

    _train_df_: pl.DataFrame = PrivateAttr(default_factory=pl.DataFrame)
    _global_stats_: dict[str, float] = PrivateAttr(default_factory=dict)
    _feature_cols_: list[str] = PrivateAttr(default_factory=list)
    _orig_dtypes_: dict = PrivateAttr(default_factory=dict)
    _column_mapping: dict[str, list[str]] = PrivateAttr(default_factory=dict)

    def _round_if_int(self, val: float, col: str) -> float:
        """Round to the nearest integer when ``col``'s original dtype is an integer type."""
        return round(val) if self._orig_dtypes_.get(col) in _INT_DTYPES else val

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> "KNNImputer":
        """Fit by storing the complete training rows as the KNN reference pool.

        Parameters
        ----------
        X : pl.DataFrame
            Training DataFrame with numeric columns.
        y : pl.Series or None, default=None
            Ignored. Present for sklearn API compatibility.

        Returns
        -------
        KNNImputer
            The fitted transformer instance.
        """
        dtype_map = dict(zip(X.columns, X.dtypes, strict=False))

        if not self._subset:
            self._subset = [
                col
                for col in X.columns
                if dtype_map[col] in _NUMERIC_DTYPES and X[col].null_count() > 0
            ]

        self._feature_cols_ = [
            col
            for col in X.columns
            if col not in self._subset and dtype_map[col] in _NUMERIC_DTYPES
        ]

        # Reference pool: rows with no nulls in either subset or feature cols
        all_cols = self._feature_cols_ + self._subset
        complete_mask = pl.all_horizontal(
            [
                pl.col(c).is_not_null() & ~pl.col(c).is_nan()
                if dtype_map[c].is_float()
                else pl.col(c).is_not_null()
                for c in all_cols
            ]
        )
        self._train_df_ = X.filter(complete_mask).select(all_cols)

        # Global median fallback (used when no feature cols are available)
        source = self._train_df_ if len(self._train_df_) > 0 else X
        # With no column to impute (subset=None on a frame without nulls) there is no
        # statistic to compute, and select([]) has no row to read.
        stats = (
            source.select([pl.col(c).median() for c in self._subset]).row(0) if self._subset else ()
        )
        self._orig_dtypes_ = {col: dtype_map[col] for col in self._subset}
        # Identity mapping: this imputer fills nulls in-place, no renaming.
        self._column_mapping = {col: [col] for col in self._subset}
        self._output_dtypes = {col: self._orig_dtypes_[col] for col in self._subset}
        self._global_stats_ = {
            col: (self._round_if_int(val if val is not None else 0.0, col))
            for col, val in zip(self._subset, stats, strict=False)
        }

        declare_indicators(self)
        return self

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Impute missing values in ``subset`` columns using KNN.

        Parameters
        ----------
        X : pl.DataFrame
            DataFrame to transform. May contain nulls in ``subset`` columns.

        Returns
        -------
        pl.DataFrame
            DataFrame with nulls in ``subset`` columns filled.
        """
        if not self._subset:
            return X  # pragma: no cover

        null_mask = X.select([pl.col(c).is_null() for c in self._subset]).to_numpy()
        query_rows = np.flatnonzero(null_mask.any(axis=1))
        indicators = indicator_exprs(self, X.schema)
        if len(query_rows) == 0:
            return X.with_columns(indicators)

        n = X.height
        # Global-median estimate for every query row; KNN overwrites the rows that have at
        # least one feature to measure a distance on.
        estimates = np.tile(
            np.array([self._global_stats_[c] for c in self._subset], dtype=np.float64),
            (len(query_rows), 1),
        )
        if self._feature_cols_ and len(self._train_df_) > 0:
            feats = (
                X.select([pl.col(c).cast(pl.Float64).fill_nan(None) for c in self._feature_cols_])
                .to_numpy()[query_rows]
                .astype(np.float64, copy=False)
            )
            self._knn_estimates(feats, estimates)

        fills = []
        for j, col in enumerate(self._subset):
            values = np.full(n, np.nan)
            values[query_rows] = estimates[:, j]
            dtype = self._orig_dtypes_[col]
            if dtype in _INT_DTYPES:
                values = np.round(values)
            fill = pl.Series(values).fill_nan(None).cast(dtype)
            fills.append(pl.col(col).fill_null(fill))
        return X.with_columns(fills + indicators)

    def _knn_estimates(self, feats: np.ndarray, estimates: np.ndarray) -> None:
        """Overwrite ``estimates`` with the KNN estimate of every row that has a feature.

        Each row is compared with the reference pool on the features it has (NaN marks a
        missing one), with the distance ``sqrt(sum of squared differences / n_available)``.
        Rows sharing the same available features share one KD-tree over the pool.
        """
        pool = self._train_df_
        pool_feats = pool.select(self._feature_cols_).cast(pl.Float64).to_numpy()
        pool_vals = pool.select(self._subset).cast(pl.Float64).to_numpy()
        k = min(self.n_neighbors, len(pool))

        avail = ~np.isnan(feats)
        patterns, inverse = np.unique(avail, axis=0, return_inverse=True)
        inverse = inverse.ravel()
        for p, pattern in enumerate(patterns):
            if not pattern.any():
                continue  # no feature to measure a distance: keep the global median
            rows = np.flatnonzero(inverse == p)
            tree = cKDTree(pool_feats[:, pattern])
            dist, idx = tree.query(feats[np.ix_(rows, pattern)], k=k, workers=-1)
            dist = dist.reshape(len(rows), k) / np.sqrt(pattern.sum())
            neighbors = pool_vals[idx.reshape(len(rows), k)]  # (rows, k, n_subset)
            if self.weights == "uniform":
                estimates[rows] = neighbors.mean(axis=1)
            else:
                w = 1.0 / (dist + 1e-10)
                estimates[rows] = np.einsum("rk,rkc->rc", w, neighbors) / w.sum(axis=1)[:, None]
