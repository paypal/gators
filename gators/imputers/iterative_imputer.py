# SPDX-License-Identifier: Apache-2.0
"""MICE-style iterative imputer for numeric columns."""

from __future__ import annotations

from typing import Any, ClassVar, Literal

import numpy as np
import polars as pl
from pydantic import PositiveInt, PrivateAttr

from ..transformer._base_transformer import ColumnSelection, _BaseTransformer
from ..transformer._weights import weighted_mean, weighted_quantiles, weighted_rows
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


# Above this condition number the normal equations lose too many digits; fall back to lstsq.
_MAX_GRAM_COND = 1e8


def _fit_linear(A: np.ndarray, j: int, w: np.ndarray | None = None) -> np.ndarray:
    """Least-squares fit of column ``j`` of ``A`` on its other columns plus an intercept.

    Returns ``[intercept, *coefs]`` with the coefficients in column order, ``j`` left out.
    The fit solves the small centered normal equations (``p x p``) instead of factorising
    the tall ``n x p`` matrix; an ill-conditioned system falls back to ``lstsq``, whose
    minimum-norm solution handles collinear columns.
    """
    feat = np.arange(A.shape[1]) != j
    mean = np.average(A, axis=0, weights=w)
    Ac = A - mean
    root = None if w is None else np.sqrt(w)[:, None]
    if root is not None:
        Ac *= root
    gram = Ac.T @ Ac
    g_ff = gram[np.ix_(feat, feat)]
    if np.linalg.cond(g_ff) < _MAX_GRAM_COND:
        w = np.linalg.solve(g_ff, gram[feat, j])
        return np.concatenate([[mean[j] - mean[feat] @ w], w])
    X_b = np.column_stack([np.ones(len(A)), A[:, feat]])
    target = A[:, j]
    if root is not None:
        X_b, target = X_b * root, target * root[:, 0]
    coefs, _, _, _ = np.linalg.lstsq(X_b, target, rcond=None)
    return coefs


def _predict(A: np.ndarray, j: int, coefs: np.ndarray) -> np.ndarray:
    """Predict column ``j`` of ``A`` from its other columns with ``[intercept, *coefs]``."""
    w = np.insert(coefs[1:], j, 0.0)
    return A @ w + coefs[0]


class IterativeImputer(_BaseTransformer):
    """Impute missing numeric values using a MICE-style iterative algorithm.

    For each numeric column that contains missing values, a linear regression
    model is fitted using all other numeric columns as predictors.  The
    algorithm repeats for ``max_iter`` rounds; on each round the imputed
    values from the previous round are used as predictors for the next,
    gradually refining the estimates.

    Algorithm (fit)
    ---------------
    1. Compute the initial fill statistic (mean or median) for every numeric
       column.
    2. Replace all ``null`` values in the training data with those initial
       statistics.
    3. For each of ``max_iter`` rounds, process every column in ``subset``
       (ascending order of null count): select rows where the column was
       *originally* non-null as the training set, fit OLS (centered normal
       equations, or ``numpy.linalg.lstsq`` when they are ill-conditioned)
       using all other numeric columns as features,
       then predict the imputed values and update those rows in the working
       copy of the data.
    4. Store the final regression coefficients.

    Algorithm (transform)
    ---------------------
    1. Initialize nulls with training statistics.
    2. For each of ``max_iter`` rounds apply the stored regression models to
       predict and update every null position.
    3. Return the DataFrame with imputed values.

    Parameters
    ----------
    max_iter : PositiveInt, default=10
        Number of full passes over the imputable columns.
    subset : list[str], polars selector or None, default=None
        Numeric columns to impute.  If ``None``, all numeric columns that
        contain at least one null in the training data are selected.
    initial_strategy : {'mean', 'median'}, default='mean'
        Statistic used to initialize missing values before the first pass.
    add_indicator : bool, default=False
        If ``True``, also add a ``{col}__is_null`` column per imputed column: 1.0 where
        the value was missing before the imputation, 0.0 elsewhere. NaN counts as missing.

    Attributes
    ----------
    statistics_ : dict[str, float]
        Per-column initialisation statistics (set after ``fit``).

    Examples
    --------
    >>> import polars as pl
    >>> from gators.imputers import IterativeImputer

    >>> X = pl.DataFrame({
    ...     "age":    [25.0, 30.0, None, 40.0, 35.0],
    ...     "salary": [50.0, None,  70.0, 80.0, 60.0],
    ...     "score":  [ 5.0,  8.0,   7.0, None,  6.0],
    ... })
    >>> imputer = IterativeImputer(max_iter=5)
    >>> imputer.fit(X)
    IterativeImputer(max_iter=5, subset=None, initial_strategy='mean', inplace=True, drop_columns=True, add_indicator=False)
    >>> imputer.transform(X)
    shape: (5, 3)
    ┌───────────┬──────────┬──────────┐
    │ age       ┆ salary   ┆ score    │
    │ ---       ┆ ---      ┆ ---      │
    │ f64       ┆ f64      ┆ f64      │
    ╞═══════════╪══════════╪══════════╡
    │ 25.0      ┆ 50.0     ┆ 5.0      │
    │ 30.0      ┆ 73.44006 ┆ 8.0      │
    │ 43.992828 ┆ 70.0     ┆ 7.0      │
    │ 40.0      ┆ 80.0     ┆ 8.514043 │
    │ 35.0      ┆ 60.0     ┆ 6.0      │
    └───────────┴──────────┴──────────┘
    """

    # transform runs the fitted regressions with numpy: a LazyFrame is collected first.
    _lazy_transform: ClassVar[bool] = False

    max_iter: PositiveInt = 10
    subset: ColumnSelection | None = None
    initial_strategy: Literal["mean", "median"] = "mean"
    inplace: bool = True
    drop_columns: bool = True
    add_indicator: bool = False

    _statistics: dict[str, float] = PrivateAttr(default_factory=dict)
    _coefs: dict[str, np.ndarray] = PrivateAttr(default_factory=dict)
    _feature_cols: list[str] = PrivateAttr(default_factory=list)
    _imputation_order: list[str] = PrivateAttr(default_factory=list)
    _feat_col_idx: dict[str, int] = PrivateAttr(default_factory=dict)
    _orig_dtypes: dict[str, Any] = PrivateAttr(default_factory=dict)
    _column_mapping: dict[str, list[str]] = PrivateAttr(default_factory=dict)

    @property
    def statistics_(self) -> dict[str, float]:
        """Per-column initialisation statistics (mean or median)."""
        return self._statistics

    def fit(
        self, X: pl.DataFrame, y: pl.Series | None = None, sample_weight: Any = None
    ) -> IterativeImputer:
        """Fit regression models for each imputable column.

        Parameters
        ----------
        X : pl.DataFrame
            Training DataFrame with numeric columns.
        y : pl.Series or None, default=None
            Ignored; present for sklearn compatibility.
        sample_weight : array-like of float, default=None
            One non-negative weight per row; a row of weight 0 is ignored. If None, every
            row counts equally.

        Returns
        -------
        IterativeImputer
            The fitted transformer instance.
        """
        # Feature pool: all numeric columns
        self._feature_cols = [
            col for col, dtype in zip(X.columns, X.dtypes, strict=False) if dtype in _NUMERIC_DTYPES
        ]
        self._feat_col_idx = {col: i for i, col in enumerate(self._feature_cols)}
        self._orig_dtypes = {col: X.schema[col] for col in self._feature_cols}

        # Determine which columns to impute
        if self._subset is None:
            impute_cols = [col for col in self._feature_cols if X[col].null_count() > 0]
        else:
            impute_cols = [col for col in self._subset if col in self._feat_col_idx]
        # Store resolved subset so transform can re-use it
        self._subset = impute_cols
        # Identity mapping: these imputers fill nulls in-place, no renaming.
        self._column_mapping = {col: [col] for col in self._subset}
        self._output_dtypes = {col: self._orig_dtypes[col] for col in self._subset}

        declare_indicators(self)

        if not self._feature_cols:
            return self

        # Compute initial fill statistics
        weights = None
        if sample_weight is not None:
            X, y, weights = weighted_rows(X, y, sample_weight)
        stats: Any
        if weights is not None:
            if self.initial_strategy == "mean":
                stats = (
                    X.with_columns(weights)
                    .select([weighted_mean(pl.col(c)).alias(c) for c in self._feature_cols])
                    .row(0)
                )
            else:
                stats = [
                    weighted_quantiles(X[c], weights, [0.5])[0] if X[c].count() else None
                    for c in self._feature_cols
                ]
        elif self.initial_strategy == "mean":
            stats = X.select([pl.col(c).mean() for c in self._feature_cols]).row(0)
        else:
            stats = X.select([pl.col(c).median() for c in self._feature_cols]).row(0)

        self._statistics = {
            col: float(stats[i] if stats[i] is not None else 0.0)
            for i, col in enumerate(self._feature_cols)
        }

        # Sort by ascending null count so simpler columns are imputed first
        null_counts = {col: X[col].null_count() for col in impute_cols}
        self._imputation_order = sorted(impute_cols, key=lambda c: null_counts[c])

        # Convert to numpy and track original null positions
        X_np = self._to_numpy(X)
        null_mask = np.isnan(X_np)  # (n_rows, n_feature_cols)

        # Initialise missing values
        for j, col in enumerate(self._feature_cols):
            X_np[null_mask[:, j], j] = self._statistics[col]

        w = None if weights is None else weights.to_numpy()
        # Row indices are fixed for the whole fit: gather them once per column.
        n_feat = len(self._feature_cols)
        train_idx = {
            c: np.flatnonzero(~null_mask[:, self._feat_col_idx[c]]) for c in self._imputation_order
        }
        pred_idx = {
            c: np.flatnonzero(null_mask[:, self._feat_col_idx[c]]) for c in self._imputation_order
        }

        # MICE iterations
        for _ in range(self.max_iter):
            for col in self._imputation_order:
                j = self._feat_col_idx[col]
                rows = train_idx[col]
                if n_feat > 1 and len(rows):
                    coefs = _fit_linear(X_np[rows], j, None if w is None else w[rows])
                    self._coefs[col] = coefs
                    # Update imputed values in working copy
                    if len(pred_idx[col]):
                        X_np[pred_idx[col], j] = _predict(X_np[pred_idx[col]], j, coefs)
                else:
                    # Fall back to global statistic
                    self._coefs[col] = np.array([self._statistics[col]])

        return self

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Impute missing values using the fitted regression models.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame; numeric columns may contain nulls.

        Returns
        -------
        pl.DataFrame
            DataFrame with imputed numeric columns.
        """
        if not self._feature_cols or not self._subset:
            return X

        X_np = self._to_numpy(X)
        null_mask = np.isnan(X_np)

        # Initialise with training statistics
        for j, col in enumerate(self._feature_cols):
            X_np[null_mask[:, j], j] = self._statistics[col]

        # Apply regression models iteratively
        pred_idx = {
            c: np.flatnonzero(null_mask[:, self._feat_col_idx[c]]) for c in self._imputation_order
        }
        for _ in range(self.max_iter):
            for col in self._imputation_order:
                rows = pred_idx[col]
                if col not in self._coefs or not len(rows):
                    continue
                j = self._feat_col_idx[col]
                coefs = self._coefs[col]
                if len(self._feature_cols) > 1 and len(coefs) > 1:
                    X_np[rows, j] = _predict(X_np[rows], j, coefs)
                else:
                    X_np[rows, j] = coefs[0]

        # Write imputed columns back in one pass — only columns that were in subset,
        # restoring each column's original dtype (regression predictions are float64).
        _int_dtypes = {
            pl.Int8,
            pl.Int16,
            pl.Int32,
            pl.Int64,
            pl.UInt8,
            pl.UInt16,
            pl.UInt32,
            pl.UInt64,
        }
        subset_set = set(self._subset if self._subset else [])
        updates: list[pl.Series] = []
        for j, col in enumerate(self._feature_cols):
            if col in subset_set and null_mask[:, j].any():
                orig_dtype = self._orig_dtypes.get(col, pl.Float64)
                values = X_np[:, j]
                if orig_dtype in _int_dtypes:
                    values = np.round(values)
                updates.append(pl.Series(col, values, dtype=pl.Float64).cast(orig_dtype))
        return X.with_columns([*updates, *indicator_exprs(self, X.schema)])

    # ------------------------------------------------------------------
    # Internal helper
    # ------------------------------------------------------------------

    def _to_numpy(self, X: pl.DataFrame) -> np.ndarray:
        """Extract ``_feature_cols`` from *X* as a float64 numpy array.

        Null values become ``NaN``.

        Parameters
        ----------
        X : pl.DataFrame
            Source DataFrame.

        Returns
        -------
        np.ndarray
            Shape ``(n_rows, n_feature_cols)``, dtype ``float64``.
        """
        return (
            X.select([pl.col(c).cast(pl.Float64) for c in self._feature_cols])
            .to_numpy(allow_copy=True)
            .astype(np.float64)
        )
