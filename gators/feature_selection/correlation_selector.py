# SPDX-License-Identifier: Apache-2.0
from typing import Any

import numpy as np
import polars as pl
from pydantic import field_validator

from ..transformer._weights import weighted_rows
from ._base_selector import _BaseSelector


def _pairwise_corr(X: pl.DataFrame, weights: pl.Series | None = None) -> np.ndarray:
    """Pearson correlation matrix of the Float64 columns of ``X``, like ``pl.corr``.

    Each pair uses the rows where both columns are non-null; a NaN value or a
    constant column gives a NaN correlation. Computed with matrix products
    instead of one ``pl.corr`` expression per pair: one product for the
    null-free columns, and masked products only for the rows and columns of
    the columns that hold nulls.
    """
    arr = X.to_numpy()  # nulls become NaN
    null_cols = [k for k, n in enumerate(X.null_count().row(0)) if n]
    w = None if weights is None else weights.to_numpy()[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = arr.mean(axis=0) if w is None else (arr * w).sum(axis=0) / w.sum()
        centred = arr - mean  # NaN for columns with nulls; recomputed below
        if w is not None:
            centred *= np.sqrt(w)
        norm = np.sqrt(np.einsum("ij,ij->j", centred, centred))
        corr = (centred.T @ centred) / np.outer(norm, norm)
        if null_cols:
            corr[null_cols, :] = _masked_corr(X, arr, null_cols, w)
            corr[:, null_cols] = corr[null_cols, :].T
    return np.clip(corr, -1.0, 1.0)


def _masked_corr(
    X: pl.DataFrame, arr: np.ndarray, rows: list[int], w: np.ndarray | None = None
) -> np.ndarray:
    """Pairwise-complete correlations of the columns ``rows`` with every column of ``arr``."""
    nan_counts = X.select(pl.all().is_nan().sum()).row(0)
    nan_cols = [k for k, n in enumerate(nan_counts) if n]
    # Only the columns with nulls or NaN need masks; the others are all valid.
    special = sorted(set(rows) | set(nan_cols))
    valid_s = ~X.select(pl.nth(special).is_null()).to_numpy()
    finite_s = valid_s & ~np.isnan(arr[:, special])
    # Shift by each column's mean (does not change the correlation) for accuracy.
    mean = arr.mean(axis=0)
    mean[special] = np.where(finite_s, arr[:, special], 0.0).sum(axis=0) / np.maximum(
        finite_s.sum(axis=0), 1
    )
    c_all = arr - mean
    c_all[:, special] = np.where(finite_s, c_all[:, special], 0.0)
    m_all = np.ones_like(arr)
    m_all[:, special] = valid_s
    c_row, m_row = c_all[:, rows], m_all[:, rows]
    wc, wm = (c_all, m_all) if w is None else (c_all * w, m_all * w)
    count = m_row.T @ wm  # [i, j]: rows where both i and j are non-null
    sum_i = c_row.T @ wm  # sum of x_i on those rows
    sum_j = m_row.T @ wc  # sum of x_j on those rows
    sum_ii = (c_row * c_row).T @ wm
    sum_jj = m_row.T @ (wc * c_all)
    cov = c_row.T @ wc - sum_i * sum_j / count
    corr = cov / np.sqrt((sum_ii - sum_i**2 / count) * (sum_jj - sum_j**2 / count))
    if nan_cols:
        # A NaN on a row where the other column is non-null makes the pair NaN.
        pos = {c: k for k, c in enumerate(special)}
        nan_f = np.column_stack(
            [valid_s[:, pos[c]] & ~finite_s[:, pos[c]] for c in nan_cols]
        ).astype(np.float64)
        hit = np.zeros(corr.shape, dtype=bool)
        hit[:, nan_cols] = (m_row.T @ nan_f) > 0  # x_j NaN where x_i is non-null
        own = [(i, nan_cols.index(r)) for i, r in enumerate(rows) if r in pos and r in nan_cols]
        if own:
            idx, cols = zip(*own, strict=True)
            own_rows = list(idx)
            own_nan = (nan_f[:, list(cols)].T @ m_all) > 0  # x_i NaN where x_j non-null
            hit[own_rows] = hit[own_rows] | own_nan
        corr[hit] = np.nan
    return corr


class CorrelationSelector(_BaseSelector):
    """Drop redundant features by removing highly correlated ones, keeping the most important.

    For every pair of numeric features (restricted to those present in
    ``importance``) whose Pearson correlation exceeds ``max_corr``, the
    feature with the lower importance score is discarded.  The greedy pass
    iterates over pairs in column order: once a feature is marked for
    removal it is skipped for all subsequent comparisons.

    Only numeric columns (non-String, non-Boolean, non-Categorical, non-Enum)
    that appear in ``importance`` are candidates for removal.  All other
    columns are kept untouched.

    Parameters
    ----------
    importance : dict[str, float]
        Mapping of feature name to importance score.  Only columns listed
        here are considered for correlation filtering; all other columns are
        passed through unchanged.
    max_corr : float, default=0.95
        Correlation threshold above which a pair is considered redundant.
        Must be in the range ``(0, 1]``.
    use_abs : bool, default=True
        When ``True`` the absolute value of the correlation is compared
        against ``max_corr``, so strong negative correlations (e.g. −0.97)
        are treated the same as strong positive ones.  When ``False`` only
        correlations that are strictly greater than ``max_corr`` (positive)
        trigger removal.

    Attributes
    ----------
    selected_features_ : list[str]
        Column names that survive the filter (set after ``fit``).
    columns_to_drop_ : list[str]
        Column names removed because a more important correlated feature
        exists (set after ``fit``).

    Examples
    --------
    >>> import polars as pl
    >>> from gators.feature_selection import CorrelationSelector

    >>> X = pl.DataFrame({
    ...     "a": [1.0, 2.0, 3.0, 4.0, 5.0],
    ...     "b": [1.1, 2.0, 3.2, 3.9, 5.1],   # nearly identical to "a" (corr 0.997)
    ...     "c": [5.0, 3.0, 1.0, 4.0, 2.0],   # independent
    ... })
    >>> importance = {"a": 0.9, "b": 0.4, "c": 0.7}

    **Example 1: Default threshold (0.95)**

    >>> selector = CorrelationSelector(importance=importance)
    >>> selector.fit(X)
    CorrelationSelector(importance={'a': 0.9, 'b': 0.4, 'c': 0.7}, max_corr=0.95, use_abs=True)
    >>> selector.columns_to_drop_
    ['b']
    >>> selector.transform(X).columns
    ['a', 'c']

    **Example 2: A higher threshold (0.999) keeps both correlated features**

    >>> selector2 = CorrelationSelector(importance=importance, max_corr=0.999)
    >>> selector2.fit(X)
    CorrelationSelector(importance={'a': 0.9, 'b': 0.4, 'c': 0.7}, max_corr=0.999, use_abs=True)
    >>> selector2.columns_to_drop_
    []

    **Example 3: use_abs=False ignores negative correlations**

    >>> X_neg = pl.DataFrame({
    ...     "a": [1.0, 2.0, 3.0, 4.0, 5.0],
    ...     "b": [-1.0, -2.0, -3.0, -4.0, -5.0],  # perfectly negatively correlated
    ...     "c": [5.0, 3.0, 1.0, 4.0, 2.0],
    ... })
    >>> importance_neg = {"a": 0.9, "b": 0.4, "c": 0.7}
    >>> selector3 = CorrelationSelector(importance=importance_neg, max_corr=0.95, use_abs=False)
    >>> selector3.fit(X_neg)
    CorrelationSelector(importance={'a': 0.9, 'b': 0.4, 'c': 0.7}, max_corr=0.95, use_abs=False)
    >>> selector3.columns_to_drop_   # negative corr not filtered when use_abs=False
    []
    """

    importance: dict[str, float]
    max_corr: float = 0.95
    use_abs: bool = True

    @field_validator("max_corr")
    @classmethod
    def check_max_corr(cls, max_corr: float) -> float:
        if not (0 < max_corr <= 1):
            raise ValueError(f"max_corr must be in (0, 1], got {max_corr}")
        return max_corr

    def fit(
        self, X: pl.DataFrame, y: pl.Series | None = None, sample_weight: Any = None
    ) -> "CorrelationSelector":
        """Compute pairwise Pearson correlations and record which columns to drop.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame.
        y : pl.Series, default=None
            Not used; present for sklearn API compatibility.
        sample_weight : array-like of float, default=None
            One non-negative weight per row; a row of weight 0 is ignored. If None, every
            row counts equally.

        Returns
        -------
        CorrelationSelector
            The fitted transformer instance.
        """
        weights = None
        if sample_weight is not None:
            X, y, weights = weighted_rows(X, y, sample_weight)
        # Numeric and temporal columns cast to Float64; String, Boolean, Categorical,
        # Enum and nested/Object columns are never candidates.
        candidates = [
            col
            for col, dtype in X.schema.items()
            if (dtype.is_numeric() or dtype.is_temporal()) and col in self.importance
        ]

        columns_to_drop: set[str] = set()

        if len(candidates) > 1:
            corr = _pairwise_corr(X.select(candidates).cast(pl.Float64), weights)
            with np.errstate(invalid="ignore"):
                high = (np.abs(corr) if self.use_abs else corr) > self.max_corr  # NaN -> False
            importance = [self.importance[c] for c in candidates]
            dropped = np.zeros(len(candidates), dtype=bool)
            # Greedy pass in column order, visiting only the pairs above the threshold.
            for i in np.flatnonzero(np.triu(high, k=1).any(axis=1)):
                if dropped[i]:
                    continue
                for j in np.flatnonzero(high[i, i + 1 :]) + i + 1:
                    if dropped[j]:
                        continue
                    if importance[i] >= importance[j]:
                        dropped[j] = True
                    else:
                        dropped[i] = True
                        break  # col_i is removed; skip remaining pairs with it
            columns_to_drop = {c for c, d in zip(candidates, dropped, strict=True) if d}

        self._columns_to_drop = [col for col in X.columns if col in columns_to_drop]
        self._selected_features = [col for col in X.columns if col not in columns_to_drop]
        return self
