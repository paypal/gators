# SPDX-License-Identifier: Apache-2.0
from typing import Annotated

import numpy as np
import polars as pl
from pydantic import Field, PrivateAttr

from ..transformer._base_transformer import ColumnSelection
from ._base_selector import _BaseSelector


def _compute_psi(reference: pl.Series, current: pl.Series, n_bins: int = 10) -> float:
    """Compute Population Stability Index between two numeric series.

    Bins are derived from the reference distribution.  A small epsilon is
    added to proportions before taking the log to avoid division by zero.

    Parameters
    ----------
    reference : pl.Series
        Reference (training-time) distribution.
    current : pl.Series
        Current (inference-time) distribution.
    n_bins : int, default=10
        Number of quantile-based bins to use.

    Returns
    -------
    float
        PSI value.  Conventionally: <0.1 stable, 0.1–0.25 moderate shift,
        >0.25 significant shift.
    """
    return _batch_psi(reference.to_frame("x"), current.to_frame("x"), ["x"], n_bins)["x"]


def _bin_counts(X: pl.DataFrame, edges: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """``np.histogram(X[col].drop_nulls(), bins=edges[col])[0]`` for every column, in one pass.

    Each bin count is a difference of ``x < edge`` counts (the last bin is closed
    on the right); values outside the edges, nulls and NaN are not counted.
    """
    exprs = []
    for k, (col, e) in enumerate(edges.items()):
        x = pl.col(col)
        exprs += [(x < float(b)).sum().alias(f"{k}_{j}") for j, b in enumerate(e[:-1])]
        exprs.append((x <= float(e[-1])).sum().alias(f"{k}_last"))
    row = X.select(exprs).row(0) if exprs else ()
    counts, pos = {}, 0
    for col, e in edges.items():
        below = np.asarray(row[pos : pos + len(e)], dtype=np.int64)
        counts[col] = np.diff(below)
        pos += len(e)
    return counts


def _batch_psi(
    reference: pl.DataFrame, current: pl.DataFrame, cols: list[str], n_bins: int
) -> dict[str, float]:
    """PSI of every column in ``cols``, equal to ``_compute_psi`` column by column.

    Uses three parallel polars passes (reference quantiles and counts, current
    counts) instead of per-column quantile, sort and histogram calls.
    """
    if not cols:
        return {}
    quantiles = [i / n_bins for i in range(n_bins + 1)]
    # One list-valued quantile per column sorts it once instead of once per quantile.
    stats = reference.select(
        [pl.col(c).quantile(quantiles).alias(f"q_{k}") for k, c in enumerate(cols)]
        + [pl.col(c).count().alias(f"ref_n_{k}") for k, c in enumerate(cols)]
    ).row(0)
    cur_n = current.select([pl.col(c).count() for c in cols]).row(0)
    ref_n = stats[len(cols) :]

    edges: dict[str, np.ndarray] = {}
    psi = {}
    for k, col in enumerate(cols):
        breaks = sorted({float(q) for q in stats[k] if q is not None})
        if ref_n[k] == 0 or cur_n[k] == 0 or len(breaks) < 2:
            psi[col] = 0.0
        else:
            edges[col] = np.array(breaks)
    ref_counts = _bin_counts(reference, edges)
    cur_counts = _bin_counts(current, edges)
    for col in edges:
        psi[col] = _psi_from_counts(ref_counts[col], cur_counts[col])
    return {col: psi[col] for col in cols}


def _psi_from_counts(ref_counts: np.ndarray, cur_counts: np.ndarray) -> float:
    """PSI from the reference and current counts of the same bins."""
    eps = 1e-8
    ref_pct = ref_counts / (ref_counts.sum() + eps)
    cur_pct = cur_counts / (cur_counts.sum() + eps)

    ref_pct = np.where(ref_pct == 0, eps, ref_pct)
    cur_pct = np.where(cur_pct == 0, eps, cur_pct)

    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


class PSIFilter(_BaseSelector):
    """Drop columns whose Population Stability Index exceeds a threshold.

    PSI quantifies how much a feature's distribution has shifted between a
    reference dataset (typically training data) and the current dataset.
    High PSI signals distributional drift; such features are unreliable at
    inference time and are dropped.

    PSI interpretation:

    - PSI < 0.10 — stable, no significant change
    - 0.10 ≤ PSI < 0.25 — moderate shift, investigate
    - PSI ≥ 0.25 — significant shift, feature is unstable

    Only numeric (Float64, Float32, Int64, Int32) columns are evaluated for
    PSI.  Non-numeric columns are always kept.

    Parameters
    ----------
    reference_df : pl.DataFrame
        Reference DataFrame whose distributions define the baseline.
    threshold : float, default=0.2
        Maximum PSI allowed.  Columns with PSI strictly above this value
        are dropped.
    n_bins : int, default=10
        Number of quantile-based bins used when computing PSI.
    subset : list[str], polars selector or None, default=None
        Numeric columns to evaluate.  If None, all numeric columns shared
        between ``reference_df`` and the DataFrame passed to ``fit`` are used.

    Attributes
    ----------
    psi_scores_ : dict[str, float]
        PSI score for each evaluated column (set after ``fit``).
    columns_to_drop_ : list[str]
        Columns dropped because their PSI exceeded the threshold.
    selected_features_ : list[str]
        Columns kept after filtering.

    Examples
    --------
    >>> import polars as pl
    >>> from gators.feature_selection import PSIFilter

    >>> reference = pl.DataFrame({
    ...     "stable": [float(i % 10) for i in range(100)],
    ...     "drifted": [float(i) for i in range(100)],
    ... })
    >>> current = pl.DataFrame({
    ...     "stable":  [float(i % 10) for i in range(100)],
    ...     "drifted": [float(i + 200) for i in range(100)],
    ... })
    >>> selector = PSIFilter(reference_df=reference, threshold=0.2)
    >>> _ = selector.fit(current)
    >>> X_transformed = selector.transform(current)
    """

    reference_df: pl.DataFrame
    threshold: float = 0.2
    n_bins: Annotated[int, Field(ge=2)] = 10
    subset: ColumnSelection | None = None

    _psi_scores: dict[str, float] = PrivateAttr(default_factory=dict)

    @property
    def psi_scores_(self) -> dict[str, float]:
        return self._psi_scores

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> "PSIFilter":
        """Compute PSI for each numeric column against the reference DataFrame.

        Parameters
        ----------
        X : pl.DataFrame
            Current DataFrame to compare against ``reference_df``.
        y : pl.Series, default=None
            Not used; present for sklearn compatibility.

        Returns
        -------
        PSIFilter
            The fitted transformer instance.
        """
        numeric_dtypes = {pl.Float64, pl.Float32, pl.Int64, pl.Int32}

        if self._subset is None:
            ref_numeric = {
                col for col, dtype in self.reference_df.schema.items() if dtype in numeric_dtypes
            }
            cur_numeric = {col for col, dtype in X.schema.items() if dtype in numeric_dtypes}
            cols_to_evaluate = sorted(ref_numeric & cur_numeric)
        else:
            cols_to_evaluate = self._subset

        self._psi_scores = _batch_psi(self.reference_df, X, cols_to_evaluate, self.n_bins)

        self._columns_to_drop = [
            col for col, psi in self._psi_scores.items() if psi > self.threshold
        ]
        self._selected_features = [col for col in X.columns if col not in self._columns_to_drop]
        return self
