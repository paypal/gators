# SPDX-License-Identifier: Apache-2.0
"""Univariate top-k and top-percentile feature selection (sklearn ``SelectKBest`` / ``SelectPercentile``)."""

from __future__ import annotations

from typing import Annotated, Literal

import numpy as np
import polars as pl
from pydantic import Field, PositiveInt, PrivateAttr
from sklearn.feature_selection import chi2, f_classif, f_regression

from ..transformer._base_transformer import ColumnSelection
from ._base_selector import _BaseSelector, _xy_to_numpy

_SCORE_FUNCS = {"f_classif": f_classif, "f_regression": f_regression, "chi2": chi2}

ScoreFunc = Literal["f_classif", "f_regression", "chi2"]


class _BaseUnivariateSelector(_BaseSelector):
    """Score each column against the target on its own, then keep the best ones.

    Subclasses implement ``_support`` to turn the scores into a keep mask.
    """

    score_func: ScoreFunc = "f_classif"
    subset: ColumnSelection | None = None

    _scores: dict[str, float] = PrivateAttr(default_factory=dict)
    _pvalues: dict[str, float] = PrivateAttr(default_factory=dict)

    @property
    def scores_(self) -> dict[str, float]:
        """Score of each evaluated column (``nan`` for a constant column)."""
        return self._scores

    @property
    def pvalues_(self) -> dict[str, float]:
        """p-value of each evaluated column's score."""
        return self._pvalues

    def _support(self, scores: np.ndarray) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> _BaseUnivariateSelector:
        """Score the ``subset`` columns against ``y`` and record which to drop.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame. The scored columns must be numeric and null-free
            (``chi2`` also needs them non-negative).
        y : pl.Series
            Target: class labels for ``f_classif`` and ``chi2``, a continuous
            target for ``f_regression``.

        Returns
        -------
        Self
            The fitted selector.

        Raises
        ------
        ValueError
            If ``y`` is ``None``.
        """
        columns = self._numeric_subset(X)
        X_np, y_np = _xy_to_numpy(X, columns, y, type(self).__name__)
        if not columns:
            self._scores, self._pvalues = {}, {}
            self._set_support(X, [], [])
            return self
        scores, pvalues = _SCORE_FUNCS[self.score_func](X_np, y_np)
        scores = np.asarray(scores, dtype=np.float64)
        self._scores = dict(zip(columns, scores.tolist(), strict=True))
        self._pvalues = dict(
            zip(columns, np.asarray(pvalues, dtype=np.float64).tolist(), strict=True)
        )
        # Like sklearn, a nan score (constant column) ranks below every real score.
        clean = np.where(np.isnan(scores), np.finfo(np.float64).min, scores)
        self._set_support(X, columns, self._support(clean).tolist())
        return self


class SelectKBest(_BaseUnivariateSelector):
    """Keep the ``k`` columns with the highest univariate score against the target.

    Each ``subset`` column is scored on its own with ``score_func`` (ANOVA F
    for classification, the F-test of a univariate linear regression, or
    chi-squared), and all but the ``k`` best are dropped. Columns outside
    ``subset`` are never dropped. The selection matches
    ``sklearn.feature_selection.SelectKBest``, ties included.

    Parameters
    ----------
    k : int or "all", default=10
        Number of columns to keep. ``"all"``, or a ``k`` at least the number
        of scored columns, keeps every column.
    score_func : {"f_classif", "f_regression", "chi2"}, default="f_classif"
        Scoring function from ``sklearn.feature_selection``.
    subset : list[str], polars selector or None, default=None
        Columns to score. If ``None``, every numeric column is scored.

    Attributes
    ----------
    selected_features_ : list[str]
        Columns kept after ``fit``.
    columns_to_drop_ : list[str]
        Columns dropped after ``fit``.
    scores_ : dict[str, float]
        Score of each scored column.
    pvalues_ : dict[str, float]
        p-value of each scored column's score.

    Examples
    --------
    >>> import polars as pl
    >>> from gators.feature_selection import SelectKBest
    >>> X = pl.DataFrame({
    ...     "signal": [0.1, 0.2, 0.15, 0.9, 1.0, 0.95],
    ...     "noise": [0.5, 0.1, 0.9, 0.4, 0.8, 0.2],
    ...     "id": ["a", "b", "c", "d", "e", "f"],
    ... })
    >>> y = pl.Series("target", [0, 0, 0, 1, 1, 1])
    >>> selector = SelectKBest(k=1).fit(X, y)
    >>> selector.selected_features_
    ['signal', 'id']
    >>> selector.transform(X).columns
    ['signal', 'id']
    """

    k: PositiveInt | Literal["all"] = 10

    def _support(self, scores: np.ndarray) -> np.ndarray:
        support = np.zeros(len(scores), dtype=bool)
        if self.k == "all" or self.k >= len(scores):
            support[:] = True
        else:
            support[np.argsort(scores, kind="mergesort")[-self.k :]] = True
        return support


class SelectPercentile(_BaseUnivariateSelector):
    """Keep the given percentage of columns with the highest univariate score.

    Each ``subset`` column is scored on its own with ``score_func``, and only
    the top ``percentile`` percent are kept. Columns outside ``subset`` are
    never dropped. The selection matches
    ``sklearn.feature_selection.SelectPercentile``, ties included.

    Parameters
    ----------
    percentile : float, default=10
        Percentage of the scored columns to keep, in ``(0, 100]``.
    score_func : {"f_classif", "f_regression", "chi2"}, default="f_classif"
        Scoring function from ``sklearn.feature_selection``.
    subset : list[str], polars selector or None, default=None
        Columns to score. If ``None``, every numeric column is scored.

    Attributes
    ----------
    selected_features_ : list[str]
        Columns kept after ``fit``.
    columns_to_drop_ : list[str]
        Columns dropped after ``fit``.
    scores_ : dict[str, float]
        Score of each scored column.
    pvalues_ : dict[str, float]
        p-value of each scored column's score.

    Examples
    --------
    >>> import polars as pl
    >>> from gators.feature_selection import SelectPercentile
    >>> X = pl.DataFrame({
    ...     "signal": [0.1, 0.2, 0.15, 0.9, 1.0, 0.95],
    ...     "noise": [0.5, 0.1, 0.9, 0.4, 0.8, 0.2],
    ... })
    >>> y = pl.Series("target", [0, 0, 0, 1, 1, 1])
    >>> SelectPercentile(percentile=50).fit(X, y).transform(X).columns
    ['signal']
    """

    percentile: Annotated[float, Field(gt=0, le=100)] = 10

    def _support(self, scores: np.ndarray) -> np.ndarray:
        if self.percentile == 100:
            return np.ones(len(scores), dtype=bool)
        threshold = np.percentile(scores, 100 - self.percentile)
        support = scores > threshold
        ties = np.where(scores == threshold)[0]
        if len(ties):
            max_feats = int(len(scores) * self.percentile / 100)
            support[ties[: max_feats - support.sum()]] = True
        return support
