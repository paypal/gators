# SPDX-License-Identifier: Apache-2.0
"""Recursive feature elimination (sklearn ``RFE`` and ``RFECV``)."""

from __future__ import annotations

from typing import Annotated, Any

import numpy as np
import polars as pl
from pydantic import Field, PositiveInt, PrivateAttr
from sklearn import clone, config_context
from sklearn import feature_selection as skfs
from sklearn.base import is_classifier
from sklearn.metrics import get_scorer
from sklearn.utils.validation import has_fit_parameter

from ..transformer._base_transformer import ColumnSelection
from ..transformer._weights import weighted_rows
from ._base_selector import _BaseSelector, _xy_to_numpy

Fraction = Annotated[float, Field(gt=0, lt=1)]


class _BaseRecursiveElimination(_BaseSelector):
    """Shared fit for RFE and RFECV: run the sklearn selector on the ``subset`` columns."""

    estimator: object
    step: PositiveInt | Fraction = 1
    importance_getter: str = "auto"
    subset: ColumnSelection | None = None

    _estimator: Any = PrivateAttr(default=None)
    _ranking: dict[str, int] = PrivateAttr(default_factory=dict)
    _n_features: int = PrivateAttr(default=0)

    @property
    def ranking_(self) -> dict[str, int]:
        """Elimination rank of each column given to the estimator; 1 means selected."""
        return self._ranking

    @property
    def n_features_(self) -> int:
        """Number of columns kept among those given to the estimator."""
        return self._n_features

    @property
    def estimator_(self) -> Any:
        """Copy of ``estimator`` fitted on the kept columns (``None`` if none was scored)."""
        return self._estimator

    def _make_sklearn(self) -> Any:  # pragma: no cover - abstract
        raise NotImplementedError

    def _fit_sklearn(self, selector: Any, X: Any, y: Any, weights: pl.Series | None) -> None:
        """Fit the sklearn selector, passing the weights to every fit of the estimator."""
        params = {} if weights is None else {"sample_weight": weights.to_numpy()}
        selector.fit(X, y, **params)

    def _store_extra(self, selector: Any) -> None:
        """Hook for subclass-specific fitted state."""

    def fit(
        self, X: pl.DataFrame, y: pl.Series | None = None, sample_weight: Any = None
    ) -> _BaseRecursiveElimination:
        """Eliminate columns recursively and record which to drop.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame. The ``subset`` columns must be numeric and suit
            the estimator (for example, no nulls for most sklearn models).
        y : pl.Series
            Target.
        sample_weight : array-like of float, default=None
            One non-negative weight per row; a row of weight 0 is ignored. If None, every
            row counts equally. The estimator must accept ``sample_weight``; ``RFECV`` also
            needs a scikit-learn version whose ``RFECV`` supports metadata routing.

        Returns
        -------
        Self
            The fitted selector.

        Raises
        ------
        ValueError
            If ``y`` is ``None``.
        """
        weights = None
        if sample_weight is not None:
            X, y, weights = weighted_rows(X, y, sample_weight)
        columns = self._numeric_subset(X)
        X_np, y_np = _xy_to_numpy(X, columns, y, type(self).__name__)
        if not columns:
            self._estimator, self._ranking, self._n_features = None, {}, 0
            self._set_support(X, [], [])
            return self
        # sklearn clones the estimator for every elimination round, so the
        # user's estimator is never fitted.
        selector = self._make_sklearn()
        self._fit_sklearn(selector, X_np, y_np, weights)
        self._estimator = selector.estimator_
        self._ranking = dict(zip(columns, selector.ranking_.tolist(), strict=True))
        self._n_features = int(selector.n_features_)
        self._store_extra(selector)
        self._set_support(X, columns, selector.support_.tolist())
        return self


class RFE(_BaseRecursiveElimination):
    """Recursive feature elimination down to a fixed number of columns.

    Fits ``estimator`` on the ``subset`` columns, removes the ``step`` least
    important (by ``coef_`` or ``feature_importances_``), and repeats until
    ``n_features_to_select`` remain. Columns outside ``subset`` are never
    dropped. The elimination is computed by ``sklearn.feature_selection.RFE``;
    the estimator passed in is cloned and never modified.

    Parameters
    ----------
    estimator : object
        An sklearn-compatible estimator exposing ``coef_`` or
        ``feature_importances_`` once fitted (or an attribute named by
        ``importance_getter``).
    n_features_to_select : int, float or None, default=None
        Number of columns to keep, or a fraction in ``(0, 1)`` of the
        ``subset`` columns. ``None`` keeps half of them.
    step : int or float, default=1
        Columns removed per round, or a fraction in ``(0, 1)`` of the
        ``subset`` columns.
    importance_getter : str, default="auto"
        Attribute holding the importances, such as ``"coef_"`` or
        ``"regressor_.coef_"``. ``"auto"`` tries ``coef_`` then
        ``feature_importances_``.
    subset : list[str], polars selector or None, default=None
        Columns given to the estimator. If ``None``, every numeric column.

    Attributes
    ----------
    selected_features_ : list[str]
        Columns kept after ``fit``.
    columns_to_drop_ : list[str]
        Columns dropped after ``fit``.
    ranking_ : dict[str, int]
        Elimination rank of each column given to the estimator (1 = kept,
        higher = removed earlier).
    n_features_ : int
        Number of columns kept among those given to the estimator.
    estimator_ : object
        Copy of ``estimator`` fitted on the kept columns.

    Examples
    --------
    >>> import polars as pl
    >>> from sklearn.linear_model import LinearRegression
    >>> from gators.feature_selection import RFE
    >>> X = pl.DataFrame({
    ...     "a": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    ...     "b": [0.5, 0.1, 0.9, 0.4, 0.8, 0.2],
    ...     "c": [3.0, 1.0, 2.0, 2.0, 1.0, 3.0],
    ... })
    >>> y = pl.Series("target", [2.0, 4.1, 5.9, 8.0, 10.1, 12.0])
    >>> selector = RFE(estimator=LinearRegression(), n_features_to_select=1).fit(X, y)
    >>> selector.selected_features_
    ['a']
    >>> selector.ranking_["a"]
    1
    """

    n_features_to_select: PositiveInt | Fraction | None = None

    def _make_sklearn(self) -> Any:
        return skfs.RFE(
            self.estimator,
            n_features_to_select=self.n_features_to_select,
            step=self.step,
            importance_getter=self.importance_getter,
        )


class RFECV(_BaseRecursiveElimination):
    """Recursive feature elimination with the number of columns chosen by cross-validation.

    Runs the elimination of ``RFE`` inside each cross-validation fold, picks
    the number of columns with the best mean ``scoring`` score, then
    eliminates down to that number on the full data. Columns outside
    ``subset`` are never dropped. The elimination is computed by
    ``sklearn.feature_selection.RFECV``; the estimator passed in is cloned
    and never modified.

    Parameters
    ----------
    estimator : object
        An sklearn-compatible estimator exposing ``coef_`` or
        ``feature_importances_`` once fitted (or an attribute named by
        ``importance_getter``).
    step : int or float, default=1
        Columns removed per round, or a fraction in ``(0, 1)`` of the
        ``subset`` columns.
    min_features_to_select : int, default=1
        Smallest number of columns considered.
    cv : int, cross-validation splitter or None, default=None
        Folds, as accepted by sklearn: ``None`` for 5-fold, an int, or a
        splitter such as ``StratifiedKFold(5, shuffle=True, random_state=0)``.
    scoring : str or None, default=None
        sklearn scoring name, such as ``"roc_auc"``. ``None`` uses the
        estimator's ``score`` method.
    importance_getter : str, default="auto"
        Attribute holding the importances. ``"auto"`` tries ``coef_`` then
        ``feature_importances_``.
    subset : list[str], polars selector or None, default=None
        Columns given to the estimator. If ``None``, every numeric column.

    Attributes
    ----------
    selected_features_ : list[str]
        Columns kept after ``fit``.
    columns_to_drop_ : list[str]
        Columns dropped after ``fit``.
    ranking_ : dict[str, int]
        Elimination rank of each column given to the estimator (1 = kept).
    n_features_ : int
        Number of columns chosen by cross-validation.
    cv_results_ : dict[str, list]
        sklearn's ``cv_results_`` as lists: ``mean_test_score``,
        ``std_test_score`` and one ``split{k}_test_score`` per fold, one entry
        per number of columns (recent sklearn versions add more keys).
    estimator_ : object
        Copy of ``estimator`` fitted on the kept columns.

    Examples
    --------
    >>> import polars as pl
    >>> from sklearn.linear_model import LinearRegression
    >>> from gators.feature_selection import RFECV
    >>> X = pl.DataFrame({
    ...     "a": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
    ...     "b": [0.5, 0.1, 0.9, 0.4, 0.8, 0.2, 0.3, 0.7],
    ... })
    >>> y = pl.Series("target", [2.0, 4.1, 5.9, 8.0, 10.1, 12.0, 13.9, 16.0])
    >>> RFECV(estimator=LinearRegression(), cv=2).fit(X, y).selected_features_
    ['a']
    """

    min_features_to_select: PositiveInt = 1
    cv: Any = None
    scoring: str | None = None

    _cv_results: dict[str, list] = PrivateAttr(default_factory=dict)

    @property
    def cv_results_(self) -> dict[str, list]:
        """Cross-validation scores per number of columns (see class docstring)."""
        return self._cv_results

    def _make_sklearn(self) -> Any:
        return skfs.RFECV(
            self.estimator,
            step=self.step,
            min_features_to_select=self.min_features_to_select,
            cv=self.cv,
            scoring=self.scoring,
            importance_getter=self.importance_getter,
        )

    def _fit_sklearn(self, selector: Any, X: Any, y: Any, weights: pl.Series | None) -> None:
        """Fit RFECV; the weights reach the fits and the scores of every fold."""
        if weights is None:
            selector.fit(X, y)
            return
        # RFECV takes weights only through scikit-learn's metadata routing.
        if not has_fit_parameter(selector.estimator, "sample_weight"):
            raise ValueError(
                f"RFECV: {type(selector.estimator).__name__}.fit does not accept sample_weight."
            )
        with config_context(enable_metadata_routing=True):
            selector.estimator = clone(selector.estimator).set_fit_request(sample_weight=True)
            # The metric behind scoring=None, spelled out so that it can receive the weights.
            default = "accuracy" if is_classifier(selector.estimator) else "r2"
            scorer = get_scorer(selector.scoring or default)
            selector.scoring = scorer.set_score_request(sample_weight=True)
            selector.fit(X, y, sample_weight=weights.to_numpy())

    def _store_extra(self, selector: Any) -> None:
        self._cv_results = {k: np.asarray(v).tolist() for k, v in selector.cv_results_.items()}
