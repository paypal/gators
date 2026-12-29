# SPDX-License-Identifier: Apache-2.0
"""Feature selection from a model's importances or coefficients (sklearn ``SelectFromModel``)."""

from __future__ import annotations

from typing import Any

import polars as pl
from pydantic import PositiveInt, PrivateAttr
from sklearn import feature_selection as skfs

from ..transformer._base_transformer import ColumnSelection
from ..transformer._weights import weighted_rows
from ._base_selector import _BaseSelector, _model_importances, _xy_to_numpy


class SelectFromModel(_BaseSelector):
    """Keep the columns whose model importance or coefficient reaches a threshold.

    Fits ``estimator`` on the ``subset`` columns and keeps those whose
    ``feature_importances_`` (trees) or absolute ``coef_`` (linear models)
    is at least ``threshold``, optionally capped to the ``max_features``
    most important. Columns outside ``subset`` are never dropped. The
    selection is computed by ``sklearn.feature_selection.SelectFromModel``.

    The estimator passed in is never modified: it is cloned before fitting
    (or, with ``prefit=True``, copied as is), and the fitted copy is exposed
    as ``estimator_``.

    Parameters
    ----------
    estimator : object
        An sklearn-compatible estimator exposing ``coef_`` or
        ``feature_importances_`` once fitted (or an attribute named by
        ``importance_getter``).
    threshold : float, str or None, default=None
        Minimum importance to keep a column. A string is ``"mean"``,
        ``"median"`` or a scaled form such as ``"1.25*mean"``. ``None`` means
        ``1e-5`` for an L1-penalised estimator and ``"mean"`` otherwise.
    prefit : bool, default=False
        If True, ``estimator`` is already fitted on exactly the ``subset``
        columns, in that order, and is not refitted. ``y`` may then be omitted.
    norm_order : int, default=1
        Norm used to reduce a 2-D ``coef_`` (multi-class) to one value per column.
    max_features : int or None, default=None
        Maximum number of columns to keep. With ``threshold=-inf`` this keeps
        exactly the ``max_features`` most important columns.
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
    scores_ : dict[str, float]
        Importance of each column given to the estimator.
    threshold_ : float
        Importance threshold actually applied.
    estimator_ : object
        The fitted copy of ``estimator``.

    Examples
    --------
    >>> import polars as pl
    >>> from sklearn.linear_model import LinearRegression
    >>> from gators.feature_selection import SelectFromModel
    >>> X = pl.DataFrame({
    ...     "a": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    ...     "b": [0.5, 0.1, 0.9, 0.4, 0.8, 0.2],
    ...     "name": ["u", "v", "w", "x", "y", "z"],
    ... })
    >>> y = pl.Series("target", [2.0, 4.1, 5.9, 8.0, 10.1, 12.0])
    >>> selector = SelectFromModel(estimator=LinearRegression(), threshold=1.0).fit(X, y)
    >>> selector.transform(X).columns
    ['a', 'name']
    """

    estimator: object
    threshold: float | str | None = None
    prefit: bool = False
    norm_order: int = 1
    max_features: PositiveInt | None = None
    importance_getter: str = "auto"
    subset: ColumnSelection | None = None

    _estimator: Any = PrivateAttr(default=None)
    _scores: dict[str, float] = PrivateAttr(default_factory=dict)
    _threshold: float | None = PrivateAttr(default=None)

    @property
    def scores_(self) -> dict[str, float]:
        """Importance of each column given to the estimator."""
        return self._scores

    @property
    def threshold_(self) -> float | None:
        """Importance threshold applied by the last ``fit``."""
        return self._threshold

    @property
    def estimator_(self) -> Any:
        """The fitted copy of ``estimator`` (``None`` if no column was given to it)."""
        return self._estimator

    def fit(
        self, X: pl.DataFrame, y: pl.Series | None = None, sample_weight: Any = None
    ) -> SelectFromModel:
        """Fit a copy of the estimator and record which columns to drop.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame. The ``subset`` columns must be numeric and suit
            the estimator (for example, no nulls for most sklearn models).
        y : pl.Series or None, default=None
            Target. Required unless ``prefit=True``.
        sample_weight : array-like of float, default=None
            One non-negative weight per row; a row of weight 0 is ignored. If None, every
            row counts equally.

        Returns
        -------
        SelectFromModel
            The fitted selector.

        Raises
        ------
        ValueError
            If ``y`` is ``None`` and ``prefit`` is False.
        """
        weights = None
        if sample_weight is not None:
            X, y, weights = weighted_rows(X, y, sample_weight)
        columns = self._numeric_subset(X)
        X_np, y_np = _xy_to_numpy(X, columns, y, "SelectFromModel", y_required=not self.prefit)
        if not columns:
            self._estimator, self._scores, self._threshold = None, {}, None
            self._set_support(X, [], [])
            return self
        # sklearn clones the estimator before fitting (deep-copies it when prefit=True),
        # so the user's estimator is left untouched.
        selector = skfs.SelectFromModel(
            self.estimator,
            threshold=self.threshold,
            prefit=self.prefit,
            norm_order=self.norm_order,
            max_features=self.max_features,
            importance_getter=self.importance_getter,
        )
        fit_params = {} if weights is None else {"sample_weight": weights.to_numpy()}
        selector.fit(X_np, y_np, **fit_params)
        self._estimator = selector.estimator_
        importances = _model_importances(self._estimator, self.importance_getter, self.norm_order)
        self._scores = dict(zip(columns, importances.tolist(), strict=True))
        self._threshold = float(selector.threshold_)
        self._set_support(X, columns, selector.get_support().tolist())
        return self
