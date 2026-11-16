# SPDX-License-Identifier: Apache-2.0
from collections.abc import Sequence
from operator import attrgetter
from typing import Any

import numpy as np
import polars as pl
from pydantic import PrivateAttr

from ..transformer._base_transformer import _BaseTransformer


def _xy_to_numpy(
    X: pl.DataFrame, columns: list[str], y: pl.Series | None, name: str, y_required: bool = True
) -> tuple[np.ndarray, np.ndarray | None]:
    """Return ``X[columns]`` and ``y`` as NumPy arrays for an sklearn scorer or estimator.

    Raises
    ------
    ValueError
        If ``y`` is ``None`` and ``y_required`` is True.
    """
    if y is None:
        if y_required:
            raise ValueError(f"y must be provided for {name}.fit()")
        return X.select(columns).to_numpy(), None
    y_np = y.to_numpy() if isinstance(y, pl.Series) else np.asarray(y)
    return X.select(columns).to_numpy(), y_np


def _model_importances(estimator: Any, importance_getter: str, norm_order: float = 1) -> np.ndarray:
    """Return one importance per feature of a fitted estimator, like sklearn's selectors.

    ``importance_getter="auto"`` reads ``coef_`` when present, else
    ``feature_importances_``; any other string is an attribute path such as
    ``"regressor_.coef_"``. A 1-D result is made absolute; a 2-D ``coef_``
    (one row per class) is reduced to the ``norm_order`` norm of each column.

    Raises
    ------
    ValueError
        If ``"auto"`` finds neither attribute.
    """
    if importance_getter == "auto":
        if hasattr(estimator, "coef_"):
            importance_getter = "coef_"
        elif hasattr(estimator, "feature_importances_"):
            importance_getter = "feature_importances_"
        else:
            raise ValueError(
                f"{type(estimator).__name__} has neither `coef_` nor `feature_importances_`; "
                "pass importance_getter explicitly."
            )
    importances = np.asarray(attrgetter(importance_getter)(estimator), dtype=np.float64)
    if importances.ndim == 1:
        return np.abs(importances)
    return np.linalg.norm(importances, axis=0, ord=norm_order)


class _BaseSelector(_BaseTransformer):
    """Base class for feature selectors.

    Provides the shared private attributes, public properties, and the
    default ``transform`` implementation used by all concrete selector
    subclasses.  Subclasses must implement ``fit``.

    Attributes
    ----------
    selected_features_ : list[str]
        Column names that survive the selection filter (set after ``fit``).
    columns_to_drop_ : list[str]
        Column names removed by the selection filter (set after ``fit``).
    """

    _selected_features: list[str] = PrivateAttr(default_factory=list)
    _columns_to_drop: list[str] = PrivateAttr(default_factory=list)

    @property
    def selected_features_(self) -> list[str]:
        return self._selected_features

    @property
    def columns_to_drop_(self) -> list[str]:
        return self._columns_to_drop

    def _numeric_subset(self, X: pl.DataFrame) -> list[str]:
        """Resolve ``_subset`` to the numeric columns of ``X`` when ``subset`` is ``None``."""
        if self._subset is None:
            self._subset = [c for c, dt in X.schema.items() if dt.is_numeric()]
        return self._subset

    def _set_support(self, X: pl.DataFrame, columns: list[str], support: Sequence[bool]) -> None:
        """Record the selection: ``columns`` with a False ``support`` entry are dropped.

        Columns of ``X`` outside ``columns`` are never dropped.
        """
        dropped = {col for col, keep in zip(columns, support, strict=True) if not keep}
        self._columns_to_drop = [c for c in X.columns if c in dropped]
        self._selected_features = [c for c in X.columns if c not in dropped]

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Drop selected columns from the DataFrame.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame to transform.

        Returns
        -------
        pl.DataFrame
            DataFrame with ``columns_to_drop_`` removed.
        """
        if not self._columns_to_drop:
            return X
        return X.drop(self._columns_to_drop)
