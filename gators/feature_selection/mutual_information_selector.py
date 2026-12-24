# SPDX-License-Identifier: Apache-2.0
"""Mutual information-based feature selector."""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
from pydantic import PositiveInt, PrivateAttr

from ..transformer._base_transformer import ColumnSelection
from ..transformer._weights import weighted_rows
from ._base_selector import _BaseSelector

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


class MutualInformationSelector(_BaseSelector):
    """Drop columns whose Mutual Information with the target falls below a threshold.

    Mutual Information (MI) measures the statistical dependence between a
    feature and the target variable, without assuming a linear relationship.
    This makes it suitable for detecting non-linear associations that
    correlation-based selectors miss.

    For categorical (``String``, ``Boolean``) features, MI is computed directly
    from joint frequency counts.  For numeric features, values are first
    discretized into ``n_bins`` equal-width bins before counting.

    Parameters
    ----------
    threshold : float, default=0.0
        Minimum MI score required to keep a column.  Columns with MI strictly
        below this value are dropped.
    n_bins : PositiveInt, default=10
        Number of equal-width bins used to discretize numeric features.
        Higher values capture finer structure but require more data.
    subset : list[str], polars selector or None, default=None
        Columns to score.  If ``None``, every column in the DataFrame is
        evaluated.

    Attributes
    ----------
    selected_features_ : list[str]
        Column names that survive the threshold (set after ``fit``).
    columns_to_drop_ : list[str]
        Column names dropped because their MI was too low (set after ``fit``).
    mi_values_ : dict[str, float]
        Mapping of feature name to its computed MI score (set after ``fit``).

    Examples
    --------
    >>> import polars as pl
    >>> from gators.feature_selection import MutualInformationSelector

    >>> X = pl.DataFrame({
    ...     "informative": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    ...     "noise":       [5.0, 1.0, 3.0, 2.0, 4.0, 6.0],
    ...     "category":   ["a", "b", "a", "b", "a", "b"],
    ... })
    >>> y = pl.Series("target", [0, 1, 0, 1, 0, 1])
    >>> selector = MutualInformationSelector(threshold=0.1)
    >>> selector.fit(X, y)
    MutualInformationSelector(threshold=0.1, n_bins=10, subset=None)
    >>> X_transformed = selector.transform(X)
    """

    threshold: float = 0.0
    n_bins: PositiveInt = 10
    subset: ColumnSelection | None = None

    _mi_values: dict[str, float] = PrivateAttr(default_factory=dict)

    @property
    def mi_values_(self) -> dict[str, float]:
        """Computed MI score for each evaluated feature."""
        return self._mi_values

    def fit(
        self, X: pl.DataFrame, y: pl.Series | None = None, sample_weight: Any = None
    ) -> MutualInformationSelector:
        """Compute MI for each feature and record which columns to drop.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame.
        y : pl.Series
            Target series (binary or multi-class).
        sample_weight : array-like of float, default=None
            One non-negative weight per row; a row of weight 0 is ignored. If None, every
            row counts equally.

        Returns
        -------
        MutualInformationSelector
            The fitted transformer instance.

        Raises
        ------
        ValueError
            If ``y`` is ``None``.
        """
        if y is None:
            raise ValueError("y must be provided for MutualInformationSelector.fit()")

        weights = None
        if sample_weight is not None:
            X, y, weights = weighted_rows(X, y, sample_weight)
        cols = self._subset if self._subset is not None else X.columns
        self._mi_values = self._compute_mi_all(X, list(cols), y, weights)

        below = {col for col, mi in self._mi_values.items() if mi < self.threshold}
        self._columns_to_drop = [col for col in X.columns if col in below]
        self._selected_features = [col for col in X.columns if col not in below]
        return self

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _bin_codes(self, X: pl.DataFrame, cols: list[str]) -> np.ndarray:
        """Return one integer code per row and column, ``-1`` for a null, in one pass.

        Numeric columns (NaN treated as null) are cut into ``n_bins`` equal-width
        bins; a constant or all-null numeric column is a single bin, nulls
        included. Other columns are cast to String, with null as its own category.
        """
        schema = X.schema
        numeric = [c for c in cols if schema[c] in _NUMERIC_DTYPES]

        def clean(c: str) -> pl.Expr:
            return pl.col(c).fill_nan(None) if schema[c].is_float() else pl.col(c)

        bounds = (
            X.select(
                [clean(c).min().alias(f"min_{i}") for i, c in enumerate(numeric)]
                + [clean(c).max().alias(f"max_{i}") for i, c in enumerate(numeric)]
            ).row(0)
            if numeric
            else ()
        )
        ranges = {c: (bounds[i], bounds[len(numeric) + i]) for i, c in enumerate(numeric)}

        exprs = []
        for c in cols:
            if c in ranges:
                x_min, x_max = ranges[c]
                if x_min is None or x_min == x_max:
                    expr = pl.lit(0, dtype=pl.Int32)
                else:
                    bin_width = (float(x_max) - float(x_min)) / self.n_bins
                    expr = (
                        ((clean(c) - float(x_min)) / bin_width)
                        .cast(pl.Int32)
                        .clip(0, self.n_bins - 1)
                        .fill_null(-1)
                    )
            else:
                expr = (pl.col(c).cast(pl.String).fill_null("__null__").rank("dense") - 1).cast(
                    pl.Int32
                )
            exprs.append(expr.alias(c))
        return X.select(exprs).to_numpy()

    def _compute_mi_all(
        self, X: pl.DataFrame, cols: list[str], y: pl.Series, weights: pl.Series | None = None
    ) -> dict[str, float]:
        """Mutual information of every column in ``cols`` with ``y``.

        Rows where the feature (numeric null) or the target is null are dropped
        for that feature. Joint counts come from one ``np.bincount`` per column.
        """
        if not cols:
            return {}
        y_codes = (y.cast(pl.String).rank("dense") - 1).fill_null(-1).cast(pl.Int64).to_numpy()
        n_y = int(y_codes.max()) + 1 if len(y_codes) else 0
        codes = self._bin_codes(X, cols)
        y_valid = y_codes >= 0
        w = None if weights is None else weights.to_numpy()
        mi_values: dict[str, float] = {}
        for k, col in enumerate(cols):
            x = codes[:, k].astype(np.int64)
            valid = y_valid & (x >= 0)
            if not valid.all():
                x, yc = x[valid], y_codes[valid]
            else:
                yc = y_codes
            w_valid = w[valid] if w is not None else None
            n = len(x) if w_valid is None else float(w_valid.sum())
            if n == 0:
                mi_values[col] = 0.0
                continue
            counts = np.bincount(x * n_y + yc, w_valid, minlength=(int(x.max()) + 1) * n_y)
            joint = counts.reshape(-1, n_y) / n
            p_x = joint.sum(axis=1, keepdims=True)
            p_y = joint.sum(axis=0, keepdims=True)
            nz = joint > 0
            mi = float(np.sum(joint[nz] * np.log(joint[nz] / (p_x * p_y)[nz])))
            mi_values[col] = max(0.0, mi)
        return mi_values
