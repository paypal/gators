# SPDX-License-Identifier: Apache-2.0
"""B-spline basis features (the gators counterpart of sklearn's SplineTransformer)."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import polars as pl
from pydantic import Field, NonNegativeInt, PrivateAttr, field_validator

from ..transformer._base_transformer import ColumnSelection, _BaseTransformer, _first_row


def _extended_knots(base: np.ndarray, degree: int, periodic: bool) -> np.ndarray:
    """Add ``degree`` knots on each side of the base knots, as sklearn does."""
    if periodic:
        period = base[-1] - base[0]
        return np.r_[base[-(degree + 1) : -1] - period, base, base[1 : degree + 1] + period]
    dist_min = base[1] - base[0]
    dist_max = base[-1] - base[-2]
    return np.r_[
        np.linspace(base[0] - degree * dist_min, base[0] - dist_min, num=degree),
        base,
        np.linspace(base[-1] + dist_max, base[-1] + degree * dist_max, num=degree),
    ]


def _times_linear(p: np.ndarray, c0: float, c1: float) -> np.ndarray:
    """Coefficients of ``p(u) * (c0 + c1 * u)`` (ascending powers, same length as ``p``)."""
    out = c0 * p
    out[1:] += c1 * p[:-1]
    return out


def _piecewise_basis(base: np.ndarray, degree: int, periodic: bool) -> np.ndarray:
    """Local polynomial coefficients of every B-spline basis function on every base interval.

    Returns ``coef`` of shape ``(n_intervals, n_splines, degree + 1)``: on the base interval
    ``[base[j], base[j + 1]]``, basis ``i`` equals ``sum_p coef[j, i, p] * (x - base[j]) ** p``.
    Built with the Cox-de Boor recursion on polynomials, so it is exact up to rounding.
    """
    t = _extended_knots(base, degree, periodic)
    n_intervals = len(base) - 1
    n_basis = len(t) - degree - 1
    coef = np.zeros((n_intervals, n_basis, degree + 1))
    for j in range(n_intervals):
        left = degree + j
        b = t[left]
        polys = [np.zeros(degree + 1) for _ in range(len(t) - 1)]
        polys[left][0] = 1.0
        for k in range(1, degree + 1):
            polys = [
                _times_linear(polys[i], b - t[i], 1.0) / (t[i + k] - t[i])
                + _times_linear(polys[i + 1], t[i + k + 1] - b, -1.0) / (t[i + k + 1] - t[i + 1])
                for i in range(len(t) - 1 - k)
            ]
        coef[j] = np.array(polys)
    if periodic:
        n_splines = n_basis - degree
        coef[:, :degree] += coef[:, n_splines:]
        coef = coef[:, :n_splines]
    return coef


def _boundary_extrapolation(
    coef: np.ndarray, base: np.ndarray, degree: int, mode: str
) -> np.ndarray:
    """Rows ``(low value, low slope, high value, high slope)`` per basis, as in sklearn."""
    n_splines = coef.shape[1]
    powers = np.arange(degree + 1)
    h = base[-1] - base[-2]
    f_min = coef[0, :, 0]
    fp_min = coef[0, :, 1] if degree >= 1 else np.zeros(n_splines)
    f_max = coef[-1] @ (h**powers)
    fp_max = (
        coef[-1, :, 1:] @ (powers[1:] * h ** (powers[1:] - 1))
        if degree >= 1
        else np.zeros(n_splines)
    )
    out = np.zeros((4, n_splines))
    if mode == "constant":
        # The basis values at the boundaries. For degree >= 1 only the first / last
        # ``degree`` are non-zero, which is what sklearn sets; for degree 0 this gives
        # the first / last basis = 1, where sklearn's SplineTransformer fails.
        out[0], out[2] = f_min, f_max
    else:  # linear: continue the boundary bases with their slope
        n_lin = degree + 1 if degree <= 1 else degree
        out[0, :n_lin], out[1, :n_lin] = f_min[:n_lin], fp_min[:n_lin]
        out[2, -n_lin:], out[3, -n_lin:] = f_max[-n_lin:], fp_max[-n_lin:]
    return out


class SplineFeatures(_BaseTransformer):
    """Append B-spline basis features of numeric columns.

    Each column is expanded into ``n_knots + degree - 1`` B-spline basis
    functions (``n_knots - 1`` when ``extrapolation='periodic'``), named
    ``'{col}__spline_{i}'``. A linear model on these features fits a smooth
    piecewise polynomial of the column, which behaves better at the edges
    than a high-degree polynomial. The numbers match
    ``sklearn.preprocessing.SplineTransformer`` with the same parameters.

    Parameters
    ----------
    subset : list[str] or polars selector, default=None
        Numeric columns to expand. When ``None``, every numeric column.
    n_knots : int, default=5
        Number of knots per column when ``knots`` is ``'uniform'`` or ``'quantile'``.
    degree : int, default=3
        Polynomial degree of the splines (3 gives cubic splines).
    knots : {'uniform', 'quantile'}, list[float] or dict[str, list[float]], default='uniform'
        Knot positions. ``'uniform'``: ``n_knots`` equally spaced points from the
        column's minimum to its maximum. ``'quantile'``: the column's quantiles
        at ``n_knots`` equally spaced levels. A list gives the same strictly
        increasing knots to every column; a dict gives each column its own.
    extrapolation : {'error', 'constant', 'linear', 'continue', 'periodic'}, default='constant'
        Values outside the first and last knot. ``'error'`` raises in ``transform``;
        ``'constant'`` repeats the boundary values; ``'linear'`` continues the
        boundary bases linearly; ``'continue'`` continues the boundary polynomials;
        ``'periodic'`` wraps the column with period ``last knot - first knot``.
    include_bias : bool, default=True
        Keep every basis. When ``False``, the last basis of each column is dropped,
        since the bases sum to one inside the knots (collinear with an intercept).
    drop_columns : bool, default=False
        Drop the ``subset`` columns after appending the features.

    Attributes
    ----------
    knots_ : dict[str, list[float]]
        Base knots of each column.
    new_column_names_ : list[str]
        Names of the generated columns.

    Notes
    -----
    Nulls (and NaN) produce null features. Fitting ignores nulls.
    In ONNX export, ``extrapolation='error'`` cannot raise and behaves like ``'continue'``.

    Examples
    --------
    >>> import polars as pl
    >>> from gators.feature_generation import SplineFeatures
    >>> X = pl.DataFrame({"x": [0.0, 1.0, 2.0, 3.0, 4.0]})
    >>> t = SplineFeatures(n_knots=3, degree=1)
    >>> out = t.fit_transform(X)
    >>> out.columns
    ['x', 'x__spline_0', 'x__spline_1', 'x__spline_2']
    >>> out.rows()[1]
    (1.0, 0.5, 0.5, 0.0)
    """

    subset: ColumnSelection | None = None
    n_knots: int = Field(default=5, ge=2)
    degree: NonNegativeInt = 3
    knots: Literal["uniform", "quantile"] | list[float] | dict[str, list[float]] = "uniform"
    extrapolation: Literal["error", "constant", "linear", "continue", "periodic"] = "constant"
    include_bias: bool = True
    drop_columns: bool = False

    _knots: dict[str, np.ndarray] = PrivateAttr(default_factory=dict)
    _coef: dict[str, np.ndarray] = PrivateAttr(default_factory=dict)
    _extrapolation_values: dict[str, np.ndarray] = PrivateAttr(default_factory=dict)
    _column_mapping: dict[str, list[str]] = PrivateAttr(default_factory=dict)

    @field_validator("knots")
    @classmethod
    def _check_knots(cls, v: Any) -> Any:
        explicit = {"": v} if isinstance(v, list) else v if isinstance(v, dict) else {}
        for col, ks in explicit.items():
            where = f" for column '{col}'" if col else ""
            if len(ks) < 2:
                raise ValueError(f"knots{where} must contain at least 2 positions.")
            if not np.all(np.diff(np.asarray(ks, dtype=float)) > 0):
                raise ValueError(f"knots{where} must be sorted without duplicates.")
        return v

    @property
    def knots_(self) -> dict[str, list[float]]:
        """Base knots of each column."""
        self.check_is_fitted()
        return {c: k.tolist() for c, k in self._knots.items()}

    @property
    def new_column_names_(self) -> list[str]:
        """Names of the generated columns."""
        self.check_is_fitted()
        return [n for names in self._column_mapping.values() for n in names]

    def _base_knots(self, X: pl.DataFrame) -> dict[str, np.ndarray]:
        if isinstance(self.knots, list):
            return {c: np.asarray(self.knots, dtype=float) for c in self._subset}
        if isinstance(self.knots, dict):
            missing = [c for c in self._subset if c not in self.knots]
            if missing:
                raise ValueError(f"SplineFeatures: knots has no entry for columns {missing}.")
            return {c: np.asarray(self.knots[c], dtype=float) for c in self._subset}
        if self.knots == "uniform":
            exprs = [e for c in self._subset for e in (pl.col(c).min(), pl.col(c).max())]
        else:
            levels = np.linspace(0.0, 1.0, self.n_knots)
            exprs = [
                pl.col(c).quantile(float(q), interpolation="linear")
                for c in self._subset
                for q in levels
            ]
        n = 2 if self.knots == "uniform" else self.n_knots
        row = X.select([e.alias(f"__k{i}") for i, e in enumerate(exprs)]).row(0) if exprs else ()
        out: dict[str, np.ndarray] = {}
        for idx, col in enumerate(self._subset):
            values = row[idx * n : (idx + 1) * n]
            if any(v is None for v in values):
                raise ValueError(f"SplineFeatures: column '{col}' has no non-null value.")
            stats = np.asarray(values, dtype=float)
            ks = np.linspace(stats[0], stats[1], self.n_knots) if self.knots == "uniform" else stats
            if not np.all(np.diff(ks) > 0):
                raise ValueError(
                    f"SplineFeatures: the {self.knots} knots of column '{col}' are not strictly "
                    "increasing (constant column, or too few distinct values for n_knots)."
                )
            out[col] = ks
        return out

    def fit(self, X: pl.DataFrame, y: Any = None) -> SplineFeatures:
        """Place the knots and precompute the spline basis of each column.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame.
        y : ignored
            Present for sklearn compatibility.

        Returns
        -------
        SplineFeatures
            The fitted transformer.

        Raises
        ------
        ValueError
            If the knots of a column are not strictly increasing, or if
            ``extrapolation='periodic'`` and ``degree >= n_knots``.
        """
        if self._subset is None:
            self._subset = [c for c, dt in X.schema.items() if dt.is_numeric()]
        knots = self._base_knots(X)
        periodic = self.extrapolation == "periodic"
        self._knots, self._coef, self._extrapolation_values = {}, {}, {}
        for col, base in knots.items():
            if periodic and len(base) <= self.degree:
                raise ValueError(
                    "SplineFeatures: periodic splines require degree < n_knots. "
                    f"Got n_knots={len(base)} and degree={self.degree} for column '{col}'."
                )
            full = _piecewise_basis(base, self.degree, periodic)
            # Without the bias, drop the last basis of each column (as sklearn does).
            coef = full if self.include_bias else full[:, :-1]
            self._knots[col] = base
            self._coef[col] = coef
            if self.extrapolation in ("constant", "linear"):
                values = _boundary_extrapolation(full, base, self.degree, self.extrapolation)
                self._extrapolation_values[col] = values[:, : coef.shape[1]]
        self._column_mapping = {
            c: [f"{c}__spline_{i}" for i in range(self._coef[c].shape[1])] for c in self._subset
        }
        self._output_dtypes = {
            n: pl.Float64 for names in self._column_mapping.values() for n in names
        }
        return self

    def _helper_names(self, col: str) -> tuple[str, str]:
        return f"__spline__{col}__interval", f"__spline__{col}__offset"

    def _segments(self, col: str) -> tuple[np.ndarray, np.ndarray, list[float]]:
        """Knot and polynomial coefficients of every segment, and the segment boundaries.

        Segments are the knot intervals, plus one segment on each side for the
        ``constant``/``linear`` extrapolation (a degree-1 polynomial from the boundary knot).
        Values below the first boundary fall in segment 0, as do values in the first
        interval when there is no extrapolation segment; the last segment likewise.
        """
        base, coef = self._knots[col], self._coef[col]
        boundaries = [float(b) for b in base[1:-1]]
        if col not in self._extrapolation_values:
            return base[:-1], coef, boundaries
        lo, lo_slope, hi, hi_slope = self._extrapolation_values[col]
        if coef.shape[2] < 2:  # degree 0: room for the extrapolation slope
            coef = np.concatenate([coef, np.zeros_like(coef)], axis=2)
        edge = np.zeros((2, *coef.shape[1:]))
        edge[0, :, 0], edge[0, :, 1] = lo, lo_slope
        edge[1, :, 0], edge[1, :, 1] = hi, hi_slope
        knots = np.concatenate([[base[0]], base[:-1], [base[-1]]])
        return knots, np.concatenate([edge[:1], coef, edge[1:]]), boundaries

    def _helper_exprs(self, col: str) -> list[pl.Expr]:
        """Segment index and offset from the segment's knot, shared by all basis columns."""
        base = self._knots[col]
        x = pl.col(col).cast(pl.Float64).fill_nan(None)
        if self.extrapolation == "periodic":
            x = base[0] + (x - base[0]) % (base[-1] - base[0])
        knots, _, boundaries = self._segments(col)
        above = [x >= b for b in boundaries]
        if col in self._extrapolation_values:
            above = [x >= float(base[0]), *above, x > float(base[-1])]
        segment = pl.sum_horizontal(above).cast(pl.UInt32) if above else pl.lit(0, pl.UInt32)
        interval_name, offset_name = self._helper_names(col)
        return [
            segment.alias(interval_name),
            (x - pl.lit(pl.Series(knots, dtype=pl.Float64)).gather(segment)).alias(offset_name),
        ]

    def _column_exprs(self, col: str) -> list[pl.Expr]:
        """Basis columns: Horner evaluation with each coefficient gathered by segment.

        The offset is null where the input is null or NaN, so the output is too.
        """
        _, coef, _ = self._segments(col)
        interval_name, offset_name = self._helper_names(col)
        segment, u = pl.col(interval_name), pl.col(offset_name)

        def table(values: np.ndarray) -> pl.Expr:
            if not values.any():
                return pl.lit(0.0)
            if np.all(values == values[0]):
                return pl.lit(float(values[0]))
            return pl.lit(pl.Series(values, dtype=pl.Float64)).gather(segment)

        exprs = []
        for i, name in enumerate(self._column_mapping[col]):
            expr = table(coef[:, i, -1])
            for p in range(coef.shape[2] - 2, -1, -1):
                expr = expr * u + table(coef[:, i, p])
            if coef.shape[2] == 1:  # degree 0: the offset does not enter the expression
                expr = pl.when(u.is_not_null()).then(expr)
            exprs.append(expr.alias(name))
        return exprs

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Append the spline basis features.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame.

        Returns
        -------
        pl.DataFrame
            DataFrame with the spline columns appended.

        Raises
        ------
        ValueError
            If ``extrapolation='error'`` and a value lies outside the knots.
        """
        if self.extrapolation == "error" and self._subset:
            outside = _first_row(
                X,
                [
                    ((pl.col(c) < self._knots[c][0]) | (pl.col(c) > self._knots[c][-1])).any()
                    for c in self._subset
                ],
            )
            bad = [c for c, flag in zip(self._subset, outside, strict=True) if flag]
            if bad:
                raise ValueError(
                    f"SplineFeatures: columns {bad} contain values beyond the limits of the knots."
                )
        # Two batched steps: per-column segment index and offset, then every basis column.
        helpers = [e for c in self._subset for e in self._helper_exprs(c)]
        result = X.with_columns(helpers).with_columns(
            [e for c in self._subset for e in self._column_exprs(c)]
        )
        result = result.drop([n for c in self._subset for n in self._helper_names(c)])
        if self.drop_columns:
            result = result.drop(self._subset)
        return result
