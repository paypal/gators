# SPDX-License-Identifier: Apache-2.0
"""Exponentially weighted moving statistics."""

from __future__ import annotations

from typing import Any, Literal

import polars as pl
from pydantic import NonNegativeInt, PositiveInt, PrivateAttr, field_validator, model_validator

from ..transformer._base_transformer import ColumnSelection, _BaseTransformer
from ._window_utils import ewm_min_kw, finish_window_expr, numeric_columns, shift_suffix

EWMFunc = Literal["mean", "std", "var"]
_DECAY_PARAMS = ("com", "span", "half_life", "alpha")


class EWMFeatures(_BaseTransformer):
    """Append exponentially weighted moving statistics (decayed history).

    For each column ``c`` of ``subset`` and each statistic ``f`` of ``func``, a
    column ``'{c}__ewm_{f}_{decay}{value}_shift{k}'`` is appended, for example
    ``'amount__ewm_mean_alpha0.3_shift1'``. Recent rows weigh more than old
    ones; set the decay with exactly one of ``com``, ``span``, ``half_life`` or
    ``alpha`` (same meaning as in ``polars.Expr.ewm_mean`` and pandas).

    The default ``shift=1`` ends the window one row before the current row, so
    the feature does not leak the row's own value. ``shift=0`` includes it and
    drops the ``_shift`` suffix.

    Rows are taken in frame order: sort by time (and group) before calling
    ``transform``. Statistics are computed on the frame passed to ``transform``;
    nothing is learned at ``fit``.

    Parameters
    ----------
    subset : list[str] or polars selector, default=None
        Numeric columns to summarise. When ``None``, every numeric column not in ``by``.
    func : list[str], default=['mean']
        Statistics among ``'mean'``, ``'std'`` and ``'var'`` (unbiased).
    com : float, default=None
        Decay as centre of mass, ``alpha = 1 / (1 + com)``, ``com >= 0``.
    span : float, default=None
        Decay as span, ``alpha = 2 / (span + 1)``, ``span >= 1``.
    half_life : float, default=None
        Decay as half-life, ``alpha = 1 - exp(-ln(2) / half_life)``, ``half_life > 0``.
    alpha : float, default=None
        Smoothing factor, ``0 < alpha <= 1``.
    adjust : bool, default=True
        Divide by the decaying sum of weights in the beginning periods (pandas ``adjust``).
    ignore_nulls : bool, default=False
        Ignore nulls when computing weights (pandas ``ignore_na``).
    min_periods : int, default=1
        Minimum number of values in the window for a non-null result.
    by : list[str], default=None
        Group columns. When set, each group has its own weighted history.
    shift : int, default=1
        Number of rows the window ends before the current row. ``0`` includes it.
    drop_columns : bool, default=False
        Drop the ``subset`` columns after appending the features.

    Attributes
    ----------
    new_column_names_ : list[str]
        Names of the generated columns.

    Notes
    -----
    ONNX export is not supported: the value of a row depends on the rows before it.

    Examples
    --------
    >>> import polars as pl
    >>> from gators.feature_generation import EWMFeatures
    >>> X = pl.DataFrame({"amount": [10.0, 20.0, 40.0]})
    >>> t = EWMFeatures(subset=["amount"], alpha=0.5, adjust=False)
    >>> t.fit_transform(X)["amount__ewm_mean_alpha0.5_shift1"].to_list()
    [None, 10.0, 15.0]
    """

    subset: ColumnSelection | None = None
    func: list[EWMFunc] = ["mean"]
    com: float | None = None
    span: float | None = None
    half_life: float | None = None
    alpha: float | None = None
    adjust: bool = True
    ignore_nulls: bool = False
    min_periods: PositiveInt = 1
    by: list[str] | None = None
    shift: NonNegativeInt = 1
    drop_columns: bool = False

    _column_mapping: dict[str, list[str]] = PrivateAttr(default_factory=dict)

    @field_validator("func")
    @classmethod
    def _check_func(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("func must not be empty.")
        return v

    @model_validator(mode="after")
    def _check_decay(self) -> EWMFeatures:
        set_params = [p for p in _DECAY_PARAMS if getattr(self, p) is not None]
        if len(set_params) != 1:
            raise ValueError(
                "EWMFeatures: set exactly one of `com`, `span`, `half_life` and `alpha` "
                f"(got {set_params or 'none'})."
            )
        value = getattr(self, set_params[0])
        valid = {
            "com": value >= 0,
            "span": value >= 1,
            "half_life": value > 0,
            "alpha": 0 < value <= 1,
        }[set_params[0]]
        if not valid:
            raise ValueError(f"EWMFeatures: invalid {set_params[0]}={value}.")
        return self

    @property
    def new_column_names_(self) -> list[str]:
        """Names of the generated columns."""
        self.check_is_fitted()
        return [n for names in self._column_mapping.values() for n in names]

    def _decay(self) -> tuple[str, float]:
        name = next(p for p in _DECAY_PARAMS if getattr(self, p) is not None)
        return name, float(getattr(self, name))

    def _name(self, col: str, fn: str) -> str:
        name, value = self._decay()
        return f"{col}__ewm_{fn}_{name}{value:g}{shift_suffix(self.shift)}"

    def fit(self, X: pl.DataFrame, y: Any = None) -> EWMFeatures:
        """Resolve the columns and record the output names.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame.
        y : ignored
            Present for sklearn compatibility.

        Returns
        -------
        EWMFeatures
            The fitted transformer.
        """
        if self._subset is None:
            self._subset = numeric_columns(X, exclude=self.by)
        self._column_mapping = {c: [self._name(c, fn) for fn in self.func] for c in self._subset}
        self._output_dtypes = {
            n: pl.Float64 for names in self._column_mapping.values() for n in names
        }
        return self

    def _stat(self, col: str, fn: str) -> pl.Expr:
        name, value = self._decay()
        kw: dict[str, Any] = {
            name: value,
            "adjust": self.adjust,
            "ignore_nulls": self.ignore_nulls,
            **ewm_min_kw(self.min_periods),
        }
        x = pl.col(col).cast(pl.Float64)
        if fn == "mean":
            return x.ewm_mean(**kw)
        if fn == "std":
            return x.ewm_std(**kw)
        return x.ewm_var(**kw)

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Append the exponentially weighted statistics.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame, sorted by time (and group).

        Returns
        -------
        pl.DataFrame
            DataFrame with the feature columns appended.
        """
        exprs = [
            finish_window_expr(self._stat(c, fn), self.shift, self.by, self._name(c, fn))
            for c in self._subset
            for fn in self.func
        ]
        result = X.with_columns(exprs)
        if self.drop_columns:
            result = result.drop(self._subset)
        return result
