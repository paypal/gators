# SPDX-License-Identifier: Apache-2.0
"""Expanding (cumulative) window statistics."""

from __future__ import annotations

from typing import Any, Literal

import polars as pl
from pydantic import NonNegativeInt, PositiveInt, PrivateAttr, field_validator

from ..transformer._base_transformer import ColumnSelection, _BaseTransformer
from ._window_utils import finish_window_expr, numeric_columns, rolling_min_kw, shift_suffix

ExpandingFunc = Literal["mean", "std", "var", "min", "max", "sum", "count"]


# Rolling window length used for an expanding window. A window at least as long as the
# frame covers every earlier row; a fixed bound (rather than the frame's height) keeps
# ``transform`` lazy. Polars gives the same results and speed for any window this long.
_EXPANDING_WINDOW = 2**40


class ExpandingWindowFeatures(_BaseTransformer):
    """Append expanding-window statistics: each row sees every row before it.

    For each column ``c`` of ``subset`` and each statistic ``f`` of ``func``, a
    column ``'{c}__expanding_{f}_shift{k}'`` holds ``f`` over all rows from the
    start of the frame (or of the ``by`` group) up to ``k = shift`` rows before
    the current one. With ``shift=0`` the current row is included and the
    suffix is dropped (``'{c}__expanding_{f}'``).

    The default ``shift=1`` excludes the current row, so the feature only uses
    information available before the row: a window that includes the current
    row leaks it into the feature (for example, its own fraud amount).

    Rows are taken in frame order: sort by time (and group) before calling
    ``transform``. Statistics are computed on the frame passed to ``transform``;
    nothing is learned at ``fit``.

    Parameters
    ----------
    subset : list[str] or polars selector, default=None
        Numeric columns to summarise. When ``None``, every numeric column not in ``by``.
    func : list[str], default=['mean']
        Statistics among ``'mean'``, ``'std'``, ``'var'``, ``'min'``, ``'max'``,
        ``'sum'`` and ``'count'`` (number of non-null values). ``std`` and ``var``
        use ``ddof=1``.
    by : list[str], default=None
        Group columns. When set, each group has its own expanding window.
    shift : int, default=1
        Number of rows the window ends before the current row. ``0`` includes it.
    min_periods : int, default=1
        Minimum number of non-null values in the window for a non-null result
        (does not apply to ``count``).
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
    >>> from gators.feature_generation import ExpandingWindowFeatures
    >>> X = pl.DataFrame({"user": [1, 1, 2, 1, 2], "amount": [10.0, 20.0, 5.0, 30.0, 7.0]})
    >>> t = ExpandingWindowFeatures(subset=["amount"], func=["mean", "max"], by=["user"])
    >>> t.fit_transform(X).select("amount__expanding_mean_shift1", "amount__expanding_max_shift1").rows()
    [(None, None), (10.0, 10.0), (None, None), (15.0, 20.0), (5.0, 5.0)]
    """

    subset: ColumnSelection | None = None
    func: list[ExpandingFunc] = ["mean"]
    by: list[str] | None = None
    shift: NonNegativeInt = 1
    min_periods: PositiveInt = 1
    drop_columns: bool = False

    _column_mapping: dict[str, list[str]] = PrivateAttr(default_factory=dict)

    @field_validator("func")
    @classmethod
    def _check_func(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("func must not be empty.")
        return v

    @property
    def new_column_names_(self) -> list[str]:
        """Names of the generated columns."""
        self.check_is_fitted()
        return [n for names in self._column_mapping.values() for n in names]

    def _name(self, col: str, fn: str) -> str:
        return f"{col}__expanding_{fn}{shift_suffix(self.shift)}"

    def fit(self, X: pl.DataFrame, y: Any = None) -> ExpandingWindowFeatures:
        """Resolve the columns and record the output names.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame.
        y : ignored
            Present for sklearn compatibility.

        Returns
        -------
        ExpandingWindowFeatures
            The fitted transformer.
        """
        if self._subset is None:
            self._subset = numeric_columns(X, exclude=self.by)
        self._column_mapping = {c: [self._name(c, fn) for fn in self.func] for c in self._subset}
        self._output_dtypes = {
            self._name(c, fn): pl.Int64 if fn == "count" else pl.Float64
            for c in self._subset
            for fn in self.func
        }
        return self

    def _stat(self, col: str, fn: str, window: int) -> pl.Expr:
        if fn == "count":
            return pl.col(col).is_not_null().cast(pl.Int64).cum_sum()
        x = pl.col(col).cast(pl.Float64)
        # A rolling window as long as the frame is an expanding window, and unlike the
        # cum_* methods it carries the running value through null rows.
        kw = rolling_min_kw(self.min_periods)
        if fn == "mean":
            return x.rolling_mean(window_size=window, **kw)
        if fn == "std":
            return x.rolling_std(window_size=window, **kw)
        if fn == "var":
            return x.rolling_var(window_size=window, **kw)
        if fn == "min":
            return x.rolling_min(window_size=window, **kw)
        if fn == "max":
            return x.rolling_max(window_size=window, **kw)
        return x.rolling_sum(window_size=window, **kw)

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Append the expanding-window statistics.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame, sorted by time (and group).

        Returns
        -------
        pl.DataFrame
            DataFrame with the feature columns appended.
        """
        window = _EXPANDING_WINDOW
        exprs = [
            finish_window_expr(self._stat(c, fn, window), self.shift, self.by, self._name(c, fn))
            for c in self._subset
            for fn in self.func
        ]
        result = X.with_columns(exprs)
        if self.drop_columns:
            result = result.drop(self._subset)
        return result
