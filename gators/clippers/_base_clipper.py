# SPDX-License-Identifier: Apache-2.0
import math
from typing import Any

import numpy as np
import polars as pl
import pyarrow as pa
from pydantic import PrivateAttr

from ..transformer._base_transformer import ColumnSelection, _BaseTransformer, _schema

_NUMPY_FLOATS: dict[Any, type[np.floating]] = {pl.Float32: np.float32, pl.Float64: np.float64}

# ``np.clip`` beats Polars' float ``clip`` per element by ~10x, but each column costs a
# Python call that holds the GIL, while Polars clips columns in parallel. Measured on
# 16 cores: NumPy wins from 100k rows with few float columns, and from 500k rows at
# any column count; below that, Polars' own ``clip`` is as fast or faster.
_NUMPY_MIN_ROWS = 100_000
_NUMPY_MAX_COLUMNS = 16
_NUMPY_ALWAYS_ROWS = 500_000


def _use_numpy(X: pl.DataFrame | pl.LazyFrame, n_float_columns: int) -> bool:
    """Return True when clipping the float columns of ``X`` with NumPy is faster."""
    if not isinstance(X, pl.DataFrame):  # lazy: height unknown, keep the Polars kernel
        return False
    if X.height >= _NUMPY_ALWAYS_ROWS:
        return True
    return X.height >= _NUMPY_MIN_ROWS and n_float_columns <= _NUMPY_MAX_COLUMNS


def _as_bound(value: float | None) -> float | None:
    """Return ``value``, or None when it is missing or NaN (both mean "no bound")."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return value


def _numpy_clip(s: pl.Series, lower: float | None, upper: float | None) -> pl.Series:
    """Clip a float Series with NumPy, keeping its nulls, NaNs and dtype.

    Polars' two-sided float ``clip`` is several times slower than ``np.clip`` on the
    values buffer. Nulls are kept by reusing the Arrow validity bitmap as is.
    """
    np_dtype = _NUMPY_FLOATS[s.dtype.base_type()]
    lo: Any = None if lower is None else np_dtype(lower)
    hi: Any = None if upper is None else np_dtype(upper)
    if s.null_count() == 0:
        return pl.Series(s.name, np.clip(s.to_numpy(), lo, hi), dtype=s.dtype)
    arr = s.rechunk().to_arrow()
    if isinstance(arr, pa.ChunkedArray):  # pragma: no cover - rechunk gives one chunk
        arr = arr.combine_chunks()
    validity, data = arr.buffers()
    values = np.frombuffer(data, dtype=np_dtype, count=arr.offset + len(arr))
    clipped = np.clip(values, lo, hi)
    out = pa.Array.from_buffers(
        arr.type, len(arr), [validity, pa.py_buffer(clipped)], arr.null_count, arr.offset
    )
    return pl.Series(s.name, out, dtype=s.dtype)


def _clip_expr(
    col: str, lower: float | None, upper: float | None, dtype: Any, use_numpy: bool = True
) -> pl.Expr:
    """Return an expression clipping ``col`` to ``[lower, upper]``.

    Same result as ``pl.col(col).clip(lower, upper)``. With ``use_numpy``, float
    columns go through ``np.clip`` (about 10x faster on large frames); other dtypes,
    and the ``lower > upper`` case where NumPy and Polars disagree, use Polars' ``clip``.
    """
    lower, upper = _as_bound(lower), _as_bound(upper)
    expr = pl.col(col)
    if lower is None and upper is None:
        return expr
    inverted = lower is not None and upper is not None and lower > upper
    if use_numpy and dtype is not None and dtype.is_float() and not inverted:
        return expr.map_batches(
            lambda s: _numpy_clip(s, lower, upper), return_dtype=dtype, is_elementwise=True
        )
    return expr.clip(lower_bound=lower, upper_bound=upper)


class _BaseClipper(_BaseTransformer):
    """Base class for clippers that cap values based on specified bounds.

    This abstract class provides common functionality for clippers that apply
    value capping based on various criteria (e.g., quantiles, MAD, Gaussian).
    Subclasses must implement the specific logic to compute clipping bounds and
    apply the clipping transformation.

    Parameters
    ----------
    inplace : bool, default=True
        If True, clip values in the original columns.
        If False, create new columns with appropriate suffixes.
    drop_columns : bool, default=True
        If inplace=False, whether to drop the original columns after clipping.
        Ignored when inplace=True.

    """

    drop_columns: bool = True
    subset: ColumnSelection | None = None
    inplace: bool = True
    _clip_bounds: dict[str, tuple[float | None, float | None]] = PrivateAttr(default_factory=dict)
    _column_mapping: dict[str, list[str]] = PrivateAttr(default_factory=dict)

    def _clip_exprs(self, X: pl.DataFrame | pl.LazyFrame, columns: list[str]) -> list[pl.Expr]:
        """Return one clipping expression per column, named per ``inplace``."""
        schema = _schema(X)
        n_floats = sum(1 for c in columns if (dt := schema.get(c)) is not None and dt.is_float())
        use_numpy = _use_numpy(X, n_floats)
        exprs = []
        for col in columns:
            lower, upper = self._clip_bounds[col]
            expr = _clip_expr(col, lower, upper, schema.get(col), use_numpy)
            exprs.append(expr.alias(col if self.inplace else self._column_mapping[col][0]))
        return exprs

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Transform the input DataFrame by clipping values to the fitted bounds.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame with numeric columns.

        Returns
        -------
        pl.DataFrame
            DataFrame with clipped numeric columns.
        """
        assert self._subset is not None
        columns = list(self._subset) if self.inplace else list(self._column_mapping)
        X = X.with_columns(self._clip_exprs(X, columns))
        if not self.inplace and self.drop_columns:
            return X.drop(self._subset)
        return X
