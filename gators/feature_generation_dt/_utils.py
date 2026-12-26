# SPDX-License-Identifier: Apache-2.0
"""Shared helpers for the datetime feature-generation transformers."""

from collections.abc import Iterable
from typing import TypeVar, cast

import polars as pl

FrameT = TypeVar("FrameT", pl.DataFrame, pl.LazyFrame)


def _collect_like(X: FrameT, lf: pl.LazyFrame) -> FrameT:
    """Return the lazy query ``lf`` built from ``X`` as the same frame type as ``X``."""
    return cast(FrameT, lf if isinstance(X, pl.LazyFrame) else lf.collect())


def _add_columns(X: FrameT, exprs: list[pl.Expr], drop: Iterable[str] = ()) -> FrameT:
    """Add ``exprs`` to ``X`` and drop ``drop`` in one lazy query.

    Going through the lazy engine lets Polars share common sub-expressions (the same
    ``dt.hour()`` or ``dt.date()`` used by several features is computed once), which
    an eager ``DataFrame.with_columns`` does not do. The result has the type of ``X``.
    """
    lf = X.lazy().with_columns(exprs)
    drop = list(drop)
    if drop:
        lf = lf.drop(drop)
    return _collect_like(X, lf)


_HAS_DAYS_IN_MONTH = hasattr(pl.col("_").dt, "days_in_month")


def _days_in_month(x: pl.Expr) -> pl.Expr:
    """Number of days in the month of ``x``.

    ``dt.days_in_month`` is several times faster than ``dt.month_end().dt.day()`` but is
    missing from older Polars releases, so fall back to the latter there.
    """
    if _HAS_DAYS_IN_MONTH:
        return x.dt.days_in_month()
    return x.dt.month_end().dt.day()  # pragma: no cover - old polars only
