# SPDX-License-Identifier: Apache-2.0
"""Shared helpers for the window feature generators (expanding and EWM)."""

from __future__ import annotations

import inspect
from typing import Any

import polars as pl

# Polars 1.21 renamed ``min_periods`` to ``min_samples`` in the rolling and ewm methods;
# gators supports ``polars>=1.0``, so pick the keyword the installed version accepts.
_ROLLING_MIN_KW = (
    "min_samples"
    if "min_samples" in inspect.signature(pl.Expr.rolling_mean).parameters
    else "min_periods"
)
_EWM_MIN_KW = (
    "min_samples"
    if "min_samples" in inspect.signature(pl.Expr.ewm_mean).parameters
    else "min_periods"
)


def rolling_min_kw(n: int) -> dict[str, Any]:
    """Keyword argument setting the minimum observations of a ``rolling_*`` call."""
    return {_ROLLING_MIN_KW: n}


def ewm_min_kw(n: int) -> dict[str, Any]:
    """Keyword argument setting the minimum observations of an ``ewm_*`` call."""
    return {_EWM_MIN_KW: n}


def shift_suffix(shift: int) -> str:
    """Name suffix of a shifted window feature: ``''`` for no shift, ``'_shift{k}'`` otherwise."""
    return f"_shift{shift}" if shift else ""


def numeric_columns(X: pl.DataFrame, exclude: list[str] | None = None) -> list[str]:
    """Numeric columns of ``X``, minus ``exclude`` (used for ``subset=None``)."""
    skip = set(exclude or [])
    return [c for c, dt in X.schema.items() if dt.is_numeric() and c not in skip]


def finish_window_expr(expr: pl.Expr, shift: int, by: list[str] | None, name: str) -> pl.Expr:
    """Shift a window statistic by ``shift`` rows and evaluate it per ``by`` group."""
    if shift:
        expr = expr.shift(shift)
    if by:
        expr = expr.over(by)
    return expr.alias(name)
