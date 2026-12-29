# SPDX-License-Identifier: Apache-2.0
"""Missing-value indicator columns shared by the imputers (``add_indicator=True``)."""

from __future__ import annotations

from typing import Any

import polars as pl


def indicator_name(col: str) -> str:
    """Name of the indicator column of ``col``, the same as the one ``IsNull`` creates."""
    return f"{col}__is_null"


def declare_indicators(imputer: Any) -> None:
    """Record at the end of ``fit`` the dtype of the indicator columns."""
    if imputer.add_indicator:
        imputer._output_dtypes = {
            **imputer._output_dtypes,
            **{indicator_name(col): pl.Float64() for col in imputer._subset or []},
        }


def indicator_exprs(imputer: Any, schema: Any) -> list[pl.Expr]:
    """Build the 0/1 indicator of every imputed column, empty without ``add_indicator``.

    The expressions read the values before imputation, so they belong in the same
    ``with_columns`` call as the fills. NaN counts as missing in float columns.
    """
    if not imputer.add_indicator:
        return []
    exprs = []
    for col in imputer._subset or []:
        missing = pl.col(col).is_null()
        if schema[col].is_float():
            missing = missing | pl.col(col).is_nan().fill_null(False)
        exprs.append(missing.cast(pl.Float64).alias(indicator_name(col)))
    return exprs


def indicator_columns(transformer: Any) -> dict[str, str]:
    """Map every indicator column that ``transformer`` adds to the column it describes."""
    if not getattr(transformer, "add_indicator", False):
        return {}
    return {indicator_name(col): col for col in transformer._subset or []}
