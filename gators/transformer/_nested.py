# SPDX-License-Identifier: Apache-2.0
"""Helpers shared by the transformers that read List and Array columns."""

from typing import Any

import polars as pl


def is_list(dtype: Any) -> bool:
    """Return True for a ``pl.List`` or ``pl.Array`` dtype."""
    return isinstance(dtype, (pl.List, pl.Array))


def inner_dtype(dtype: Any) -> Any:
    """Return the dtype of the elements :func:`list_expr` gives for a list column."""
    if isinstance(dtype, pl.Array) and len(dtype.shape) > 1:
        return pl.Array(dtype.inner, dtype.shape[1:])
    return dtype.inner


def list_expr(col: str, dtype: Any, actual: Any = None) -> pl.Expr:
    """Return ``col`` as a List expression, with Categorical and Enum elements as strings.

    ``dtype`` is the fitted dtype. An all-null column may arrive as ``pl.Null``: pass its
    dtype as ``actual`` to have it cast back.
    """
    expr = pl.col(col)
    if actual == pl.Null:
        expr = expr.cast(dtype)
    if isinstance(dtype, pl.Array):
        expr = expr.arr.to_list()
    if inner_dtype(dtype).base_type() in (pl.Categorical, pl.Enum):
        expr = expr.cast(pl.List(pl.String))
    return expr


def list_columns(name: str, schema: Any, subset: list[str] | None) -> list[str]:
    """Return ``subset``, or every List and Array column when it is None.

    Raises
    ------
    TypeError
        If a column of ``subset`` is not a List or Array column.
    """
    if subset is None:
        return [col for col, dtype in schema.items() if is_list(dtype)]
    wrong = {col: schema[col] for col in subset if not is_list(schema[col])}
    if wrong:
        raise TypeError(f"{name}: expected List or Array columns, got {wrong}.")
    return subset
