# SPDX-License-Identifier: Apache-2.0
"""Null-aware row-wise statistics built from horizontal Polars expressions.

``pl.concat_list(...).list.<agg>()`` and ``list.eval`` allocate a list per row and are
10-100x slower than horizontal expressions. These helpers keep the list semantics
(nulls ignored, ``ddof=1``, ``None`` when there are too few values) without building lists.
"""

from __future__ import annotations

import polars as pl

# Above this group size the O(k^2) rank-based median costs more than building lists.
_MAX_RANK_MEDIAN_COLUMNS = 16


Columns = list[str] | list[pl.Expr]


def _exprs(cols: Columns) -> list[pl.Expr]:
    return [pl.col(c) if isinstance(c, str) else c for c in cols]


def _floats(cols: Columns) -> list[pl.Expr]:
    return [c.cast(pl.Float64) for c in _exprs(cols)]


def row_count(cols: Columns) -> pl.Expr:
    """Number of non-null values in each row."""
    return pl.sum_horizontal([c.is_not_null() for c in _exprs(cols)])


def row_var(cols: Columns) -> pl.Expr:
    """Sample variance (``ddof=1``) of the non-null values of each row."""
    xs = _floats(cols)
    n = row_count(cols)
    mean = pl.sum_horizontal(xs) / n
    sum_sq = pl.sum_horizontal([(x - mean) ** 2 for x in xs])
    return pl.when(n > 1).then(sum_sq / (n - 1)).otherwise(None)


def row_std(cols: Columns) -> pl.Expr:
    """Sample standard deviation (``ddof=1``) of the non-null values of each row."""
    return row_var(cols).sqrt()


def row_median(cols: Columns) -> pl.Expr:
    """Median of the non-null values of each row (``None`` for an all-null row).

    Each value gets a unique rank among the non-null values of its row (ties broken by
    column position), and the median averages the values ranked ``(n-1)//2`` and ``n//2``.
    NaN sorts last, as in ``list.median``.
    """
    if len(cols) > _MAX_RANK_MEDIAN_COLUMNS:
        return pl.concat_list(_exprs(cols)).list.median()
    xs = _floats(cols)
    n = row_count(cols)
    ranks = [
        pl.sum_horizontal(
            [xs[j] <= x for j in range(i)] + [xs[j] < x for j in range(i + 1, len(xs))]
        )
        for i, x in enumerate(xs)
    ]

    def value_at(position: pl.Expr) -> pl.Expr:
        return pl.sum_horizontal(
            [
                pl.when(x.is_not_null() & (r == position)).then(x)
                for x, r in zip(xs, ranks, strict=True)
            ]
        )

    lo, hi = (n - 1) // 2, n // 2
    return pl.when(n > 0).then((value_at(lo) + value_at(hi)) / 2.0).otherwise(None)
