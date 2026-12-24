# SPDX-License-Identifier: Apache-2.0
"""Sample-weight support shared by the ``fit`` methods.

Two properties hold for every weighted statistic: a row of weight 0 counts as absent, and
an integer weight ``k`` counts as ``k`` copies of the row. Quantiles are the averaged
inverted CDF, the definition scikit-learn uses for its weighted quantiles; it equals the
usual median at 0.5.
"""

from typing import Any

import numpy as np
import polars as pl

WEIGHT = "__sample_weight__"


def check_sample_weight(sample_weight: Any, n_rows: int) -> pl.Series:
    """Return ``sample_weight`` as a Float64 Series named ``WEIGHT``.

    Raises
    ------
    ValueError
        If the weights are not one finite, non-negative number per row, or are all zero.
    """
    if isinstance(sample_weight, pl.Series):
        weights = sample_weight.cast(pl.Float64).to_numpy()
    else:
        weights = np.asarray(sample_weight, dtype=np.float64)
    if weights.shape != (n_rows,):
        raise ValueError(
            f"sample_weight must hold one weight per row: expected shape ({n_rows},), "
            f"got {weights.shape}."
        )
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("sample_weight must hold finite, non-negative numbers.")
    if n_rows and not weights.any():
        raise ValueError("sample_weight must hold at least one positive weight.")
    return pl.Series(WEIGHT, weights, dtype=pl.Float64)


def weighted_rows(
    X: pl.DataFrame, y: Any, sample_weight: Any
) -> tuple[pl.DataFrame, Any, pl.Series]:
    """Validate the weights and drop the rows of weight 0 from ``X``, ``y`` and the weights."""
    weights = check_sample_weight(sample_weight, len(X))
    keep = weights > 0
    if not keep.all():
        X = X.filter(keep)
        weights = weights.filter(keep)
        if y is not None:
            y = y.filter(keep) if isinstance(y, pl.Series) else np.asarray(y)[keep.to_numpy()]
    return X, y, weights


def weight_sum(expr: pl.Expr) -> pl.Expr:
    """Total weight of the rows where ``expr`` is not null."""
    return pl.col(WEIGHT).filter(expr.is_not_null()).sum()


def weighted_mean(expr: pl.Expr) -> pl.Expr:
    """Weighted mean of ``expr`` over its non-null rows (null when there are none)."""
    total = weight_sum(expr)
    return pl.when(total > 0).then((expr * pl.col(WEIGHT)).sum() / total)


def weighted_var(expr: pl.Expr, ddof: int = 0) -> pl.Expr:
    """Weighted variance of ``expr``, with frequency-weight degrees of freedom."""
    total = weight_sum(expr)
    centred = expr - weighted_mean(expr)
    return pl.when(total > ddof).then((centred * centred * pl.col(WEIGHT)).sum() / (total - ddof))


def weighted_quantiles(values: pl.Series, weights: pl.Series, probs: Any) -> np.ndarray:
    """Weighted quantiles of a numeric column, ignoring nulls and NaNs.

    Returns NaN for every probability when the column has no value.
    """
    x = values.cast(pl.Float64).fill_null(np.nan).to_numpy()
    w = weights.to_numpy()
    present = ~np.isnan(x)
    x, w = x[present], w[present]
    probs = np.asarray(probs, dtype=np.float64)
    if x.size == 0:
        return np.full(probs.shape, np.nan)
    order = np.argsort(x, kind="stable")
    x, cum = x[order], np.cumsum(w[order])
    target = probs * cum[-1]
    # Compare with a tolerance: cumulated weights such as 0.1 + 0.2 carry rounding errors.
    eps = 1e-12 * cum[-1]
    last = x.size - 1
    low = np.minimum(np.searchsorted(cum, target - eps, side="left"), last)
    high = np.minimum(np.searchsorted(cum, target + eps, side="right"), last)
    return np.asarray((x[low] + x[high]) / 2.0, dtype=np.float64)


def weighted_mode(values: pl.Series, weights: pl.Series) -> Any:
    """Value with the largest total weight, the smallest one on ties; None if all null."""
    counts = (
        pl.DataFrame({"value": values, WEIGHT: weights})
        .drop_nulls("value")
        .group_by("value")
        .agg(pl.col(WEIGHT).sum())
    )
    if counts.is_empty():
        return None
    top = counts.filter(pl.col(WEIGHT) >= pl.col(WEIGHT).max() * (1 - 1e-12))
    return top["value"].min()
