# SPDX-License-Identifier: Apache-2.0
"""Column resolution and maximum-likelihood lambda estimation for power transforms."""

from typing import Literal

import polars as pl


def resolve_power_columns(
    X: pl.DataFrame, subset: list[str] | None, lambdas: dict[str, int | float] | None
) -> list[str]:
    """Return the columns a power transform works on.

    Parameters
    ----------
    X : pl.DataFrame
        Frame being fitted.
    subset : list[str] or None
        Resolved ``subset`` (``None`` when the user gave none).
    lambdas : dict[str, int | float] or None
        Fixed lambdas given by the user.

    Returns
    -------
    list[str]
        ``subset`` followed by the ``lambdas`` keys it lacks; the ``lambdas`` keys
        when ``subset`` is None; all numeric columns when both are None.
    """
    fixed = lambdas or {}
    if subset is not None:
        return list(subset) + [col for col in fixed if col not in subset]
    if fixed:
        return list(fixed)
    return [col for col, dtype in X.schema.items() if dtype.is_numeric()]


def estimate_lambdas(
    X: pl.DataFrame, columns: list[str], method: Literal["box-cox", "yeo-johnson"]
) -> dict[str, float]:
    """Estimate the lambda of each column by maximum likelihood.

    Uses ``scipy.stats.boxcox_normmax(method="mle")`` or
    ``scipy.stats.yeojohnson_normmax``, the estimators behind
    ``sklearn.preprocessing.PowerTransformer``. Nulls and NaNs are ignored. A column
    with fewer than two distinct values gets lambda 1.

    Parameters
    ----------
    X : pl.DataFrame
        Frame being fitted.
    columns : list[str]
        Columns to estimate a lambda for.
    method : {"box-cox", "yeo-johnson"}
        Power transform family.

    Returns
    -------
    dict[str, float]
        Estimated lambda per column.
    """
    if not columns:
        return {}
    from scipy import stats  # scipy ships with scikit-learn, a core dependency

    data = X.select([pl.col(c).cast(pl.Float64).fill_nan(None) for c in columns])
    lambdas: dict[str, float] = {}
    for col in columns:
        values = data[col].drop_nulls()
        if values.n_unique() < 2:
            lambdas[col] = 1.0
            continue
        arr = values.to_numpy()
        if method == "box-cox":
            lambdas[col] = float(stats.boxcox_normmax(arr, method="mle"))
        else:
            lambdas[col] = float(stats.yeojohnson_normmax(arr))
    return lambdas
