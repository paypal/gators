# SPDX-License-Identifier: Apache-2.0
"""Column resolution and maximum-likelihood lambda estimation for power transforms."""

import math
import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

import numpy as np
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


def _var(x: np.ndarray, w: np.ndarray | None) -> float:
    """Variance of ``x``, weighted when ``w`` is given."""
    if w is None:
        return float(x.var())
    return float(np.average((x - np.average(x, weights=w)) ** 2, weights=w))


def _log_var_scaled(z: np.ndarray, buf: np.ndarray, w: np.ndarray | None = None) -> float:
    """Return ``log(var(exp(z)))`` without overflow, using ``buf`` as scratch space."""
    shift = z.max()
    np.subtract(z, shift, out=buf)
    np.exp(buf, out=buf)
    var = _var(buf, w)
    if not var > 0.0:
        return -np.inf
    return 2.0 * shift + math.log(var)


def _boxcox_neg_llf_factory(x: np.ndarray, w: np.ndarray | None = None) -> Callable[[float], float]:
    """Negative Box-Cox log-likelihood, a real-valued equivalent of ``scipy.stats.boxcox_llf``."""
    logx = np.log(x)
    sum_logx = float(logx.sum() if w is None else logx @ w)
    n = float(x.size if w is None else w.sum())
    buf = np.empty_like(logx)
    log_var_lambda0 = math.log(_var(logx, w))

    def neg_llf(lmb: float) -> float:
        if lmb == 0:
            logvar = log_var_lambda0
        else:
            np.multiply(logx, lmb, out=buf)
            logvar = _log_var_scaled(buf, buf, w) - 2.0 * math.log(abs(lmb))
        return -((lmb - 1.0) * sum_logx - n / 2.0 * logvar)

    return neg_llf


def _yeojohnson_neg_llf_factory(
    x: np.ndarray, w: np.ndarray | None = None
) -> Callable[[float], float]:
    """Negative Yeo-Johnson log-likelihood, a real-valued equivalent of
    ``scipy.stats.yeojohnson_llf`` (infinite likelihoods are rejected, as in scipy)."""
    eps = np.finfo(np.float64).eps
    n = float(x.size if w is None else w.sum())
    pos = x >= 0
    signed_log1p = np.sign(x) * np.log1p(np.abs(x))
    signed_log1p_sum = float(signed_log1p.sum() if w is None else signed_log1p @ w)
    all_pos, all_neg = bool(pos.all()), bool((~pos).all())
    if all_pos:
        base = np.log1p(x)
    elif all_neg:
        base = np.log1p(-x)
    else:
        log1p_pos, log1p_neg = np.log1p(x[pos]), np.log1p(-x[~pos])
        out = np.empty_like(x)
    buf = np.empty_like(x)

    def neg_llf(lmb: float) -> float:
        if all_pos or all_neg:
            power = lmb if all_pos else 2.0 - lmb
            if abs(power) < eps:
                logvar = math.log(_var(base, w))
            else:
                np.multiply(base, power, out=buf)
                logvar = _log_var_scaled(buf, buf, w) - 2.0 * math.log(abs(power))
        else:
            if abs(lmb) < eps:
                out[pos] = log1p_pos
            else:
                out[pos] = np.expm1(lmb * log1p_pos) / lmb
            if abs(lmb - 2) > eps:
                out[~pos] = -np.expm1((2 - lmb) * log1p_neg) / (2 - lmb)
            else:
                out[~pos] = -log1p_neg
            sigma = _var(out, w)
            logvar = math.log(sigma) if sigma >= np.finfo(np.float64).smallest_normal else -np.inf
        llf = -n / 2.0 * logvar + (lmb - 1.0) * signed_log1p_sum
        if not np.isfinite(llf):
            return np.inf  # scipy rejects infinite likelihoods
        return -llf

    return neg_llf


def _yeojohnson_bounds(x: np.ndarray) -> tuple[float, float]:
    """Search bounds of ``scipy.stats.yeojohnson_normmax`` (safe from over/underflow)."""
    finfo = np.finfo(np.float64)
    log1p_max_x = math.log1p(20 * float(np.max(np.abs(x))))
    log_eps = math.log(finfo.eps)
    lb = (math.log(finfo.tiny) - log_eps) / 2 / log1p_max_x
    ub = (math.log(finfo.max) + log_eps) / 2 / log1p_max_x
    if np.all(x < 0):
        return 2 - ub, 2 - lb
    if np.any(x < 0):
        return max(2 - ub, lb), min(2 - lb, ub)
    return lb, ub


_BOXCOX_MAX = np.finfo(np.float64).max / 10000


def _boxcox_overflows(x: np.ndarray, lmb: float) -> bool:
    """Whether ``lmb`` makes the most extreme value overflow, as checked by scipy."""
    from scipy import special

    xmax, xmin = float(x.max()), float(x.min())
    if xmin >= 1:
        x_treme = xmax
    elif xmax <= 1:
        x_treme = xmin
    else:
        big = special.boxcox(xmax, lmb) > abs(special.boxcox(xmin, lmb))
        x_treme = xmax if big else xmin
    return not abs(special.boxcox(x_treme, lmb)) <= _BOXCOX_MAX


def _estimate_one(
    arr: np.ndarray,
    method: Literal["box-cox", "yeo-johnson"],
    w: np.ndarray | None = None,
) -> float:
    """Maximum-likelihood lambda of one column without nulls/NaNs."""
    from scipy import optimize, stats

    if not np.all(np.isfinite(arr)) or (method == "box-cox" and np.any(arr <= 0)):
        # Let scipy raise its usual error for invalid data.
        if method == "box-cox":
            return float(stats.boxcox_normmax(arr, method="mle"))
        return float(stats.yeojohnson_normmax(arr))
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if method == "box-cox":
            lmb = float(optimize.brent(_boxcox_neg_llf_factory(arr, w), brack=(-2.0, 2.0)))
            if _boxcox_overflows(arr, lmb):
                # Rare: scipy constrains lambda to avoid overflow; defer to it.
                if w is not None:  # scipy takes no weights: bisect to the same bound
                    return float(
                        optimize.bisect(
                            lambda v: 1.0 if _boxcox_overflows(arr, v) else -1.0, 0, lmb
                        )
                    )
                return float(stats.boxcox_normmax(arr, method="mle"))
            return lmb
        lb, ub = _yeojohnson_bounds(arr)
        return float(optimize.fminbound(_yeojohnson_neg_llf_factory(arr, w), lb, ub, xtol=1.48e-08))


def estimate_lambdas(
    X: pl.DataFrame,
    columns: list[str],
    method: Literal["box-cox", "yeo-johnson"],
    weights: pl.Series | None = None,
) -> dict[str, float]:
    """Estimate the lambda of each column by maximum likelihood.

    Gives the lambdas of ``scipy.stats.boxcox_normmax(method="mle")`` and
    ``scipy.stats.yeojohnson_normmax``, the estimators behind
    ``sklearn.preprocessing.PowerTransformer``: the same optimizer, bracket and bounds,
    with a real-valued, overflow-safe log-likelihood that is an order of magnitude
    faster than scipy's complex ``logsumexp`` one. Columns are estimated in parallel
    threads (NumPy releases the GIL). Nulls and NaNs are ignored. A column with fewer
    than two distinct values gets lambda 1.

    Parameters
    ----------
    X : pl.DataFrame
        Frame being fitted.
    columns : list[str]
        Columns to estimate a lambda for.
    method : {"box-cox", "yeo-johnson"}
        Power transform family.
    weights : pl.Series, default=None
        Positive weight of each row in the likelihood.

    Returns
    -------
    dict[str, float]
        Estimated lambda per column.
    """
    if not columns:
        return {}
    data = X.select([pl.col(c).cast(pl.Float64).fill_nan(None) for c in columns])
    n_unique = data.select(pl.all().drop_nulls().n_unique()).row(0)
    lambdas: dict[str, float] = {}
    todo: list[str] = []
    for col, n in zip(columns, n_unique, strict=True):
        if n < 2:
            lambdas[col] = 1.0
        else:
            todo.append(col)

    def _run(col: str) -> float:
        values = data[col]
        w = None if weights is None else weights.filter(values.is_not_null()).to_numpy()
        return _estimate_one(values.drop_nulls().to_numpy(), method, w)

    workers = min(len(todo), os.cpu_count() or 1)
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_run, todo))
    else:
        results = [_run(col) for col in todo]
    lambdas.update(zip(todo, results, strict=True))
    return {col: lambdas[col] for col in columns}
