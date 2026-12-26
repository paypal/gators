# SPDX-License-Identifier: Apache-2.0
"""The fast clip expression gives exactly what ``pl.Expr.clip`` gives."""

import math

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal, assert_series_equal

from gators.clippers import CustomClipper, GaussianClipper
from gators.clippers._base_clipper import (
    _NUMPY_ALWAYS_ROWS,
    _NUMPY_MAX_COLUMNS,
    _NUMPY_MIN_ROWS,
    _clip_expr,
    _use_numpy,
)

NAN = math.nan
VALUES = [1.0, NAN, None, -5.0, 5.0, 0.5, -0.0, None, 2.0]


def _check(s: pl.Series, lower, upper) -> None:
    df = s.to_frame()
    got = df.select(_clip_expr(s.name, lower, upper, s.dtype)).to_series()
    lo = None if lower is None or (isinstance(lower, float) and math.isnan(lower)) else lower
    hi = None if upper is None or (isinstance(upper, float) and math.isnan(upper)) else upper
    assert_series_equal(got, s.clip(lo, hi))


@pytest.mark.parametrize("dtype", [pl.Float64, pl.Float32])
@pytest.mark.parametrize(
    "bounds",
    [(-1.0, 1.0), (None, 1.0), (-1.0, None), (None, None), (NAN, 1.0), (-1.0, NAN), (2.0, -2.0)],
)
def test_matches_polars_clip(dtype, bounds):
    _check(pl.Series("a", VALUES, dtype=dtype), *bounds)


@pytest.mark.parametrize("dtype", [pl.Float64, pl.Float32])
def test_no_nulls(dtype):
    _check(pl.Series("a", [1.0, NAN, -5.0, 5.0], dtype=dtype), -1.0, 1.0)


def test_sliced_and_chunked_series():
    s = pl.Series("a", VALUES * 50)
    _check(s.slice(3, 200), -1.0, 1.0)
    chunked = pl.concat([s.slice(0, 7), s.slice(7, 100)], rechunk=False)
    assert chunked.n_chunks() > 1
    _check(chunked, -1.0, 1.0)


def test_sliced_frame_column():
    df = pl.DataFrame({"a": VALUES * 20}).slice(5, 100)
    got = df.select(_clip_expr("a", -1.0, 1.0, pl.Float64))
    assert_frame_equal(got, df.select(pl.col("a").clip(-1.0, 1.0)))


def test_int_column_keeps_polars_clip():
    s = pl.Series("a", [-10, 0, None, 10])
    _check(s, -1.5, 1.5)


def test_empty_column():
    _check(pl.Series("a", [], dtype=pl.Float64), -1.0, 1.0)


def test_lazy_and_eager_agree():
    rng = np.random.default_rng(0)
    X = pl.DataFrame({"a": rng.standard_normal(1000), "b": rng.integers(-50, 50, 1000)})
    X = X.with_columns(pl.when(pl.col("a") > 1.5).then(None).otherwise(pl.col("a")).alias("a"))
    clipper = GaussianClipper(n_sigmas=1).fit(X)
    eager = clipper.transform(X)
    assert_frame_equal(clipper.transform(X.lazy()).collect(), eager)
    lower, upper = clipper._clip_bounds["a"]
    assert_series_equal(eager["a"], X["a"].clip(lower, upper))


def test_custom_clipper_float32():
    X = pl.DataFrame({"a": pl.Series([-5.0, None, 0.5, 5.0], dtype=pl.Float32)})
    out = CustomClipper(lower_bounds={"a": -1.1}, upper_bounds={"a": 1.1}).fit_transform(X)
    assert_frame_equal(out, X.select(pl.col("a").clip(-1.1, 1.1)))


def test_use_numpy_rule():
    small = pl.DataFrame({"a": [1.0]})
    tall = pl.DataFrame({"a": np.zeros(_NUMPY_MIN_ROWS)})
    taller = pl.DataFrame({"a": np.zeros(_NUMPY_ALWAYS_ROWS)})
    assert not _use_numpy(small, 1)
    assert _use_numpy(tall, 1)
    assert not _use_numpy(tall, _NUMPY_MAX_COLUMNS + 1)
    assert _use_numpy(taller, _NUMPY_MAX_COLUMNS + 1)
    assert not _use_numpy(taller.lazy(), 1)


@pytest.mark.parametrize("inplace", [True, False])
def test_large_frame_matches_polars_clip(inplace):
    rng = np.random.default_rng(1)
    n = _NUMPY_MIN_ROWS
    X = pl.DataFrame(
        {
            "a": rng.standard_normal(n),
            "b": rng.standard_normal(n).astype(np.float32),
            "c": rng.integers(-50, 50, n),
        }
    ).with_columns(pl.when(pl.col("a") > 2).then(None).otherwise(pl.col("a")).alias("a"))
    # NaN in a column makes its Gaussian bounds NaN (no bound): kept in its own column
    X = X.with_columns(pl.when(pl.col("a") < -2).then(NAN).otherwise(pl.col("a")).alias("d"))
    clipper = GaussianClipper(n_sigmas=1, inplace=inplace, drop_columns=False).fit(X)
    out = clipper.transform(X)
    for col, (lower, upper) in clipper._clip_bounds.items():
        name = col if inplace else f"{col}__clip_gaussian"
        assert_series_equal(out[name], X[col].clip(lower, upper).alias(name))
    assert_frame_equal(clipper.transform(X.lazy()).collect(), out)
