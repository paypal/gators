# SPDX-License-Identifier: Apache-2.0
"""Tests for OutlierTrimmer."""

import polars as pl
import pytest
from polars.testing import assert_frame_equal, assert_series_equal

from gators.clippers import (
    CustomClipper,
    GaussianClipper,
    IQRClipper,
    MADClipper,
    OutlierTrimmer,
    QuantileClipper,
)
from gators.encoders import TargetEncoder
from gators.pipeline import Pipeline


@pytest.fixture
def X():
    return pl.DataFrame(
        {
            "a": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 100.0],
            "b": [-50.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
            "cat": ["x", "x", "x", "y", "y", "y", "x", "y", "x", "y"],
        }
    )


@pytest.fixture
def y():
    return pl.Series("y", [1, 0, 1, 0, 1, 0, 1, 0, 1, 1])


def _manual_mask(X, bounds):
    mask = pl.lit(True)
    for col, (lo, hi) in bounds.items():
        if lo is not None:
            mask = mask & (pl.col(col) >= lo)
        if hi is not None:
            mask = mask & (pl.col(col) <= hi)
    return X.select(mask).to_series()


@pytest.mark.parametrize(
    "clipper",
    [
        IQRClipper(subset=["a", "b"]),
        GaussianClipper(subset=["a", "b"], n_sigmas=1),
        MADClipper(subset=["a", "b"]),
        QuantileClipper(subset=["a", "b"], lower_quantile=0.1, upper_quantile=0.9),
        CustomClipper(lower_bounds={"b": 0.0}, upper_bounds={"a": 50.0}),
    ],
)
def test_reuses_clipper_bounds(X, y, clipper):
    trimmer = OutlierTrimmer(clipper=clipper).fit(X, y)
    reference = clipper.__sklearn_clone__().fit(X, y)
    assert trimmer.bounds_ == reference._clip_bounds
    mask = _manual_mask(X, reference._clip_bounds)
    Xt, yt = trimmer.transform_x_y(X, y)
    assert_frame_equal(Xt, X.filter(mask))
    assert_series_equal(yt, y.filter(mask))
    assert_frame_equal(trimmer.transform(X), X.filter(mask))


def test_default_iqr(X):
    trimmer = OutlierTrimmer().fit(X)
    assert set(trimmer.bounds_) == {"a", "b"}
    assert trimmer.subset_ == ["a", "b"]
    out = trimmer.transform(X)
    assert out["a"].to_list() == [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]


def test_clipper_param_not_fitted(X):
    clipper = IQRClipper(subset=["a"])
    OutlierTrimmer(clipper=clipper).fit(X)
    assert not clipper._is_fitted


@pytest.mark.parametrize(("tail", "expected"), [("left", 9), ("right", 9), ("both", 8)])
def test_tail(X, tail, expected):
    trimmer = OutlierTrimmer(clipper=IQRClipper(subset=["a", "b"]), tail=tail).fit(X)
    out = trimmer.transform(X)
    assert out.height == expected
    if tail == "left":
        assert 100.0 in out["a"].to_list()
    if tail == "right":
        assert -50.0 in out["b"].to_list()


def test_missing_values_are_kept():
    X = pl.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0, 1000.0, None, float("nan")]})
    trimmer = OutlierTrimmer(clipper=IQRClipper(subset=["a"])).fit(X.head(6))
    out = trimmer.transform(X)
    assert out.height == 7
    assert out["a"].null_count() == 1
    assert out["a"].is_nan().sum() == 1


def test_clippers_unchanged(X):
    """The clippers still cap rather than drop rows."""
    clipper = IQRClipper(subset=["a"]).fit(X)
    assert clipper.transform(X).height == X.height


def test_schema_checks_bound_columns_only(X):
    trimmer = OutlierTrimmer(clipper=IQRClipper(subset=["a"])).fit(X)
    assert trimmer.transform(X.select("a")).height == 9


def test_not_fitted(X):
    with pytest.raises(Exception, match="not fitted"):
        OutlierTrimmer().transform(X)
    with pytest.raises(Exception, match="not fitted"):
        _ = OutlierTrimmer().bounds_


def test_get_params_and_clone():
    trimmer = OutlierTrimmer(clipper=MADClipper(n_mads=2.0), tail="right")
    params = trimmer.get_params()
    assert params["tail"] == "right"
    assert isinstance(params["clipper"], MADClipper)
    cloned = trimmer.__sklearn_clone__()
    assert cloned.clipper is not trimmer.clipper
    assert cloned.clipper.n_mads == 2.0


def test_invalid_clipper():
    with pytest.raises(ValueError):
        OutlierTrimmer(clipper=TargetEncoder())


def test_pipeline_supervised_step_after_trim(X, y):
    steps = [
        ("trim", OutlierTrimmer(clipper=IQRClipper(subset=["a", "b"]))),
        ("te", TargetEncoder(subset=["cat"])),
    ]
    pipe = Pipeline(steps=steps)
    out = pipe.fit_transform(X, y)
    mask = _manual_mask(X, IQRClipper(subset=["a", "b"]).fit(X)._clip_bounds)
    expected = TargetEncoder(subset=["cat"]).fit_transform(X.filter(mask), y.filter(mask))
    assert_frame_equal(out, expected)
    Xt, yt = pipe.transform_x_y(X, y)
    assert_frame_equal(Xt, expected)
    assert_series_equal(yt, y.filter(mask))


def test_onnx_not_supported(X):
    pytest.importorskip("onnx")
    from gators.onnx_converters import OnnxNotSupportedError, pipeline_to_onnx

    X_num = X.select("a", "b")
    pipe = Pipeline(steps=[("trim", OutlierTrimmer())]).fit(X_num)
    with pytest.raises(OnnxNotSupportedError):
        pipeline_to_onnx(pipe)
