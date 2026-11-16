# SPDX-License-Identifier: Apache-2.0
"""Tests for EWMFeatures (ROADMAP E3)."""

import math
import pickle

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal
from pydantic import ValidationError
from sklearn.base import clone

from gators.feature_generation import EWMFeatures
from gators.onnx_converters import OnnxNotSupportedError, to_onnx_graph


@pytest.fixture
def X():
    return pl.DataFrame({"g": ["a", "a", "b", "a", "b"], "x": [1.0, 3.0, 10.0, 7.0, 20.0]})


def _ewm_mean_adjusted(values, alpha):
    out = []
    for i in range(len(values)):
        w = np.array([(1 - alpha) ** (i - j) for j in range(i + 1)])
        out.append(float(np.dot(w, values[: i + 1]) / w.sum()))
    return out


@pytest.mark.parametrize(
    "decay, alpha",
    [({"alpha": 0.4}, 0.4), ({"com": 1.5}, 0.4), ({"span": 4.0}, 0.4), ({"half_life": 1.0}, 0.5)],
)
def test_mean_matches_reference_for_every_decay(decay, alpha):
    values = [1.0, 3.0, 10.0, 7.0]
    X = pl.DataFrame({"x": values})
    t = EWMFeatures(subset=["x"], shift=0, **decay)
    out = t.fit_transform(X)
    name = t.new_column_names_[0]
    key, value = next(iter(decay.items()))
    assert name == f"x__ewm_mean_{key}{value:g}"
    assert np.allclose(out[name].to_numpy(), _ewm_mean_adjusted(values, alpha))


def test_default_shift_and_groups(X):
    t = EWMFeatures(subset=["x"], alpha=0.5, adjust=False, by=["g"])
    out = t.fit_transform(X)
    # group a: 1, 3, 7 -> ewm 1, 2, 4.5 -> shifted None, 1, 2 ; group b: 10, 20 -> None, 10
    assert out["x__ewm_mean_alpha0.5_shift1"].to_list() == [None, 1.0, None, 2.0, 10.0]


def test_std_and_var_consistent(X):
    t = EWMFeatures(subset=["x"], func=["std", "var"], span=3.0, shift=0)
    out = t.fit_transform(X)
    std = out["x__ewm_std_span3"].to_numpy()
    var = out["x__ewm_var_span3"].to_numpy()
    mask = ~np.isnan(std)
    assert np.allclose(std[mask] ** 2, var[mask])
    assert out.schema["x__ewm_std_span3"] == pl.Float64


def test_min_periods_and_ignore_nulls():
    X = pl.DataFrame({"x": [1.0, None, 3.0, 5.0]})
    out = EWMFeatures(alpha=0.5, shift=0, min_periods=2, ignore_nulls=True).fit_transform(X)
    assert out["x__ewm_mean_alpha0.5"][0] is None
    assert out["x__ewm_mean_alpha0.5"][3] is not None


def test_auto_subset_drop_columns_and_names(X):
    t = EWMFeatures(alpha=0.5, by=["g"], drop_columns=True)
    out = t.fit_transform(X)
    assert t.subset is None and t.subset_ == ["x"]
    assert out.columns == ["g", "x__ewm_mean_alpha0.5_shift1"]
    assert t.get_feature_names_out() == out.columns


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"alpha": 0.5, "span": 3.0},
        {"alpha": 0.0},
        {"alpha": 1.5},
        {"com": -1.0},
        {"span": 0.5},
        {"half_life": 0.0},
        {"alpha": 0.5, "func": ["max"]},
        {"alpha": 0.5, "func": []},
    ],
)
def test_invalid_params(kwargs):
    with pytest.raises(ValidationError):
        EWMFeatures(**kwargs)


def test_clone_pickle(X):
    t = EWMFeatures(subset=["x"], half_life=2.0, func=["mean", "std"]).fit(X)
    expected = t.transform(X)
    assert_frame_equal(clone(t).fit_transform(X), expected)
    assert_frame_equal(pickle.loads(pickle.dumps(t)).transform(X), expected)
    assert not math.isnan(expected["x__ewm_mean_half_life2_shift1"][1])


def test_onnx_not_supported(X):
    t = EWMFeatures(subset=["x"], alpha=0.5).fit(X)
    with pytest.raises(OnnxNotSupportedError):
        to_onnx_graph(t)
