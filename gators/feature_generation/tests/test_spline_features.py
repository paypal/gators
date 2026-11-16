# SPDX-License-Identifier: Apache-2.0
"""Tests for SplineFeatures (ROADMAP E4), checked against sklearn's SplineTransformer."""

import pickle

import numpy as np
import polars as pl
import polars.selectors as cs
import pytest
from polars.testing import assert_frame_equal
from pydantic import ValidationError
from sklearn.base import clone
from sklearn.preprocessing import SplineTransformer

from gators.feature_generation import SplineFeatures

RNG = np.random.default_rng(0)
TRAIN = np.c_[RNG.normal(size=60), RNG.uniform(-3.0, 5.0, size=60)]
# Points inside, on and beyond the training range.
TEST = np.c_[
    np.r_[np.linspace(-4.0, 4.0, 41), TRAIN[:, 0].min(), TRAIN[:, 0].max()],
    np.r_[np.linspace(-6.0, 9.0, 41), TRAIN[:, 1].min(), TRAIN[:, 1].max()],
]


def _frame(arr):
    return pl.DataFrame({"a": arr[:, 0], "b": arr[:, 1]})


def _compare(params, train=TRAIN, test=TEST):
    # One sklearn transformer per column: with extrapolation='linear' and degree <= 1,
    # sklearn's transform increments `degree` inside its per-feature loop, which shifts
    # the boundaries it uses for the second and later features.
    expected = np.hstack(
        [
            SplineTransformer(**params).fit(train[:, [i]]).transform(test[:, [i]])
            for i in range(train.shape[1])
        ]
    )
    t = SplineFeatures(**params, drop_columns=True).fit(_frame(train))
    out = t.transform(_frame(test))
    assert out.shape == expected.shape
    np.testing.assert_allclose(out.to_numpy(), expected, rtol=0, atol=1e-10)
    return t


@pytest.mark.parametrize("extrapolation", ["constant", "linear", "continue", "periodic"])
@pytest.mark.parametrize("degree", [0, 1, 2, 3])
@pytest.mark.parametrize("knots", ["uniform", "quantile"])
@pytest.mark.parametrize("include_bias", [True, False])
def test_matches_sklearn(extrapolation, degree, knots, include_bias):
    if degree == 0 and extrapolation == "constant":
        pytest.skip("sklearn's SplineTransformer fails here; see test_degree_zero_constant")
    _compare(
        {
            "n_knots": 5,
            "degree": degree,
            "knots": knots,
            "extrapolation": extrapolation,
            "include_bias": include_bias,
        }
    )


@pytest.mark.parametrize("n_knots", [2, 3, 8])
def test_matches_sklearn_n_knots(n_knots):
    _compare({"n_knots": n_knots, "degree": 3, "extrapolation": "linear"})


def test_error_extrapolation():
    params = {"n_knots": 4, "degree": 3, "extrapolation": "error"}
    inside = TRAIN[:10]
    _compare(params, test=inside)
    t = SplineFeatures(**params).fit(_frame(TRAIN))
    with pytest.raises(ValueError, match="beyond the limits"):
        t.transform(_frame(TEST))


def test_explicit_knots_list_and_dict():
    knots = [-2.0, -0.5, 1.0, 3.0]
    sk = SplineTransformer(knots=np.c_[knots, knots], degree=2).fit(TRAIN)
    t = SplineFeatures(knots=knots, degree=2, drop_columns=True).fit(_frame(TRAIN))
    np.testing.assert_allclose(t.transform(_frame(TEST)).to_numpy(), sk.transform(TEST), atol=1e-10)
    assert t.knots_ == {"a": knots, "b": knots}

    t = SplineFeatures(knots={"a": knots, "b": [0.0, 1.0]}, degree=1).fit(_frame(TRAIN))
    assert len(t.new_column_names_) == (4 + 1 - 1) + (2 + 1 - 1)


def test_names_dtypes_and_feature_names():
    t = SplineFeatures(subset=["a"], n_knots=4, degree=2)
    out = t.fit_transform(_frame(TRAIN))
    names = [f"a__spline_{i}" for i in range(5)]
    assert out.columns == ["a", "b", *names]
    assert t.new_column_names_ == names
    assert t.get_feature_names_out() == out.columns
    assert all(out.schema[n] == pl.Float64 for n in names)
    assert t._output_dtypes == dict.fromkeys(names, pl.Float64)


def test_bases_sum_to_one_inside_knots():
    out = SplineFeatures(drop_columns=True).fit_transform(_frame(TRAIN))
    np.testing.assert_allclose(out.select(cs.starts_with("a__")).sum_horizontal(), 1.0)


def test_nulls_and_nan_give_null_features():
    X = pl.DataFrame({"x": [0.0, 1.0, 2.0, 3.0]})
    t = SplineFeatures(n_knots=3, degree=2).fit(X)
    out = t.transform(pl.DataFrame({"x": [None, float("nan"), 1.5]}))
    for name in t.new_column_names_:
        assert out[name][0] is None
        assert out[name][1] is None
        assert out[name][2] is not None


def test_integer_column_and_auto_subset():
    X = pl.DataFrame({"n": [0, 1, 2, 3, 4], "s": ["a", "b", "c", "d", "e"]})
    t = SplineFeatures(n_knots=3, degree=1)
    out = t.fit_transform(X)
    assert t.subset is None and t.subset_ == ["n"]
    expected = SplineTransformer(n_knots=3, degree=1).fit_transform(np.arange(5.0)[:, None])
    np.testing.assert_allclose(out.select(cs.starts_with("n__")).to_numpy(), expected, atol=1e-12)


@pytest.mark.parametrize(
    "X, kwargs, match",
    [
        (pl.DataFrame({"x": [1.0, 1.0]}), {}, "strictly increasing"),
        (pl.DataFrame({"x": [0.0, 0.0, 0.0, 1.0]}), {"knots": "quantile"}, "strictly increasing"),
        (pl.DataFrame({"x": [None, None]}, schema={"x": pl.Float64}), {}, "no non-null"),
        (pl.DataFrame({"x": [0.0, 1.0]}), {"n_knots": 3, "extrapolation": "periodic"}, "degree < n_knots"),
        (pl.DataFrame({"x": [0.0, 1.0]}), {"knots": {"y": [0.0, 1.0]}}, "no entry"),
    ],
)
def test_fit_errors(X, kwargs, match):
    with pytest.raises(ValueError, match=match):
        SplineFeatures(**kwargs).fit(X)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_knots": 1},
        {"degree": -1},
        {"knots": [1.0]},
        {"knots": [0.0, 2.0, 1.0]},
        {"knots": {"a": [0.0, 0.0]}},
        {"extrapolation": "wrap"},
    ],
)
def test_invalid_params(kwargs):
    with pytest.raises(ValidationError):
        SplineFeatures(**kwargs)


def test_fit_keeps_params_clone_pickle_refit():
    X = _frame(TRAIN)
    t = SplineFeatures(knots="quantile").fit(X)
    assert t.get_params()["subset"] is None and t.knots == "quantile"
    expected = t.transform(X)
    assert_frame_equal(clone(t).fit_transform(X), expected)
    assert_frame_equal(pickle.loads(pickle.dumps(t)).transform(X), expected)
    t.fit(X.select("b"))
    assert t.subset_ == ["b"] and list(t.knots_) == ["b"]
