# SPDX-License-Identifier: Apache-2.0
"""Tests for FunctionTransformer (ROADMAP E1)."""

import math
import pickle

import numpy as np
import polars as pl
import polars.selectors as cs
import pytest
from polars.testing import assert_frame_equal
from pydantic import ValidationError
from sklearn.base import clone

from gators.feature_generation import FunctionTransformer
from gators.feature_generation.function_transformer import _NAMED_FUNCTIONS
from gators.pipeline import Pipeline


def double_it(e: pl.Expr) -> pl.Expr:
    return e * 2


@pytest.fixture
def X():
    return pl.DataFrame(
        {
            "a": [1.0, 4.0, 9.0, None],
            "b": [-2, 0, 3, 5],
            "s": ["x", "y", "z", "w"],
        }
    )


def test_named_function_inplace_on_auto_detected_numeric(X):
    t = FunctionTransformer(func="sqrt")
    out = t.fit_transform(X)
    assert t.subset is None
    assert t.subset_ == ["a", "b"]
    assert out.columns == ["a", "b", "s"]
    assert out["a"].to_list() == [1.0, 2.0, 3.0, None]
    assert out["b"].dtype == pl.Float64
    assert out["s"].to_list() == X["s"].to_list()


@pytest.mark.parametrize("name", sorted(_NAMED_FUNCTIONS))
def test_every_named_function_matches_numpy(name):
    x = np.array([0.25, 0.5, 2.0, 3.0])
    X = pl.DataFrame({"x": x})
    numpy_funcs = {
        "abs": np.abs,
        "exp": np.exp,
        "log": np.log,
        "log1p": np.log1p,
        "log2": np.log2,
        "log10": np.log10,
        "sqrt": np.sqrt,
        "cbrt": np.cbrt,
        "square": np.square,
        "reciprocal": np.reciprocal,
        "sign": np.sign,
        "sin": np.sin,
        "cos": np.cos,
        "tanh": np.tanh,
    }
    out = FunctionTransformer(func=name).fit_transform(X)
    assert np.allclose(out["x"].to_numpy(), numpy_funcs[name](x))


def test_not_inplace_appends_with_default_suffix(X):
    t = FunctionTransformer(func="abs", subset=["b"], inplace=False)
    out = t.fit_transform(X)
    assert out.columns == ["a", "b", "s", "b__abs"]
    assert out["b__abs"].to_list() == [2.0, 0.0, 3.0, 5.0]
    assert out["b"].to_list() == [-2, 0, 3, 5]
    assert t.new_column_names_ == {"b": "b__abs"}
    assert t.get_feature_names_out() == out.columns


def test_callable_keeps_dtype_and_uses_its_name(X):
    t = FunctionTransformer(func=double_it, subset=["b"], inplace=False)
    out = t.fit_transform(X)
    assert out["b__double_it"].to_list() == [-4, 0, 6, 10]
    assert out["b__double_it"].dtype == pl.Int64
    assert t._output_dtypes == {"b__double_it": pl.Int64}


def test_lambda_suffix_and_custom_suffix(X):
    t = FunctionTransformer(func=lambda e: e + 1, subset=["b"], inplace=False)
    assert t.fit_transform(X).columns[-1] == "b__func"
    t = FunctionTransformer(func=lambda e: e + 1, subset=["b"], inplace=False, suffix="p1")
    assert t.fit_transform(X).columns[-1] == "b__p1"


def test_selector_subset(X):
    t = FunctionTransformer(func="square", subset=cs.integer())
    out = t.fit_transform(X)
    assert t.subset_ == ["b"]
    assert out["b"].to_list() == [4.0, 0.0, 9.0, 25.0]


def test_exprs_append_and_overwrite(X):
    t = FunctionTransformer(
        exprs={"a": pl.col("a").fill_null(0.0), "ab": pl.col("a") * pl.col("b")}
    )
    out = t.fit_transform(X)
    assert out.columns == ["a", "b", "s", "ab"]
    assert out["a"].to_list() == [1.0, 4.0, 9.0, 0.0]
    assert out["ab"].to_list() == [-2.0, 0.0, 27.0, None]
    assert t.get_feature_names_out() == ["a", "b", "s", "ab"]
    assert t._output_dtypes == {"a": pl.Float64, "ab": pl.Float64}


def test_exprs_are_stateless(X):
    """Aggregations are evaluated on the transform frame, not learned at fit."""
    t = FunctionTransformer(exprs={"centered": pl.col("b") - pl.col("b").mean()}).fit(X)
    other = pl.DataFrame({"a": [0.0, 0.0], "b": [10, 20], "s": ["p", "q"]})
    assert t.transform(other)["centered"].to_list() == [-5.0, 5.0]


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({}, "exactly one"),
        ({"func": "abs", "exprs": {"x": pl.col("a")}}, "exactly one"),
        ({"exprs": {"x": pl.col("a")}, "subset": ["a"]}, "subset"),
        ({"exprs": {}}, "must not be empty"),
    ],
)
def test_invalid_parameter_combinations(X, kwargs, match):
    with pytest.raises(ValueError, match=match):
        FunctionTransformer(**kwargs).fit(X)


def test_unknown_named_function_rejected():
    with pytest.raises(ValidationError):
        FunctionTransformer(func="logit")


def test_callable_must_return_expression(X):
    with pytest.raises(TypeError, match="polars expression"):
        FunctionTransformer(func=lambda e: 3, subset=["a"]).fit(X)


def test_bad_expression_fails_at_fit(X):
    with pytest.raises(pl.exceptions.ColumnNotFoundError):
        FunctionTransformer(exprs={"x": pl.col("missing") + 1}).fit(X)


def test_fit_leaves_parameters_untouched_and_refits(X):
    t = FunctionTransformer(func="abs", inplace=False)
    t.fit(X)
    assert t.get_params()["subset"] is None
    other = pl.DataFrame({"c": [-1.0]})
    assert t.fit_transform(other).columns == ["c", "c__abs"]
    assert t.subset_ == ["c"]


def test_transform_before_fit_raises(X):
    from gators.exceptions import NotFittedError

    with pytest.raises(NotFittedError):
        FunctionTransformer(func="abs").transform(X)


def test_lazyframe_input(X):
    out = FunctionTransformer(func="abs", subset=["b"]).fit_transform(X.lazy()).collect()
    assert out["b"].to_list() == [2.0, 0.0, 3.0, 5.0]


def test_empty_frame(X):
    out = FunctionTransformer(func="log1p").fit(X).transform(X.head(0))
    assert out.height == 0
    assert out.schema["b"] == pl.Float64


@pytest.mark.parametrize(
    "kwargs",
    [
        {"func": "log1p", "subset": ["a"]},
        {"func": double_it, "subset": ["b"], "inplace": False},
        {"exprs": {"ab": pl.col("a") * pl.col("b")}},
    ],
)
def test_clone_and_pickle_round_trip(X, kwargs):
    t = FunctionTransformer(**kwargs).fit(X)
    expected = t.transform(X)

    c = clone(t)
    assert not c._is_fitted
    assert_frame_equal(c.fit_transform(X), expected)

    restored = pickle.loads(pickle.dumps(t))
    assert_frame_equal(restored.transform(X), expected)


def test_clone_keeps_lambda(X):
    """A lambda survives clone (same object); only pickling it is unsupported."""
    t = FunctionTransformer(func=lambda e: e.abs(), subset=["b"])
    c = clone(t)
    assert c.func is t.func
    with pytest.raises((pickle.PicklingError, AttributeError)):
        pickle.dumps(t)


def test_get_set_params():
    t = FunctionTransformer(func="abs")
    assert t.get_params()["func"] == "abs"
    t.set_params(func="exp", inplace=False)
    assert t.func == "exp"
    assert t.inplace is False


def test_in_pipeline(X):
    pipe = Pipeline(
        steps=[
            ("log", FunctionTransformer(func="log1p", subset=["a"], inplace=False)),
            ("ratio", FunctionTransformer(exprs={"r": pl.col("a__log1p") / math.log(2.0)})),
        ]
    )
    out = pipe.fit_transform(X)
    assert out["r"][0] == pytest.approx(1.0)
