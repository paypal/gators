# SPDX-License-Identifier: Apache-2.0
"""ONNX export of the smoothed / multiclass TargetEncoder (B4)."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from gators.encoders import TargetEncoder
from gators.onnx_converters import pipeline_to_onnx, to_onnx_graph
from gators.pipeline import Pipeline

from .conftest import assert_onnx_close, run_onnx


@pytest.fixture
def X():
    return pl.DataFrame(
        {
            "cat": ["a", "b", "a", "c", "b", "a", "c", "b"],
            "num": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        }
    )


@pytest.fixture
def X_new():
    return pl.DataFrame({"cat": ["a", "zzz", None, "c"], "num": [1.0, 2.0, 3.0, 4.0]})


@pytest.mark.parametrize("smooth", ["auto", 2.0])
@pytest.mark.parametrize("inplace", [True, False])
def test_smoothed_continuous(X, X_new, smooth, inplace):
    y = pl.Series([1.0, 3.0, 2.0, 5.0, 0.5, 4.0, 2.5, 1.5])
    enc = TargetEncoder(subset=["cat"], smooth=smooth, inplace=inplace).fit(X, y)
    model = to_onnx_graph(enc)
    expected = enc.transform(X_new)
    assert_onnx_close(
        run_onnx(model, X_new),
        expected.select(pl.exclude("cat") if not inplace else pl.all()),
        atol=1e-5,
    )


@pytest.mark.parametrize("drop_columns", [True, False])
def test_multiclass(X, X_new, drop_columns):
    y = pl.Series(["r", "g", "b", "r", "g", "b", "r", "g"])
    enc = TargetEncoder(subset=["cat"], smooth=1.0, inplace=False, drop_columns=drop_columns)
    enc.fit(X, y)
    model = to_onnx_graph(enc)
    out = run_onnx(model, X_new)
    expected = enc.transform(X_new)
    numeric = [c for c in expected.columns if expected[c].dtype != pl.String]
    assert_onnx_close(out, expected.select(numeric), atol=1e-5)
    assert set(out) == set(expected.columns)
    # unknown and null categories get the class priors
    assert np.allclose([out[f"cat__target_enc_{c}"][1] for c in "bgr"], [2 / 8, 3 / 8, 3 / 8])


def test_multiclass_inplace_in_pipeline(X, X_new):
    y = pl.Series(["r", "g", "b", "r", "g", "b", "r", "g"])
    pipe = Pipeline(steps=[("te", TargetEncoder(subset=["cat"], cv=2))]).fit(X, y)
    model = pipeline_to_onnx(pipe)
    out = run_onnx(model, X_new)
    expected = pipe.transform(X_new)
    assert "cat" not in expected.columns
    assert_onnx_close(out, expected, atol=1e-5)


def test_binary_string_target_with_dtype(X, X_new):
    y = pl.Series(["no", "yes", "no", "yes", "yes", "no", "yes", "no"])
    enc = TargetEncoder(subset=["cat"], smooth="auto", dtype="float32").fit(X, y)
    model = to_onnx_graph(enc)
    assert_onnx_close(run_onnx(model, X_new), enc.transform(X_new), atol=1e-5)


def test_boolean_column(X):
    Xb = pl.DataFrame({"F": [True, False, True, False]})
    enc = TargetEncoder(subset=["F"]).fit(Xb, pl.Series([1.0, 0.0, 1.0, 1.0]))
    assert_onnx_close(run_onnx(to_onnx_graph(enc), Xb), enc.transform(Xb), atol=1e-6)


@pytest.mark.parametrize("params", [{}, {"smooth": 2.0}, {"inplace": False}])
def test_column_with_every_category_below_min_count(params):
    X = pl.DataFrame({"A": ["a", "b", "a", "b"], "B": ["c", "c", "c", "d"]})
    y = pl.Series([1.0, 0.0, 1.0, 0.0])
    enc = TargetEncoder(min_count=3, **params).fit(X, y)
    assert_onnx_close(run_onnx(to_onnx_graph(enc), X), enc.transform(X), atol=1e-6)


def test_numeric_column_with_every_category_below_min_count():
    X = pl.DataFrame({"N": [1, 2, 1, 2]})
    y = pl.Series([1.0, 0.0, 1.0, 0.0])
    enc = TargetEncoder(subset=["N"], min_count=3, smooth=1.0).fit(X, y)
    assert_onnx_close(run_onnx(to_onnx_graph(enc), X), enc.transform(X), atol=1e-6)


@pytest.mark.parametrize("dtype", [pl.String, pl.Categorical, pl.Enum(["true", "false"])])
def test_string_like_column_with_boolean_spelled_categories(dtype):
    X = pl.DataFrame({"F": ["true", "false", "true", "false"]}).cast({"F": dtype})
    enc = TargetEncoder().fit(X, pl.Series([1.0, 0.0, 1.0, 1.0]))
    assert_onnx_close(run_onnx(to_onnx_graph(enc), X), enc.transform(X), atol=1e-6)
