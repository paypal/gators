# SPDX-License-Identifier: Apache-2.0
"""ONNX export of FunctionTransformer (E1) and SplineFeatures (E4)."""
from __future__ import annotations

import polars as pl
import pytest

from gators.feature_generation import FunctionTransformer
from gators.feature_generation.function_transformer import _NAMED_FUNCTIONS
from gators.onnx_converters import OnnxNotSupportedError, pipeline_to_onnx, to_onnx_graph
from gators.pipeline import Pipeline

from .conftest import assert_onnx_close, run_onnx


@pytest.fixture
def X():
    return pl.DataFrame({"a": [0.25, 0.5, 2.0, 3.0], "b": [-2.0, -0.5, 1.5, 8.0]})


# ── FunctionTransformer ───────────────────────────────────────────────────────

@pytest.mark.parametrize("name", sorted(_NAMED_FUNCTIONS))
@pytest.mark.parametrize("float_datatype", ["float32", "float64"])
def test_function_named(X, name, float_datatype):
    data = X if name not in ("log", "log1p", "log2", "log10", "sqrt") else X.select("a")
    t = FunctionTransformer(func=name).fit(data)
    model = to_onnx_graph(t, float_datatype=float_datatype)
    assert_onnx_close(run_onnx(model, data), t.transform(data), atol=1e-5)


def test_function_not_inplace(X):
    t = FunctionTransformer(func="cbrt", subset=["b"], inplace=False).fit(X)
    model = to_onnx_graph(t)
    out = run_onnx(model, X)
    expected = t.transform(X)
    assert list(out) == expected.columns
    assert_onnx_close(out, expected, atol=1e-6)


def test_function_integer_input_is_cast():
    X = pl.DataFrame({"n": [1, 4, 9]})
    t = FunctionTransformer(func="sqrt", inplace=False).fit(X)
    out = run_onnx(to_onnx_graph(t), X)
    assert_onnx_close(out, t.transform(X), atol=1e-9)


def test_function_in_pipeline(X):
    pipe = Pipeline(
        steps=[
            ("abs", FunctionTransformer(func="abs", subset=["b"])),
            ("log", FunctionTransformer(func="log1p", inplace=False)),
        ]
    ).fit(X)
    out = run_onnx(pipeline_to_onnx(pipe), X)
    assert_onnx_close(out, pipe.transform(X), atol=1e-6)


@pytest.mark.parametrize(
    "kwargs",
    [{"func": lambda e: e.abs()}, {"exprs": {"c": pl.col("a") + pl.col("b")}}],
)
def test_function_callable_and_exprs_not_supported(X, kwargs):
    t = FunctionTransformer(**kwargs).fit(X)
    with pytest.raises(OnnxNotSupportedError):
        to_onnx_graph(t)
