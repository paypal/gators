# SPDX-License-Identifier: Apache-2.0
"""ONNX export of a gators Pipeline nested as a step of another Pipeline."""
from __future__ import annotations

import polars as pl
import pytest

from gators.data_cleaning import DropColumns
from gators.feature_selection import CorrelationSelector
from gators.imputers import NumericImputer, StringImputer
from gators.onnx_converters import (
    OnnxNotSupportedError,
    check_pipeline_onnx_compatibility,
    get_output_columns,
    pipeline_to_onnx,
    to_onnx_graph,
)
from gators.pipeline import Pipeline
from gators.scalers import StandardScaler

from .conftest import assert_onnx_close, run_onnx


@pytest.fixture
def X():
    return pl.DataFrame(
        {
            "a": [1.0, None, 3.0, 4.0, 5.0, 6.0],
            "b": [2.0, 4.0, None, 8.0, 10.0, 12.0],
            "c": [0.5, 0.1, 0.9, None, 0.3, 0.2],
            "s": ["x", None, "y", "x", "z", "y"],
        }
    )


def _nested() -> Pipeline:
    numeric = Pipeline(
        steps=[
            ("impute", NumericImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    text = Pipeline(
        steps=[
            ("inner", Pipeline(steps=[("fill", StringImputer(strategy="constant", value="m"))])),
        ]
    )
    return Pipeline(
        steps=[
            ("numeric", numeric),
            ("text", text),
            ("select", CorrelationSelector(importance={"a": 0.9, "b": 0.1}, max_corr=0.5)),
        ]
    )


def test_nested_pipeline_to_onnx(X):
    pipe = _nested().fit(X)
    expected = pipe.transform(X)

    out = run_onnx(pipeline_to_onnx(pipe), X)

    assert sorted(out) == sorted(expected.columns)
    assert "b" not in out
    assert list(out["s"]) == expected["s"].to_list()
    assert_onnx_close(out, expected.drop("s"))


def test_nested_pipeline_compatibility_and_output_columns(X):
    pipe = _nested().fit(X)
    assert check_pipeline_onnx_compatibility(pipe) == {"numeric": True, "text": True, "select": True}
    assert get_output_columns(pipe, X.columns) == pipe.transform(X).columns


def test_to_onnx_graph_on_pipeline(X):
    pipe = Pipeline(
        steps=[("impute", NumericImputer(strategy="mean")), ("drop", DropColumns(subset=["c"]))]
    ).fit(X)
    expected = pipe.transform(X)
    out = run_onnx(to_onnx_graph(pipe), X)
    assert sorted(out) == sorted(expected.columns)
    assert_onnx_close(out, expected.drop("s"))


def test_nested_pipeline_unsupported_inner_step_raises(X):
    pipe = Pipeline(
        steps=[("inner", Pipeline(steps=[("ffill", NumericImputer(strategy="forward"))]))]
    ).fit(X)
    with pytest.raises(OnnxNotSupportedError):
        pipeline_to_onnx(pipe)
