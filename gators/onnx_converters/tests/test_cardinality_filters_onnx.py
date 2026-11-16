# SPDX-License-Identifier: Apache-2.0
"""ONNX parity tests for DropLowCardinality and HighCardinalityFilter."""
from __future__ import annotations

import polars as pl
import pytest

from gators.data_cleaning import DropLowCardinality, HighCardinalityFilter
from gators.onnx_converters import to_onnx_graph

from .conftest import assert_onnx_close, run_onnx


@pytest.fixture
def X():
    return pl.DataFrame(
        {
            "id": [float(i) for i in range(20)],
            "few": [float(i % 2) for i in range(20)],
            "one": [1.0] * 20,
            "cat": ["a", "b"] * 10,
            "const_cat": ["z"] * 20,
        }
    )


@pytest.mark.parametrize(
    "transformer, dropped",
    [
        (DropLowCardinality(min_count=2), ["const_cat"]),
        (DropLowCardinality(min_count=3, subset=["few", "one"]), ["few", "one"]),
        (HighCardinalityFilter(max_unique=10), ["id"]),
        (HighCardinalityFilter(max_ratio=0.5, subset=["id", "few"]), ["id"]),
    ],
)
def test_cardinality_filter_onnx(X, transformer, dropped):
    transformer.fit(X)
    expected = transformer.transform(X)
    assert [c for c in X.columns if c not in expected.columns] == dropped

    model = to_onnx_graph(transformer)
    out = run_onnx(model, X)

    assert [o.name for o in model.graph.output] == expected.columns
    strings = [c for c in expected.columns if expected[c].dtype == pl.String]
    for col in strings:
        assert list(out[col]) == expected[col].to_list()
    assert_onnx_close(out, expected.drop(strings))
