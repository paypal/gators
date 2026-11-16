# SPDX-License-Identifier: Apache-2.0
"""ONNX parity tests for Replace (literal substring replacement)."""
from __future__ import annotations

import polars as pl
import pytest

from gators.data_cleaning import Replace
from gators.onnx_converters import OnnxNotSupportedError, pipeline_to_onnx, to_onnx_graph
from gators.pipeline import Pipeline

from .conftest import run_onnx


@pytest.fixture
def X():
    return pl.DataFrame(
        {
            "a": ["", "ab", "xabyabab", "aaab", None, "no match", "ab ab"],
            "b": ["x", "y", "xx", "w", "v", "u", "x"],
            "n": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        }
    )


def _expected(transformer, X: pl.DataFrame) -> pl.DataFrame:
    # ONNX string tensors carry nulls as "" (the converters' convention).
    return transformer.transform(X.with_columns(pl.col("a", "b").fill_null("")))


def _assert_equal(out, expected: pl.DataFrame) -> None:
    for col in expected.columns:
        if expected[col].dtype == pl.String:
            assert list(out[col]) == expected[col].to_list(), col
        else:
            assert list(out[col]) == pytest.approx(expected[col].to_list()), col


@pytest.mark.parametrize(
    "kwargs",
    [{}, {"inplace": False}, {"inplace": False, "drop_columns": False}],
)
def test_replace_onnx_parity(X, kwargs):
    to_replace = {"a": {"ab": "Z!", "Z": "-", " ": "_"}, "b": {"x": "XX"}}
    t = Replace(to_replace=to_replace, **kwargs).fit(X)
    expected = _expected(t, X)

    model = to_onnx_graph(t)
    out = run_onnx(model, X)

    assert [o.name for o in model.graph.output] == expected.columns
    _assert_equal(out, expected)


def test_replace_onnx_replacement_with_empty_string(X):
    t = Replace(to_replace={"a": {"a": ""}}).fit(X)
    _assert_equal(run_onnx(to_onnx_graph(t), X), _expected(t, X))


def test_replace_onnx_no_match_in_batch(X):
    t = Replace(to_replace={"b": {"zzz": "!"}}).fit(X)
    _assert_equal(run_onnx(to_onnx_graph(t), X), _expected(t, X))


def test_replace_onnx_empty_batch(X):
    t = Replace(to_replace={"a": {"ab": "Z"}}).fit(X)
    out = run_onnx(to_onnx_graph(t), X.clear())
    assert out["a"].shape == (0,)


@pytest.mark.parametrize("old, new", [("a.", "Z"), ("^ab", "Z"), ("ab", "$1"), ("", "Z")])
def test_replace_onnx_regex_pattern_raises(X, old, new):
    t = Replace(to_replace={"a": {old: new}}).fit(X)
    with pytest.raises(OnnxNotSupportedError, match="regular expressions"):
        to_onnx_graph(t)


def test_replace_onnx_regex_pattern_coerce_passes_through(X):
    t = Replace(to_replace={"a": {"a.": "Z"}, "b": {"x": "y"}}).fit(X)
    out = run_onnx(to_onnx_graph(t, errors="coerce"), X)
    assert list(out["a"]) == X["a"].fill_null("").to_list()
    assert list(out["b"]) == _expected(t, X)["b"].to_list()


def test_replace_onnx_in_pipeline(X):
    pipe = Pipeline(
        steps=[
            ("first", Replace(to_replace={"a": {"ab": "c"}})),
            ("second", Replace(to_replace={"a": {"cc": "D"}}, inplace=False)),
        ]
    ).fit(X)
    expected = pipe.transform(X.with_columns(pl.col("a").fill_null("")))
    _assert_equal(run_onnx(pipeline_to_onnx(pipe), X), expected)
