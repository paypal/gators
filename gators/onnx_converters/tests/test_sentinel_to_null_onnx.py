# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import polars as pl
import pytest

from gators.data_cleaning import SentinelToNull
from gators.imputers import NumericImputer, StringImputer
from gators.onnx_converters import OnnxNotSupportedError, pipeline_to_onnx, to_onnx_graph
from gators.pipeline import Pipeline

from .conftest import assert_onnx_close, run_onnx


@pytest.fixture
def df():
    return pl.DataFrame({
        "A": [1.0, -999.0, float("inf"), None, 5.0],
        "B": [-1.0, 2.0, -999.0, 4.0, -1.0],
    })


@pytest.mark.parametrize("float_datatype", ["float32", "float64"])
def test_sentinel_to_null_float(df, float_datatype):
    t = SentinelToNull(values=[-999, float("inf"), float("nan")]).fit(df)
    model = to_onnx_graph(t, float_datatype=float_datatype)
    assert_onnx_close(run_onnx(model, df), t.transform(df))


def test_sentinel_to_null_string():
    X = pl.DataFrame({"S": ["a", "N/A", "?", None, "b"]})
    t = SentinelToNull(values=["N/A", "?"]).fit(X)
    out = run_onnx(to_onnx_graph(t), X)
    assert list(out["S"]) == ["a", "", "", "", "b"]
    assert t.transform(X)["S"].fill_null("").to_list() == list(out["S"])


def test_sentinel_to_null_categorical():
    X = pl.DataFrame({"S": pl.Series(["a", "N/A", "b"], dtype=pl.Categorical)})
    t = SentinelToNull(values=["N/A"]).fit(X)
    out = run_onnx(to_onnx_graph(t), X)
    assert list(out["S"]) == ["a", "", "b"]


def test_sentinel_to_null_then_imputers_pipeline():
    X = pl.DataFrame({"A": [1.0, -999.0, 3.0, 4.0], "S": ["x", "N/A", "x", "y"]})
    pipe = Pipeline(steps=[
        ("sentinel", SentinelToNull(values=[-999, "N/A"])),
        ("num", NumericImputer(strategy="mean", subset=["A"])),
        ("str", StringImputer(strategy="most_frequent", subset=["S"])),
    ]).fit(X)
    out = run_onnx(pipeline_to_onnx(pipe), X)
    expected = pipe.transform(X)
    assert_onnx_close({"A": out["A"]}, expected.select("A"))
    assert list(out["S"]) == expected["S"].to_list()


def test_sentinel_to_null_integer_column_raises():
    X = pl.DataFrame({"I": [1, -999, 3]})
    t = SentinelToNull(values=[-999]).fit(X)
    with pytest.raises(OnnxNotSupportedError):
        to_onnx_graph(t)
    out = run_onnx(to_onnx_graph(t, errors="coerce"), X)
    assert list(out["I"]) == [1, -999, 3]
