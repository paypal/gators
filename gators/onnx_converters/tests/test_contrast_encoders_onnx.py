# SPDX-License-Identifier: Apache-2.0
"""ONNX export of the base-N and contrast encoders (B7)."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from gators.encoders import (
    BackwardDifferenceEncoder,
    BaseNEncoder,
    HelmertEncoder,
    PolynomialEncoder,
    SumEncoder,
)
from gators.onnx_converters import pipeline_to_onnx, to_onnx_graph
from gators.pipeline import Pipeline

from .conftest import assert_onnx_close, run_onnx

ENCODERS = [
    BaseNEncoder(base=3),
    BaseNEncoder(base=3, handle_unknown="null"),
    BaseNEncoder(base=4, dtype="int64"),
    SumEncoder(),
    HelmertEncoder(handle_missing="value", missing_value=-5.0),
    BackwardDifferenceEncoder(dtype="float32"),
    PolynomialEncoder(unknown_value=-1.0),
]


@pytest.fixture
def X():
    return pl.DataFrame(
        {
            "cat": ["a", "b", "c", "d", "e", "a", "b"],
            "num": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        }
    )


@pytest.fixture
def X_new():
    return pl.DataFrame({"cat": ["a", "zzz", None, "e"], "num": [1.0, 2.0, 3.0, 4.0]})


@pytest.mark.parametrize("enc", ENCODERS, ids=lambda e: repr(e)[:70])
def test_matches_transform(X, X_new, enc):
    enc.fit(X)
    model = to_onnx_graph(enc)
    for frame in (X, X_new):
        expected = enc.transform(frame)
        out = run_onnx(model, frame)
        assert set(out) == set(expected.columns)
        for col in expected.columns:
            got = out[col].astype(np.float64)
            want = expected[col].cast(pl.Float64).to_numpy()
            np.testing.assert_allclose(got, want, atol=1e-5, err_msg=col)


def test_keep_columns_in_pipeline(X, X_new):
    pipe = Pipeline(steps=[("sum", SumEncoder(subset=["cat"], drop_columns=False))]).fit(X)
    model = pipeline_to_onnx(pipe)
    out = run_onnx(model, X_new)
    expected = pipe.transform(X_new)
    np.testing.assert_array_equal(out["cat"], X_new["cat"].fill_null("").to_numpy())
    assert_onnx_close(out, expected.drop("cat"), atol=1e-5)
