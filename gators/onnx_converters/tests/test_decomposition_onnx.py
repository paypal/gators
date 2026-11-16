# SPDX-License-Identifier: Apache-2.0
"""ONNX tests for gators.decomposition (PCA, TruncatedSVD): Concat → MatMul → Add → Gather."""
from __future__ import annotations

import numpy as np
import polars as pl
import pytest

import gators.onnx_converters._decomposition_converters  # noqa: F401  (registers converters)
from gators.decomposition import PCA, TruncatedSVD
from gators.imputers import NumericImputer
from gators.onnx_converters import pipeline_to_onnx, to_onnx_graph
from gators.pipeline import Pipeline
from gators.scalers import StandardScaler

from .conftest import run_onnx


@pytest.fixture
def X():
    rng = np.random.default_rng(3)
    data = rng.normal(size=(30, 4)) @ rng.normal(size=(4, 4))
    return pl.DataFrame({f"x{i}": data[:, i] for i in range(4)}).with_columns(
        pl.Series("n", rng.integers(0, 5, size=30)),
        pl.Series("s", ["a", "b", "c"] * 10),
    )


def _check(t, X, float_datatype="float64", atol=1e-8):
    out = run_onnx(to_onnx_graph(t, float_datatype=float_datatype), X)
    exp = t.transform(X)
    assert set(out) == set(exp.columns)
    for col in t.feature_names_out_:
        np.testing.assert_allclose(out[col].astype(float), exp[col].to_numpy(), atol=atol)
    return out


@pytest.mark.parametrize("whiten", [False, True])
@pytest.mark.parametrize("drop_columns", [True, False])
def test_pca(X, whiten, drop_columns):
    t = PCA(n_components=3, whiten=whiten, drop_columns=drop_columns).fit(X)
    out = _check(t, X)
    assert ("x0" in out) is not drop_columns
    assert list(out["s"]) == X["s"].to_list()


def test_pca_float32(X):
    t = PCA(n_components=0.9).fit(X)
    out = _check(t, X, float_datatype="float32", atol=1e-4)
    assert out["pca__0"].dtype == np.float32


def test_truncated_svd_subset(X):
    t = TruncatedSVD(n_components=2, subset=["x0", "x1", "n"]).fit(X)
    _check(t, X)


def test_int_only_inputs():
    X = pl.DataFrame({"a": [1, 2, 3, 4], "b": [4, 1, 0, 2]})
    t = PCA(n_components=2).fit(X)
    _check(t, X, atol=1e-5)


def test_in_pipeline(X):
    X_null = X.with_columns(pl.when(pl.col("x0") > 1).then(None).otherwise(pl.col("x0")).alias("x0"))
    pipe = Pipeline(steps=[
        ("imp", NumericImputer(strategy="mean")),
        ("scale", StandardScaler(subset=["x0", "x1", "x2", "x3"])),
        ("pca", PCA(n_components=2, subset=["x0", "x1", "x2", "x3"])),
        ("svd", TruncatedSVD(n_components=1, subset=["pca__0", "pca__1", "n"], drop_columns=False)),
    ])
    pipe.fit(X_null)
    out = run_onnx(pipeline_to_onnx(pipe), X_null)
    exp = pipe.transform(X_null)
    for col in ["pca__0", "pca__1", "svd__0", "n"]:
        np.testing.assert_allclose(out[col].astype(float), exp[col].cast(pl.Float64).to_numpy(), atol=1e-6)
