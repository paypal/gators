# SPDX-License-Identifier: Apache-2.0
"""ONNX parity tests for KNNImputer."""
from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from gators.imputers import KNNImputer, NumericImputer
from gators.onnx_converters import get_output_columns, pipeline_to_onnx, to_onnx_graph
from gators.pipeline import Pipeline

from .conftest import run_onnx


def _with_nulls(values, every: int, offset: int) -> list[float | None]:
    return [None if i % every == offset else float(v) for i, v in enumerate(values)]


@pytest.fixture
def X():
    rng = np.random.default_rng(0)
    n = 40
    return pl.DataFrame(
        {
            "f1": rng.normal(size=n),
            "f2": rng.normal(size=n),
            "a": _with_nulls(rng.normal(size=n), 5, 0),
            "b": _with_nulls(rng.normal(size=n), 7, 1),
            "s": ["x"] * n,
        }
    )


def _assert_close(out, expected: pl.DataFrame, cols) -> None:
    for col in cols:
        np.testing.assert_allclose(
            out[col].astype(np.float64), expected[col].to_numpy(), rtol=1e-5, atol=1e-6, err_msg=col
        )


@pytest.mark.parametrize("weights", ["uniform", "distance"])
@pytest.mark.parametrize("float_datatype", ["float64", "float32"])
def test_knn_imputer_onnx_parity(X, weights, float_datatype):
    t = KNNImputer(n_neighbors=3, weights=weights).fit(X)
    expected = t.transform(X)
    model = to_onnx_graph(t, float_datatype=float_datatype)
    out = run_onnx(model, X)
    assert [o.name for o in model.graph.output] == X.columns
    _assert_close(out, expected, ["f1", "f2", "a", "b"])
    assert list(out["s"]) == X["s"].to_list()


def test_knn_imputer_onnx_more_neighbors_than_pool(X):
    t = KNNImputer(n_neighbors=500).fit(X)
    _assert_close(run_onnx(to_onnx_graph(t), X), t.transform(X), ["a", "b"])


def test_knn_imputer_onnx_nothing_to_fill(X):
    t = KNNImputer(n_neighbors=3).fit(X)
    full = X.drop_nulls()
    _assert_close(run_onnx(to_onnx_graph(t), full), full, ["f1", "f2", "a", "b"])


def test_knn_imputer_onnx_infinite_value_in_pool(X):
    fit = X.with_columns(f1=pl.Series([np.inf, *X["f1"][1:]]), f2=X["f2"].scatter([3], None))
    t = KNNImputer(n_neighbors=3).fit(fit)
    _assert_close(run_onnx(to_onnx_graph(t), X), t.transform(X), ["f1", "f2", "a", "b"])


def test_knn_imputer_onnx_integer_target_rounded():
    X = pl.DataFrame(
        {
            "f": [0.0, 0.1, 0.2, 5.0, 5.1, 5.2, 0.05, 5.05],
            "t": [1, 2, 2, 10, 11, 11, None, None],
        }
    )
    t = KNNImputer(n_neighbors=3, subset=["t"]).fit(X)
    expected = t.transform(X)
    # An exported integer column cannot hold NaN; feed it as float (null -> NaN), as a
    # preceding step that outputs floats would.
    t._input_dtypes = {**t._input_dtypes, "t": pl.Float64}
    out = run_onnx(to_onnx_graph(t), X.with_columns(pl.col("t").cast(pl.Float64)))
    np.testing.assert_allclose(out["t"], expected["t"].cast(pl.Float64).to_numpy())


def test_knn_imputer_onnx_integer_input_passes_through():
    X = pl.DataFrame({"f": [0.0, 1.0, 2.0], "t": [1, None, 3]})
    t = KNNImputer(subset=["t"]).fit(X)
    out = run_onnx(to_onnx_graph(t), X.fill_null(0))
    assert list(out["t"]) == [1, 0, 3]


def test_knn_imputer_onnx_row_without_features_uses_median(X):
    t = KNNImputer(n_neighbors=3).fit(X)
    X_new = pl.DataFrame(
        {"f1": [None, 0.1], "f2": [None, 0.2], "a": [None, None], "b": [1.0, None], "s": ["x", "y"]},
        schema=X.schema,
    )
    out = run_onnx(to_onnx_graph(t), X_new)
    _assert_close(out, t.transform(X_new), ["a", "b"])
    assert out["a"][0] == pytest.approx(t._global_stats_["a"])


def test_knn_imputer_onnx_no_feature_columns():
    X = pl.DataFrame({"a": [1.0, None, 3.0, 4.0], "b": [None, 2.0, 2.0, 8.0]})
    t = KNNImputer().fit(X)
    assert t._feature_cols_ == []
    _assert_close(run_onnx(to_onnx_graph(t), X), t.transform(X), ["a", "b"])


def test_knn_imputer_onnx_keeps_column_order(X):
    t = KNNImputer(inplace=False, drop_columns=True).fit(X)
    assert get_output_columns(t, X.columns) == X.columns == t.transform(X).columns


def test_two_knn_imputers_in_pipeline(X):
    # b's nulls must not fall on a's null rows: transform picks feature columns per
    # missing-pattern group, the graph per row (see the converter's accuracy note).
    X = X.with_columns(b=pl.Series(_with_nulls(np.arange(40.0) % 3, 5, 1)))
    pipe = Pipeline(
        steps=[
            ("knn_a", KNNImputer(n_neighbors=2, subset=["a"])),
            ("knn_b", KNNImputer(n_neighbors=4, subset=["b"], weights="distance")),
            ("rest", NumericImputer(strategy="mean")),
        ]
    ).fit(X)
    _assert_close(run_onnx(pipeline_to_onnx(pipe), X), pipe.transform(X), ["f1", "f2", "a", "b"])


def test_knn_imputer_onnx_parity_with_null_features():
    # Feature nulls in query rows: python and ONNX both measure distance on the
    # features each row has.
    rng = np.random.default_rng(3)
    n = 60
    X = pl.DataFrame(
        {
            "f1": _with_nulls(rng.normal(size=n), 6, 2),
            "f2": _with_nulls(rng.normal(size=n), 9, 0),
            "a": _with_nulls(rng.normal(size=n), 4, 0),
        }
    )
    for weights in ["uniform", "distance"]:
        t = KNNImputer(n_neighbors=3, subset=["a"], weights=weights).fit(X)
        _assert_close(run_onnx(to_onnx_graph(t), X), t.transform(X), ["a"])
