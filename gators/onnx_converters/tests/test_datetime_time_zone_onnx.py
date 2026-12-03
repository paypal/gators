# SPDX-License-Identifier: Apache-2.0
"""ONNX tests for datetime format parsing and time-zone conversion (ROADMAP E5).

Converting a time zone keeps the int64 instant, so it is a pass-through in ONNX.
Extracting components in a non-UTC zone, or localising naive values to a
non-UTC zone, needs time-zone rules and raises OnnxNotSupportedError.
"""
from __future__ import annotations

from datetime import datetime

import numpy as np
import polars as pl
import pytest

from gators.data_cleaning import CastColumns
from gators.feature_generation_dt import CyclicFeatures, OrdinalFeatures
from gators.onnx_converters import pipeline_to_onnx, to_onnx_graph
from gators.onnx_converters._exceptions import OnnxNotSupportedError
from gators.pipeline import Pipeline

from .conftest import run_onnx


@pytest.fixture
def X():
    return pl.DataFrame({
        "ts": [datetime(2024, 1, 15, 23, 30), datetime(2024, 7, 15, 10, 0)],
        "val": [1.0, 2.0],
    })


def test_cast_columns_time_zone_is_passthrough(X):
    t = CastColumns(subset=["ts"], dtype=pl.Datetime, time_zone="Europe/Paris").fit(X)
    out = run_onnx(to_onnx_graph(t), X)
    expected = t.transform(X)["ts"].to_physical().to_numpy()
    assert np.array_equal(out["ts"], expected)


def test_cast_columns_non_utc_source_time_zone_raises(X):
    t = CastColumns(subset=["ts"], dtype=pl.Datetime, source_time_zone="Europe/Paris").fit(X)
    with pytest.raises(OnnxNotSupportedError, match="source_time_zone"):
        to_onnx_graph(t)


def test_cast_columns_custom_format_raises():
    X = pl.DataFrame({"ts": ["2024-01-15T10:30:00"]})
    t = CastColumns(subset=["ts"], dtype=pl.Datetime, format="%Y-%m-%dT%H:%M:%S").fit(X)
    with pytest.raises(OnnxNotSupportedError, match="no ONNX equivalent"):
        to_onnx_graph(t)


def test_ordinal_utc_time_zone_parity(X):
    t = OrdinalFeatures(subset=["ts"], components=["hour", "day_of_month"], time_zone="UTC").fit(X)
    out = run_onnx(to_onnx_graph(t), X)
    expected = t.transform(X)
    for col in ("ts__hour", "ts__day_of_month"):
        assert np.allclose(out[col], expected[col].to_numpy())


def test_ordinal_non_utc_time_zone_raises(X):
    t = OrdinalFeatures(subset=["ts"], components=["hour"], time_zone="Europe/Paris").fit(X)
    with pytest.raises(OnnxNotSupportedError, match="time zone other than UTC"):
        to_onnx_graph(t)


def test_pipeline_cast_to_local_zone_then_features_raises(X):
    pipe = Pipeline(steps=[
        ("cast", CastColumns(subset=["ts"], dtype=pl.Datetime, time_zone="Europe/Paris")),
        ("cyc", CyclicFeatures(subset=["ts"], components=["hour"], angles=[0.0])),
    ]).fit(X)
    with pytest.raises(OnnxNotSupportedError, match="time zone other than UTC"):
        pipeline_to_onnx(pipe)


def test_zoned_utc_column_is_supported(X):
    Xz = X.with_columns(pl.col("ts").dt.replace_time_zone("UTC"))
    t = OrdinalFeatures(subset=["ts"], components=["hour"]).fit(Xz)
    out = run_onnx(to_onnx_graph(t), Xz)
    assert list(out["ts__hour"]) == [23, 10]
