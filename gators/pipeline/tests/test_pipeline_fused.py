# SPDX-License-Identifier: Apache-2.0
"""Tests for the fused (single lazy query) path of ``Pipeline.transform``."""

import warnings

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal
from sklearn.base import BaseEstimator, TransformerMixin

from gators.data_cleaning import DropDuplicateRows
from gators.encoders import WOEEncoder
from gators.feature_generation import RowStatisticsFeatures
from gators.imputers import NumericImputer, StringImputer
from gators.pipeline import Pipeline
from gators.pipeline import pipeline as pipeline_module
from gators.scalers import StandardScaler


class _AddOne(BaseEstimator, TransformerMixin):
    """A non-Gators step that only accepts an eager DataFrame."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        assert isinstance(X, pl.DataFrame)
        return X.with_columns(pl.col("a") + 1)


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    n = 200
    a = rng.normal(size=n)
    a[::7] = np.nan
    X = pl.DataFrame(
        {
            "a": a,
            "b": rng.normal(size=n),
            "c": rng.choice(["x", "y", "z", ""], size=n),
        }
    ).with_columns(pl.col("a").fill_nan(None), pl.col("c").replace("", None))
    X = pl.concat([X, X.head(20)])
    y = pl.Series("y", rng.integers(0, 2, X.height))
    return X, y


def _steps():
    return [
        ("nimp", NumericImputer(strategy="median", subset=["a"])),
        ("simp", StringImputer(strategy="constant", value="MISSING", subset=["c"])),
        ("rows", RowStatisticsFeatures(column_groups={"g": ["a", "b"]}, func=["mean", "std"])),
        ("eager", _AddOne()),
        ("woe", WOEEncoder(subset=["c"])),
        ("dedup", DropDuplicateRows()),
        ("scale", StandardScaler(subset=["a", "b"])),
    ]


def test_fused_transform_matches_eager(data, monkeypatch):
    X, y = data
    pipe = Pipeline(steps=_steps()).fit(X, y)
    expected = pipe.transform(X)
    monkeypatch.setattr(pipeline_module, "_FUSE_MIN_CELLS", 0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", pl.exceptions.PerformanceWarning)
        result = pipe.transform(X)
    assert isinstance(result, pl.DataFrame)
    assert result.height < X.height  # dedup ran
    assert_frame_equal(result, expected, abs_tol=1e-12)


def test_small_frame_is_not_fused(data, monkeypatch):
    X, y = data
    pipe = Pipeline(steps=_steps()[:2]).fit(X, y)
    called = []
    monkeypatch.setattr(Pipeline, "_transform_fused", lambda self, X: called.append(X))
    pipe.transform(X)
    assert not called


def test_verbose_is_not_fused(data, monkeypatch, capsys):
    X, y = data
    pipe = Pipeline(steps=_steps()[:2], verbose=True).fit(X, y)
    monkeypatch.setattr(pipeline_module, "_FUSE_MIN_CELLS", 0)
    pipe.transform(X)
    assert "[Pipeline] transform" in capsys.readouterr().out
