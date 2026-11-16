# SPDX-License-Identifier: Apache-2.0
"""Tests for the ``shift`` option of RollingStatisticsFeatures (ROADMAP E3)."""

import polars as pl
import pytest
from pydantic import ValidationError

from gators.feature_generation import RollingStatisticsFeatures


@pytest.fixture
def X():
    return pl.DataFrame({"g": [1, 1, 1, 2, 2], "x": [1.0, 2.0, 3.0, 10.0, 20.0]})


def test_default_shift_keeps_names_and_values(X):
    out = RollingStatisticsFeatures(subset=["x"], window_size=2, func=["sum"]).fit_transform(X)
    assert out["x__rolling_sum_2"].to_list() == [None, 3.0, 5.0, 13.0, 30.0]


def test_shift_excludes_current_row(X):
    t = RollingStatisticsFeatures(subset=["x"], window_size=2, func=["sum", "max"], shift=1)
    out = t.fit_transform(X)
    assert t.new_column_names_ == ["x__rolling_sum_2_shift1", "x__rolling_max_2_shift1"]
    assert out["x__rolling_sum_2_shift1"].to_list() == [None, None, 3.0, 5.0, 13.0]
    assert out["x__rolling_max_2_shift1"].to_list() == [None, None, 2.0, 3.0, 10.0]
    assert list(t._output_dtypes) == t.new_column_names_


def test_shift_within_groups(X):
    t = RollingStatisticsFeatures(subset=["x"], window_size=1, func=["mean"], by=["g"], shift=1)
    out = t.fit_transform(X)
    assert out["x__rolling_mean_1_shift1"].to_list() == [None, 1.0, 2.0, None, 10.0]


def test_negative_shift_rejected():
    with pytest.raises(ValidationError):
        RollingStatisticsFeatures(subset=["x"], window_size=2, func=["sum"], shift=-1)
