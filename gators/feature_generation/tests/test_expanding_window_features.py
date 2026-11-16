# SPDX-License-Identifier: Apache-2.0
"""Tests for ExpandingWindowFeatures (ROADMAP E3)."""

import pickle

import numpy as np
import polars as pl
import polars.selectors as cs
import pytest
from polars.testing import assert_frame_equal
from pydantic import ValidationError
from sklearn.base import clone

from gators.feature_generation import ExpandingWindowFeatures
from gators.onnx_converters import OnnxNotSupportedError, to_onnx_graph


@pytest.fixture
def X():
    return pl.DataFrame(
        {
            "user": [1, 1, 2, 1, 2, 1],
            "amount": [10.0, 20.0, 5.0, None, 7.0, 40.0],
            "n": [1, 2, 3, 4, 5, 6],
        }
    )


def _expanding(values, fn, shift, min_periods=1):
    """Reference: statistic over values[0 : i + 1 - shift], nulls skipped."""
    out = []
    for i in range(len(values)):
        window = [v for v in values[: max(i + 1 - shift, 0)] if v is not None]
        if fn == "count":
            out.append(len(window) if i >= shift else None)
            continue
        if len(window) < max(min_periods, 2 if fn in ("std", "var") else 1):
            out.append(None)
            continue
        arr = np.array(window, dtype=float)
        out.append(
            {
                "mean": arr.mean,
                "std": lambda: arr.std(ddof=1),
                "var": lambda: arr.var(ddof=1),
                "min": arr.min,
                "max": arr.max,
                "sum": arr.sum,
            }[fn]()
        )
    return out


def _assert_close(actual, expected):
    assert len(actual) == len(expected)
    for a, e in zip(actual, expected):
        if e is None:
            assert a is None
        else:
            assert abs(a - e) < 1e-10


@pytest.mark.parametrize("fn", ["mean", "std", "var", "min", "max", "sum", "count"])
@pytest.mark.parametrize("shift", [0, 1, 2])
def test_matches_reference(X, fn, shift):
    t = ExpandingWindowFeatures(subset=["amount"], func=[fn], shift=shift)
    out = t.fit_transform(X)
    name = f"amount__expanding_{fn}" + (f"_shift{shift}" if shift else "")
    _assert_close(out[name].to_list(), _expanding(X["amount"].to_list(), fn, shift))


def test_by_group(X):
    t = ExpandingWindowFeatures(subset=["amount"], func=["mean", "count"], by=["user"])
    out = t.fit_transform(X)
    # user 1 rows: 10, 20, None, 40 ; user 2 rows: 5, 7
    assert out["amount__expanding_mean_shift1"].to_list() == [None, 10.0, None, 15.0, 5.0, 15.0]
    assert out["amount__expanding_count_shift1"].to_list() == [None, 1, None, 2, 1, 2]


def test_default_shift_excludes_current_row(X):
    out = ExpandingWindowFeatures(subset=["n"], func=["max"]).fit_transform(X)
    assert out["n__expanding_max_shift1"].to_list() == [None, 1.0, 2.0, 3.0, 4.0, 5.0]


def test_min_periods(X):
    t = ExpandingWindowFeatures(subset=["n"], func=["sum"], shift=0, min_periods=3)
    assert t.fit_transform(X)["n__expanding_sum"].to_list() == [None, None, 6.0, 10.0, 15.0, 21.0]


def test_auto_subset_excludes_by_and_drop_columns(X):
    t = ExpandingWindowFeatures(by=["user"], drop_columns=True)
    out = t.fit_transform(X)
    assert t.subset is None
    assert t.subset_ == ["amount", "n"]
    assert out.columns == ["user", "amount__expanding_mean_shift1", "n__expanding_mean_shift1"]
    assert t.get_feature_names_out() == out.columns
    assert t.new_column_names_ == out.columns[1:]


def test_selector_subset_and_dtypes(X):
    t = ExpandingWindowFeatures(subset=cs.by_name("n"), func=["mean", "count"])
    out = t.fit_transform(X)
    assert t.subset_ == ["n"]
    assert out.schema["n__expanding_mean_shift1"] == pl.Float64
    assert out.schema["n__expanding_count_shift1"] == pl.Int64
    assert t._output_dtypes == {
        "n__expanding_mean_shift1": pl.Float64,
        "n__expanding_count_shift1": pl.Int64,
    }


def test_empty_frame(X):
    t = ExpandingWindowFeatures(subset=["amount"], func=["sum"]).fit(X)
    assert t.transform(X.head(0)).height == 0


@pytest.mark.parametrize("kwargs", [{"func": []}, {"func": ["median"]}, {"shift": -1}])
def test_invalid_params(kwargs):
    with pytest.raises(ValidationError):
        ExpandingWindowFeatures(**kwargs)


def test_clone_pickle_refit(X):
    t = ExpandingWindowFeatures(func=["sum"]).fit(X)
    expected = t.transform(X)
    assert_frame_equal(clone(t).fit_transform(X), expected)
    assert_frame_equal(pickle.loads(pickle.dumps(t)).transform(X), expected)
    assert t.fit(X.select("n")).subset_ == ["n"]


def test_onnx_not_supported(X):
    t = ExpandingWindowFeatures(subset=["n"]).fit(X)
    with pytest.raises(OnnxNotSupportedError):
        to_onnx_graph(t)
