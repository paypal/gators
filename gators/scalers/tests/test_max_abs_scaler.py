# SPDX-License-Identifier: Apache-2.0
import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal
from sklearn.preprocessing import MaxAbsScaler as SkMaxAbsScaler

from gators.scalers import MaxAbsScaler


@pytest.fixture
def X():
    return pl.DataFrame(
        {"A": [-4.0, 0.0, 2.0, 1.0], "B": [1, 5, 10, 0], "C": [0.0, 0.0, 0.0, 0.0], "D": list("abcd")}
    )


def test_matches_sklearn(X):
    num = X.select("A", "B", "C")
    scaler = MaxAbsScaler().fit(X)
    assert scaler.subset_ == ["A", "B", "C"]
    out = scaler.transform(X)
    ref = SkMaxAbsScaler().fit_transform(num.to_numpy().astype(float))
    assert np.allclose(out.select("A", "B", "C").to_numpy(), ref)
    assert out["D"].to_list() == X["D"].to_list()
    assert scaler.max_abs_ == {"A": 4.0, "B": 10.0, "C": 1.0}


def test_subset_and_not_inplace(X):
    scaler = MaxAbsScaler(subset=["A"], inplace=False).fit(X)
    out = scaler.transform(X)
    assert "A" not in out.columns
    assert out["A__maxabs_scale"].to_list() == [-1.0, 0.0, 0.5, 0.25]
    assert scaler.get_feature_names_out() == ["B", "C", "D", "A__maxabs_scale"]
    assert_frame_equal(scaler.inverse_transform(out).select(X.columns), X)


def test_not_inplace_keep_columns(X):
    out = MaxAbsScaler(subset=["A"], inplace=False, drop_columns=False).fit_transform(X)
    assert out.columns == ["A", "B", "C", "D", "A__maxabs_scale"]


def test_inverse_transform_inplace(X):
    scaler = MaxAbsScaler(subset=["A", "C"]).fit(X)
    assert_frame_equal(scaler.inverse_transform(scaler.transform(X)), X)


def test_nulls_ignored():
    X = pl.DataFrame({"A": [None, -2.0, 1.0], "B": [None, None, None]}, schema={"A": pl.Float64, "B": pl.Float64})
    out = MaxAbsScaler().fit_transform(X)
    assert out["A"].to_list() == [None, -1.0, 0.5]
    assert out["B"].to_list() == [None, None, None]


def test_subset_param_unchanged_and_clone(X):
    from sklearn.base import clone

    scaler = MaxAbsScaler().fit(X)
    assert scaler.subset is None
    assert clone(scaler).get_params() == scaler.get_params()


def test_inverse_transform_keeps_scaled_columns_when_drop_columns_false():
    X = pl.DataFrame({"A": [1.0, -2.0]})
    scaler = MaxAbsScaler(inplace=False, drop_columns=False).fit(X)
    out = scaler.inverse_transform(scaler.transform(X).drop("A"))
    assert out.columns == ["A__maxabs_scale", "A"]
    assert out["A"].to_list() == [1.0, -2.0]
