# SPDX-License-Identifier: Apache-2.0
import numpy as np
import polars as pl
import pytest
from pydantic import ValidationError
from sklearn.preprocessing import Normalizer as SkNormalizer

from gators.scalers import Normalizer


@pytest.fixture
def X():
    return pl.DataFrame(
        {
            "A": [3.0, -1.0, 0.0, 2.5],
            "B": [4, 1, 0, -7],
            "C": [0.5, 2.0, 0.0, 4.0],
            "S": ["a", "b", "c", "d"],
        }
    )


@pytest.mark.parametrize("norm", ["l1", "l2", "max"])
def test_matches_sklearn(X, norm):
    num = ["A", "B", "C"]
    t = Normalizer(norm=norm).fit(X)
    assert t.subset_ == num
    out = t.transform(X)
    ref = SkNormalizer(norm=norm).fit_transform(X.select(num).to_numpy().astype(float))
    assert np.allclose(out.select(num).to_numpy(), ref)
    assert all(out[c].dtype == pl.Float64 for c in num)
    assert out["S"].to_list() == X["S"].to_list()


def test_subset_not_inplace(X):
    t = Normalizer(subset=["A", "B"], inplace=False).fit(X)
    out = t.transform(X)
    assert out.columns == ["C", "S", "A__normalized", "B__normalized"]
    assert t.get_feature_names_out() == out.columns
    assert abs(out["A__normalized"][0] - 0.6) < 1e-10
    assert abs(out["B__normalized"][0] - 0.8) < 1e-10
    kept = Normalizer(subset=["A"], inplace=False, drop_columns=False).fit_transform(X)
    assert kept.columns == ["A", "B", "C", "S", "A__normalized"]


def test_nulls_ignored_in_norm():
    X = pl.DataFrame({"A": [3.0, None, None], "B": [4.0, -2.0, None]})
    out = Normalizer(norm="max").fit_transform(X)
    assert out["A"].to_list() == [0.75, None, None]
    assert out["B"].to_list() == [1.0, -1.0, None]


def test_params_unchanged_and_clone(X):
    from sklearn.base import clone

    t = Normalizer(norm="l1").fit(X)
    assert t.subset is None
    assert clone(t).get_params() == t.get_params()


def test_invalid_norm():
    with pytest.raises(ValidationError):
        Normalizer(norm="l3")


def test_no_numeric_column_passes_through():
    X = pl.DataFrame({"A": ["x", "y"]})
    assert Normalizer().fit(X).transform(X).equals(X)


def test_existing_column_named_like_temporary_norm_is_kept():
    X = pl.DataFrame({"a": [3.0, 0.0], "b": [4.0, 0.0], "__gators_row_norm__": [7.0, 8.0]})
    out = Normalizer(subset=["a", "b"]).fit_transform(X)
    assert out.columns == X.columns
    assert out["a"].to_list() == [0.6, 0.0]
    assert out["__gators_row_norm__"].to_list() == [7.0, 8.0]
