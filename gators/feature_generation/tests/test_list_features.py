# SPDX-License-Identifier: Apache-2.0
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from gators.feature_generation import ListFeatures

ALL = ["length", "n_unique", "sum", "mean", "median", "std", "min", "max", "first", "last"]


@pytest.fixture
def X():
    return pl.DataFrame(
        {"id": [1, 2, 3, 4], "v": [[1, 2, 2, 3], [5, None], [], None]},
        schema={"id": pl.Int64, "v": pl.List(pl.Int64)},
    )


def test_all_functions(X):
    result = ListFeatures(func=ALL).fit_transform(X)
    assert result.columns == ["id", "v"] + [f"v__{f}" for f in ALL]
    assert result.row(0)[2:7] == (4, 3, 8, 2.0, 2.0)
    assert abs(result["v__std"][0] - (2 / 3) ** 0.5) < 1e-10
    assert result.row(0)[8:] == (1, 3, 1, 3)
    assert result.row(1)[2:] == (2, 1, 5, 5.0, 5.0, None, 5, 5, 5, None)
    assert result.row(2)[2:] == (0, 0, 0, None, None, None, None, None, None, None)
    assert result.row(3)[2:] == (None,) * 10


def test_contains(X):
    result = ListFeatures(func=[], contains={"v": [2, 5]}, drop_columns=True).fit_transform(X)
    assert result.columns == ["id", "v__contains_2", "v__contains_5"]
    assert result["v__contains_2"].to_list() == [True, False, False, None]


@pytest.mark.parametrize("dtype", [pl.Array(pl.Float64, 2), pl.List(pl.Float32)])
def test_array_and_float_lists(dtype):
    X = pl.DataFrame({"v": [[1.0, 3.0], None]}, schema={"v": dtype})
    result = ListFeatures(func=["length", "mean"], drop_columns=True).fit_transform(X)
    assert result.rows() == [(2, 2.0), (None, None)]


def test_multidimensional_array():
    X = pl.DataFrame({"v": [[[1, 2], [3, 4]]]}, schema={"v": pl.Array(pl.Int64, (2, 2))})
    result = ListFeatures(drop_columns=True).fit_transform(X)
    assert result.rows() == [(2,)]


def test_non_numeric_lists(X):
    X = X.with_columns(pl.Series("s", [["a"], ["a", "b"], [], None], dtype=pl.List(pl.String)))
    auto = ListFeatures(func=["length", "sum"], drop_columns=True).fit(X)
    assert auto.get_feature_names_out() == ["id", "v__length", "v__sum", "s__length"]
    with pytest.raises(TypeError, match="need lists of numbers"):
        ListFeatures(subset=["s"], func=["sum"]).fit(X)
    categorical = X.with_columns(pl.col("s").cast(pl.List(pl.Categorical)))
    result = ListFeatures(subset=["s"], contains={"s": ["b"]}).fit_transform(categorical)
    assert result["s__contains_b"].to_list() == [False, True, False, None]


def test_invalid_parameters(X):
    with pytest.raises(ValueError, match="at least one entry"):
        ListFeatures(func=[])
    with pytest.raises(TypeError, match="expected List or Array"):
        ListFeatures(subset=["id"]).fit(X)
    with pytest.raises(ValueError, match="not selected"):
        ListFeatures(contains={"id": [1]}).fit(X)


def test_lazy_all_null_empty_and_json(X, tmp_path):
    model = ListFeatures(func=["length", "mean"], contains={"v": [1]}).fit(X)
    result = model.transform(X)
    assert_frame_equal(model.transform(X.lazy()).collect(), result)
    nulls = pl.DataFrame({"id": [1], "v": [None]})
    assert model.transform(nulls).row(0) == (1, None, None, None, None)
    assert model.transform(X.clear()).columns == result.columns
    model.save(tmp_path / "m.json")
    assert_frame_equal(ListFeatures.load(tmp_path / "m.json").transform(X), result)
