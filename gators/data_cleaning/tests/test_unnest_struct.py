# SPDX-License-Identifier: Apache-2.0
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from gators.data_cleaning import UnnestStruct
from gators.exceptions import SchemaError


@pytest.fixture
def X():
    return pl.DataFrame(
        {
            "id": [1, 2],
            "user": [{"age": 31, "geo": {"country": "FR", "zip": 1}}, None],
            "other": [{"x": 0.5}, {"x": 1.5}],
        }
    )


def test_flattens_every_level(X):
    result = UnnestStruct().fit_transform(X)
    assert result.columns == [
        "id",
        "user__age",
        "user__geo__country",
        "user__geo__zip",
        "other__x",
    ]
    assert result.rows() == [(1, 31, "FR", 1, 0.5), (2, None, None, None, 1.5)]


def test_options(X):
    step = UnnestStruct(subset=["user"], separator=".", max_depth=1, drop_columns=False)
    result = step.fit_transform(X)
    assert result.columns == ["id", "user", "other", "user.age", "user.geo"]
    assert isinstance(result.schema["user.geo"], pl.Struct)
    assert UnnestStruct(max_depth=2).fit_transform(X).equals(UnnestStruct().fit_transform(X))


def test_errors(X):
    with pytest.raises(TypeError, match="expected Struct"):
        UnnestStruct(subset=["id"]).fit(X)
    with pytest.raises(ValueError, match="duplicate output columns"):
        UnnestStruct().fit(X.with_columns(pl.lit(1).alias("other__x")))
    with pytest.raises(SchemaError):
        UnnestStruct().fit(X).transform(X.with_columns(pl.struct(y=1).alias("other")))


def test_lazy_all_null_empty_and_json(X, tmp_path):
    step = UnnestStruct().fit(X)
    result = step.transform(X)
    assert step.get_feature_names_out() == result.columns
    assert_frame_equal(step.transform(X.lazy()).collect(), result)
    nulls = X.with_columns(pl.lit(None).alias("user"))
    assert step.transform(nulls)["user__geo__zip"].to_list() == [None, None]
    assert step.transform(X.clear()).schema == result.schema
    step.save(tmp_path / "s.json")
    assert_frame_equal(UnnestStruct.load(tmp_path / "s.json").transform(X), result)


def test_no_struct_column():
    X = pl.DataFrame({"a": [1]})
    assert_frame_equal(UnnestStruct().fit_transform(X), X)
