# SPDX-License-Identifier: Apache-2.0
import polars as pl
import pytest
from polars.testing import assert_frame_equal
from sklearn.preprocessing import MultiLabelBinarizer

from gators.encoders import MultiHotEncoder
from gators.pipeline import Pipeline
from gators.scalers import StandardScaler


@pytest.fixture
def X():
    return pl.DataFrame(
        {"id": [1, 2, 3, 4], "tags": [["a", "b", "a"], ["a", None], None, []]},
        schema={"id": pl.Int64, "tags": pl.List(pl.String)},
    )


def test_basic(X):
    result = MultiHotEncoder(dtype="uint8").fit_transform(X)
    expected = pl.DataFrame(
        {"id": [1, 2, 3, 4], "tags__a": [1, 1, 0, 0], "tags__b": [1, 0, 0, 0]},
        schema={"id": pl.Int64, "tags__a": pl.UInt8, "tags__b": pl.UInt8},
    )
    assert_frame_equal(result, expected)


def test_matches_sklearn():
    rows = [["x", "y"], ["z"], [], ["y", "z", "y"]]
    binarizer = MultiLabelBinarizer().fit(rows)
    result = MultiHotEncoder().fit_transform(pl.DataFrame({"t": rows}))
    names = [f"t__{c}" for c in binarizer.classes_]
    assert result.select(names).to_numpy().tolist() == binarizer.transform(rows).tolist()


def test_order_min_count_and_max_categories():
    X = pl.DataFrame({"t": [["c", "b"], ["b", "a"], ["b"], ["c"]]})
    assert MultiHotEncoder().fit(X).get_feature_names_out() == ["t__b", "t__c", "t__a"]
    assert MultiHotEncoder(min_count=2).fit(X).get_feature_names_out() == ["t__b", "t__c"]
    assert MultiHotEncoder(min_count=0.75).fit(X).get_feature_names_out() == ["t__b"]
    assert MultiHotEncoder(max_categories=1).fit(X).get_feature_names_out() == ["t__b"]


def test_column_categories_and_keep_columns(X):
    encoder = MultiHotEncoder(column_categories={"tags": ["b", "z"]}, drop_columns=False)
    result = encoder.fit_transform(X)
    assert result.columns == ["id", "tags", "tags__b", "tags__z"]
    assert result["tags__z"].sum() == 0


@pytest.mark.parametrize(
    "dtype",
    [
        pl.Array(pl.String, 2),
        pl.List(pl.Categorical),
        pl.List(pl.Enum(["a", "b"])),
        pl.Array(pl.Enum(["a", "b"]), 2),
    ],
)
def test_other_list_dtypes(dtype):
    X = pl.DataFrame({"t": [["a", "b"], ["b", "b"], None]}, schema={"t": dtype})
    result = MultiHotEncoder(dtype="int8").fit_transform(X)
    assert result.to_dict(as_series=False) == {"t__b": [1, 1, 0], "t__a": [1, 0, 0]}


def test_integer_elements():
    result = MultiHotEncoder(dtype="boolean").fit_transform(pl.DataFrame({"t": [[1, 2], [2]]}))
    assert result.to_dict(as_series=False) == {"t__2": [True, True], "t__1": [True, False]}


def test_handle_missing(X):
    result = MultiHotEncoder(handle_missing="null").fit_transform(X)
    assert result["tags__a"].to_list() == [1.0, 1.0, None, 0.0]
    with pytest.raises(ValueError, match="'tags' has null lists"):
        MultiHotEncoder(handle_missing="error").fit(X).transform(X)


def test_handle_unknown(X):
    new = pl.DataFrame({"id": [1], "tags": [["a", "zzz"]]})
    assert MultiHotEncoder().fit(X).transform(new)["tags__a"].to_list() == [1.0]
    encoder = MultiHotEncoder(handle_unknown="error").fit(X)
    assert encoder.transform(X).height == 4  # nulls and empty lists are not unknown
    with pytest.raises(ValueError, match="'tags' has unknown categories"):
        encoder.transform(new)
    with pytest.raises(ValueError, match="unknown categories"):
        encoder.transform(new.lazy())


def test_all_null_and_empty_frames(X):
    encoder = MultiHotEncoder().fit(X)
    nulls = pl.DataFrame({"id": [1, 2], "tags": [None, None]})
    assert encoder.transform(nulls)["tags__a"].to_list() == [0.0, 0.0]
    assert encoder.transform(X.clear()).columns == ["id", "tags__a", "tags__b"]
    assert MultiHotEncoder().fit_transform(X.clear()).columns == ["id"]


def test_rejects_other_columns(X):
    with pytest.raises(TypeError, match="expected List or Array"):
        MultiHotEncoder(subset=["id"]).fit(X)
    with pytest.raises(TypeError, match="nested"):
        MultiHotEncoder().fit(pl.DataFrame({"t": [[[1]], [[2]]]}))
    with pytest.raises(ValueError, match="duplicate output columns"):
        MultiHotEncoder().fit(X.with_columns(pl.lit(1).alias("tags__a")))


def test_lazy_pipeline_and_persistence(X, tmp_path):
    pipe = Pipeline(
        steps=[("hot", MultiHotEncoder()), ("scale", StandardScaler(subset=["tags__a"]))]
    )
    result = pipe.fit_transform(X)
    assert_frame_equal(pipe.transform(X.lazy()).collect(), result)
    assert pipe.get_feature_names_out() == result.columns
    trimmed = pipe.trim_to(["tags__b"])
    assert_frame_equal(trimmed.transform(X).select("tags__b"), result.select("tags__b"))
    pipe.save(tmp_path / "pipe.json")
    assert_frame_equal(Pipeline.load(tmp_path / "pipe.json").transform(X), result)
