# SPDX-License-Identifier: Apache-2.0
import numpy as np
import polars as pl
import pytest

from gators.exceptions import SchemaError
from gators.pipeline import ModelHandoff


@pytest.fixture
def X():
    return pl.DataFrame(
        {
            "i": [1, 2, None],
            "f": pl.Series([0.5, None, 2.5], dtype=pl.Float32),
            "b": [True, None, False],
            "s": ["b", "a", None],
            "c": pl.Series(["y", None, "x"], dtype=pl.Categorical),
            "e": pl.Series(["lo", "hi", "hi"], dtype=pl.Enum(["lo", "mid", "hi"])),
        }
    )


NUMERIC = ["i", "f", "b"]


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_numpy_output_is_c_contiguous(X, dtype):
    out = ModelHandoff(dtype=dtype).fit_transform(X.select(NUMERIC))
    assert out.dtype == np.dtype(dtype)
    assert out.flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(out, [[1, 0.5, 1], [2, np.nan, np.nan], [np.nan, 2.5, 0]])


def test_column_order_is_the_fitted_one(X):
    X = X.select(NUMERIC)
    handoff = ModelHandoff().fit(X)
    shuffled = X.select("b", "f", "i").with_columns(extra=pl.lit("z"))
    np.testing.assert_array_equal(handoff.transform(shuffled), handoff.transform(X))
    np.testing.assert_array_equal(handoff.transform(shuffled.lazy()), handoff.transform(X))
    assert handoff.get_feature_names_out() == handoff.feature_names_in_ == NUMERIC


def test_subset_order():
    X = pl.DataFrame({"a": [1], "b": [2], "id": ["k"]})
    handoff = ModelHandoff(subset=["b", "a"]).fit(X)
    assert handoff.transform(X).tolist() == [[2.0, 1.0]]


def test_numeric_dtype_change_is_accepted_only_for_arrays():
    train, serve = pl.DataFrame({"a": [1, 2]}), pl.DataFrame({"a": [1.5]})
    assert ModelHandoff().fit(train).transform(serve).tolist() == [[1.5]]
    with pytest.raises(SchemaError, match="dtype"):
        ModelHandoff(output="arrow").fit(train).transform(serve)


def test_schema_errors():
    handoff = ModelHandoff().fit(pl.DataFrame({"a": [1], "b": [2]}))
    with pytest.raises(SchemaError, match="missing"):
        handoff.transform(pl.DataFrame({"a": [1]}))
    with pytest.raises(SchemaError, match="dtype"):
        handoff.transform(pl.DataFrame({"a": ["1"], "b": [2]}))


def test_numpy_output_rejects_categories(X):
    with pytest.raises(TypeError, match="output='codes'"):
        ModelHandoff().fit(X)


@pytest.mark.parametrize("output", ["numpy", "codes", "arrow"])
def test_unsupported_dtype_rejected(output):
    with pytest.raises(TypeError, match="'l'"):
        ModelHandoff(output=output).fit(pl.DataFrame({"l": [[1, 2]]}))


def test_codes(X):
    handoff = ModelHandoff(output="codes").fit(X)
    assert handoff.categorical_features_ == ["s", "c", "e"]
    assert handoff.categorical_indices_ == [3, 4, 5]
    assert handoff.categories_ == {"s": ["a", "b"], "c": ["x", "y"], "e": ["lo", "mid", "hi"]}
    np.testing.assert_array_equal(
        handoff.transform(X)[:, 3:], [[1, 1, 0], [0, np.nan, 2], [np.nan, 0, 2]]
    )


def test_unseen_and_all_null_categories():
    X = pl.DataFrame({"s": ["a", "b"], "n": pl.Series([None, None], dtype=pl.String)})
    handoff = ModelHandoff(output="codes").fit(X)
    out = handoff.transform(pl.DataFrame({"s": ["b", "zzz"], "n": ["q", None]}))
    np.testing.assert_array_equal(out, [[1, np.nan], [np.nan, np.nan]])


def test_arrow_has_no_dictionary(X):
    pa = pytest.importorskip("pyarrow")
    handoff = ModelHandoff(output="arrow").fit(X)
    table = handoff.transform(X)
    assert table.column_names == X.columns
    assert not any(pa.types.is_dictionary(t) for t in table.schema.types)
    assert table.schema.field("i").type == pa.int64()
    assert table.schema.field("b").type == pa.uint8()
    assert table.column("s").to_pylist() == [1, 0, None]
    assert all(column.num_chunks == 1 for column in table.columns)


def test_empty_frame(X):
    handoff = ModelHandoff(output="codes").fit(X)
    assert handoff.transform(X.clear()).shape == (0, 6)
