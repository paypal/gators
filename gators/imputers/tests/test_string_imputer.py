# SPDX-License-Identifier: Apache-2.0
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from gators.imputers.string_imputer import StringImputer
from gators.exceptions import NotFittedError


@pytest.fixture
def sample_X():
    return pl.DataFrame({"A": ["a", "b", None], "B": ["x", None, "y"], "C": [1, 2, 3]})


@pytest.fixture
def mode_X():
    return pl.DataFrame(
        {
            "A": ["a", "b", None, "a"],
            "B": ["x", "x", "y", None],
        }
    )


def test_fit_constant_strategy(sample_X):
    imputer = StringImputer(strategy="constant", value="__NULL__")
    imputer.fit(sample_X)

    assert imputer._statistics["A"] == "__NULL__"
    assert imputer._statistics["B"] == "__NULL__"


def test_fit_mode_strategy(mode_X):
    imputer = StringImputer(strategy="most_frequent")
    imputer.fit(mode_X)

    assert imputer._statistics["A"] == "a"
    assert imputer._statistics["B"] == "x"


def test_transform_constant_strategy(sample_X):
    imputer = StringImputer(strategy="constant", value="__NULL__", inplace=False)
    imputer.fit(sample_X)

    transformed = imputer.transform(sample_X)

    expected = pl.DataFrame(
        {
            "C": [1, 2, 3],
            "A__impute_constant": ["a", "b", "__NULL__"],
            "B__impute_constant": ["x", "__NULL__", "y"],
        }
    )

    assert_frame_equal(transformed, expected)


def test_transform_mode_strategy(mode_X):
    imputer = StringImputer(strategy="most_frequent", inplace=False)
    imputer.fit(mode_X)

    transformed = imputer.transform(mode_X)

    expected = pl.DataFrame(
        {
            "A__impute_most_frequent": ["a", "b", "a", "a"],
            "B__impute_most_frequent": ["x", "x", "y", "x"],
        }
    )

    assert_frame_equal(transformed, expected)


@pytest.fixture
def sample_X_drop():
    return pl.DataFrame(
        {
            "A": ["a", "b", None],
            "B": ["x", None, "y"],
        }
    )


def test_drop_columns(sample_X_drop):
    imputer = StringImputer(strategy="constant", value="__NULL__", drop_columns=False, inplace=False)
    imputer.fit(sample_X_drop)
    transformed = imputer.transform(sample_X_drop)
    expected = pl.DataFrame(
        {
            "A": ["a", "b", None],
            "B": ["x", None, "y"],
            "A__impute_constant": ["a", "b", "__NULL__"],
            "B__impute_constant": ["x", "__NULL__", "y"],
        }
    )

    assert_frame_equal(transformed, expected)


def test_transform_without_fit_returns_x_unchanged():
    """transform() before fit() raises NotFittedError."""


def test_transform_without_fit_returns_x_unchanged():
    X = pl.DataFrame({"A": ["a", None, "b"]})
    imputer = StringImputer(strategy="constant", value="__NULL__")
    with pytest.raises(NotFittedError):
        imputer.transform(X)


def test_most_frequent_all_null_defaults_to_null_sentinel():
    X = pl.DataFrame({"A": pl.Series([None, None, None], dtype=pl.String)})
    imputer = StringImputer(strategy="most_frequent")
    imputer.fit(X)
    assert imputer._statistics["A"] == "__NULL__"
    result = imputer.transform(X)
    assert result["A"].to_list() == ["__NULL__", "__NULL__", "__NULL__"]


def test_transform_inplace_true():
    """inplace=True fills nulls in the original columns (lines 124-126)."""
    X = pl.DataFrame({"A": ["a", None, "b"], "B": ["x", "y", None]})
    imputer = StringImputer(strategy="constant", value="__NULL__", inplace=True)
    imputer.fit(X)
    result = imputer.transform(X)
    assert result["A"].null_count() == 0
    assert result["B"].null_count() == 0
    assert result["A"][1] == "__NULL__"
    assert result["B"][2] == "__NULL__"


# ── F5: Categorical and Enum columns ──────────────────────────────────────────

@pytest.fixture
def cat_X():
    return pl.DataFrame({
        "s": ["a", None, "b", "b"],
        "cat": pl.Series(["z", None, "a", "z"], dtype=pl.Categorical),
        "enum": pl.Series(["x", None, "y", "y"], dtype=pl.Enum(["x", "y"])),
        "num": [1.0, None, 2.0, 3.0],
    })


def test_auto_detect_categorical_and_enum(cat_X):
    imputer = StringImputer(strategy="most_frequent").fit(cat_X)
    assert imputer.subset_ == ["s", "cat", "enum"]
    result = imputer.transform(cat_X)
    assert result["s"].to_list() == ["a", "b", "b", "b"]
    assert result["cat"].to_list() == ["z", "z", "a", "z"]
    assert result["enum"].to_list() == ["x", "y", "y", "y"]
    assert result.schema == cat_X.schema
    assert result["num"].null_count() == 1


def test_most_frequent_tie_on_categorical_is_alphabetical():
    X = pl.DataFrame({"cat": pl.Series(["z", "a", None], dtype=pl.Categorical)})
    assert StringImputer(strategy="most_frequent").fit(X)._statistics == {"cat": "a"}


def test_constant_on_categorical_keeps_dtype(cat_X):
    result = StringImputer(strategy="constant", subset=["cat"]).fit_transform(cat_X)
    assert result["cat"].to_list() == ["z", "__NULL__", "a", "z"]
    assert result.schema["cat"] == pl.Categorical


def test_constant_on_enum_requires_a_category(cat_X):
    with pytest.raises(ValueError, match="Enum"):
        StringImputer(strategy="constant").fit(cat_X)
    result = StringImputer(strategy="constant", value="x", subset=["enum"]).fit_transform(cat_X)
    assert result["enum"].to_list() == ["x", "x", "y", "y"]


def test_most_frequent_empty_subset_selected():
    X = pl.DataFrame({"x": [1, 2]})
    imputer = StringImputer(strategy="most_frequent").fit(X)
    assert_frame_equal(imputer.transform(X), X)
