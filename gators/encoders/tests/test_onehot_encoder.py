# SPDX-License-Identifier: Apache-2.0
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from gators.encoders import OneHotEncoder
from gators.exceptions import NotFittedError


@pytest.fixture
def sample_X():
    return pl.DataFrame(
        {
            "A": ["foo", "bar", "foo", "bar", "baz"],
            "B": ["one", "one", "two", "two", "one"],
        }
    )


@pytest.fixture
def encoder():
    return OneHotEncoder()


def test_transform_defaults(sample_X):
    encoder = OneHotEncoder()
    encoder.fit(sample_X)
    transformed_X = encoder.transform(sample_X)
    expected_X = pl.DataFrame(
        {
            "A__foo": [1, 0, 1, 0, 0],
            "A__bar": [0, 1, 0, 1, 0],
            "A__baz": [0, 0, 0, 0, 1],
            "B__one": [1, 1, 0, 0, 1],
            "B__two": [0, 0, 1, 1, 0],
        },
        schema={
            "A__foo": pl.Float64,
            "A__bar": pl.Float64,
            "A__baz": pl.Float64,
            "B__one": pl.Float64,
            "B__two": pl.Float64,
        },
    )
    assert_frame_equal(transformed_X, expected_X, check_column_order=False)


def test_transform_with_columns_and_no_drop(sample_X):
    encoder = OneHotEncoder(subset=["A"], drop_columns=False)
    encoder.fit(sample_X)
    transformed_X = encoder.transform(sample_X)
    expected_X = pl.DataFrame(
        {
            "A": ["foo", "bar", "foo", "bar", "baz"],
            "B": ["one", "one", "two", "two", "one"],
            "A__foo": [1, 0, 1, 0, 0],
            "A__bar": [0, 1, 0, 1, 0],
            "A__baz": [0, 0, 0, 0, 1],
        },
        schema={
            "A": pl.String,
            "B": pl.String,
            "A__foo": pl.Float64,
            "A__bar": pl.Float64,
            "A__baz": pl.Float64,
        },
    )
    assert_frame_equal(transformed_X, expected_X, check_column_order=False)


def test_transform_with_min_count(sample_X):
    encoder = OneHotEncoder(min_count=2)
    encoder.fit(sample_X)
    transformed_X = encoder.transform(sample_X)
    expected_X = pl.DataFrame(
        {
            "A__foo": [1, 0, 1, 0, 0],
            "A__bar": [0, 1, 0, 1, 0],
            "B__one": [1, 1, 0, 0, 1],
            "B__two": [0, 0, 1, 1, 0],
        },
        schema={
            "A__foo": pl.Float64,
            "A__bar": pl.Float64,
            "B__one": pl.Float64,
            "B__two": pl.Float64,
        },
    )
    assert_frame_equal(transformed_X, expected_X, check_column_order=False)


def test_transform_with_min_count_ratio(sample_X):
    encoder = OneHotEncoder(min_count=0.3)
    encoder.fit(sample_X)
    transformed_X = encoder.transform(sample_X)
    expected_X = pl.DataFrame(
        {
            "A__foo": [1, 0, 1, 0, 0],
            "A__bar": [0, 1, 0, 1, 0],
            "B__one": [1, 1, 0, 0, 1],
            "B__two": [0, 0, 1, 1, 0],
        },
        schema={
            "A__foo": pl.Float64,
            "A__bar": pl.Float64,
            "B__one": pl.Float64,
            "B__two": pl.Float64,
        },
    )
    assert_frame_equal(transformed_X, expected_X, check_column_order=False)


def test_transform_with_categories(sample_X):
    categories = {"A": ["foo", "baz"], "B": ["one"]}
    encoder = OneHotEncoder(column_categories=categories)
    encoder.fit(sample_X)
    transformed_X = encoder.transform(sample_X)
    expected_X = pl.DataFrame(
        {
            "A__foo": [1, 0, 1, 0, 0],
            "A__baz": [0, 0, 0, 0, 1],
            "B__one": [1, 1, 0, 0, 1],
        },
        schema={"A__foo": pl.Float64, "A__baz": pl.Float64, "B__one": pl.Float64},
    )
    assert_frame_equal(transformed_X, expected_X, check_column_order=False)


def test_transform_with_missing_categories_at_test_time():
    """Test handling of categories present in fit but missing in transform."""
    train_X = pl.DataFrame(
        {
            "A": ["foo", "bar", "baz"],
            "B": ["one", "two", "three"],
        }
    )

    test_X = pl.DataFrame(
        {
            "A": ["foo", "bar"],  # Missing "baz"
            "B": ["one", "two"],  # Missing "three"
        }
    )

    encoder = OneHotEncoder()
    encoder.fit(train_X)
    transformed_X = encoder.transform(test_X)

    # Should have columns for all categories from fit, missing ones filled with 0
    assert "A__foo" in transformed_X.columns
    assert "A__bar" in transformed_X.columns
    assert "A__baz" in transformed_X.columns  # Should exist with zeros
    assert "B__three" in transformed_X.columns  # Should exist with zeros

    # Check that missing categories are filled with zeros
    assert all(transformed_X["A__baz"] == 0)
    assert all(transformed_X["B__three"] == 0)


def test_transform_categorical_dtype():
    X = pl.DataFrame(
        {
            "A": pl.Series(["foo", "bar", "foo", "bar", "baz"]).cast(pl.Categorical),
            "B": pl.Series(["one", "one", "two", "two", "one"]).cast(pl.Categorical),
        }
    )
    encoder = OneHotEncoder()
    encoder.fit(X)
    transformed_X = encoder.transform(X)
    expected_X = pl.DataFrame(
        {
            "A__foo": [1, 0, 1, 0, 0],
            "A__bar": [0, 1, 0, 1, 0],
            "A__baz": [0, 0, 0, 0, 1],
            "B__one": [1, 1, 0, 0, 1],
            "B__two": [0, 0, 1, 1, 0],
        },
        schema={
            "A__foo": pl.Float64,
            "A__bar": pl.Float64,
            "A__baz": pl.Float64,
            "B__one": pl.Float64,
            "B__two": pl.Float64,
        },
    )
    assert_frame_equal(transformed_X, expected_X, check_column_order=False)


def test_transform_without_fit_returns_x_unchanged():
    """transform() before fit() raises NotFittedError."""


def test_transform_without_fit_returns_x_unchanged():
    X = pl.DataFrame({"cat": ["a", "b", "c"]})
    encoder = OneHotEncoder()
    with pytest.raises(NotFittedError):
        encoder.transform(X)


def test_transform_null_maps_to_missing_category():
    """Null values must be flagged via the MISSING__ indicator learned in fit(), not left all-zero."""
    X = pl.DataFrame({"A": ["foo", "bar", "foo", None]})
    encoder = OneHotEncoder(subset=["A"])
    encoder.fit(X)
    transformed_X = encoder.transform(X)
    expected_X = pl.DataFrame(
        {
            "A__foo": [1.0, 0.0, 1.0, 0.0],
            "A__bar": [0.0, 1.0, 0.0, 0.0],
            "A__MISSING__": [0.0, 0.0, 0.0, 1.0],
        }
    )
    assert_frame_equal(transformed_X, expected_X, check_column_order=False)


def test_refit_learns_new_categories():
    """fit must not store learned categories in the column_categories parameter."""
    encoder = OneHotEncoder().fit(pl.DataFrame({"c": ["a", "b"]}))
    assert encoder.column_categories is None
    assert encoder.column_categories_ == {"c": ["a", "b"]}
    encoder.fit(pl.DataFrame({"c": ["x", "y"]}))
    assert encoder.column_categories_ == {"c": ["x", "y"]}
    assert encoder._column_mapping == {"c": ["c__x", "c__y"]}


def test_given_column_categories_are_kept():
    encoder = OneHotEncoder(column_categories={"c": ["a"]}).fit(pl.DataFrame({"c": ["a", "b"]}))
    assert encoder.column_categories == {"c": ["a"]}
    assert encoder.subset_ == ["c"]


def test_inverse_transform_without_categorical_column_is_identity():
    X = pl.DataFrame({"A": [1.0, 2.0]})
    enc = OneHotEncoder().fit(X)
    assert_frame_equal(enc.inverse_transform(X), X)
