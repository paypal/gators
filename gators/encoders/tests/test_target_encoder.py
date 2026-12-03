# SPDX-License-Identifier: Apache-2.0
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from gators.encoders import TargetEncoder


@pytest.fixture
def sample_X():
    return pl.DataFrame(
        {
            "A": ["foo", "bar", "foo", "bar", "baz"],
            "B": ["true", "false", "true", "true", "false"],
        }
    )


@pytest.fixture
def sample_target():
    return pl.Series("target", [1, 0, 1, 1, 0])


def test_transform_defaults(sample_X, sample_target):
    encoder = TargetEncoder(inplace=False)
    encoder.fit(sample_X, sample_target)
    transformed_X = encoder.transform(sample_X)
    expected_X = pl.DataFrame(
        {
            "A__target_enc": [1.0, 0.5, 1.0, 0.5, 0.0],
            "B__target_enc": [1.0, 0.0, 1.0, 1.0, 0.0],
        }
    )
    assert_frame_equal(transformed_X, expected_X, check_column_order=False)


def test_transform_with_columns_and_no_drop(sample_X, sample_target):
    encoder = TargetEncoder(subset=["A"], drop_columns=False, inplace=False)
    encoder.fit(sample_X, sample_target)
    transformed_X = encoder.transform(sample_X)
    expected_X = pl.DataFrame(
        {
            "A": ["foo", "bar", "foo", "bar", "baz"],
            "B": ["true", "false", "true", "true", "false"],
            "A__target_enc": [1.0, 0.5, 1.0, 0.5, 0.0],
        }
    )
    assert_frame_equal(transformed_X, expected_X, check_column_order=False)


def test_transform_with_min_count(sample_X, sample_target):
    encoder = TargetEncoder(min_count=2, inplace=False)
    encoder.fit(sample_X, sample_target)
    transformed_X = encoder.transform(sample_X)
    expected_X = pl.DataFrame(
        {
            "A__target_enc": [1.0, 0.5, 1.0, 0.5, 0.0],
            "B__target_enc": [1.0, 0.0, 1.0, 1.0, 0.0],
        }
    )
    assert_frame_equal(transformed_X, expected_X, check_column_order=False)


def test_transform_with_min_count_ratio(sample_X, sample_target):
    encoder = TargetEncoder(min_count=0.3, inplace=False)
    encoder.fit(sample_X, sample_target)
    transformed_X = encoder.transform(sample_X)
    expected_X = pl.DataFrame(
        {
            "A__target_enc": [1.0, 0.5, 1.0, 0.5, 0.0],
            "B__target_enc": [1.0, 0.0, 1.0, 1.0, 0.0],
        }
    )
    assert_frame_equal(transformed_X, expected_X, check_column_order=False)


def test_transform_unseen(sample_X, sample_target):
    encoder = TargetEncoder(inplace=False)
    encoder.fit(sample_X, sample_target)
    sample_X_new = pl.DataFrame(
        {
            "A": [None, "bar", "foo", "bar", "zeta"],
            "B": [None, "false", "true", "true", "false"],
        }
    )
    transformed_X = encoder.transform(sample_X_new)
    expected_X = pl.DataFrame(
        {
            "A__target_enc": [0.0, 0.5, 1.0, 0.5, 0.0],
            "B__target_enc": [0.0, 0.0, 1.0, 1.0, 0.0],
        }
    )
    assert_frame_equal(transformed_X, expected_X, check_column_order=False)


def test_fit_without_y_raises_value_error():
    """fit() raises ValueError when y is None."""
    X = pl.DataFrame({"A": ["a", "b", "c"]})
    encoder = TargetEncoder(subset=["A"])
    with pytest.raises(ValueError, match="requires a target variable"):
        encoder.fit(X, y=None)


def test_target_encoder_with_enum_columns():
    """Enum columns are cast to String before unpivot so no SchemaError is raised."""
    X = pl.DataFrame(
        {
            "A": pl.Series(["[0,1)", "[1,2)", "[0,1)", "[1,2)", "[0,1)"]).cast(
                pl.Enum(["[0,1)", "[1,2)"])
            ),
            "B": pl.Series(["[0,5)", "[5,10)", "[5,10)", "[0,5)", "[0,5)"]).cast(
                pl.Enum(["[0,5)", "[5,10)"])
            ),
        }
    )
    y = pl.Series("target", [1, 0, 1, 1, 0])
    encoder = TargetEncoder(inplace=False)
    encoder.fit(X, y=y)
    result = encoder.transform(X)
    assert result.shape == (5, 2)
    assert "A__target_enc" in result.columns
    assert "B__target_enc" in result.columns
    assert result.dtypes == [pl.Float64, pl.Float64]


def test_target_encoder_with_categorical_columns():
    """Categorical columns are cast to String before unpivot so no SchemaError is raised."""
    X = pl.DataFrame(
        {
            "A": pl.Series(["cat", "dog", "cat", "dog", "cat"]).cast(pl.Categorical),
            "B": pl.Series(["x", "x", "y", "y", "x"]).cast(pl.Categorical),
        }
    )
    y = pl.Series("target", [1, 0, 1, 1, 0])
    encoder = TargetEncoder(inplace=False)
    encoder.fit(X, y=y)
    result = encoder.transform(X)
    assert result.shape == (5, 2)
    assert result.dtypes == [pl.Float64, pl.Float64]


def test_multiclass_target_needs_two_classes():
    X = pl.DataFrame({"A": ["a", "b"]})
    with pytest.raises(ValueError, match="at least 2 classes"):
        TargetEncoder(target_type="multiclass").fit(X, pl.Series([1, 1]))


def test_fit_transform_lazy_frame_stays_lazy():
    X = pl.DataFrame({"A": ["a", "b", "a", "b"]})
    y = pl.Series([1.0, 0.0, 1.0, 0.0])
    out = TargetEncoder(cv=2, shuffle=False).fit_transform(X.lazy(), y)
    assert isinstance(out, pl.LazyFrame)
    expected = TargetEncoder(cv=2, shuffle=False).fit_transform(X, y)
    assert_frame_equal(out.collect(), expected)


@pytest.mark.parametrize(
    ("params", "expected_a"),
    [({}, 0.0), ({"smooth": 2.0}, 0.5), ({"cv": 2, "shuffle": False}, 0.0)],
)
def test_column_with_every_category_below_min_count_is_encoded_as_unknown(params, expected_a):
    X = pl.DataFrame({"A": ["a", "b", "a", "b"], "B": ["c", "c", "c", "d"]})
    y = pl.Series([1.0, 0.0, 1.0, 0.0])
    enc = TargetEncoder(min_count=3, **params).fit(X, y)
    out = enc.transform(X)
    assert out["A"].dtype == pl.Float64
    assert out["A"].to_list() == [expected_a] * 4
    assert enc.mapping_["A"] == {}


def test_multiclass_column_with_every_category_below_min_count():
    X = pl.DataFrame({"A": ["a", "b", "a", "b"]})
    y = pl.Series(["r", "g", "b", "r"])
    out = TargetEncoder(min_count=3, target_type="multiclass").fit(X, y).transform(X)
    assert out.columns == ["A__target_enc_b", "A__target_enc_g", "A__target_enc_r"]
    assert all(v == 0.0 for col in out.columns for v in out[col])
