# SPDX-License-Identifier: Apache-2.0
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from gators.discretizers.custom_discretizer import CustomDiscretizer


@pytest.fixture
def sample_dataframe() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "feature1": [0.5, 1.5, 2.5, 3.5, 4.5],
            "feature2": [1, 3, 5, 7, 9],
        }
    )


def test_transform_with_defaults(sample_dataframe: pl.DataFrame):
    custom_discretizer = CustomDiscretizer(
        subset=["feature1", "feature2"],
        bins={"feature1": [2, 3], "feature2": [3, 5]},
        num_bins=5,
        rounding=3,
        drop_columns=True,
        inplace=False,
    )
    _ = custom_discretizer.fit(sample_dataframe)
    transformed_X = custom_discretizer.transform(sample_dataframe).cast(pl.String)
    expected_X = pl.DataFrame(
        {
            "feature1__discretize_custom": [
                "(-inf,2.0]",
                "(-inf,2.0]",
                "(2.0,3.0]",
                "(3.0,inf)",
                "(3.0,inf)",
            ],
            "feature2__discretize_custom": [
                "(-inf,3.0]",
                "(-inf,3.0]",
                "(3.0,5.0]",
                "(5.0,inf)",
                "(5.0,inf)",
            ],
        }
    )
    assert_frame_equal(transformed_X, expected_X)


def test_transform_without_dropping_columns(sample_dataframe: pl.DataFrame):
    custom_discretizer = CustomDiscretizer(
        subset=["feature1"],
        bins={"feature1": [2, 3], "feature2": [3, 5]},
        num_bins=5,
        rounding=3,
        drop_columns=False,
        inplace=False,
    )
    _ = custom_discretizer.fit(sample_dataframe)
    transformed_X = custom_discretizer.transform(sample_dataframe).with_columns(
        pl.col("feature1__discretize_custom").cast(pl.String)
    )
    expected_X = pl.DataFrame(
        {
            "feature1": [0.5, 1.5, 2.5, 3.5, 4.5],
            "feature2": [1, 3, 5, 7, 9],
            "feature1__discretize_custom": [
                "(-inf,2.0]",
                "(-inf,2.0]",
                "(2.0,3.0]",
                "(3.0,inf)",
                "(3.0,inf)",
            ],
        }
    )
    assert_frame_equal(transformed_X, expected_X)


def test_transform_columns_none(sample_dataframe: pl.DataFrame):
    """Test with subset=None, should use bins dict keys."""
    custom_discretizer = CustomDiscretizer(
        subset=None,
        bins={"feature1": [2, 3]},
        rounding=3,
        drop_columns=True,
        inplace=False,
    )
    _ = custom_discretizer.fit(sample_dataframe)
    # Columns should be derived from bins
    assert custom_discretizer.subset_ == ["feature1"]

    transformed_X = custom_discretizer.transform(sample_dataframe)
    expected_X = pl.DataFrame(
        {
            "feature2": [1, 3, 5, 7, 9],
            "feature1__discretize_custom": [
                "(-inf,2.0]",
                "(-inf,2.0]",
                "(2.0,3.0]",
                "(3.0,inf)",
                "(3.0,inf)",
            ],
        }
    )
    # Compare values, not dtype (can be Categorical or Enum)
    assert_frame_equal(transformed_X.cast(pl.String), expected_X.cast(pl.String))


def test_transform_as_numerics(sample_dataframe: pl.DataFrame):
    """Test with as_numerics=True, should generate numeric labels."""
    custom_discretizer = CustomDiscretizer(
        subset=["feature1"],
        bins={"feature1": [2, 3]},
        rounding=3,
        drop_columns=True,
        inplace=False,
        as_numerics=True,
    )
    _ = custom_discretizer.fit(sample_dataframe)
    transformed_X = custom_discretizer.transform(sample_dataframe)
    expected_X = pl.DataFrame(
        {
            "feature2": [1, 3, 5, 7, 9],
            "feature1__discretize_custom": [0, 0, 1, 2, 2],
        }
    )
    # Check values match (dtype should be numeric)
    assert transformed_X["feature1__discretize_custom"].dtype == pl.Float64
    assert_frame_equal(
        transformed_X,
        expected_X.with_columns(
            pl.col("feature1__discretize_custom").cast(
                transformed_X["feature1__discretize_custom"].dtype
            )
        ),
    )


if __name__ == "__main__":
    pytest.main()


def test_infinite_edges_are_accepted(sample_dataframe: pl.DataFrame):
    """-inf/inf edges, as the bins docs allow, give the same bins as the inner edges alone."""
    inf = float("inf")
    with_inf = CustomDiscretizer(bins={"feature1": [-inf, 2, 3, inf]}).fit(sample_dataframe)
    inner = CustomDiscretizer(bins={"feature1": [2, 3]}).fit(sample_dataframe)
    assert_frame_equal(with_inf.transform(sample_dataframe), inner.transform(sample_dataframe))
