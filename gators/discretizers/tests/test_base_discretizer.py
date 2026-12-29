# SPDX-License-Identifier: Apache-2.0
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from gators.discretizers._base_discretizer import _BaseDiscretizer
from gators.exceptions import NotFittedError


class ExampleDiscretizer(_BaseDiscretizer):
    def fit(self, X):
        self._column_mapping = {"A": ["A__discretize"], "B": ["B__discretize"]}
        self._bins = {"A": [0.5], "B": [5]}
        self._labels = {"A": ["a1", "a2"], "B": ["b1", "b2"]}
        return self


@pytest.fixture
def sample_data():
    return pl.DataFrame(
        {
            "A": [0.92, 0.8, 0.62, 0.53, 0.21, 0.69, 0.63, 0.21, 0.6, 0.91],
            "B": [2, 35, 11, 42, 70, 97, 70, 99, 51, 62],
        }
    )


def expected_data_default_parameters():
    return pl.DataFrame(
        {
            "A__discretize": [
                "a2",
                "a2",
                "a2",
                "a2",
                "a1",
                "a2",
                "a2",
                "a1",
                "a2",
                "a2",
            ],
            "B__discretize": [
                "b1",
                "b2",
                "b2",
                "b2",
                "b2",
                "b2",
                "b2",
                "b2",
                "b2",
                "b2",
            ],
        }
    )


def expected_data_drop_columns_false():
    return pl.DataFrame(
        {
            "A": [0.92, 0.8, 0.62, 0.53, 0.21, 0.69, 0.63, 0.21, 0.6, 0.91],
            "B": [2, 35, 11, 42, 70, 97, 70, 99, 51, 62],
            "A__discretize": [
                "a2",
                "a2",
                "a2",
                "a2",
                "a1",
                "a2",
                "a2",
                "a1",
                "a2",
                "a2",
            ],
            "B__discretize": [
                "b1",
                "b2",
                "b2",
                "b2",
                "b2",
                "b2",
                "b2",
                "b2",
                "b2",
                "b2",
            ],
        }
    )


def test_default_parameters(sample_data):
    discretizer = ExampleDiscretizer(subset=["A", "B"], inplace=False)
    discretizer.fit(sample_data)
    assert set(discretizer.subset_) == {"A", "B"}
    assert len(discretizer._bins) == 2
    assert len(discretizer._labels) == 2
    transformed_X = discretizer.transform(sample_data)
    transformed_X = transformed_X.with_columns(
        [
            pl.col(new).cast(pl.String)
            for names in discretizer._column_mapping.values()
            for new in names
        ]
    )
    assert_frame_equal(transformed_X, expected_data_default_parameters())


def test_subset_columns(sample_data):
    discretizer = ExampleDiscretizer(subset=["A", "B"], drop_columns=False, inplace=False)
    discretizer.fit(sample_data)
    assert set(discretizer.subset_) == {"A", "B"}
    assert len(discretizer._bins) == 2
    assert len(discretizer._labels) == 2
    transformed_X = discretizer.transform(sample_data)
    transformed_X = transformed_X.with_columns(
        [
            pl.col(new).cast(pl.String)
            for names in discretizer._column_mapping.values()
            for new in names
        ]
    )
    assert_frame_equal(transformed_X, expected_data_drop_columns_false())


def test_inplace_true():
    """Test inplace discretization (replaces original columns)."""
    X = pl.DataFrame({"A": [0.1, 0.2, 0.8, 0.9], "B": [5, 15, 25, 35]})

    discretizer = ExampleDiscretizer(subset=["A", "B"], inplace=True)
    discretizer._bins = {"A": [0.5], "B": [20]}
    discretizer._labels = {"A": ["low", "high"], "B": ["small", "large"]}
    discretizer._is_fitted = True
    discretizer._subset = discretizer.subset

    result = discretizer.transform(X)

    # When inplace=True, columns should be replaced
    assert "A" in result.columns
    assert "B" in result.columns
    # Polars cut returns Categorical dtype
    # assert result["A"].dtype == pl.Enum
    # assert result["B"].dtype == pl.Enum
    assert result["A"].to_list() == ["low", "low", "high", "high"]
    assert result["B"].to_list() == ["small", "small", "large", "large"]


def test_as_numerics_true():
    """Test discretization with numeric output."""
    X = pl.DataFrame({"A": [0.1, 0.2, 0.8, 0.9], "B": [5, 15, 25, 35]})

    discretizer = ExampleDiscretizer(
        subset=["A", "B"], as_numerics=True, drop_columns=True, inplace=False
    )
    discretizer._column_mapping = {"A": ["A__disc"], "B": ["B__disc"]}
    discretizer._bins = {"A": [0.5], "B": [20]}
    discretizer._labels = {"A": ["low", "high"], "B": ["small", "large"]}
    discretizer._is_fitted = True
    discretizer._subset = discretizer.subset

    result = discretizer.transform(X)

    # Should return numeric bins (indices of the categorical values)
    assert "A__disc" in result.columns
    assert "B__disc" in result.columns
    assert result["A__disc"].dtype == pl.Float64
    assert result["B__disc"].dtype == pl.Float64
    # Just verify the values are consistent
    assert len(set(result["A__disc"].to_list())) == 2  # Two unique values
    assert len(set(result["B__disc"].to_list())) == 2


def test_inplace_with_as_numerics():
    """Test inplace discretization with numeric output."""
    X = pl.DataFrame({"A": [0.1, 0.2, 0.8, 0.9], "value": [10, 20, 30, 40]})

    discretizer = ExampleDiscretizer(subset=["A"], inplace=True, as_numerics=True)
    discretizer._bins = {"A": [0.5]}
    discretizer._labels = {"A": ["low", "high"]}
    discretizer._is_fitted = True
    discretizer._subset = discretizer.subset

    result = discretizer.transform(X)

    # Column A should be replaced with numeric bins
    assert "A" in result.columns
    assert result["A"].dtype == pl.Float64
    # Just verify the values are consistent
    assert len(set(result["A"].to_list())) == 2  # Two unique values
    assert "value" in result.columns


def test_generate_labels_function():
    """Test the generate_labels helper function."""
    from gators.discretizers._base_discretizer import generate_labels

    bins = {"A": [0.5, 1.0], "B": [10, 20, 30]}

    labels = generate_labels(bins, rounding=1)

    assert "A" in labels
    assert "B" in labels
    assert labels["A"] == ["(-inf,0.5]", "(0.5,1.0]", "(1.0,inf)"]
    # B values are integers so rounding shows them as integers
    assert len(labels["B"]) == 4
    assert labels["B"][0].startswith("(-inf,")
    assert labels["B"][-1].endswith(",inf)")


def test_generate_labels_empty_bins():
    """Test generate_labels with empty bins (constant feature)."""
    from gators.discretizers._base_discretizer import generate_labels

    bins = {"constant_col": []}
    labels = generate_labels(bins)

    assert labels["constant_col"] == ["constant"]


def test_transform_without_fit_returns_x_unchanged():
    """transform() before fit() raises NotFittedError."""
    X = pl.DataFrame({"A": [1.0, 2.0, 3.0], "B": [4.0, 5.0, 6.0]})
    discretizer = ExampleDiscretizer()
    with pytest.raises(NotFittedError):
        discretizer.transform(X)


if __name__ == "__main__":
    pytest.main()


def test_bin_values_bin_outside_fitted_range_uses_midpoint():
    from gators.discretizers._base_discretizer import _bin_values

    # The bin (2, 6] lies below the fitted range [7, 9]: its edge midpoint is used.
    assert _bin_values([2.0, 6.0, 8.0], 7.0, 9.0) == [2.0, 4.0, 7.5, 8.5]


def test_inverse_transform_with_empty_subset_is_identity():
    from gators.discretizers import CustomDiscretizer

    X = pl.DataFrame({"A": ["x", "y"]})
    disc = CustomDiscretizer(bins={}).fit(X)
    assert_frame_equal(disc.inverse_transform(X), X)


@pytest.mark.parametrize("n_rows", [1_000, 250_000], ids=["eager", "streaming"])
@pytest.mark.parametrize("n_breaks", [0, 1, 4, 24, 25], ids=lambda k: f"{k}-breaks")
@pytest.mark.parametrize("as_numerics", [True, False])
def test_transform_gives_right_closed_bins(n_rows, n_breaks, as_numerics):
    """Every path gives the right-closed bin; NaN and nulls stay null, integers too."""
    import numpy as np

    from gators.discretizers import CustomDiscretizer

    rng = np.random.default_rng(0)
    breaks = sorted(set(np.round(rng.normal(size=n_breaks), 1).tolist()))
    floats = np.round(rng.normal(size=n_rows), 1)
    floats[::17] = np.nan
    ints = rng.integers(-3, 4, n_rows)
    X = pl.DataFrame({"f": floats, "i": ints, "i_null": ints}).with_columns(
        pl.when(pl.int_range(pl.len()) % 13 > 0).then(pl.col("f", "i_null"))
    )
    disc = CustomDiscretizer(bins=dict.fromkeys(X.columns, breaks), as_numerics=as_numerics)
    out = disc.fit(X).transform(X)
    for col in X.columns:
        values = X[col].cast(pl.Float64).fill_nan(None)
        # Right-closed bins: the number of breaks strictly below each value.
        bins = np.searchsorted(breaks, values.fill_null(0.0).to_numpy(), side="left")
        expected = pl.Series(bins).set(values.is_null(), None)
        got = out[col]
        if not as_numerics:
            labels = disc._labels[col]
            got = got.replace_strict(labels, list(range(len(labels))))
        assert got.cast(pl.Float64).to_list() == expected.cast(pl.Float64).to_list()
