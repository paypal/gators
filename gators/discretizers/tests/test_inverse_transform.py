# SPDX-License-Identifier: Apache-2.0
"""Tests for discretizer inverse_transform (bins mapped back to representative values)."""

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from gators.discretizers import (
    CustomDiscretizer,
    EqualLengthDiscretizer,
    EqualSizeDiscretizer,
    GeometricDiscretizer,
    KMeansDiscretizer,
    QuantileDiscretizer,
)
from gators.discretizers._base_discretizer import _bin_values
from gators.exceptions import NotFittedError


@pytest.fixture
def X():
    return pl.DataFrame(
        {"A": [1.0, 2.0, 3.0, 4.0, 10.0], "B": [5, 5, 5, 5, 5], "C": ["x"] * 5}
    )


def test_bin_values_midpoints_clipped_to_range():
    assert _bin_values([2.0, 6.0], 0.0, 10.0) == [1.0, 4.0, 8.0]


def test_bin_values_bin_outside_range_uses_edges():
    # Bins below 2 and above 6 lie outside the fitted range [3, 5].
    assert _bin_values([2.0, 6.0], 3.0, 5.0) == [2.0, 4.0, 6.0]


def test_bin_values_constant_and_all_null():
    assert _bin_values([], 5.0, 5.0) == [5.0]
    assert _bin_values([], None, None) == [None]
    assert _bin_values([1.0], None, None) == [1.0, 1.0]


def test_custom_inplace(X):
    disc = CustomDiscretizer(bins={"A": [2.0, 6.0]}).fit(X)
    out = disc.inverse_transform(disc.transform(X))
    expected = X.with_columns(pl.Series("A", [1.5, 1.5, 4.0, 4.0, 8.0]))
    assert_frame_equal(out, expected)


@pytest.mark.parametrize(
    "cls",
    [
        EqualLengthDiscretizer,
        EqualSizeDiscretizer,
        GeometricDiscretizer,
        KMeansDiscretizer,
        QuantileDiscretizer,
    ],
)
@pytest.mark.parametrize("as_numerics", [False, True])
def test_values_fall_in_their_bin(cls, as_numerics, X):
    disc = cls(num_bins=3, as_numerics=as_numerics).fit(X)
    binned = disc.transform(X)
    restored = disc.inverse_transform(binned)
    assert restored.columns == X.columns
    assert restored.schema["A"] == pl.Float64
    # Re-discretizing the representative values gives the same bins. Restored columns are
    # Float64, so the integer column B is cast back to its fitted dtype first.
    assert_frame_equal(disc.transform(disc.align_schema(restored)), binned)
    assert restored["A"].min() >= 1.0 and restored["A"].max() <= 10.0


def test_not_inplace_drop_columns_restores_original_name_and_order(X):
    disc = EqualLengthDiscretizer(num_bins=3, inplace=False).fit(X)
    binned = disc.transform(X)
    assert "A" not in binned.columns
    out = disc.inverse_transform(binned)
    assert out.columns == ["A", "B", "C"]
    assert out["A"].to_list() == [2.5, 2.5, 2.5, 2.5, 8.5]


def test_not_inplace_keep_columns_drops_generated(X):
    disc = EqualLengthDiscretizer(num_bins=3, inplace=False, drop_columns=False).fit(X)
    assert_frame_equal(disc.inverse_transform(disc.transform(X)), X)


def test_nulls_and_unknown_labels_become_null(X):
    disc = CustomDiscretizer(bins={"A": [2.0, 6.0]}).fit(X)
    binned = pl.DataFrame({"A": [None, "not a bin"], "B": [5, 5], "C": ["x", "x"]})
    assert disc.inverse_transform(binned)["A"].to_list() == [None, None]


def test_inverse_requires_fit(X):
    with pytest.raises(NotFittedError):
        CustomDiscretizer(bins={"A": [2.0]}).inverse_transform(X)
