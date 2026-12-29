# SPDX-License-Identifier: Apache-2.0
"""Test that TreeBasedDiscretizer no longer needs lightgbm."""

import sys
from unittest.mock import patch

import polars as pl

from gators.discretizers import TreeBasedDiscretizer


def test_tree_based_discretizer_fits_without_lightgbm():
    """fit() works when lightgbm cannot be imported."""
    X = pl.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]})
    y = pl.Series([0, 0, 0, 1, 1, 1])
    disc = TreeBasedDiscretizer(subset=["a"], num_bins=2, min_samples_leaf=1)

    # Setting sys.modules["lightgbm"] = None makes `import lightgbm` raise ImportError
    with patch.dict(sys.modules, {"lightgbm": None}):
        disc.fit(X, y)
    assert disc._bins["a"] == [3.5]
