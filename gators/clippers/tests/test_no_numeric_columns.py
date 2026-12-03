# SPDX-License-Identifier: Apache-2.0
"""Clippers and OutlierTrimmer on a frame with no numeric column."""

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from gators.clippers import GaussianClipper, IQRClipper, MADClipper, OutlierTrimmer, QuantileClipper


@pytest.mark.parametrize(
    "transformer",
    [
        GaussianClipper(),
        IQRClipper(),
        MADClipper(),
        QuantileClipper(),
        IQRClipper(inplace=False),
        OutlierTrimmer(),
    ],
)
def test_no_numeric_column_passes_through(transformer):
    X = pl.DataFrame({"A": ["x", "y"], "B": [True, False]})
    out = transformer.fit(X).transform(X)
    assert_frame_equal(out, X)
    assert transformer.get_feature_names_out() == ["A", "B"]
