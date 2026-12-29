# SPDX-License-Identifier: Apache-2.0
import numpy as np
import polars as pl
import pytest
from polars.testing import assert_series_equal

from gators.feature_generation._row_utils import row_count, row_median, row_std, row_var


@pytest.mark.parametrize("k", [2, 3, 4, 5, 17])
def test_row_helpers_match_list_aggregations(k):
    rng = np.random.default_rng(k)
    values = rng.integers(-2, 3, (500, k)).astype(float)  # many ties
    values[rng.random(values.shape) < 0.3] = np.nan
    X = pl.DataFrame({f"c{i}": values[:, i] for i in range(k)}).fill_nan(None)
    X = X.with_columns(  # a few genuine NaN, and an all-null row
        pl.when(pl.int_range(pl.len()) % 41 == 0).then(float("nan")).otherwise("c0").alias("c0")
    ).with_columns(pl.when(pl.int_range(pl.len()) == 1).then(None).otherwise(pl.all()).name.keep())
    cols = X.columns
    lst = pl.concat_list(cols)
    out = X.select(
        row_count(cols).alias("count"),
        row_var(cols).alias("var"),
        row_std(cols).alias("std"),
        row_median(cols).alias("median"),
    )
    expected = X.select(
        lst.list.drop_nulls().list.len().cast(pl.UInt32).alias("count"),
        lst.list.var().alias("var"),
        lst.list.std().alias("std"),
        lst.list.median().alias("median"),
    )
    for name in ["var", "std", "median"]:
        assert_series_equal(out[name], expected[name], abs_tol=1e-12)
    assert_series_equal(out["count"].cast(pl.UInt32), expected["count"])
