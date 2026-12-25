# SPDX-License-Identifier: Apache-2.0
from datetime import date, datetime
from typing import List

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from gators.data_cleaning import CastColumns


@pytest.fixture
def sample_data() -> pl.DataFrame:
    X = {
        "column1": ["10", "20", "30"],
        "column2": ["1.1", "2.2", "3.3"],
        "column3": [True, False, True],
    }
    return pl.DataFrame(X)


@pytest.fixture
def expected_data_int() -> pl.DataFrame:
    X = {
        "column1__cast_int64": [10, 20, 30],
        "column2": ["1.1", "2.2", "3.3"],
        "column3": [True, False, True],
    }
    return pl.DataFrame(X)


@pytest.fixture
def expected_data_float() -> pl.DataFrame:
    X = {
        "column1__cast_float64": [10.0, 20.0, 30.0],
        "column2__cast_float64": [1.1, 2.2, 3.3],
        "column3": [True, False, True],
    }
    return pl.DataFrame(X)


@pytest.fixture
def expected_data_float_drop_columns_false() -> pl.DataFrame:
    X = {
        "column1": ["10", "20", "30"],
        "column2": ["1.1", "2.2", "3.3"],
        "column1__cast_float64": [10.0, 20.0, 30.0],
        "column2__cast_float64": [1.1, 2.2, 3.3],
        "column3": [True, False, True],
    }
    return pl.DataFrame(X)


def test_cast_columns_transform_int(
    sample_data,
    expected_data_int,
):
    cast_columns = CastColumns(subset=["column1"], dtype=pl.Int64, drop_columns=True, inplace=False)
    cast_columns.fit(sample_data)
    transformed_X = cast_columns.transform(sample_data)
    assert_frame_equal(transformed_X, expected_data_int, check_column_order=False)


def test_cast_columns_transform_float(
    sample_data,
    expected_data_float,
):
    cast_columns = CastColumns(
        subset=["column1", "column2"],
        dtype=pl.Float64,
        drop_columns=True,
        inplace=False,
    )
    cast_columns.fit(sample_data)
    transformed_X = cast_columns.transform(sample_data)
    assert_frame_equal(transformed_X, expected_data_float, check_column_order=False)


def test_cast_columns_transform_float_drop_false(
    sample_data,
    expected_data_float_drop_columns_false,
):
    cast_columns = CastColumns(
        subset=["column1", "column2"],
        dtype=pl.Float64,
        drop_columns=False,
        inplace=False,
    )
    cast_columns.fit(sample_data)
    transformed_X = cast_columns.transform(sample_data)
    assert_frame_equal(
        transformed_X, expected_data_float_drop_columns_false, check_column_order=False
    )


def test_cast_columns_transform_all_columns():
    """Test casting all columns when subset=None."""
    X = pl.DataFrame(
        {
            "col1": ["10", "20", "30"],
            "col2": ["1", "2", "3"],
        }
    )
    cast_columns = CastColumns(subset=None, dtype=pl.Int64, inplace=True)
    cast_columns.fit(X)
    transformed_X = cast_columns.transform(X)

    assert transformed_X["col1"].dtype == pl.Int64
    assert transformed_X["col2"].dtype == pl.Int64


def test_cast_columns_datetime_conversion_inplace_false():
    """Test datetime conversion with inplace=False."""
    X = pl.DataFrame(
        {
            "date_col": ["2020-01-01 10:00:00", "2020-01-02 11:00:00", "2020-01-03 12:00:00"],
            "other_col": [1, 2, 3],
        }
    )
    cast_columns = CastColumns(
        subset=["date_col"], dtype=pl.Datetime, inplace=False, drop_columns=True
    )
    cast_columns.fit(X)
    transformed_X = cast_columns.transform(X)

    assert "date_col__cast_datetime" in transformed_X.columns
    assert "date_col" not in transformed_X.columns
    assert transformed_X["date_col__cast_datetime"].dtype == pl.Datetime


def test_cast_columns_date_conversion_inplace_false():
    """Test date conversion with inplace=False."""
    X = pl.DataFrame(
        {
            "date_col": ["2020-01-01", "2020-01-02", "2020-01-03"],
            "other_col": [1, 2, 3],
        }
    )
    cast_columns = CastColumns(subset=["date_col"], dtype=pl.Date, inplace=False, drop_columns=True)
    cast_columns.fit(X)
    transformed_X = cast_columns.transform(X)

    assert "date_col__cast_date" in transformed_X.columns
    assert "date_col" not in transformed_X.columns
    assert transformed_X["date_col__cast_date"].dtype == pl.Date


def test_cast_columns_generic_cast_inplace_false():
    """Test generic cast operation with inplace=False."""
    X = pl.DataFrame(
        {
            "col1": [1, 2, 3],
            "col2": [4, 5, 6],
        }
    )
    cast_columns = CastColumns(subset=["col1"], dtype=pl.Float64, inplace=False, drop_columns=True)
    cast_columns.fit(X)
    transformed_X = cast_columns.transform(X)

    assert "col1__cast_float64" in transformed_X.columns
    assert "col1" not in transformed_X.columns
    assert transformed_X["col1__cast_float64"].dtype == pl.Float64


def test_cast_columns_datetime_conversion_inplace_true():
    """Test datetime conversion with inplace=True."""
    X = pl.DataFrame(
        {
            "date_col": ["2020-01-01 10:00:00", "2020-01-02 11:00:00", "2020-01-03 12:00:00"],
            "other_col": [1, 2, 3],
        }
    )
    cast_columns = CastColumns(subset=["date_col"], dtype=pl.Datetime, inplace=True)
    cast_columns.fit(X)
    transformed_X = cast_columns.transform(X)

    assert "date_col" in transformed_X.columns
    assert transformed_X["date_col"].dtype == pl.Datetime


def test_cast_columns_date_conversion_inplace_true():
    """Test date conversion with inplace=True."""
    X = pl.DataFrame(
        {
            "date_col": ["2020-01-01", "2020-01-02", "2020-01-03"],
            "other_col": [1, 2, 3],
        }
    )
    cast_columns = CastColumns(subset=["date_col"], dtype=pl.Date, inplace=True)
    cast_columns.fit(X)
    transformed_X = cast_columns.transform(X)

    assert "date_col" in transformed_X.columns
    assert transformed_X["date_col"].dtype == pl.Date


def test_cast_columns_datetime_custom_format_iso():
    X = pl.DataFrame({"ts": ["2024-01-15T10:30:00", "2024-06-01T23:59:59"]})
    t = CastColumns(subset=["ts"], dtype=pl.Datetime, format="%Y-%m-%dT%H:%M:%S")
    result = t.fit_transform(X)
    assert result["ts"].to_list() == [
        datetime(2024, 1, 15, 10, 30),
        datetime(2024, 6, 1, 23, 59, 59),
    ]


def test_cast_columns_date_custom_format_day_first():
    X = pl.DataFrame({"d": ["31/01/2024", "01/02/2024"]})
    t = CastColumns(subset=["d"], dtype=pl.Date, format="%d/%m/%Y", inplace=False)
    result = t.fit_transform(X)
    assert result["d__cast_date"].to_list() == [date(2024, 1, 31), date(2024, 2, 1)]


def test_cast_columns_default_format_unchanged_for_iso_t():
    X = pl.DataFrame({"ts": ["2024-01-15T10:30:00"]})
    with pytest.raises(pl.exceptions.InvalidOperationError):
        CastColumns(subset=["ts"], dtype=pl.Datetime).fit_transform(X)


def test_cast_columns_time_zone_naive_assumed_utc():
    X = pl.DataFrame({"ts": ["2024-01-15 10:00:00", "2024-07-15 10:00:00"]})
    t = CastColumns(subset=["ts"], dtype=pl.Datetime, time_zone="Europe/Paris")
    result = t.fit_transform(X)
    assert result.schema["ts"] == pl.Datetime("us", "Europe/Paris")
    # CET (+1) in winter, CEST (+2) in summer
    assert result["ts"].dt.hour().to_list() == [11, 12]


def test_cast_columns_source_time_zone():
    X = pl.DataFrame({"ts": ["2024-01-15 10:00:00"]})
    t = CastColumns(
        subset=["ts"], dtype=pl.Datetime, source_time_zone="America/New_York", time_zone="UTC"
    )
    assert t.fit_transform(X)["ts"].dt.hour().to_list() == [15]


def test_cast_columns_source_time_zone_only_localises():
    X = pl.DataFrame({"ts": [datetime(2024, 1, 15, 10)]})
    t = CastColumns(subset=["ts"], dtype=pl.Datetime, source_time_zone="Asia/Tokyo")
    result = t.fit_transform(X)
    assert result.schema["ts"] == pl.Datetime("us", "Asia/Tokyo")
    assert result["ts"].dt.hour().to_list() == [10]


def test_cast_columns_time_zone_offset_format_and_zoned_source():
    X = pl.DataFrame({"ts": ["2024-01-15T10:00:00+0200"]})
    parse = CastColumns(subset=["ts"], dtype=pl.Datetime, format="%Y-%m-%dT%H:%M:%S%z")
    parsed = parse.fit_transform(X)
    assert parsed.schema["ts"] == pl.Datetime("us", "UTC")
    # A zoned source keeps its own zone: source_time_zone is ignored.
    t = CastColumns(
        subset=["ts"], dtype=pl.Datetime, time_zone="Asia/Tokyo", source_time_zone="Europe/Paris"
    )
    assert t.fit_transform(parsed)["ts"].dt.hour().to_list() == [17]


def test_cast_columns_datetime_options_not_modified_by_fit():
    t = CastColumns(subset=["ts"], dtype=pl.Datetime, format="%Y", time_zone="UTC")
    t.fit(pl.DataFrame({"ts": ["2024"]}))
    params = t.get_params()
    assert (params["format"], params["time_zone"], params["source_time_zone"]) == (
        "%Y",
        "UTC",
        None,
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dtype": pl.Float64, "format": "%Y"},
        {"dtype": pl.Date, "time_zone": "UTC"},
        {"dtype": pl.Int64, "source_time_zone": "UTC"},
    ],
)
def test_cast_columns_datetime_options_validation(kwargs):
    with pytest.raises(ValueError):
        CastColumns(**kwargs)


@pytest.mark.parametrize("dtype", [pl.Date, pl.Datetime])
def test_cast_columns_strict_date_parsing(dtype):
    X = pl.DataFrame({"d": ["2024-01-02", "soon"]})
    options = {"subset": ["d"], "dtype": dtype, "format": "%Y-%m-%d"}
    if dtype == pl.Datetime:
        X = X.with_columns(pl.col("d") + " 00:00")
        options["format"] = "%Y-%m-%d %H:%M"
    with pytest.raises(pl.exceptions.InvalidOperationError):
        CastColumns(**options).fit_transform(X)
    result = CastColumns(**options, strict=False).fit_transform(X)
    assert result["d"].is_null().to_list() == [False, True]
