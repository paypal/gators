# SPDX-License-Identifier: Apache-2.0
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from gators.imputers.numeric_imputer import NumericImputer
from gators.exceptions import NotFittedError


@pytest.fixture
def sample_dataframe():
    return pl.DataFrame(
        {
            "A": [1, 2, None, 4, 5],
            "B": [None, 2, 2, None, 5],
            "C": ["x", "y", "z", "x", "y"],
            "D": [1.1, 2.2, None, 4.4, None],
        }
    )


def test_imputer_constant(sample_dataframe):
    imputer = NumericImputer(strategy="constant", value=0, inplace=False)
    imputer.fit(sample_dataframe)
    transformed = imputer.transform(sample_dataframe)

    expected = sample_dataframe.with_columns(
        [
            pl.col("A").fill_null(0).alias("A__impute_constant"),
            pl.col("B").fill_null(0).alias("B__impute_constant"),
            pl.col("D").fill_null(0).alias("D__impute_constant"),
        ]
    ).drop(["A", "B", "D"])

    assert_frame_equal(transformed, expected)


# Test case when drop_columns is False
def test_imputer_constant_no_drop_columns(sample_dataframe):
    imputer = NumericImputer(strategy="constant", value=0, drop_columns=False, inplace=False)
    imputer.fit(sample_dataframe)
    transformed = imputer.transform(sample_dataframe)

    expected = sample_dataframe.with_columns(
        [
            pl.col("A").fill_null(0).alias("A__impute_constant"),
            pl.col("B").fill_null(0).alias("B__impute_constant"),
            pl.col("D").fill_null(0).alias("D__impute_constant"),
        ]
    )

    assert_frame_equal(transformed, expected)


def test_imputer_specific_columns(sample_dataframe):
    imputer = NumericImputer(strategy="mean", subset=["A", "B"], inplace=False)
    imputer.fit(sample_dataframe)
    transformed = imputer.transform(sample_dataframe)

    expected = sample_dataframe.with_columns(
        [
            pl.col("A").fill_null(strategy="mean").alias("A__impute_mean"),
            pl.col("B").fill_null(strategy="mean").alias("B__impute_mean"),
        ]
    ).drop(["A", "B"])

    assert_frame_equal(transformed, expected)


def test_imputer_mean(sample_dataframe):
    imputer = NumericImputer(strategy="mean", inplace=False)
    imputer.fit(sample_dataframe)
    transformed = imputer.transform(sample_dataframe)

    expected = sample_dataframe.with_columns(
        [
            pl.col("A").fill_null(strategy="mean").alias("A__impute_mean"),
            pl.col("B").fill_null(strategy="mean").alias("B__impute_mean"),
            pl.col("D").fill_null(strategy="mean").alias("D__impute_mean"),
        ]
    ).drop(["A", "B", "D"])

    assert_frame_equal(transformed, expected)


def test_imputer_median(sample_dataframe):
    imputer = NumericImputer(strategy="median", inplace=False)
    imputer.fit(sample_dataframe)
    transformed = imputer.transform(sample_dataframe)

    # Integer columns (A, B) round the median fill value to preserve the original dtype.
    expected = sample_dataframe.with_columns(
        [
            pl.col("A")
            .fill_null(int(round(sample_dataframe["A"].median())))
            .alias("A__impute_median"),
            pl.col("B")
            .fill_null(int(round(sample_dataframe["B"].median())))
            .alias("B__impute_median"),
            pl.col("D").fill_null(sample_dataframe["D"].median()).alias("D__impute_median"),
        ]
    ).drop(["A", "B", "D"])

    assert_frame_equal(transformed, expected)


def test_imputer_mode(sample_dataframe):
    imputer = NumericImputer(strategy="most_frequent", inplace=False)
    imputer.fit(sample_dataframe)
    transformed = imputer.transform(sample_dataframe)

    expected = sample_dataframe.with_columns(
        [
            pl.col("A")
            .fill_null(sample_dataframe["A"].drop_nulls().drop_nans().mode().sort()[0])
            .alias("A__impute_most_frequent"),
            pl.col("B")
            .fill_null(sample_dataframe["B"].drop_nulls().drop_nans().mode().sort()[0])
            .alias("B__impute_most_frequent"),
            pl.col("D")
            .fill_null(sample_dataframe["D"].drop_nulls().drop_nans().mode().sort()[0])
            .alias("D__impute_most_frequent"),
        ]
    ).drop(["A", "B", "D"])

    assert_frame_equal(transformed, expected)


def test_imputer_min(sample_dataframe):
    imputer = NumericImputer(strategy="min", inplace=False)
    imputer.fit(sample_dataframe)
    transformed = imputer.transform(sample_dataframe)

    expected = sample_dataframe.with_columns(
        [
            pl.col("A").fill_null(strategy="min").alias("A__impute_min"),
            pl.col("B").fill_null(strategy="min").alias("B__impute_min"),
            pl.col("D").fill_null(strategy="min").alias("D__impute_min"),
        ]
    ).drop(["A", "B", "D"])

    assert_frame_equal(transformed, expected)


def test_imputer_max(sample_dataframe):
    imputer = NumericImputer(strategy="max", inplace=False)
    imputer.fit(sample_dataframe)
    transformed = imputer.transform(sample_dataframe)

    expected = sample_dataframe.with_columns(
        [
            pl.col("A").fill_null(strategy="max").alias("A__impute_max"),
            pl.col("B").fill_null(strategy="max").alias("B__impute_max"),
            pl.col("D").fill_null(strategy="max").alias("D__impute_max"),
        ]
    ).drop(["A", "B", "D"])

    assert_frame_equal(transformed, expected)


def test_imputer_forward(sample_dataframe):
    imputer = NumericImputer(strategy="forward", inplace=False)
    imputer.fit(sample_dataframe)
    transformed = imputer.transform(sample_dataframe)

    expected = sample_dataframe.with_columns(
        [
            pl.col("A").fill_null(strategy="forward").alias("A__impute_forward"),
            pl.col("B").fill_null(strategy="forward").alias("B__impute_forward"),
            pl.col("D").fill_null(strategy="forward").alias("D__impute_forward"),
        ]
    ).drop(["A", "B", "D"])

    assert_frame_equal(transformed, expected)


def test_imputer_backward(sample_dataframe):
    imputer = NumericImputer(strategy="backward", inplace=False)
    imputer.fit(sample_dataframe)
    transformed = imputer.transform(sample_dataframe)

    expected = sample_dataframe.with_columns(
        [
            pl.col("A").fill_null(strategy="backward").alias("A__impute_backward"),
            pl.col("B").fill_null(strategy="backward").alias("B__impute_backward"),
            pl.col("D").fill_null(strategy="backward").alias("D__impute_backward"),
        ]
    ).drop(["A", "B", "D"])

    assert_frame_equal(transformed, expected)


def test_imputer_zero(sample_dataframe):
    imputer = NumericImputer(strategy="zero", inplace=False)
    imputer.fit(sample_dataframe)
    transformed = imputer.transform(sample_dataframe)

    expected = sample_dataframe.with_columns(
        [
            pl.col("A").fill_null(strategy="zero").alias("A__impute_zero"),
            pl.col("B").fill_null(strategy="zero").alias("B__impute_zero"),
            pl.col("D").fill_null(strategy="zero").alias("D__impute_zero"),
        ]
    ).drop(["A", "B", "D"])

    assert_frame_equal(transformed, expected)


def test_imputer_one(sample_dataframe):
    imputer = NumericImputer(strategy="one", inplace=False)
    imputer.fit(sample_dataframe)
    transformed = imputer.transform(sample_dataframe)

    expected = sample_dataframe.with_columns(
        [
            pl.col("A").fill_null(strategy="one").alias("A__impute_one"),
            pl.col("B").fill_null(strategy="one").alias("B__impute_one"),
            pl.col("D").fill_null(strategy="one").alias("D__impute_one"),
        ]
    ).drop(["A", "B", "D"])

    assert_frame_equal(transformed, expected)


def test_imputer_forward_no_drop_columns(sample_dataframe):
    imputer = NumericImputer(strategy="forward", drop_columns=False, inplace=False)
    imputer.fit(sample_dataframe)
    transformed = imputer.transform(sample_dataframe)

    expected = sample_dataframe.with_columns(
        [
            pl.col("A").fill_null(strategy="forward").alias("A__impute_forward"),
            pl.col("B").fill_null(strategy="forward").alias("B__impute_forward"),
            pl.col("D").fill_null(strategy="forward").alias("D__impute_forward"),
        ]
    )

    assert_frame_equal(transformed, expected)


def test_imputer_zero_specific_columns(sample_dataframe):
    imputer = NumericImputer(strategy="zero", subset=["A", "D"], inplace=False)
    imputer.fit(sample_dataframe)
    transformed = imputer.transform(sample_dataframe)

    expected = sample_dataframe.with_columns(
        [
            pl.col("A").fill_null(strategy="zero").alias("A__impute_zero"),
            pl.col("D").fill_null(strategy="zero").alias("D__impute_zero"),
        ]
    ).drop(["A", "D"])

    assert_frame_equal(transformed, expected)


def test_imputer_mean_inplace_true(sample_dataframe):
    """Test imputer with inplace=True and a built-in strategy."""
    imputer = NumericImputer(strategy="mean", subset=["A", "B"], inplace=True)
    imputer.fit(sample_dataframe)
    transformed = imputer.transform(sample_dataframe)

    # Original columns should be imputed in place
    expected = sample_dataframe.with_columns(
        [
            pl.col("A").fill_null(strategy="mean"),
            pl.col("B").fill_null(strategy="mean"),
        ]
    )

    assert_frame_equal(transformed, expected)


def test_imputer_constant_default_value(sample_dataframe):
    """constant strategy uses the default value=0.0 when no value is specified."""
    imputer = NumericImputer(strategy="constant")  # value defaults to 0.0
    imputer.fit(sample_dataframe)
    assert imputer.value == 0
    assert imputer._statistics["A"] == 0


def test_transform_without_fit_returns_x_unchanged():
    """transform() before fit() raises NotFittedError."""


def test_transform_without_fit_returns_x_unchanged():
    X = pl.DataFrame({"A": [1.0, None], "B": [2.0, 3.0]})
    imputer = NumericImputer(strategy="mean")
    with pytest.raises(NotFittedError):
        imputer.transform(X)


def test_imputer_constant_inplace_true(sample_dataframe):
    """constant strategy with inplace=True fills nulls in-place (else/inplace branch)."""
    imputer = NumericImputer(strategy="constant", value=0, inplace=True)
    imputer.fit(sample_dataframe)
    result = imputer.transform(sample_dataframe)
    assert result["A"].null_count() == 0
    assert result["B"].null_count() == 0
    assert result["D"].null_count() == 0


@pytest.mark.parametrize("strategy", ["mean", "median", "min", "max"])
def test_all_null_column_statistics_defaults_to_zero(strategy):
    # _statistics fallback to 0 is used by the ONNX exporter; transform uses Polars native for mean/min/max
    X = pl.DataFrame({"A": pl.Series([None, None, None], dtype=pl.Float64)})
    imputer = NumericImputer(strategy=strategy)
    imputer.fit(X)
    assert imputer._statistics["A"] == 0


def test_all_null_column_median_fills_zero():
    # median uses _statistics in transform, so all-null → 0
    X = pl.DataFrame({"A": pl.Series([None, None, None], dtype=pl.Float64)})
    imputer = NumericImputer(strategy="median")
    imputer.fit(X)
    result = imputer.transform(X)
    assert result["A"].to_list() == [0.0, 0.0, 0.0]


@pytest.mark.parametrize("strategy", ["mean", "median", "min", "max"])
def test_all_nan_column_defaults_to_zero(strategy):
    X = pl.DataFrame({"A": pl.Series([float("nan"), float("nan")], dtype=pl.Float64)})
    imputer = NumericImputer(strategy=strategy)
    imputer.fit(X)
    assert imputer._statistics["A"] == 0


def test_most_frequent_all_null_defaults_to_zero():
    X = pl.DataFrame({"A": pl.Series([None, None, None], dtype=pl.Float64)})
    imputer = NumericImputer(strategy="most_frequent")
    imputer.fit(X)
    assert imputer._statistics["A"] == 0
    result = imputer.transform(X)
    assert result["A"].to_list() == [0.0, 0.0, 0.0]


# ── F5: auto-detection skips non-numeric dtypes; temporal columns keep their dtype ──

@pytest.fixture
def mixed_X():
    import datetime as dt

    return pl.DataFrame({
        "num": [1.0, None, 3.0],
        "int": [1, None, 3],
        "cat": pl.Series(["a", None, "b"], dtype=pl.Categorical),
        "enum": pl.Series(["x", None, "y"], dtype=pl.Enum(["x", "y"])),
        "date": [dt.date(2020, 1, 1), None, dt.date(2020, 1, 5)],
        "str": ["a", None, "b"],
        "bool": [True, None, False],
    })


def test_auto_detect_numeric_only(mixed_X):
    imputer = NumericImputer(strategy="mean").fit(mixed_X)
    assert imputer.subset_ == ["num", "int"]
    result = imputer.transform(mixed_X)
    assert result["num"].to_list() == [1.0, 2.0, 3.0]
    assert result["int"].to_list() == [1, 2, 3]
    assert_frame_equal(result.drop("num", "int"), mixed_X.drop("num", "int"))


@pytest.mark.parametrize("strategy", ["mean", "median", "min", "max", "most_frequent", "forward"])
def test_explicit_date_column_keeps_dtype(mixed_X, strategy):
    import datetime as dt

    expected = {
        "mean": dt.date(2020, 1, 3), "median": dt.date(2020, 1, 3), "min": dt.date(2020, 1, 1),
        "max": dt.date(2020, 1, 5), "most_frequent": dt.date(2020, 1, 1),
        "forward": dt.date(2020, 1, 1),
    }[strategy]
    result = NumericImputer(strategy=strategy, subset=["date"]).fit_transform(mixed_X)
    assert result.schema["date"] == pl.Date
    assert result["date"][1] == expected


def test_explicit_datetime_column_mean_keeps_time_unit():
    import datetime as dt

    X = pl.DataFrame(
        {"t": [dt.datetime(2020, 1, 1), None, dt.datetime(2020, 1, 3)]},
        schema={"t": pl.Datetime("ms")},
    )
    result = NumericImputer(strategy="mean", subset=["t"], inplace=False).fit_transform(X)
    assert result.schema["t__impute_mean"] == pl.Datetime("ms")
    assert result["t__impute_mean"][1] == dt.datetime(2020, 1, 2)


def test_all_null_date_column_passes_through():
    X = pl.DataFrame({"d": pl.Series([None, None], dtype=pl.Date)})
    assert_frame_equal(NumericImputer(strategy="median", subset=["d"]).fit_transform(X), X)


@pytest.mark.parametrize("strategy", ["constant", "zero", "one"])
def test_numeric_fill_on_date_column_raises(mixed_X, strategy):
    with pytest.raises(ValueError, match="temporal"):
        NumericImputer(strategy=strategy, subset=["date"]).fit(mixed_X)


# ── F3: end-of-tail imputation ────────────────────────────────────────────────

@pytest.fixture
def tail_X():
    return pl.DataFrame({
        "A": [1.0, 2.0, 3.0, 4.0, 5.0, None],
        "B": [10, 20, 30, 40, 50, None],
    })


@pytest.mark.parametrize("tail", ["right", "left"])
def test_gaussian_tail(tail_X, tail):
    imputer = NumericImputer(strategy="gaussian_tail", tail=tail).fit(tail_X)
    sign = 1 if tail == "right" else -1
    std_a = tail_X["A"].std()
    std_b = tail_X["B"].std()
    expected_a = 3.0 + sign * 3 * std_a
    expected_b = round(30 + sign * 3 * std_b)
    result = imputer.transform(tail_X)
    assert abs(result["A"][-1] - expected_a) < 1e-10
    assert result["B"][-1] == expected_b
    assert result.schema == tail_X.schema


# quantile(0.25) = 2.0 and quantile(0.75) = 4.0 on [1, 2, 3, 4, 5], so IQR = 2.0
@pytest.mark.parametrize("tail, expected", [("right", 4.0 + 1.5 * 2.0), ("left", 2.0 - 1.5 * 2.0)])
def test_iqr_tail(tail_X, tail, expected):
    result = NumericImputer(strategy="iqr_tail", tail=tail, subset=["A"]).fit_transform(tail_X)
    assert abs(result["A"][-1] - expected) < 1e-10


def test_tail_custom_fold_and_inplace_false(tail_X):
    imputer = NumericImputer(strategy="iqr_tail", fold=3.0, subset=["A"], inplace=False)
    result = imputer.fit_transform(tail_X)
    assert result.columns == ["B", "A__impute_iqr_tail"]
    assert abs(result["A__impute_iqr_tail"][-1] - (4.0 + 3.0 * 2.0)) < 1e-10


def test_tail_ignores_nan_and_handles_single_value_and_all_null():
    X = pl.DataFrame({
        "A": [1.0, float("nan"), 3.0, None],
        "B": [7.0, None, None, None],
        "C": pl.Series([None, None, None, None], dtype=pl.Float64),
    })
    result = NumericImputer(strategy="gaussian_tail").fit_transform(X)
    std_a = pl.Series([1.0, 3.0]).std()
    assert abs(result["A"][1] - (2.0 + 3 * std_a)) < 1e-10
    assert abs(result["A"][3] - (2.0 + 3 * std_a)) < 1e-10
    assert result["B"].to_list() == [7.0, 7.0, 7.0, 7.0]
    assert result["C"].to_list() == [0.0, 0.0, 0.0, 0.0]


def test_tail_fold_must_be_positive():
    with pytest.raises(ValueError):
        NumericImputer(strategy="gaussian_tail", fold=0)


def test_tail_fit_does_not_change_params(tail_X):
    imputer = NumericImputer(strategy="gaussian_tail").fit(tail_X)
    assert imputer.fold is None and imputer.tail == "right" and imputer.subset is None


# ── F6: interpolation ─────────────────────────────────────────────────────────

def test_interpolate_linear_keeps_dtypes():
    X = pl.DataFrame({
        "A": [None, 1.0, None, float("nan"), 4.0, None],
        "B": [0, None, None, 3, None, 5],
    })
    result = NumericImputer(strategy="interpolate").fit_transform(X)
    expected = pl.DataFrame({
        "A": [None, 1.0, 2.0, 3.0, 4.0, None],
        "B": [0, 1, 2, 3, 4, 5],
    })
    assert_frame_equal(result, expected)


def test_interpolate_nearest():
    X = pl.DataFrame({"A": [1.0, None, None, 4.0]})
    result = NumericImputer(strategy="interpolate", interpolation="nearest").fit_transform(X)
    assert result["A"].to_list() == [1.0, 1.0, 4.0, 4.0]


def test_interpolate_by_column_not_imputed_and_unsorted():
    X = pl.DataFrame({"t": [0, 1, 4, 3], "A": [0.0, None, 4.0, None]})
    imputer = NumericImputer(strategy="interpolate", by="t").fit(X)
    assert imputer.subset_ == ["A"]
    result = imputer.transform(X)
    assert result["A"].to_list() == [0.0, 1.0, 4.0, 3.0]
    assert_frame_equal(result.select("t"), X.select("t"))


def test_interpolate_by_datetime_inplace_false():
    import datetime as dt

    X = pl.DataFrame({
        "t": [dt.datetime(2020, 1, 1), dt.datetime(2020, 1, 2), dt.datetime(2020, 1, 5)],
        "A": [0.0, None, 4.0],
    })
    result = NumericImputer(strategy="interpolate", by="t", inplace=False).fit_transform(X)
    assert result.columns == ["t", "A__impute_interpolate"]
    assert result["A__impute_interpolate"].to_list() == [0.0, 1.0, 4.0]


def test_interpolate_date_column_row_order():
    import datetime as dt

    X = pl.DataFrame({"d": [dt.date(2020, 1, 1), None, dt.date(2020, 1, 5)]})
    result = NumericImputer(strategy="interpolate", subset=["d"]).fit_transform(X)
    assert result["d"].to_list() == [dt.date(2020, 1, 1), dt.date(2020, 1, 3), dt.date(2020, 1, 5)]


def test_interpolate_by_invalid_settings():
    X = pl.DataFrame({"t": [0, 1, 2], "A": [0.0, None, 2.0]})
    with pytest.raises(ValueError, match="not in the input"):
        NumericImputer(strategy="interpolate", by="missing").fit(X)
    with pytest.raises(ValueError, match="linear"):
        NumericImputer(strategy="interpolate", by="t", interpolation="nearest").fit(X)


def test_interpolate_depends_on_transform_batch():
    imputer = NumericImputer(strategy="interpolate").fit(pl.DataFrame({"A": [1.0, 2.0]}))
    result = imputer.transform(pl.DataFrame({"A": [10.0, None, 30.0]}))
    assert result["A"].to_list() == [10.0, 20.0, 30.0]


@pytest.mark.parametrize("strategy, expected", [("mean", 7 / 3), ("median", 2.0), ("min", 1.0)])
def test_nan_does_not_enter_the_statistic(strategy, expected):
    X = pl.DataFrame({"A": [1.0, 2.0, 4.0, float("nan"), None]})
    out = NumericImputer(strategy=strategy).fit_transform(X)
    assert max(abs(v - expected) for v in out["A"][3:]) < 1e-10
