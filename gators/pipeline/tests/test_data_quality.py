# SPDX-License-Identifier: Apache-2.0
import warnings
from datetime import datetime

import polars as pl
import pytest
from polars.testing import assert_frame_equal
from sklearn.linear_model import LinearRegression

from gators.exceptions import DataQualityError, DataQualityWarning, SchemaError
from gators.imputers import NumericImputer
from gators.pipeline import DataQualityCheck, Pipeline


@pytest.fixture
def X():
    return pl.DataFrame(
        {
            "x": [1.0, 2.0, None, 4.0],
            "n": [10, 20, 30, 40],
            "c": ["a", "b", "a", None],
            "t": [datetime(2024, 1, d) for d in (1, 2, 3, 4)],
            "l": [[1], [2], None, [3]],
        }
    )


def _failed(check, X):
    report = check.report(X).filter(~pl.col("passed"))
    return dict(
        zip(zip(report["column"], report["check"], strict=True), report["rate"], strict=True)
    )


def test_training_frame_passes(X):
    check = DataQualityCheck(on_fail="raise", max_null_increase=0, min_rows=1).fit(X)
    assert_frame_equal(check.transform(X), X)
    report = check.report(X)
    assert report["passed"].all()
    assert report.group_by("check").len().sort("check").rows() == [
        ("null_rate", 5),
        ("out_of_range", 3),
        ("unseen_categories", 1),
    ]


def test_each_check(X):
    check = DataQualityCheck(min_rows=1).fit(X)
    X_new = X.with_columns(
        x=pl.Series([0.0, float("nan"), None, 9.0]),
        c=pl.Series(["a", "z", "b", None]),
        t=pl.col("t") + pl.duration(days=1),
    )
    assert _failed(check, X_new) == {
        ("x", "null_rate"): 0.5,
        ("x", "out_of_range"): 1.0,
        ("c", "unseen_categories"): pytest.approx(1 / 3),
        ("t", "out_of_range"): 0.25,
    }


def test_limits(X):
    X_new = X.with_columns(n=pl.Series([10, 20, 30, 45]), c=pl.Series(["a", "b", "a", "z"]))
    assert len(_failed(DataQualityCheck().fit(X), X_new)) == 2
    tolerant = DataQualityCheck(max_out_of_range=0.25, max_unseen=0.25).fit(X)
    assert _failed(tolerant, X_new) == {}
    margin = DataQualityCheck(range_margin=0.2, max_unseen=1).fit(X)
    assert _failed(margin, X_new) == {}


def test_null_rate_needs_min_rows(X):
    X_new = X.head(1).with_columns(x=pl.lit(None, dtype=pl.Float64))
    assert _failed(DataQualityCheck().fit(X), X_new) == {}
    assert _failed(DataQualityCheck(min_rows=1).fit(X), X_new) == {("x", "null_rate"): 1.0}


def test_max_categories(X):
    check = DataQualityCheck(max_categories=1).fit(X)
    assert "unseen_categories" not in check.report(X)["check"]


@pytest.mark.parametrize("dtype", [pl.Categorical, pl.Enum(["a", "b", "z"])])
def test_categorical_dtypes(X, dtype):
    X = X.with_columns(pl.col("c").cast(dtype))
    X_new = X.with_columns(c=pl.Series(["z"] * 4, dtype=dtype))
    assert _failed(DataQualityCheck().fit(X), X_new) == {("c", "unseen_categories"): 1.0}


def test_on_fail(X):
    X_new = X.with_columns(n=pl.lit(99, dtype=pl.Int64))
    with pytest.warns(DataQualityWarning, match="'n' out_of_range 100.00%.*such as 99"):
        assert_frame_equal(DataQualityCheck().fit(X).transform(X_new), X_new)
    with pytest.raises(DataQualityError, match="'n' out_of_range"):
        DataQualityCheck(on_fail="raise").fit(X).transform(X_new)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        DataQualityCheck(on_fail="ignore").fit(X).transform(X_new)


def test_subset_empty_and_all_null_frames(X):
    check = DataQualityCheck(on_fail="raise", subset=["x"]).fit(X)
    check.transform(X.with_columns(n=pl.lit(99)))
    with pytest.raises(SchemaError):
        check.transform(X.drop("x"))
    full = DataQualityCheck(on_fail="raise").fit(X)
    assert full.transform(X.head(0)).is_empty()
    assert full.get_feature_names_out() == X.columns
    full.transform(X.with_columns(x=pl.lit(None)))
    DataQualityCheck(on_fail="raise").fit(X.head(0)).transform(X.head(0))


def test_in_pipeline(X, tmp_path):
    X = X.select("x", "n")
    pipe = Pipeline(
        steps=[
            ("check", DataQualityCheck(on_fail="raise")),
            ("impute", NumericImputer(strategy="mean")),
            ("model", LinearRegression()),
        ]
    ).fit(X, pl.Series("y", [1.0, 2.0, 3.0, 4.0]))
    assert pipe.predict(X).shape == (4,)
    bad = X.with_columns(n=pl.lit(99, dtype=pl.Int64))
    with pytest.raises(DataQualityError):
        pipe.predict(bad)
    with pytest.raises(DataQualityError):
        pipe[:-1].transform(bad.lazy()).collect()


def test_profile_is_saved_as_json(X, tmp_path):
    check = DataQualityCheck(min_rows=1).fit(X)
    check.save(tmp_path / "check.json")
    loaded = DataQualityCheck.load(tmp_path / "check.json")
    X_new = X.with_columns(c=pl.lit("z"), n=pl.lit(99, dtype=pl.Int64))
    assert_frame_equal(loaded.report(X_new), check.report(X_new))
