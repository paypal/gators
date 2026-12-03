# SPDX-License-Identifier: Apache-2.0
"""Tests for DropMissingRows."""

import polars as pl
import polars.selectors as cs
import pytest
from polars.testing import assert_frame_equal, assert_series_equal

from gators.data_cleaning import DropMissingRows
from gators.discretizers import TreeBasedDiscretizer
from gators.pipeline import Pipeline


@pytest.fixture
def X():
    return pl.DataFrame(
        {
            "a": [1.0, None, 3.0, float("nan"), 5.0],
            "b": ["x", "y", None, None, "z"],
            "c": [1, 2, 3, 4, 5],
        }
    )


@pytest.fixture
def y():
    return pl.Series("y", [0, 1, 0, 1, 1])


def test_any_default(X, y):
    Xt, yt = DropMissingRows().fit(X, y).transform_x_y(X, y)
    assert Xt["c"].to_list() == [1, 5]
    assert_series_equal(yt, pl.Series("y", [0, 1]))


def test_nan_is_missing(X):
    out = DropMissingRows(subset=["a"]).fit_transform(X)
    assert out["c"].to_list() == [1, 3, 5]


def test_how_all(X):
    out = DropMissingRows(subset=["a", "b"], how="all").fit_transform(X)
    assert out["c"].to_list() == [1, 2, 3, 5]


@pytest.mark.parametrize(
    ("threshold", "expected"),
    [(1.0, [1, 5]), (2 / 3, [1, 2, 3, 5]), (0.5, [1, 2, 3, 5]), (0.2, [1, 2, 3, 4, 5])],
)
def test_threshold(X, threshold, expected):
    out = DropMissingRows(threshold=threshold).fit_transform(X)
    assert out["c"].to_list() == expected


def test_threshold_float_rounding():
    """0.7 * 10 is 7.000000000000001 in floating point: 7 present values must be enough."""
    X = pl.DataFrame({f"c{i}": [1.0 if i < 7 else None] for i in range(10)})
    assert DropMissingRows(threshold=0.7).fit_transform(X).height == 1
    assert DropMissingRows(threshold=0.71).fit_transform(X).height == 0


def test_threshold_with_how_all_raises(X):
    with pytest.raises(ValueError, match="not both"):
        DropMissingRows(how="all", threshold=0.5).fit(X)


@pytest.mark.parametrize("threshold", [0.0, 1.5])
def test_threshold_out_of_range(threshold):
    with pytest.raises(ValueError):
        DropMissingRows(threshold=threshold)


def test_missing_only_uses_fit_columns(X):
    X_train = X.with_columns(pl.col("b").fill_null("w"))
    dropper = DropMissingRows(missing_only=True).fit(X_train)
    assert dropper.subset_ == ["a"]
    # Nulls in "b" at transform time do not drop rows: "b" had no missing values in fit.
    assert dropper.transform(X)["c"].to_list() == [1, 3, 5]
    assert dropper.subset is None


def test_missing_only_no_missing_keeps_all():
    X = pl.DataFrame({"a": [1, 2]})
    dropper = DropMissingRows(missing_only=True).fit(X)
    assert dropper.subset_ == []
    assert_frame_equal(
        dropper.transform(pl.DataFrame({"a": [None, 2]})), pl.DataFrame({"a": [None, 2]})
    )


def test_selector_subset(X):
    dropper = DropMissingRows(subset=cs.string()).fit(X)
    assert dropper.subset_ == ["b"]
    assert dropper.transform(X)["c"].to_list() == [1, 2, 5]


def test_subset_missing_column(X):
    with pytest.raises(ValueError, match="not found"):
        DropMissingRows(subset=["zzz"]).fit(X)


def test_empty_frame():
    X = pl.DataFrame({"a": pl.Series([], dtype=pl.Float64)})
    assert DropMissingRows().fit_transform(X).height == 0


def test_lazyframe(X, y):
    dropper = DropMissingRows().fit(X.lazy())
    Xt, yt = dropper.transform_x_y(X.lazy(), y)
    assert Xt["c"].to_list() == [1, 5]
    assert yt.to_list() == [0, 1]


def test_get_set_params():
    dropper = DropMissingRows(how="all")
    assert dropper.get_params() == {
        "subset": None,
        "how": "all",
        "threshold": None,
        "missing_only": False,
    }
    dropper.set_params(how="any", threshold=0.5)
    assert dropper.threshold == 0.5


def test_pipeline_supervised_step_after_drop():
    """A supervised discretizer after the row filter is fitted on the realigned target."""
    n = 40
    X = pl.DataFrame(
        {
            "a": [None if i % 4 == 0 else float(i) for i in range(n)],
            "c": [float(i) for i in range(n)],
        }
    )
    y = pl.Series("y", [int(i >= 20) for i in range(n)])
    params = {"subset": ["c"], "num_bins": 3, "min_samples_leaf": 2, "random_state": 0}
    pipe = Pipeline(steps=[("drop", DropMissingRows()), ("tree", TreeBasedDiscretizer(**params))])
    out = pipe.fit_transform(X, y)
    keep = X["a"].is_not_null()
    X_exp, y_exp = X.filter(keep), y.filter(keep)
    expected = TreeBasedDiscretizer(**params).fit_transform(X_exp, y_exp)
    assert_frame_equal(out, expected)
    Xt, yt = (
        Pipeline(steps=[("drop", DropMissingRows()), ("tree", TreeBasedDiscretizer(**params))])
        .fit(X, y)
        .transform_x_y(X, y)
    )
    assert_frame_equal(Xt, expected)
    assert_series_equal(yt, y_exp)


def test_onnx_not_supported(X):
    pytest.importorskip("onnx")
    from gators.onnx_converters import OnnxNotSupportedError, pipeline_to_onnx

    X_num = X.select("a", "c")
    pipe = Pipeline(steps=[("drop", DropMissingRows())]).fit(X_num)
    with pytest.raises(OnnxNotSupportedError):
        pipeline_to_onnx(pipe)
