# SPDX-License-Identifier: Apache-2.0
import polars as pl
import polars.selectors as cs
import pytest
from polars.testing import assert_frame_equal
from pydantic import ValidationError
from sklearn.base import clone

from gators.data_cleaning import SentinelToNull


@pytest.fixture
def X():
    return pl.DataFrame({
        "f": [1.0, -999.0, float("inf"), float("nan"), None],
        "i": [1, -999, 3, 4, None],
        "s": ["a", "N/A", "", "b", None],
        "c": pl.Series(["a", "N/A", "b", "b", None], dtype=pl.Categorical),
        "e": pl.Series(["x", "N/A", "y", "y", None], dtype=pl.Enum(["x", "y", "N/A"])),
        "b": [True, False, None, True, False],
    })


def test_numeric_and_string_sentinels(X):
    t = SentinelToNull(values=[-999, float("inf"), "N/A", ""])
    result = t.fit_transform(X)
    expected = pl.DataFrame({
        "f": [1.0, None, None, float("nan"), None],
        "i": [1, None, 3, 4, None],
        "s": ["a", None, None, "b", None],
        "c": pl.Series(["a", None, "b", "b", None], dtype=pl.Categorical),
        "e": pl.Series(["x", None, "y", "y", None], dtype=pl.Enum(["x", "y", "N/A"])),
        "b": [True, False, None, True, False],
    })
    assert_frame_equal(result, expected)
    assert t.subset_ == ["f", "i", "s", "c", "e"]


def test_nan_sentinel_converts_nan_to_null(X):
    result = SentinelToNull(values=[float("nan")]).fit_transform(X)
    assert result["f"].to_list() == [1.0, -999.0, float("inf"), None, None]
    assert_frame_equal(result.drop("f"), X.drop("f"))


def test_numeric_only_values_skip_string_columns(X):
    t = SentinelToNull(values=[-999]).fit(X)
    assert t.subset_ == ["f", "i"]
    assert_frame_equal(t.transform(X).select("s", "c", "e"), X.select("s", "c", "e"))


def test_string_only_values_skip_numeric_columns(X):
    t = SentinelToNull(values=["N/A"]).fit(X)
    assert t.subset_ == ["s", "c", "e"]
    assert_frame_equal(t.transform(X).select("f", "i"), X.select("f", "i"))


def test_integer_column_ignores_non_whole_numbers():
    X = pl.DataFrame({"i": [1, 2, 3]})
    result = SentinelToNull(values=[1.5, float("inf"), 2.0]).fit_transform(X)
    assert_frame_equal(result, pl.DataFrame({"i": [1, None, 3]}))


def test_enum_ignores_sentinels_outside_categories():
    X = pl.DataFrame({"e": pl.Series(["x", "y"], dtype=pl.Enum(["x", "y"]))})
    result = SentinelToNull(values=["missing", "y"]).fit_transform(X)
    assert result["e"].to_list() == ["x", None]
    assert result.schema["e"] == pl.Enum(["x", "y"])


def test_subset_list_and_selector(X):
    t = SentinelToNull(values=[-999], subset=["i"]).fit(X)
    assert t.transform(X)["f"].to_list()[1] == -999.0
    assert t.transform(X)["i"].to_list()[1] is None
    t2 = SentinelToNull(values=[-999], subset=cs.float()).fit(X)
    assert t2.subset is not None and t2.subset_ == ["f"]


def test_column_without_applicable_sentinel_passes_through(X):
    result = SentinelToNull(values=[-999], subset=["s", "b"]).fit_transform(X)
    assert_frame_equal(result, X)


def test_fit_does_not_modify_params_and_clone(X):
    t = SentinelToNull(values=[-999])
    t.fit(X)
    assert t.subset is None
    assert t.get_params()["values"] == [-999]
    assert clone(t).values == [-999]


def test_empty_values_rejected():
    with pytest.raises(ValidationError):
        SentinelToNull(values=[])


def test_empty_dataframe():
    X = pl.DataFrame({"f": pl.Series([], dtype=pl.Float64)})
    assert_frame_equal(SentinelToNull(values=[-1]).fit_transform(X), X)
