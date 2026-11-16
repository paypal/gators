# SPDX-License-Identifier: Apache-2.0
"""OneHotEncoder ``drop`` and ``max_categories`` (ROADMAP B1)."""
import polars as pl
import pytest
from sklearn.base import clone

from gators.encoders import OneHotEncoder

X = pl.DataFrame(
    {
        "a": ["x", "x", "x", "y", "y", "z"],
        "b": ["p", "q", "p", "q", "p", "p"],
    }
)


def test_drop_first():
    enc = OneHotEncoder(drop="first").fit(X)
    assert enc.dropped_categories_ == {"a": "x", "b": "p"}
    out = enc.transform(X)
    assert out.columns == ["a__y", "a__z", "b__q"]
    assert out.row(0) == (0.0, 0.0, 0.0)
    assert enc.get_feature_names_out() == out.columns
    # The dropped category is still known
    assert enc.column_categories_ == {"a": ["x", "y", "z"], "b": ["p", "q"]}


def test_drop_if_binary():
    enc = OneHotEncoder(drop="if_binary").fit(X)
    assert enc.dropped_categories_ == {"b": "p"}
    assert enc.transform(X).columns == ["a__x", "a__y", "a__z", "b__q"]


def test_drop_dict_and_column_categories():
    enc = OneHotEncoder(drop={"a": "z"}).fit(X)
    assert enc.transform(X).columns == ["a__x", "a__y", "b__p", "b__q"]
    enc = OneHotEncoder(column_categories={"a": ["z", "y"]}, drop="first").fit(X)
    assert enc.transform(X).columns == ["b", "a__y"]
    with pytest.raises(ValueError, match="'w' is not among the categories of column 'a'"):
        OneHotEncoder(drop={"a": "w"}).fit(X)


def test_dropped_category_is_not_unknown():
    enc = OneHotEncoder(drop="first", handle_unknown="error", unknown_value=-1).fit(X)
    out = enc.transform(pl.DataFrame({"a": ["x"], "b": ["p"]}))
    assert out.row(0) == (0.0, 0.0, 0.0)
    enc = OneHotEncoder(drop="first", unknown_value=-1).fit(X)
    out = enc.transform(pl.DataFrame({"a": ["x", "w"], "b": ["p", "p"]}))
    assert out.rows() == [(0.0, 0.0, 0.0), (-1.0, -1.0, 0.0)]


def test_max_categories():
    enc = OneHotEncoder(max_categories=2).fit(X)
    assert enc.column_categories_ == {"a": ["x", "y"], "b": ["p", "q"]}
    out = enc.transform(X)
    assert out.columns == ["a__x", "a__y", "b__p", "b__q"]
    assert out.row(5) == (0.0, 0.0, 1.0, 0.0)  # "z" is beyond the cap
    # Ties are broken by category
    tie = pl.DataFrame({"a": ["c", "b", "a", "b", "c", "a"]})
    assert OneHotEncoder(max_categories=2).fit(tie).column_categories_ == {"a": ["a", "b"]}


def test_max_categories_ignored_for_given_categories_and_clone():
    enc = OneHotEncoder(column_categories={"a": ["x", "y", "z"]}, max_categories=1).fit(X)
    assert enc.column_categories_ == {"a": ["x", "y", "z"]}
    params = clone(OneHotEncoder(drop={"a": "x"}, max_categories=3)).get_params()
    assert params["drop"] == {"a": "x"} and params["max_categories"] == 3
    with pytest.raises(ValueError):
        OneHotEncoder(max_categories=0)
    with pytest.raises(ValueError):
        OneHotEncoder(drop="last")


def test_refit_resets_dropped_categories():
    enc = OneHotEncoder(drop="if_binary").fit(X)
    enc.fit(X.select("a"))
    assert enc.dropped_categories_ == {}
