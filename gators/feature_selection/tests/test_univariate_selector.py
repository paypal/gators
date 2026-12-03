# SPDX-License-Identifier: Apache-2.0
"""Tests for SelectKBest and SelectPercentile."""

import numpy as np
import polars as pl
import polars.selectors as cs
import pytest
from pydantic import ValidationError
from sklearn import feature_selection as skfs
from sklearn.base import clone

from gators.feature_selection import SelectKBest, SelectPercentile


@pytest.fixture
def clf_data():
    rng = np.random.default_rng(0)
    n = 120
    y = rng.integers(0, 2, n)
    X = pl.DataFrame(
        {
            "strong": y * 2.0 + rng.normal(scale=0.5, size=n),
            "medium": y * 0.6 + rng.normal(scale=1.0, size=n),
            "weak": y * 0.1 + rng.normal(scale=1.0, size=n),
            "noise": rng.normal(size=n),
            "count": rng.integers(0, 10, n),
            "const": [1.0] * n,
            "name": ["a"] * n,
        }
    )
    return X, pl.Series("y", y)


@pytest.fixture
def reg_data():
    rng = np.random.default_rng(1)
    n = 100
    a, b, c = rng.normal(size=(3, n))
    X = pl.DataFrame({"a": a, "b": b, "c": c})
    return X, pl.Series("y", 3 * a + 0.5 * b + rng.normal(scale=0.1, size=n))


NUMERIC = ["strong", "medium", "weak", "noise", "count", "const"]


def _sk_selected(sk_selector, X: pl.DataFrame, y: pl.Series, cols: list[str]) -> list[str]:
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # constant feature warning
        sk_selector.fit(X.select(cols).to_numpy(), y.to_numpy())
    return [c for c, keep in zip(cols, sk_selector.get_support()) if keep]


@pytest.mark.parametrize("score_func", ["f_classif", "chi2"])
@pytest.mark.parametrize("k", [1, 2, 3, 5, "all"])
def test_select_k_best_matches_sklearn(clf_data, score_func, k):
    X, y = clf_data
    X = X.drop("const").with_columns(cs.numeric().abs())  # chi2 needs non-negative inputs
    sel = SelectKBest(k=k, score_func=score_func).fit(X, y)
    cols = [c for c in NUMERIC if c != "const"]
    expected = _sk_selected(skfs.SelectKBest(getattr(skfs, score_func), k=k), X, y, cols)
    assert [c for c in sel.selected_features_ if c != "name"] == expected
    assert "name" in sel.selected_features_


@pytest.mark.parametrize("percentile", [10, 25, 50, 75, 100])
def test_select_percentile_matches_sklearn(clf_data, percentile):
    X, y = clf_data
    sel = SelectPercentile(percentile=percentile).fit(X, y)
    expected = _sk_selected(skfs.SelectPercentile(skfs.f_classif, percentile=percentile), X, y, NUMERIC)
    assert [c for c in sel.selected_features_ if c != "name"] == expected


def test_select_percentile_ties_match_sklearn():
    tied = [0.0, 1.0, 1.0, 0.0, 1.0, 1.0]
    X = pl.DataFrame({f"x{i}": tied for i in range(4)} | {"z": [0.0, 0.0, 1.0, 0.0, 0.0, 1.0]})
    y = pl.Series([0, 1, 0, 1, 0, 1])
    sel = SelectPercentile(percentile=50).fit(X, y)
    expected = _sk_selected(skfs.SelectPercentile(percentile=50), X, y, X.columns)
    assert sel.selected_features_ == expected
    assert len(expected) == 2


def test_f_regression(reg_data):
    X, y = reg_data
    sel = SelectKBest(k=2, score_func="f_regression").fit(X, y)
    assert sel.selected_features_ == ["a", "b"]
    assert sel.columns_to_drop_ == ["c"]
    assert sel.transform(X).columns == ["a", "b"]
    sk_scores, sk_p = skfs.f_regression(X.to_numpy(), y.to_numpy())
    assert list(sel.scores_.values()) == pytest.approx(list(sk_scores))
    assert list(sel.pvalues_.values()) == pytest.approx(list(sk_p))


def test_constant_column_scores_nan_and_ranks_last(clf_data):
    X, y = clf_data
    sel = SelectKBest(k=5).fit(X, y)
    assert np.isnan(sel.scores_["const"])
    assert "const" in sel.columns_to_drop_


def test_subset_and_selector_subset(clf_data):
    X, y = clf_data
    sel = SelectKBest(k=1, subset=["weak", "strong"]).fit(X, y)
    assert sel.columns_to_drop_ == ["weak"]
    assert set(sel.scores_) == {"weak", "strong"}

    sel = SelectKBest(k=1, subset=cs.starts_with("s")).fit(X.drop("name"), y)
    assert sel.columns_to_drop_ == []  # "strong" is the only numeric match and is kept
    sel = SelectKBest(k=1, subset=cs.by_name("medium", "noise")).fit(X, y)
    assert sel.columns_to_drop_ == ["noise"]


def test_fit_does_not_modify_params_and_refits(clf_data):
    X, y = clf_data
    sel = SelectKBest(k=2)
    sel.fit(X, y)
    assert sel.subset is None
    assert sel.subset_ == NUMERIC
    sel.fit(X.select("noise", "strong"), y)
    assert sel.selected_features_ == ["noise", "strong"]
    assert sel.scores_.keys() == {"noise", "strong"}


def test_clone_and_params(clf_data):
    X, y = clf_data
    sel = SelectPercentile(percentile=50, score_func="chi2", subset=["count"]).fit(X, y)
    cloned = clone(sel)
    assert cloned.get_params() == sel.get_params()
    assert not cloned.__sklearn_is_fitted__()
    assert cloned.set_params(percentile=20).percentile == 20


def test_no_numeric_columns_keeps_everything():
    X = pl.DataFrame({"s": ["a", "b"]})
    sel = SelectKBest(k=1).fit(X, pl.Series([0, 1]))
    assert sel.transform(X).columns == ["s"]
    assert sel.scores_ == {}


def test_requires_y(clf_data):
    X, _ = clf_data
    with pytest.raises(ValueError, match="y must be provided"):
        SelectKBest().fit(X)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: SelectKBest(k=0),
        lambda: SelectKBest(k="some"),
        lambda: SelectKBest(score_func="mutual_info"),
        lambda: SelectPercentile(percentile=0),
        lambda: SelectPercentile(percentile=101),
    ],
)
def test_invalid_params(factory):
    with pytest.raises(ValidationError):
        factory()


def test_get_feature_names_out(clf_data):
    X, y = clf_data
    sel = SelectKBest(k=2).fit(X, y)
    assert sel.get_feature_names_out() == sel.transform(X).columns
