# SPDX-License-Identifier: Apache-2.0
"""Tests for SelectFromModel."""

import numpy as np
import polars as pl
import pytest
from sklearn import feature_selection as skfs
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression
from sklearn.utils.validation import check_is_fitted

from gators.feature_selection import SelectFromModel


@pytest.fixture
def reg_data():
    rng = np.random.default_rng(0)
    n = 200
    a, b, c, d = rng.normal(size=(4, n))
    X = pl.DataFrame({"a": a, "b": b, "c": c, "d": d, "name": ["x"] * n})
    y = pl.Series("y", 4 * a + 2 * b + 0.05 * c + rng.normal(scale=0.1, size=n))
    return X, y


@pytest.fixture
def clf_data():
    rng = np.random.default_rng(1)
    n = 300
    y = rng.integers(0, 3, n)
    X = pl.DataFrame(
        {
            "s1": y + rng.normal(scale=0.3, size=n),
            "s2": (y == 2) * 1.0 + rng.normal(scale=0.3, size=n),
            "n1": rng.normal(size=n),
            "n2": rng.normal(size=n),
        }
    )
    return X, pl.Series("y", y)


def _numeric(X):
    return X.select(["a", "b", "c", "d"]).to_numpy()


@pytest.mark.parametrize(
    "estimator, kwargs",
    [
        (Lasso(alpha=0.1), {}),
        (LinearRegression(), {"threshold": "median"}),
        (LinearRegression(), {"threshold": "0.5*mean"}),
        (LinearRegression(), {"threshold": -np.inf, "max_features": 1}),
        (LinearRegression(), {"threshold": 0.5}),
    ],
)
def test_matches_sklearn_regression(reg_data, estimator, kwargs):
    X, y = reg_data
    sel = SelectFromModel(estimator=estimator, **kwargs).fit(X, y)
    sk = skfs.SelectFromModel(clone(estimator), **kwargs).fit(_numeric(X), y.to_numpy())
    expected = [c for c, keep in zip(["a", "b", "c", "d"], sk.get_support()) if keep]
    assert [c for c in sel.selected_features_ if c != "name"] == expected
    assert "name" in sel.selected_features_
    assert sel.threshold_ == pytest.approx(sk.threshold_)
    assert sel.transform(X).columns == sel.selected_features_


def test_lasso_drops_irrelevant_columns(reg_data):
    X, y = reg_data
    sel = SelectFromModel(estimator=Lasso(alpha=0.1)).fit(X, y)
    assert sel.columns_to_drop_ == ["c", "d"]
    assert sel.scores_["a"] > sel.scores_["b"] > sel.scores_["c"]


def test_multiclass_coef_and_tree_importances(clf_data):
    X, y = clf_data
    for est in [LogisticRegression(max_iter=1000), RandomForestClassifier(random_state=0)]:
        sel = SelectFromModel(estimator=est).fit(X, y)
        sk = skfs.SelectFromModel(clone(est)).fit(X.to_numpy(), y.to_numpy())
        assert sel.selected_features_ == [c for c, k in zip(X.columns, sk.get_support()) if k]
        assert "n1" in sel.columns_to_drop_
        assert set(sel.scores_) == set(X.columns)


def test_user_estimator_not_mutated(reg_data):
    X, y = reg_data
    est = LinearRegression()
    sel = SelectFromModel(estimator=est).fit(X, y)
    with pytest.raises(NotFittedError):
        check_is_fitted(est)
    assert sel.estimator is est
    assert sel.estimator_ is not est
    check_is_fitted(sel.estimator_)


def test_prefit(reg_data):
    X, y = reg_data
    est = LinearRegression().fit(_numeric(X), y.to_numpy())
    coef_before = est.coef_.copy()
    sel = SelectFromModel(estimator=est, prefit=True, threshold=1.0).fit(X)
    assert sel.selected_features_ == ["a", "b", "name"]
    assert sel.estimator_ is not est
    np.testing.assert_array_equal(est.coef_, coef_before)


def test_prefit_unfitted_estimator_raises(reg_data):
    X, _ = reg_data
    with pytest.raises(NotFittedError):
        SelectFromModel(estimator=LinearRegression(), prefit=True).fit(X)


def test_importance_getter(reg_data):
    X, y = reg_data
    sel = SelectFromModel(estimator=LinearRegression(), importance_getter="coef_", threshold=1.0)
    assert sel.fit(X, y).columns_to_drop_ == ["c", "d"]


def test_requires_y_unless_prefit(reg_data):
    X, _ = reg_data
    with pytest.raises(ValueError, match="y must be provided"):
        SelectFromModel(estimator=LinearRegression()).fit(X)


def test_subset_clone_and_refit(reg_data):
    X, y = reg_data
    sel = SelectFromModel(estimator=LinearRegression(), threshold=1.0, subset=["b", "c"])
    sel.fit(X, y)
    assert sel.subset == ["b", "c"]
    assert sel.columns_to_drop_ == ["c"]
    assert set(sel.scores_) == {"b", "c"}

    cloned = clone(sel)
    assert not cloned.__sklearn_is_fitted__()
    assert cloned.get_params()["threshold"] == 1.0
    assert cloned.estimator is not sel.estimator

    sel.set_params(subset=None).fit(X, y)
    assert sel.columns_to_drop_ == ["c", "d"]


def test_no_numeric_columns():
    X = pl.DataFrame({"s": ["a", "b"]})
    sel = SelectFromModel(estimator=LinearRegression()).fit(X, pl.Series([0.0, 1.0]))
    assert sel.transform(X).columns == ["s"]
    assert sel.estimator_ is None


def test_auto_importance_getter_requires_coef_or_importances():
    from sklearn.cluster import KMeans

    X = pl.DataFrame({"A": [1.0, 2.0, 3.0, 4.0]})
    sel = SelectFromModel(estimator=KMeans(n_clusters=2, n_init=1, random_state=0))
    with pytest.raises(ValueError, match="neither `coef_` nor `feature_importances_`"):
        sel.fit(X, pl.Series([0, 1, 0, 1]))
