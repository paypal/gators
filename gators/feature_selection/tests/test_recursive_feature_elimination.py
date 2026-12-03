# SPDX-License-Identifier: Apache-2.0
"""Tests for RFE and RFECV."""

import numpy as np
import polars as pl
import pytest
from pydantic import ValidationError
from sklearn import feature_selection as skfs
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.utils.validation import check_is_fitted

from gators.feature_selection import RFE, RFECV

NUMERIC = ["a", "b", "c", "d", "e"]


@pytest.fixture
def reg_data():
    rng = np.random.default_rng(0)
    n = 150
    cols = rng.normal(size=(5, n))
    X = pl.DataFrame(dict(zip(NUMERIC, cols)) | {"name": ["x"] * n})
    y = pl.Series("y", 5 * cols[0] + 3 * cols[1] + 1 * cols[2] + rng.normal(scale=0.1, size=n))
    return X, y


@pytest.fixture
def clf_data():
    rng = np.random.default_rng(1)
    n = 200
    y = rng.integers(0, 2, n)
    X = pl.DataFrame(
        {
            "s1": y * 2.0 + rng.normal(scale=0.5, size=n),
            "s2": y * 1.0 + rng.normal(scale=0.5, size=n),
            "n1": rng.normal(size=n),
            "n2": rng.normal(size=n),
        }
    )
    return X, pl.Series("y", y)


def _sk_support(sk, X: pl.DataFrame, y: pl.Series, cols: list[str]):
    sk.fit(X.select(cols).to_numpy(), y.to_numpy())
    return sk


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_features_to_select": 2},
        {"n_features_to_select": 3, "step": 2},
        {"n_features_to_select": 0.4},
        {"step": 0.5},
        {},
    ],
)
def test_rfe_matches_sklearn(reg_data, kwargs):
    X, y = reg_data
    sel = RFE(estimator=LinearRegression(), **kwargs).fit(X, y)
    sk = _sk_support(skfs.RFE(LinearRegression(), **kwargs), X, y, NUMERIC)
    assert list(sel.ranking_.values()) == sk.ranking_.tolist()
    assert sel.n_features_ == sk.n_features_
    assert [c for c in sel.selected_features_ if c != "name"] == [
        c for c, keep in zip(NUMERIC, sk.support_) if keep
    ]
    assert "name" in sel.selected_features_
    assert sel.transform(X).columns == sel.selected_features_


def test_rfe_ranks_and_drops(reg_data):
    X, y = reg_data
    sel = RFE(estimator=LinearRegression(), n_features_to_select=2).fit(X, y)
    assert sel.selected_features_ == ["a", "b", "name"]
    assert sel.columns_to_drop_ == ["c", "d", "e"]
    assert sel.ranking_["a"] == sel.ranking_["b"] == 1
    assert sel.ranking_["c"] == 2
    assert sel.estimator_.coef_.shape == (2,)


def test_rfe_tree_importances(clf_data):
    X, y = clf_data
    est = RandomForestClassifier(n_estimators=20, random_state=0)
    sel = RFE(estimator=est, n_features_to_select=2).fit(X, y)
    assert sel.selected_features_ == ["s1", "s2"]


def test_estimator_not_mutated_and_clone(reg_data):
    X, y = reg_data
    est = LinearRegression()
    sel = RFE(estimator=est, n_features_to_select=2, subset=["a", "c", "d"]).fit(X, y)
    with pytest.raises(NotFittedError):
        check_is_fitted(est)
    assert sel.estimator is est
    assert sel.subset == ["a", "c", "d"]
    assert sel.columns_to_drop_ == ["d"]

    cloned = clone(sel)
    assert not cloned.__sklearn_is_fitted__()
    assert cloned.get_params()["n_features_to_select"] == 2
    assert cloned.fit(X, y).selected_features_ == sel.selected_features_


def test_refit_with_new_params(reg_data):
    X, y = reg_data
    sel = RFE(estimator=LinearRegression(), n_features_to_select=1).fit(X, y)
    assert sel.n_features_ == 1
    sel.set_params(n_features_to_select=4).fit(X, y)
    assert sel.n_features_ == 4
    assert len(sel.columns_to_drop_) == 1 and sel.columns_to_drop_[0] in {"d", "e"}


def test_rfecv_matches_sklearn(clf_data):
    X, y = clf_data
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=0)
    sel = RFECV(estimator=LogisticRegression(), cv=cv, scoring="roc_auc").fit(X, y)
    sk = _sk_support(
        skfs.RFECV(LogisticRegression(), cv=cv, scoring="roc_auc"), X, y, X.columns
    )
    assert sel.n_features_ == sk.n_features_
    assert list(sel.ranking_.values()) == sk.ranking_.tolist()
    assert sel.cv_results_["mean_test_score"] == pytest.approx(sk.cv_results_["mean_test_score"])
    assert "s1" in sel.selected_features_
    assert sel.transform(X).columns == sel.selected_features_


def test_rfecv_regression_min_features(reg_data):
    X, y = reg_data
    sel = RFECV(estimator=LinearRegression(), cv=KFold(3), min_features_to_select=4).fit(X, y)
    assert sel.n_features_ >= 4
    assert len(sel.cv_results_["mean_test_score"]) == 2  # 4 and 5 columns


def test_rfecv_clone_keeps_cv(clf_data):
    cv = StratifiedKFold(n_splits=3)
    cloned = clone(RFECV(estimator=LogisticRegression(), cv=cv, scoring="accuracy"))
    assert isinstance(cloned.cv, StratifiedKFold)
    assert cloned.scoring == "accuracy"


def test_requires_y(reg_data):
    X, _ = reg_data
    with pytest.raises(ValueError, match="y must be provided"):
        RFE(estimator=LinearRegression()).fit(X)


def test_no_numeric_columns():
    X = pl.DataFrame({"s": ["a", "b"]})
    sel = RFECV(estimator=LinearRegression()).fit(X, pl.Series([0.0, 1.0]))
    assert sel.transform(X).columns == ["s"]
    assert sel.ranking_ == {} and sel.n_features_ == 0


@pytest.mark.parametrize(
    "kwargs",
    [{"step": 0}, {"step": 1.5}, {"n_features_to_select": 0}, {"n_features_to_select": -0.5}],
)
def test_invalid_params(kwargs):
    with pytest.raises(ValidationError):
        RFE(estimator=LinearRegression(), **kwargs)
