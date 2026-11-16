# SPDX-License-Identifier: Apache-2.0
"""Tests for PCA, including numeric parity with sklearn.decomposition.PCA."""

import numpy as np
import polars as pl
import polars.selectors as cs
import pytest
from sklearn.base import clone
from sklearn.decomposition import PCA as SkPCA

from gators.decomposition import PCA
from gators.exceptions import NotFittedError


@pytest.fixture
def X():
    rng = np.random.default_rng(0)
    data = rng.normal(size=(60, 5)) @ rng.normal(size=(5, 5)) + rng.normal(size=5)
    frame = pl.DataFrame({f"x{i}": data[:, i] for i in range(5)})
    return frame.with_columns(
        pl.Series("n", rng.integers(0, 10, size=60)),
        pl.Series("s", ["a", "b"] * 30),
    )


NUMERIC = ["x0", "x1", "x2", "x3", "x4", "n"]


def _match_signs(ours: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Flip the columns of ``ours`` to the sign of ``ref`` (SVD signs are arbitrary)."""
    signs = np.sign(np.sum(ours * ref, axis=0))
    signs[signs == 0] = 1.0
    return ours * signs


@pytest.mark.parametrize("n_components", [None, 1, 3, 6, 0.9])
@pytest.mark.parametrize("whiten", [False, True])
def test_matches_sklearn(X, n_components, whiten):
    pca = PCA(n_components=n_components, whiten=whiten)
    result = pca.fit_transform(X)
    A = X.select(NUMERIC).to_numpy().astype(float)
    sk = SkPCA(n_components=n_components, whiten=whiten, svd_solver="full").fit(A)
    assert pca.n_components_ == sk.n_components_
    assert pca.subset_ == NUMERIC
    np.testing.assert_allclose(pca.explained_variance_, sk.explained_variance_, rtol=1e-10)
    np.testing.assert_allclose(pca.explained_variance_ratio_, sk.explained_variance_ratio_, rtol=1e-10)
    np.testing.assert_allclose(pca.singular_values_, sk.singular_values_, rtol=1e-10)
    np.testing.assert_allclose(pca.mean_, sk.mean_, atol=1e-10)
    np.testing.assert_allclose(
        np.abs(pca.components_), np.abs(sk.components_), atol=1e-8
    )
    Z = result.select(pca.feature_names_out_).to_numpy()
    np.testing.assert_allclose(_match_signs(Z, sk.transform(A)), sk.transform(A), atol=1e-8)


def test_output_columns_and_drop(X):
    pca = PCA(n_components=2)
    result = pca.fit_transform(X)
    assert result.columns == ["s", "pca__0", "pca__1"]
    assert pca.get_feature_names_out() == result.columns


def test_keep_columns_and_prefix(X):
    pca = PCA(n_components=2, subset=["x0", "x1"], drop_columns=False, prefix="pc")
    result = pca.fit_transform(X)
    assert result.columns == X.columns + ["pc__0", "pc__1"]
    assert pca.get_feature_names_out() == result.columns


def test_selector_subset(X):
    pca = PCA(n_components=2, subset=cs.starts_with("x"))
    pca.fit(X)
    assert pca.subset_ == ["x0", "x1", "x2", "x3", "x4"]
    assert cs.is_selector(pca.subset)


def test_components_orthonormal_and_scores_centred(X):
    pca = PCA().fit(X)
    C = pca.components_
    np.testing.assert_allclose(C @ C.T, np.eye(C.shape[0]), atol=1e-10)
    Z = pca.transform(X).select(pca.feature_names_out_).to_numpy()
    np.testing.assert_allclose(Z.mean(axis=0), 0.0, atol=1e-10)


def test_whiten_unit_variance(X):
    pca = PCA(n_components=3, whiten=True)
    Z = pca.fit_transform(X).select(pca.feature_names_out_).to_numpy()
    np.testing.assert_allclose(Z.var(axis=0, ddof=1), 1.0, rtol=1e-10)


def test_sign_convention(X):
    pca = PCA().fit(X)
    rows = np.arange(pca.n_components_)
    assert (pca.components_[rows, np.argmax(np.abs(pca.components_), axis=1)] > 0).all()


def test_null_in_transform_gives_null_row(X):
    pca = PCA(n_components=2, subset=["x0", "x1"]).fit(X)
    X_null = X.head(3).with_columns(pl.Series("x0", [None, 1.0, 2.0], dtype=pl.Float64))
    result = pca.transform(X_null)
    assert result["pca__0"].null_count() == 1
    assert result["pca__0"][0] is None


def test_empty_transform(X):
    pca = PCA(n_components=2).fit(X)
    result = pca.transform(X.clear())
    assert result.height == 0
    assert result.columns == ["s", "pca__0", "pca__1"]


def test_fit_rejects_nulls(X):
    with pytest.raises(ValueError, match="null"):
        PCA().fit(X.with_columns(pl.lit(None, dtype=pl.Float64).alias("x0")))


def test_fit_rejects_no_numeric_columns():
    with pytest.raises(ValueError, match="no numeric"):
        PCA().fit(pl.DataFrame({"s": ["a", "b"]}))


def test_fit_rejects_single_row():
    with pytest.raises(ValueError, match="2 rows"):
        PCA().fit(pl.DataFrame({"a": [1.0], "b": [2.0]}))


def test_too_many_components(X):
    with pytest.raises(ValueError, match="n_components"):
        PCA(n_components=7).fit(X)


@pytest.mark.parametrize("bad", [0, -1, 0.0, 1.5])
def test_invalid_n_components(bad):
    with pytest.raises(ValueError):
        PCA(n_components=bad)


def test_not_fitted(X):
    with pytest.raises(NotFittedError):
        PCA().transform(X)


def test_params_clone_and_refit(X):
    pca = PCA(n_components=2, whiten=True, subset=None)
    pca.fit(X)
    assert pca.subset is None
    assert pca.get_params()["n_components"] == 2
    copy = clone(pca)
    assert copy.get_params() == pca.get_params()
    assert copy.components_ is None
    pca.set_params(n_components=1)
    pca.fit(X.select(["x0", "x1"]))
    assert pca.components_.shape == (1, 2)
    assert pca.get_feature_names_out() == ["pca__0"]


def test_constant_data_whiten_does_not_divide_by_zero():
    X = pl.DataFrame({"a": [1.0, 1.0, 1.0], "b": [2.0, 2.0, 2.0]})
    pca = PCA(n_components=1, whiten=True)
    result = pca.fit_transform(X)
    assert result["pca__0"].to_list() == [0.0, 0.0, 0.0]
    np.testing.assert_allclose(pca.explained_variance_ratio_, [0.0])
