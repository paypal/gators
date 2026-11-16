# SPDX-License-Identifier: Apache-2.0
"""Tests for TruncatedSVD, including numeric parity with sklearn.decomposition.TruncatedSVD."""

import numpy as np
import polars as pl
import pytest
from sklearn.base import clone
from sklearn.decomposition import TruncatedSVD as SkTruncatedSVD

from gators.decomposition import TruncatedSVD
from gators.exceptions import NotFittedError
from gators.feature_generation_str import TfidfFeatures


@pytest.fixture
def X():
    rng = np.random.default_rng(1)
    data = np.abs(rng.normal(size=(40, 6)))
    return pl.DataFrame({f"x{i}": data[:, i] for i in range(6)})


def _match_signs(ours: np.ndarray, ref: np.ndarray) -> np.ndarray:
    signs = np.sign(np.sum(ours * ref, axis=0))
    signs[signs == 0] = 1.0
    return ours * signs


@pytest.mark.parametrize("n_components", [1, 2, 5])
def test_matches_sklearn_arpack(X, n_components):
    svd = TruncatedSVD(n_components=n_components)
    result = svd.fit_transform(X)
    A = X.to_numpy()
    sk = SkTruncatedSVD(n_components=n_components, algorithm="arpack").fit(A)
    np.testing.assert_allclose(svd.singular_values_, sk.singular_values_, rtol=1e-8)
    np.testing.assert_allclose(svd.explained_variance_, sk.explained_variance_, rtol=1e-8)
    np.testing.assert_allclose(svd.explained_variance_ratio_, sk.explained_variance_ratio_, rtol=1e-8)
    np.testing.assert_allclose(np.abs(svd.components_), np.abs(sk.components_), atol=1e-8)
    Z = result.select(svd.feature_names_out_).to_numpy()
    ref = sk.transform(A)
    np.testing.assert_allclose(_match_signs(Z, ref), ref, atol=1e-8)


def test_full_rank_allowed_and_columns(X):
    svd = TruncatedSVD(n_components=6)
    result = svd.fit_transform(X)
    assert result.columns == [f"svd__{i}" for i in range(6)]
    np.testing.assert_allclose(svd.explained_variance_ratio_.sum(), 1.0, rtol=1e-10)


def test_no_centring(X):
    """Scores reproduce X @ components_.T with no mean removal."""
    svd = TruncatedSVD(n_components=3, drop_columns=False, prefix="lsa")
    result = svd.fit_transform(X)
    np.testing.assert_allclose(
        result.select(svd.feature_names_out_).to_numpy(), X.to_numpy() @ svd.components_.T,
        atol=1e-12,
    )
    assert result.columns == X.columns + ["lsa__0", "lsa__1", "lsa__2"]
    assert svd.get_feature_names_out() == result.columns


def test_on_tfidf_features():
    """Latent semantic analysis: TruncatedSVD after TfidfFeatures."""
    X = pl.DataFrame({"text": ["the cat sat", "the dog sat", "a cat and a dog", "dogs bark"]})
    tfidf = TfidfFeatures(subset=["text"], drop_columns=True)
    features = tfidf.fit_transform(X)
    result = TruncatedSVD(n_components=2).fit_transform(features)
    assert result.shape == (4, 2)


def test_too_many_components(X):
    with pytest.raises(ValueError, match="n_components"):
        TruncatedSVD(n_components=7).fit(X)


@pytest.mark.parametrize("bad", [0, -2, 1.5])
def test_invalid_n_components(bad):
    with pytest.raises(ValueError):
        TruncatedSVD(n_components=bad)


def test_not_fitted(X):
    with pytest.raises(NotFittedError):
        TruncatedSVD().transform(X)


def test_clone_and_params(X):
    svd = TruncatedSVD(n_components=3).fit(X)
    copy = clone(svd)
    assert copy.get_params() == svd.get_params()
    assert copy.n_components_ is None
    assert svd.n_components_ == 3


def test_zero_matrix():
    X = pl.DataFrame({"a": [0.0, 0.0], "b": [0.0, 0.0]})
    svd = TruncatedSVD(n_components=1).fit(X)
    np.testing.assert_allclose(svd.explained_variance_ratio_, [0.0])
    assert svd.transform(X)["svd__0"].to_list() == [0.0, 0.0]
