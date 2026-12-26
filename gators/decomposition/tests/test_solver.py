# SPDX-License-Identifier: Apache-2.0
"""Tests for the shared exact SVD solver and the batched (eager/lazy/streaming) projection."""

from unittest import mock

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from gators.decomposition import PCA, TruncatedSVD
from gators.decomposition import _base_decomposition as base
from gators.decomposition._base_decomposition import _flip_signs, _right_singular


def _exact(A):
    _, S, Vt = np.linalg.svd(A, full_matrices=False)
    return S, _flip_signs(Vt)


def _matrix(n, p, decay, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(n, p)) * np.exp(-decay * np.arange(p))
    return np.ascontiguousarray(A - A.mean(axis=0))


def _assert_matches_exact(A, k):
    S, Vt = _right_singular(A, lambda _: k)
    S0, Vt0 = _exact(A)
    np.testing.assert_allclose(S[:k], S0[:k], rtol=1e-12, atol=1e-12 * S0[0])
    np.testing.assert_allclose(Vt[:k], Vt0[:k], atol=1e-9)


def test_gram_path_used_for_well_separated_spectrum():
    A = _matrix(5000, 30, decay=0.3)
    with mock.patch.object(base, "_cholesky_qr2_svd", side_effect=AssertionError):
        _assert_matches_exact(A, 5)


def test_cholesky_qr2_path_for_clustered_spectrum():
    # A relative gap of 1e-6 is resolved by the SVD but not by the Gram eigenvectors.
    rng = np.random.default_rng(1)
    U, _ = np.linalg.qr(rng.normal(size=(2000, 40)))
    V, _ = np.linalg.qr(rng.normal(size=(40, 40)))
    s = np.linspace(10.0, 1.0, 40)
    s[1] = s[0] * (1 - 1e-6)
    A = (U * s) @ V.T
    with mock.patch.object(base, "_cholesky_qr2_svd", wraps=base._cholesky_qr2_svd) as cqr:
        _assert_matches_exact(A, 40)
    assert cqr.call_count == 1


def test_householder_fallback_for_ill_conditioned_input():
    A = _matrix(500, 12, decay=0.0)
    A[:, -1] = A[:, 0] + 1e-9 * A[:, 1]  # nearly collinear: cond ~ 1e9
    with mock.patch.object(base, "_cholesky_qr2_svd", wraps=base._cholesky_qr2_svd) as cqr:
        _assert_matches_exact(A, 12)
    assert cqr.call_count == 1  # tried, rejected, then Householder QR


def test_rank_deficient_input():
    A = _matrix(300, 8, decay=0.0)
    A[:, 4:] = A[:, :4]
    S, _ = _right_singular(A, lambda _: 8)
    np.testing.assert_allclose(S, _exact(A)[0], atol=1e-10 * S[0])


def test_wide_input():
    A = _matrix(15, 40, decay=0.1)
    _assert_matches_exact(A, 15)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
@pytest.mark.parametrize("model", [PCA, TruncatedSVD])
def test_fit_rejects_non_finite(model, bad):
    X = pl.DataFrame({"a": [1.0, 2.0, 3.0, bad], "b": [0.0, 1.0, 5.0, 2.0]})
    with pytest.raises(ValueError, match="NaN or infinite"):
        model(n_components=1).fit(X)


@pytest.mark.parametrize("model", [PCA, TruncatedSVD])
@pytest.mark.parametrize("drop_columns", [True, False])
def test_eager_lazy_streaming_agree(model, drop_columns):
    rng = np.random.default_rng(3)
    X = pl.DataFrame(rng.normal(size=(2000, 4)), schema=list("abcd")).with_columns(
        s=pl.lit("k")
    )
    X_null = X.with_columns(
        pl.when(pl.int_range(pl.len()) % 5 == 0).then(None).otherwise(pl.col("a")).alias("a")
    )
    m = model(n_components=2, subset=list("abcd"), drop_columns=drop_columns).fit(X)
    eager = m.transform(X_null)
    assert_frame_equal(eager, m.transform(X_null.lazy()).collect())
    assert_frame_equal(eager, m.transform(X_null.lazy()).collect(engine="streaming"))
    assert eager[m.feature_names_out_[0]].null_count() == 400
    W, b = m._projection()
    expected = X.select(list("abcd")).to_numpy() @ W + b
    np.testing.assert_allclose(m.transform(X).select(m.feature_names_out_).to_numpy(), expected)


def test_truncated_svd_variance_with_dominant_mean():
    # S**2/n - (v.mean)**2 cancels catastrophically when the mean dominates.
    rng = np.random.default_rng(4)
    data = 1e6 + rng.normal(size=(1000, 3)) * [1.0, 0.1, 0.01]
    m = TruncatedSVD(n_components=3).fit(pl.DataFrame(data, schema=list("abc")))
    W, _ = m._projection()
    expected = (data @ W).var(axis=0)
    np.testing.assert_allclose(m.explained_variance_, expected, rtol=1e-6)
    assert (m.explained_variance_ >= 0).all()
