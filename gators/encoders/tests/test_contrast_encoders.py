# SPDX-License-Identifier: Apache-2.0
"""Base-N and contrast encoders (B7)."""

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from gators.encoders import (
    BackwardDifferenceEncoder,
    BaseNEncoder,
    BinaryEncoder,
    HelmertEncoder,
    PolynomialEncoder,
    SumEncoder,
)

S20 = np.sqrt(20.0)
# Contrast matrices for 4 levels (patsy / category_encoders, without the intercept).
EXPECTED_4 = {
    SumEncoder: [[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, -1, -1]],
    HelmertEncoder: [[-1, -1, -1], [1, -1, -1], [0, 2, -1], [0, 0, 3]],
    BackwardDifferenceEncoder: [
        [-0.75, -0.5, -0.25],
        [0.25, -0.5, -0.25],
        [0.25, 0.5, -0.25],
        [0.25, 0.5, 0.75],
    ],
    PolynomialEncoder: [
        [-3 / S20, 0.5, -1 / S20],
        [-1 / S20, -0.5, 3 / S20],
        [1 / S20, -0.5, -3 / S20],
        [3 / S20, 0.5, 1 / S20],
    ],
}
SUFFIX = {
    SumEncoder: "sum_enc",
    HelmertEncoder: "helmert_enc",
    BackwardDifferenceEncoder: "backward_diff_enc",
    PolynomialEncoder: "poly_enc",
}
CONTRASTS = list(EXPECTED_4)


@pytest.fixture
def X():
    return pl.DataFrame({"A": ["a", "b", "c", "d", "b", "a"], "n": [1, 2, 3, 4, 5, 6]})


# ── contrast encoders ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("cls", CONTRASTS, ids=lambda c: c.__name__)
def test_contrast_matrix_four_levels(X, cls):
    out = cls().fit(X).transform(X)
    names = [f"A__{SUFFIX[cls]}_{j}" for j in range(3)]
    assert out.columns == ["n", *names]
    first_rows = out.select(names).head(4).to_numpy()  # rows a, b, c, d
    assert np.allclose(first_rows, np.array(EXPECTED_4[cls], dtype=float), atol=1e-10)


def test_three_level_matrices():
    X = pl.DataFrame({"A": ["a", "b", "c"]})
    rows = {cls: cls().fit(X).transform(X).to_numpy() for cls in CONTRASTS}
    assert np.allclose(rows[SumEncoder], [[1, 0], [0, 1], [-1, -1]])
    assert np.allclose(rows[HelmertEncoder], [[-1, -1], [1, -1], [0, 2]])
    assert np.allclose(
        rows[BackwardDifferenceEncoder], [[-2 / 3, -1 / 3], [1 / 3, -1 / 3], [1 / 3, 2 / 3]]
    )
    r2, r6 = np.sqrt(0.5), 1 / np.sqrt(6)
    assert np.allclose(rows[PolynomialEncoder], [[-r2, r6], [0, -2 * r6], [r2, r6]])


@pytest.mark.parametrize("k", [2, 5, 7])
@pytest.mark.parametrize("cls", CONTRASTS, ids=lambda c: c.__name__)
def test_contrast_columns_sum_to_zero_and_full_rank(cls, k):
    matrix = cls()._contrast(k)
    assert matrix.shape == (k, k - 1)
    assert np.allclose(matrix.sum(axis=0), 0.0)
    # with an intercept column the coding spans all k levels
    assert np.linalg.matrix_rank(np.hstack([np.ones((k, 1)), matrix])) == k


def test_polynomial_is_orthonormal():
    matrix = PolynomialEncoder()._contrast(6)
    assert np.allclose(matrix.T @ matrix, np.eye(5))


def test_column_categories_sets_level_order(X):
    enc = PolynomialEncoder(column_categories={"A": ["d", "c", "b", "a"]}).fit(X)
    assert enc.subset_ == ["A"]
    out = enc.transform(X)
    # "d" is now the first level
    assert np.allclose(out.select(pl.exclude("n")).row(3), EXPECTED_4[PolynomialEncoder][0])
    with pytest.raises(ValueError, match="not in subset"):
        SumEncoder(subset=["n"], column_categories={"A": ["a"]}).fit(X)


@pytest.mark.parametrize("cls", CONTRASTS, ids=lambda c: c.__name__)
def test_unknown_missing_and_inverse(X, cls):
    enc = cls(drop_columns=False).fit(X)
    X_new = pl.DataFrame({"A": ["zzz", None, "c"], "n": [1, 2, 3]})
    out = enc.transform(X_new)
    width = 3
    codes = out.select(pl.col(f"^A__{SUFFIX[cls]}_.*$"))
    assert codes.row(0) == (0.0,) * width  # unknown -> zeros, as category_encoders
    assert codes.row(1) == (0.0,) * width  # unseen null -> unknown
    # inverse: drop_columns=False keeps "A", the codes are just dropped
    assert_frame_equal(enc.inverse_transform(out), X_new)
    enc = cls().fit(X)
    back = enc.inverse_transform(enc.transform(X_new))
    assert back["A"].to_list() == [None, None, "c"]
    assert_frame_equal(enc.inverse_transform(enc.transform(X)), X)


def test_null_is_a_level_only_as_category():
    X = pl.DataFrame({"A": ["a", None, "b", "a"]})
    assert len(SumEncoder().fit(X).get_feature_names_out()) == 2  # a, null, b -> 2 columns
    enc = SumEncoder(handle_missing="value", missing_value=9.0).fit(X)
    assert enc.get_feature_names_out() == ["A__sum_enc_0"]
    assert enc.transform(X)["A__sum_enc_0"].to_list() == [1.0, 9.0, -1.0, 1.0]


def test_single_level_gives_no_columns():
    X = pl.DataFrame({"A": ["a", "a"], "n": [1, 2]})
    enc = HelmertEncoder().fit(X)
    assert enc.transform(X).columns == ["n"]
    assert enc.inverse_transform(enc.transform(X))["A"].to_list() == ["a", "a"]


def test_handle_unknown_error(X):
    enc = SumEncoder(handle_unknown="error").fit(X)
    with pytest.raises(ValueError, match="not seen during fit"):
        enc.transform(pl.DataFrame({"A": ["zzz"], "n": [1]}))


# ── base-N ────────────────────────────────────────────────────────────────────


def test_base_n_digits():
    cats = [f"c{i}" for i in range(10)]
    X = pl.DataFrame({"A": cats})
    enc = BaseNEncoder(base=3).fit(X)
    assert enc.n_digits_ == {"A": 3}
    out = enc.transform(X)
    assert out.columns == ["A__base_n_enc_0", "A__base_n_enc_1", "A__base_n_enc_2"]
    value = (out[:, 0] + 3 * out[:, 1] + 9 * out[:, 2]).to_list()
    assert value == list(range(10))
    assert BaseNEncoder(base=10).fit(X).n_digits_ == {"A": 1}
    assert BaseNEncoder(base=4).fit(X.head(1)).n_digits_ == {"A": 1}


def test_base_two_equals_binary_encoder(X):
    base_n = BaseNEncoder(base=2).fit(X).transform(X)
    binary = BinaryEncoder().fit(X).transform(X)
    assert np.array_equal(base_n.to_numpy(), binary.to_numpy())
    assert binary.columns == ["n", "A__binary_enc_0", "A__binary_enc_1"]


def test_base_n_inverse_and_unknown(X):
    enc = BaseNEncoder(base=3, handle_unknown="null").fit(X)
    assert_frame_equal(enc.inverse_transform(enc.transform(X)), X)
    X_new = pl.DataFrame({"A": ["zzz", "d"], "n": [1, 2]})
    out = enc.transform(X_new)
    assert out.row(0)[1:] == (None, None)
    assert enc.inverse_transform(out)["A"].to_list() == [None, "d"]


def test_base_n_params():
    with pytest.raises(ValueError):
        BaseNEncoder(base=1)
    enc = BaseNEncoder(base=5)
    assert enc.get_params()["base"] == 5
