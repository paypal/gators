# SPDX-License-Identifier: Apache-2.0
"""Shared base class for linear decomposition transformers (PCA, truncated SVD)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import numpy as np
import polars as pl
from pydantic import PrivateAttr
from scipy.linalg import solve_triangular

from ..transformer._base_transformer import ColumnSelection, _BaseTransformer

# Above this condition number the CholeskyQR2 factor loses accuracy (it is exact to
# machine precision up to ~1e8); fall back to Householder QR there.
_CHOLESKY_QR_MAX_COND = 1e7
# Accuracy demanded of the Gram-matrix eigendecomposition before it is used instead of an
# SVD: relative error of each kept eigenvalue, and angle error of each kept eigenvector.
_GRAM_VALUE_TOL = 1e-12
_GRAM_VECTOR_TOL = 1e-10


class _NonFiniteInputError(ValueError):
    """The training matrix holds a NaN or an infinite value."""


def _flip_signs(vt: np.ndarray) -> np.ndarray:
    """Make the SVD deterministic: the largest-magnitude entry of each row of ``vt`` is positive.

    This is ``sklearn.utils.extmath.svd_flip(u, vt, u_based_decision=False)`` without ``u``.
    """
    rows = np.arange(vt.shape[0])
    signs = np.sign(vt[rows, np.argmax(np.abs(vt), axis=1)])
    signs[signs == 0] = 1.0
    return vt * signs[:, None]


def _cholesky_qr2_svd(A: np.ndarray, G: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Singular values and right singular vectors of a tall *A* by CholeskyQR2.

    ``A = Q R`` with ``R = R2 R1``: ``R1 = chol(A^T A)``, ``Q1 = A R1^{-1}``,
    ``R2 = chol(Q1^T Q1)``. The SVD of the small ``p x p`` factor ``R`` gives the
    singular values and right singular vectors of *A* to machine precision while
    ``cond(A)`` stays below ~1e8 (Yamamoto et al., 2015). Everything that touches
    the ``n x p`` matrix is a BLAS-3 product, unlike the LAPACK SVD, which also
    builds the ``n x p`` left singular vectors nobody uses.

    Returns ``None`` when *A* is too ill-conditioned (or rank-deficient) for it.
    """
    try:
        R1 = np.linalg.cholesky(G).T
        Q1 = solve_triangular(R1, A.T, trans="T", check_finite=False).T
        R2 = np.linalg.cholesky(Q1.T @ Q1).T
    except np.linalg.LinAlgError:
        return None
    _, S, Vt = np.linalg.svd(R2 @ R1)
    if not (S[-1] > 0 and S[0] / S[-1] < _CHOLESKY_QR_MAX_COND):
        return None
    return S, Vt


def _gram_is_accurate(lam: np.ndarray, k: int) -> bool:
    """Whether the top *k* eigenpairs of a computed Gram matrix are accurate enough.

    Forming ``G = A^T A`` and diagonalising it perturbs every eigenvalue by about
    ``p * eps * lam_max``. Eigenvalue ``i`` is then accurate to that over ``lam_i``,
    and its eigenvector to that over the gap to its neighbours. Well separated
    leading components, the usual case, pass; small or clustered ones go to an SVD.
    """
    err = lam.size * np.finfo(np.float64).eps * lam[0]
    if k == 0 or err == 0.0:
        return True
    gaps = np.abs(np.diff(lam))
    left = np.concatenate(([np.inf], gaps))[:k]
    right = np.concatenate((gaps, [np.inf]))[:k]
    return bool(
        np.all(err <= _GRAM_VALUE_TOL * lam[:k])
        and np.all(err <= _GRAM_VECTOR_TOL * np.minimum(left, right))
    )


def _right_singular(
    A: np.ndarray, n_kept: Callable[[np.ndarray], int]
) -> tuple[np.ndarray, np.ndarray]:
    """All singular values ``S`` and right singular vectors ``Vt`` of *A*, signs flipped.

    *A* is a C-contiguous float64 matrix (its Gram product is several times
    faster in that layout); ``n_kept(S)`` is how many leading components the
    caller keeps. A tall *A* is solved, in order of cost, by:

    1. the eigendecomposition of ``A^T A``, when :func:`_gram_is_accurate` says
       the kept components are exact to ~1e-12 (one pass over *A*);
    2. CholeskyQR2 (three BLAS-3 passes), exact while ``cond(A) < 1e7``;
    3. Householder QR without ``Q``, then the SVD of ``R``.

    A wide *A* gets a plain SVD. All three agree with ``np.linalg.svd`` to the
    accuracy above, without building the ``n x p`` left singular vectors.

    Raises
    ------
    _NonFiniteInputError
        If *A* holds a NaN or an infinite value.
    """
    n, p = A.shape
    if n >= p:
        G = A.T @ A
        if np.isfinite(G).all():
            lam, V = np.linalg.eigh(G)
            lam, V = np.clip(lam[::-1], 0.0, None), V[:, ::-1]
            S = np.sqrt(lam)
            if _gram_is_accurate(lam, n_kept(S)):
                return S, _flip_signs(np.ascontiguousarray(V.T))
            result = _cholesky_qr2_svd(A, G)
            if result is not None:
                S, Vt = result
                return S, _flip_signs(Vt)
        elif not np.isfinite(A).all():
            raise _NonFiniteInputError
        # Ill-conditioned or overflowing: QR without Q, then the SVD of R.
        A = np.linalg.qr(A, mode="r")
    elif not np.isfinite(A).all():
        raise _NonFiniteInputError
    _, S, Vt = np.linalg.svd(A, full_matrices=False)
    return S, _flip_signs(Vt)


class _BaseDecomposition(_BaseTransformer):
    """Base class for projections ``Z = (X - mean_) @ components_.T`` onto new columns.

    Subclasses implement ``_fit_frame`` (learn the projection from the
    selected columns) and ``_projection`` (return the weights ``W`` and bias ``b``
    so that ``Z = X @ W + b``). The same ``W`` and ``b`` drive ``transform``
    and the ONNX export (a ``MatMul`` followed by an ``Add``).
    """

    subset: ColumnSelection | None = None
    prefix: str = "component"
    drop_columns: bool = True

    _components: Any = PrivateAttr(default=None)
    _explained_variance: Any = PrivateAttr(default=None)
    _explained_variance_ratio: Any = PrivateAttr(default=None)
    _singular_values: Any = PrivateAttr(default=None)
    _column_mapping: dict[str, list[str]] = PrivateAttr(default_factory=dict)

    @property
    def components_(self) -> np.ndarray | None:
        """Principal axes, shape ``(n_components_, n_features)``."""
        return self._components

    @property
    def explained_variance_(self) -> np.ndarray | None:
        """Variance explained by each component."""
        return self._explained_variance

    @property
    def explained_variance_ratio_(self) -> np.ndarray | None:
        """Fraction of the total variance explained by each component."""
        return self._explained_variance_ratio

    @property
    def singular_values_(self) -> np.ndarray | None:
        """Singular values of the (centred, for PCA) training matrix for each component."""
        return self._singular_values

    @property
    def n_components_(self) -> int | None:
        """Number of components kept."""
        return None if self._components is None else int(self._components.shape[0])

    @property
    def feature_names_out_(self) -> list[str]:
        """Names of the generated component columns."""
        return [name for names in self._column_mapping.values() for name in names]

    def _fit_frame(self, frame: pl.DataFrame) -> None:  # pragma: no cover - abstract
        """Learn the projection from *frame*, the selected numeric columns."""
        raise NotImplementedError

    def _projection(self) -> tuple[np.ndarray, np.ndarray]:  # pragma: no cover - abstract
        raise NotImplementedError

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> _BaseDecomposition:
        """Learn the projection from the numeric columns of *X*.

        Parameters
        ----------
        X : pl.DataFrame
            Training DataFrame.
        y : pl.Series or None, default=None
            Ignored; present for sklearn compatibility.

        Returns
        -------
        _BaseDecomposition
            The fitted transformer instance.

        Raises
        ------
        ValueError
            If no numeric column is selected or the selected columns hold
            null, NaN or infinite values.
        """
        if self._subset is None:
            self._subset = [col for col, dt in X.schema.items() if dt.is_numeric()]
        if not self._subset:
            raise ValueError(f"{type(self).__name__}: no numeric column to decompose.")
        try:
            self._fit_frame(X.select(self._subset))
        except _NonFiniteInputError:
            raise ValueError(
                f"{type(self).__name__}: input contains null, NaN or infinite values; "
                "impute them before fitting."
            ) from None

        names = [f"{self.prefix}__{i}" for i in range(self._components.shape[0])]
        self._column_mapping = {self._subset[0]: names, **{c: [] for c in self._subset[1:]}}
        self._output_dtypes = dict.fromkeys(names, pl.Float64)
        return self

    def _project(self, A: np.ndarray, W: np.ndarray, b: np.ndarray) -> list[pl.Series]:
        """Return one Float64 Series per component of ``A @ W + b``.

        The product is formed transposed, ``W^T A^T``, so each component is a
        contiguous row: polars wraps it without a strided copy. A NaN (a null
        in the input) in any selected column gives a null component.
        """
        A = A.astype(np.float64, copy=False)
        ZT = W.T @ A.T
        ZT += b[:, None]
        return [
            pl.Series(name, ZT[i], dtype=pl.Float64, nan_to_null=True)
            for i, name in enumerate(self.feature_names_out_)
        ]

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Append the component columns to *X*.

        Rows with a missing value in any selected column get ``null`` components.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame.

        Returns
        -------
        pl.DataFrame
            DataFrame with the component columns appended (and the selected
            columns dropped when ``drop_columns=True``).
        """
        W, b = self._projection()
        names = self.feature_names_out_
        packed = f"__{self.prefix}__components"

        def project(batch: pl.Series) -> pl.Series:
            A = batch.struct.unnest().to_numpy()
            return pl.DataFrame(self._project(A, W, b)).to_struct(packed)

        # One elementwise BLAS product per batch (streaming-safe, and run on
        # parallel chunks) instead of n_features x n_components horizontal sums.
        # Eager input goes through the same plan: it is ~3x faster than a single
        # full-frame product.
        lazy = isinstance(X, pl.LazyFrame)
        out = (
            X.lazy()
            .with_columns(
                pl.struct(self._subset)
                .map_batches(
                    project,
                    return_dtype=pl.Struct(dict.fromkeys(names, pl.Float64)),
                    is_elementwise=True,
                )
                .alias(packed)
            )
            .unnest(packed)
        )
        if self.drop_columns:
            out = out.drop(self._subset)
        return cast(pl.DataFrame, out if lazy else out.collect())
