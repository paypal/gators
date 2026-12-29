# SPDX-License-Identifier: Apache-2.0
"""Principal component analysis."""

from __future__ import annotations

from typing import Annotated, Any

import numpy as np
import polars as pl
from pydantic import Field, PositiveInt, PrivateAttr

from ._base_decomposition import _BaseDecomposition, _right_singular


def _variance_ratio(S: np.ndarray) -> np.ndarray:
    """Fraction of the total variance carried by each singular value."""
    variance = S**2
    total = variance.sum()
    return variance / total if total > 0 else np.zeros_like(variance)


class PCA(_BaseDecomposition):
    """Project numeric columns onto their principal components.

    The data are centred and decomposed exactly, matching
    ``sklearn.decomposition.PCA(svd_solver='full')`` to machine precision. Tall
    data use a CholeskyQR2 factorisation (BLAS-3 products and a small
    ``n_features x n_features`` SVD), with a Householder QR fallback for
    ill-conditioned inputs, which is many times faster than a full SVD.
    Component ``i`` is appended as column ``'{prefix}__{i}'``:

    .. math::

        Z = (X - \\bar{X})\\, V_k^\\top

    where the rows of :math:`V_k` are the first *k* principal axes. Signs follow
    scikit-learn's convention (the largest-magnitude weight of each axis is
    positive).

    Parameters
    ----------
    n_components : int, float or None, default=None
        Number of components to keep. An int keeps that many components; a
        float in ``(0, 1)`` keeps the smallest number of components whose
        cumulative explained-variance ratio exceeds it; ``None`` keeps
        ``min(n_samples, n_features)`` components.
    whiten : bool, default=False
        Divide each component by the square root of its explained variance,
        so the outputs have unit variance.
    subset : list[str], polars selector or None, default=None
        Numeric columns to decompose. When ``None``, every numeric column is
        used.
    prefix : str, default='pca'
        Prefix of the generated column names.
    drop_columns : bool, default=True
        Drop the decomposed columns after appending the components.

    Attributes
    ----------
    components_ : np.ndarray
        Principal axes, shape ``(n_components_, n_features)``.
    explained_variance_ : np.ndarray
        Variance explained by each component (``ddof=1``).
    explained_variance_ratio_ : np.ndarray
        Fraction of the total variance explained by each component.
    singular_values_ : np.ndarray
        Singular values of the centred training matrix for each component.
    mean_ : np.ndarray
        Per-column training mean.
    n_components_ : int
        Number of components kept.

    Examples
    --------
    >>> import polars as pl
    >>> from gators.decomposition import PCA
    >>> X = pl.DataFrame({
    ...     "a": [2.5, 0.5, 2.2, 1.9, 3.1, 2.3],
    ...     "b": [2.4, 0.7, 2.9, 2.2, 3.0, 2.7],
    ...     "c": [1.0, 0.0, 1.0, 1.0, 2.0, 1.0],
    ... })
    >>> pca = PCA(n_components=2)
    >>> result = pca.fit_transform(X)
    >>> result.columns
    ['pca__0', 'pca__1']
    >>> round(float(pca.explained_variance_ratio_.sum()), 3)
    0.989
    """

    n_components: PositiveInt | Annotated[float, Field(gt=0.0, lt=1.0)] | None = None
    whiten: bool = False
    prefix: str = "pca"

    _mean: Any = PrivateAttr(default=None)

    @property
    def mean_(self) -> np.ndarray | None:
        """Per-column training mean."""
        return self._mean

    def _fit_frame(self, frame: pl.DataFrame) -> None:
        n_samples, n_features = frame.shape
        if n_samples < 2:
            raise ValueError("PCA needs at least 2 rows to estimate variances.")
        max_k = min(n_samples, n_features)
        if isinstance(self.n_components, int) and self.n_components > max_k:
            raise ValueError(
                f"n_components={self.n_components} must be <= min(n_samples, n_features)={max_k}."
            )
        # A null becomes NaN in A (polars' mean skips it) and is rejected by the solver.
        floats = frame.select(pl.all().cast(pl.Float64))
        mean = floats.mean().to_numpy()[0]
        A = floats.to_numpy(order="c")
        with np.errstate(invalid="ignore"):  # inf - inf -> NaN, rejected by the solver
            if A.flags.writeable:  # polars copied: centre in place (zero-copy is read-only)
                A -= mean
            else:
                A = A - mean

        def n_kept(S: np.ndarray) -> int:
            if self.n_components is None:
                return max_k
            if isinstance(self.n_components, int):
                return self.n_components
            ratio = _variance_ratio(S)
            return min(
                int(np.searchsorted(np.cumsum(ratio), self.n_components, side="right")) + 1, max_k
            )

        S, Vt = _right_singular(A, n_kept)
        S = S[:max_k]
        k = n_kept(S)
        self._mean = mean
        self._components = Vt[:k]
        self._explained_variance = S[:k] ** 2 / (n_samples - 1)
        self._explained_variance_ratio = _variance_ratio(S)[:k]
        self._singular_values = S[:k]

    def _projection(self) -> tuple[np.ndarray, np.ndarray]:
        W = self._components.T
        if self.whiten:
            scale = np.sqrt(self._explained_variance)
            W = W / np.where(scale > 0, scale, 1.0)
        return W, -self._mean @ W
