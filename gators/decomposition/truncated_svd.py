# SPDX-License-Identifier: Apache-2.0
"""Truncated singular value decomposition."""

from __future__ import annotations

import numpy as np
from pydantic import PositiveInt

from ._base_decomposition import _BaseDecomposition, _svd_flip


class TruncatedSVD(_BaseDecomposition):
    """Project numeric columns onto their top right singular vectors (no centring).

    Unlike :class:`~gators.decomposition.PCA`, the data are not centred, as in
    ``sklearn.decomposition.TruncatedSVD`` (latent semantic analysis on
    TF-IDF or count features). The decomposition is an exact NumPy SVD, so it
    matches scikit-learn's ``algorithm='arpack'`` up to the sign of each
    component. Component ``i`` is appended as column ``'{prefix}__{i}'``:

    .. math::

        Z = X\\, V_k^\\top

    Parameters
    ----------
    n_components : int, default=2
        Number of components to keep; at most ``min(n_samples, n_features)``.
    subset : list[str], polars selector or None, default=None
        Numeric columns to decompose. When ``None``, every numeric column is
        used.
    prefix : str, default='svd'
        Prefix of the generated column names.
    drop_columns : bool, default=True
        Drop the decomposed columns after appending the components.

    Attributes
    ----------
    components_ : np.ndarray
        Right singular vectors, shape ``(n_components_, n_features)``.
    explained_variance_ : np.ndarray
        Variance of each component on the training data (``ddof=0``).
    explained_variance_ratio_ : np.ndarray
        ``explained_variance_`` divided by the total variance of the inputs.
    singular_values_ : np.ndarray
        Singular values of the training matrix for each component.
    n_components_ : int
        Number of components kept.

    Examples
    --------
    >>> import polars as pl
    >>> from gators.decomposition import TruncatedSVD
    >>> X = pl.DataFrame({
    ...     "a": [1.0, 0.0, 2.0, 0.0],
    ...     "b": [0.0, 1.0, 0.0, 3.0],
    ...     "c": [1.0, 1.0, 0.0, 1.0],
    ... })
    >>> svd = TruncatedSVD(n_components=2)
    >>> svd.fit_transform(X).columns
    ['svd__0', 'svd__1']
    """

    n_components: PositiveInt = 2
    prefix: str = "svd"

    def _fit_matrix(self, A: np.ndarray) -> None:
        max_k = min(A.shape)
        if self.n_components > max_k:
            raise ValueError(
                f"n_components={self.n_components} must be <= min(n_samples, n_features)={max_k}."
            )
        k = self.n_components
        U, S, Vt = np.linalg.svd(A, full_matrices=False)
        U, Vt = _svd_flip(U, Vt)
        projected = U[:, :k] * S[:k]
        explained_variance = projected.var(axis=0)
        total = A.var(axis=0).sum()
        self._components = Vt[:k]
        self._explained_variance = explained_variance
        self._explained_variance_ratio = (
            explained_variance / total if total > 0 else np.zeros_like(explained_variance)
        )
        self._singular_values = S[:k]

    def _projection(self) -> tuple[np.ndarray, np.ndarray]:
        return self._components.T, np.zeros(self._components.shape[0])
