# SPDX-License-Identifier: Apache-2.0
"""Shared base class for linear decomposition transformers (PCA, truncated SVD)."""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
from pydantic import PrivateAttr

from ..transformer._base_transformer import ColumnSelection, _BaseTransformer


def _svd_flip(u: np.ndarray, vt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Make the SVD deterministic: the largest-magnitude entry of each row of ``vt`` is positive.

    This is ``sklearn.utils.extmath.svd_flip(u, vt, u_based_decision=False)``.
    """
    rows = np.arange(vt.shape[0])
    signs = np.sign(vt[rows, np.argmax(np.abs(vt), axis=1)])
    signs[signs == 0] = 1.0
    return u * signs, vt * signs[:, None]


class _BaseDecomposition(_BaseTransformer):
    """Base class for projections ``Z = (X - mean_) @ components_.T`` onto new columns.

    Subclasses implement ``_fit_matrix`` (learn the projection from a dense
    float matrix) and ``_projection`` (return the weights ``W`` and bias ``b``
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

    def _fit_matrix(self, A: np.ndarray) -> None:  # pragma: no cover - abstract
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
        A = X.select(self._subset).to_numpy().astype(np.float64)
        if not np.isfinite(A).all():
            raise ValueError(
                f"{type(self).__name__}: input contains null, NaN or infinite values; "
                "impute them before fitting."
            )
        self._fit_matrix(A)

        names = [f"{self.prefix}__{i}" for i in range(self._components.shape[0])]
        self._column_mapping = {self._subset[0]: names, **{c: [] for c in self._subset[1:]}}
        self._output_dtypes = dict.fromkeys(names, pl.Float64)
        return self

    def _projection_exprs(self, W: np.ndarray, b: np.ndarray) -> list[pl.Expr]:
        """Return one expression per component: ``sum_j W[j, i] * x_j + b[i]``.

        Used on a LazyFrame, where the selected columns cannot be read into numpy.
        A null or NaN in any selected column gives a null component, as in the eager path.
        """
        cols = [pl.col(c).cast(pl.Float64) for c in self._subset]
        any_null = pl.any_horizontal([c.is_null() for c in cols])
        exprs = []
        for i, name in enumerate(self.feature_names_out_):
            z = pl.sum_horizontal([c * float(W[j, i]) for j, c in enumerate(cols)]) + float(b[i])
            exprs.append(pl.when(any_null).then(None).otherwise(z.fill_nan(None)).alias(name))
        return exprs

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
        if isinstance(X, pl.LazyFrame):
            X = X.with_columns(self._projection_exprs(W, b))
        else:
            Z = X.select(self._subset).to_numpy().astype(np.float64) @ W + b
            X = X.with_columns(
                [
                    pl.Series(name, Z[:, i], dtype=pl.Float64, nan_to_null=True)
                    for i, name in enumerate(self.feature_names_out_)
                ]
            )
        if self.drop_columns:
            X = X.drop(self._subset)
        return X
