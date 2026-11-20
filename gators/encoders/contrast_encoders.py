# SPDX-License-Identifier: Apache-2.0
"""Contrast-coding encoders: sum, Helmert, backward difference and polynomial.

Each encoder maps the ``k`` levels of a column to the rows of a ``k x (k - 1)``
contrast matrix, the coding of ``category_encoders`` (which takes the matrices from
patsy) without the intercept column: one output column ``{col}__{name}_enc_{j}`` per
matrix column. Levels are the categories in order of first appearance, or the order
given in ``column_categories``; the order matters for the Helmert, backward
difference and polynomial codings.
"""

import re
import textwrap
from abc import abstractmethod
from typing import Any

import numpy as np
from pydantic import PositiveFloat, PositiveInt

from ._table_encoder import _TableEncoder

_PARAMETERS = """
    Parameters
    ----------
    subset : list[str], polars selector or None, default=None
        Columns to encode. If None, all string, categorical and enum columns (or the
        columns of ``column_categories`` when given).
    column_categories : dict[str, list] or None, default=None
        Levels of each column, in order. Columns not listed learn their levels from
        ``fit`` in order of first appearance, keeping those meeting ``min_count``.
    min_count : int | float, default=1
        Minimum count (>= 1) or frequency (< 1) of a learned level; rarer categories
        are handled as unknown.
    drop_columns : bool, default=True
        Whether to drop the original columns after encoding. The encoded columns are
        always new columns (``inplace`` is ignored).
    handle_unknown : {"value", "error", "null"}, default="value"
        Unknown categories are encoded as a row of ``unknown_value`` (0 by default,
        as in ``category_encoders``), raise, or get nulls.
    unknown_value, handle_missing, missing_value
        See :class:`~gators.encoders._base_encoder._BaseEncoder`. A null is a level
        only under ``handle_missing="category"``.
    dtype : str, default="float64"
        Output dtype; contrast values are fractional for most codings, so keep a
        float type.
"""


class _ContrastEncoder(_TableEncoder):
    """Base of the contrast-coding encoders: subclasses give the contrast matrix."""

    column_categories: dict[str, list[Any]] | None = None
    min_count: PositiveInt | PositiveFloat = 1

    @abstractmethod
    def _contrast(self, n_levels: int) -> np.ndarray:
        """Return the ``n_levels x (n_levels - 1)`` contrast matrix."""

    def _codes(self, n_levels: int) -> list[tuple[float, ...]]:
        matrix = self._contrast(n_levels).reshape(n_levels, max(n_levels - 1, 0))
        return [tuple(float(v) for v in row) for row in matrix]

    def _given_levels(self, col: str) -> list[Any] | None:
        return (self.column_categories or {}).get(col)

    def fit(self, X: Any, y: Any = None) -> "_ContrastEncoder":
        """Fit the encoder by assigning a contrast-matrix row to every level.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame with categorical columns.
        y : pl.Series, default=None
            Not used, present for sklearn compatibility.

        Returns
        -------
        self
            The fitted encoder.
        """
        given = self.column_categories or {}
        if not self._subset and given:
            self._subset = list(given)
        extra = [col for col in given if col not in (self._subset or given)]
        if extra:
            raise ValueError(f"column_categories has columns {extra} that are not in subset.")
        return super().fit(X, y)


class SumEncoder(_ContrastEncoder):
    """Sum (deviation) coding: each level but the last against the grand mean.

    Level ``i < k - 1`` is the unit vector ``e_i``; the last level is all ``-1``.
    Matches ``category_encoders.SumEncoder`` (patsy ``Sum``) without the intercept.
    {parameters}
    Examples
    --------
    >>> import polars as pl
    >>> from gators.encoders import SumEncoder
    >>> X = pl.DataFrame({{"A": ["a", "b", "c", "a"]}})
    >>> SumEncoder().fit(X).transform(X).rows()
    [(1.0, 0.0), (0.0, 1.0), (-1.0, -1.0), (1.0, 0.0)]
    """

    def _suffix(self) -> str:
        return "sum_enc"

    def _contrast(self, n_levels: int) -> np.ndarray:
        matrix = np.eye(n_levels)[:, :-1]
        matrix[-1, :] = -1.0
        return matrix


class HelmertEncoder(_ContrastEncoder):
    """Helmert coding: each level against the mean of the previous levels.

    Column ``j`` is ``-1`` for levels ``0 .. j``, ``j + 1`` for level ``j + 1`` and 0
    after. Matches ``category_encoders.HelmertEncoder`` (patsy ``Helmert``) without
    the intercept.
    {parameters}
    Examples
    --------
    >>> import polars as pl
    >>> from gators.encoders import HelmertEncoder
    >>> X = pl.DataFrame({{"A": ["a", "b", "c"]}})
    >>> HelmertEncoder().fit(X).transform(X).rows()
    [(-1.0, -1.0), (1.0, -1.0), (0.0, 2.0)]
    """

    def _suffix(self) -> str:
        return "helmert_enc"

    def _contrast(self, n_levels: int) -> np.ndarray:
        matrix = np.zeros((n_levels, n_levels - 1))
        for j in range(n_levels - 1):
            matrix[: j + 1, j] = -1.0
            matrix[j + 1, j] = j + 1.0
        return matrix


class BackwardDifferenceEncoder(_ContrastEncoder):
    """Backward difference coding: each level against the previous one.

    Column ``j`` is ``-(k - 1 - j) / k`` for levels ``0 .. j`` and ``(j + 1) / k``
    after. Matches ``category_encoders.BackwardDifferenceEncoder`` (patsy ``Diff``)
    without the intercept.
    {parameters}
    Examples
    --------
    >>> import polars as pl
    >>> from gators.encoders import BackwardDifferenceEncoder
    >>> X = pl.DataFrame({{"A": ["a", "b", "c"]}})
    >>> [tuple(round(v, 4) for v in row)
    ...  for row in BackwardDifferenceEncoder().fit(X).transform(X).rows()]
    [(-0.6667, -0.3333), (0.3333, -0.3333), (0.3333, 0.6667)]
    """

    def _suffix(self) -> str:
        return "backward_diff_enc"

    def _contrast(self, n_levels: int) -> np.ndarray:
        matrix = np.zeros((n_levels, n_levels - 1))
        for j in range(n_levels - 1):
            matrix[: j + 1, j] = -(n_levels - 1 - j) / n_levels
            matrix[j + 1 :, j] = (j + 1) / n_levels
        return matrix


class PolynomialEncoder(_ContrastEncoder):
    """Orthogonal polynomial coding: linear, quadratic, cubic, ... trends over the levels.

    The levels are taken as equally spaced; column ``j`` is the orthonormal polynomial
    of degree ``j + 1`` (R's ``contr.poly``). Matches
    ``category_encoders.PolynomialEncoder`` (patsy ``Poly``) without the intercept. Give
    the level order in ``column_categories`` for a meaningful trend.
    {parameters}
    Examples
    --------
    >>> import polars as pl
    >>> from gators.encoders import PolynomialEncoder
    >>> X = pl.DataFrame({{"A": ["low", "mid", "high"]}})
    >>> [tuple(round(v, 4) for v in row)
    ...  for row in PolynomialEncoder().fit(X).transform(X).rows()]
    [(-0.7071, 0.4082), (0.0, -0.8165), (0.7071, 0.4082)]
    """

    def _suffix(self) -> str:
        return "poly_enc"

    def _contrast(self, n_levels: int) -> np.ndarray:
        scores = np.arange(n_levels, dtype=float)
        scores -= scores.mean()
        raw = scores.reshape(-1, 1) ** np.arange(n_levels).reshape(1, -1)
        q, r = np.linalg.qr(raw)
        q = q * np.sign(np.diag(r))
        q = q / np.sqrt((q**2).sum(axis=0))
        q[np.abs(q) < 1e-12] = 0.0  # exact zeros (no -0.0 or rounding noise)
        return q[:, 1:]


def _fill_parameters(doc: str) -> str:
    """Insert the shared Parameters section at ``{parameters}``, indented like that line.

    Python 3.13+ strips docstring indentation at compile time and older versions keep
    it, so the section is re-indented to the placeholder's own indentation.
    """
    match = re.search(r"^([ \t]*)\{parameters\}", doc, flags=re.M)
    indent = match.group(1) if match else ""
    section = textwrap.indent(textwrap.dedent(_PARAMETERS).strip("\n"), indent).lstrip()
    # A blank line before the section header, as numpydoc requires.
    return doc.format(parameters="\n" + indent + section + "\n")


for _cls in (SumEncoder, HelmertEncoder, BackwardDifferenceEncoder, PolynomialEncoder):
    _cls.__doc__ = _fill_parameters(_cls.__doc__ or "")
