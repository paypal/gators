# SPDX-License-Identifier: Apache-2.0
"""Shared base of the encoders that write several columns per category from a code table."""

from abc import abstractmethod
from typing import Any, ClassVar

import polars as pl
from pydantic import PrivateAttr

from ._base_encoder import InverseTables, _BaseEncoder


def _digit_codes(n: int, base: int) -> list[tuple[float, ...]]:
    """Return the base-``base`` digits (least significant first) of ``0 .. n-1``.

    The number of digits is the smallest ``d >= 1`` with ``base ** d >= n``.
    """
    width = 1
    while base**width < n:
        width += 1
    return [tuple(float(i // base**d % base) for d in range(width)) for i in range(n)]


class _TableEncoder(_BaseEncoder):
    """Base of encoders mapping each category of a column to a row of a code table.

    The levels of a column are its categories (meeting ``min_count``) in order of first
    appearance; ``_codes(k)`` gives the code row of each of the ``k`` levels, one value
    per output column. ``mapping_`` is keyed by output column, as for ``BinaryEncoder``.
    The encoded columns are always new columns (``inplace`` is ignored) and the
    originals are dropped when ``drop_columns=True``.
    """

    _levels: dict[str, list[Any]] = PrivateAttr(default_factory=dict)
    # A null counts as a level under every ``handle_missing`` (BinaryEncoder's behaviour);
    # otherwise it does only under ``handle_missing="category"``.
    _null_level_always: ClassVar[bool] = False

    @abstractmethod
    def _codes(self, n_levels: int) -> list[tuple[float, ...]]:
        """Return the code row of each of ``n_levels`` levels."""

    @abstractmethod
    def _suffix(self) -> str:
        """Return the suffix of the output columns, e.g. ``"binary_enc"``."""

    def _given_levels(self, col: str) -> list[Any] | None:
        """Return user-given levels of ``col``, or None to learn them in ``fit``."""
        return None

    def _learn_levels(self, X: pl.DataFrame, col: str, threshold: float) -> list[Any]:
        """Return the categories of ``col`` meeting ``threshold``, in order of first appearance."""
        counts = X.group_by(col, maintain_order=True).len()
        levels = counts.filter(pl.col("len") >= threshold)[col].to_list()
        if not (self._null_level_always or self.handle_missing == "category"):
            levels = [level for level in levels if level is not None]
        return levels

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> "_TableEncoder":
        """Fit the transformer by computing the code of every category.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame with categorical columns.
        y : pl.Series, default=None
            Target series (not used, present for sklearn compatibility).

        Returns
        -------
        self
            The fitted transformer instance.
        """
        if not self._subset:
            self._subset = [
                col for col, dtype in X.schema.items() if dtype.base_type() in self._CAT_DTYPES
            ]
        threshold = self.min_count if self.min_count >= 1 else self.min_count * len(X)
        self._levels = {}
        self.mapping_ = {}
        self._column_mapping = {}
        for col in self._subset:
            given = self._given_levels(col)
            levels = list(given) if given is not None else self._learn_levels(X, col, threshold)
            if not levels:
                continue
            codes = self._codes(len(levels))
            width = len(codes[0])
            names = [f"{col}__{self._suffix()}_{i}" for i in range(width)]
            self._levels[col] = levels
            self._column_mapping[col] = names
            for i, name in enumerate(names):
                self.mapping_[name] = {
                    level: code[i] for level, code in zip(levels, codes, strict=True)
                }
        self._declare_output_dtypes(
            [new for names in self._column_mapping.values() for new in names]
        )
        return self

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Encode the categorical columns, one output column per code position.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame with categorical columns.

        Returns
        -------
        pl.DataFrame
            DataFrame with the encoded columns.

        Raises
        ------
        ValueError
            If ``handle_unknown="error"`` and ``X`` has unknown categories, or
            ``handle_missing="error"`` and ``X`` has nulls in an encoded column.
        """
        if self._subset is None:
            return X  # pragma: no cover
        self._validate(X, self._levels)
        X = X.with_columns(
            [
                self._encode_expr(col, self.mapping_[name]).alias(name)
                for col in self._subset
                for name in self._column_mapping.get(col, [])
            ]
        )
        if self.drop_columns and self._subset:
            X = X.drop(self._subset)
        return X

    def _inverse_tables(self) -> InverseTables:
        """Return the output columns and the code row of every level of each column."""
        keep_null = self.handle_missing == "category"
        return {
            col: (
                self._column_mapping[col],
                {
                    level: tuple(self.mapping_[name][level] for name in self._column_mapping[col])
                    for level in levels
                    if level is not None or keep_null
                },
            )
            for col, levels in self._levels.items()
        }
