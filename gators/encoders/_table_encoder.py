# SPDX-License-Identifier: Apache-2.0
"""Shared base of the encoders that write several columns per category from a code table."""

from abc import abstractmethod
from typing import Any, ClassVar

import numpy as np
import polars as pl
from pydantic import PrivateAttr

from ._base_encoder import COUNT, OUTPUT_DTYPES, InverseTables, _BaseEncoder, _category_counts


def _digit_codes(n: int, base: int) -> np.ndarray:
    """Return the base-``base`` digits (least significant first) of ``0 .. n-1``.

    The number of digits is the smallest ``d >= 1`` with ``base ** d >= n``; the result
    is an ``n x d`` float array.
    """
    width = 1
    while base**width < n:
        width += 1
    return (np.arange(n)[:, None] // base ** np.arange(width) % base).astype(np.float64)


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
    def _codes(self, n_levels: int) -> np.ndarray:
        """Return the ``n_levels x width`` float array of the code row of every level."""

    @abstractmethod
    def _suffix(self) -> str:
        """Return the suffix of the output columns, e.g. ``"binary_enc"``."""

    def _given_levels(self, col: str) -> list[Any] | None:
        """Return user-given levels of ``col``, or None to learn them in ``fit``."""
        return None

    def _learn_levels(self, X: pl.DataFrame, cols: list[str], threshold: float) -> list[list[Any]]:
        """Return the categories of each column meeting ``threshold``, in order of first appearance."""
        keep_null = self._null_level_always or self.handle_missing == "category"
        return [
            [
                level
                for level in d.filter(pl.col(COUNT) >= threshold)[col].to_list()
                if level is not None or keep_null
            ]
            for col, d in zip(cols, _category_counts(X, cols, maintain_order=True), strict=True)
        ]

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
        given = {col: self._given_levels(col) for col in self._subset}
        to_learn = [col for col in self._subset if given[col] is None]
        learned = dict(zip(to_learn, self._learn_levels(X, to_learn, threshold), strict=True))
        for col in self._subset:
            given_levels = given[col]
            levels = list(given_levels) if given_levels is not None else learned[col]
            if not levels:
                continue
            codes = self._codes(len(levels))
            names = [f"{col}__{self._suffix()}_{i}" for i in range(codes.shape[1])]
            self._levels[col] = levels
            self._column_mapping[col] = names
            for i, name in enumerate(names):
                self.mapping_[name] = dict(zip(levels, codes[:, i].tolist(), strict=True))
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
        dtype = OUTPUT_DTYPES[self.dtype]
        unknown = pl.lit(self._unknown_fill(), dtype=pl.Float64)
        null_is_missing = self.handle_missing in ("value", "null")
        missing = pl.lit(self._missing_fill(), dtype=pl.Float64)
        index_exprs, exprs, index_names = [], [], []
        for col in self._subset:
            names = self._column_mapping.get(col, [])
            if not names:
                continue
            levels = self._levels[col]
            # One lookup per column gives each row's level position (a temporary column);
            # every output column then gathers its code from a small per-level Series.
            index_name = f"__{col}__level__"
            index_names.append(index_name)
            index_exprs.append(
                pl.col(col)
                .replace_strict(
                    pl.Series(levels, strict=False),
                    pl.Series(range(len(levels)), dtype=pl.UInt32),
                    default=None,
                    return_dtype=pl.UInt32,
                )
                .alias(index_name)
            )
            for name in names:
                mapping = self.mapping_[name]
                # fit() writes each mapping in level order; look keys up only if that changed.
                values = (
                    mapping.values()
                    if list(mapping) == levels
                    else [mapping.get(level) for level in levels]
                )
                codes = pl.Series(list(values), dtype=pl.Float64, strict=False)
                value = pl.lit(codes).gather(pl.col(index_name)).fill_null(unknown)
                if null_is_missing:
                    value = pl.when(pl.col(col).is_null()).then(missing).otherwise(value)
                exprs.append(value.cast(dtype).alias(name))
        dropped = index_names + (list(self._subset) if self.drop_columns else [])
        out = X.lazy().with_columns(index_exprs).with_columns(exprs).drop(dropped)
        return out.collect() if isinstance(X, pl.DataFrame) else out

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
