# SPDX-License-Identifier: Apache-2.0
from typing import Any

import polars as pl
from pydantic import Field, PositiveFloat, PositiveInt, PrivateAttr

from ..transformer._base_transformer import ColumnSelection, _BaseTransformer
from ..transformer._weights import weighted_rows
from ._base_encoder import COUNT, _category_counts, _count_threshold


class RareCategoryEncoder(_BaseTransformer):
    """
    Encodes rare categories.

    Parameters
    ----------
    subset : list[str], polars selector or None, default=None
        List of categorical columns to encode. If None, all string, boolean, and categorical columns are selected.
    default : str, default="__RARE__"
        Value to replace rare categories with.
    min_count : PositiveInt | PositiveFloat, default=2
        Minimum count threshold for categories. Categories below this threshold are replaced with `default`. If >= 1, treated as absolute count; if < 1, treated as frequency.
    inplace : bool, default=True
        If True, replace original columns with encoded values.
        If False, create new columns with suffix '__encode_rare'.
    drop_columns : bool, default=True
        If inplace=False, whether to drop the original columns after encoding.
        Ignored when inplace=True.

    Examples
    --------
    >>> import polars as pl
    >>> from gators.encoders import RareCategoryEncoder

    >>> # Sample data
    >>> X =pl.DataFrame({
    ...     'A': ['cat', 'dog', 'cat', 'dog', 'cat'],
    ...     'B': ['x', 'x', 'y', 'y', 'x'],
    ...     'target': [1, 0, 1, 1, 0]
    ... })

    >>> encoder = RareCategoryEncoder(inplace=False)
    >>> _ = encoder.fit(X)
    >>> transformed_X =encoder.transform(X)
    >>> print(transformed_X)
    shape: (5, 3)
    ┌────────┬────────────────┬────────────────┐
    │ target ┆ A__encode_rare ┆ B__encode_rare │
    │ ---    ┆ ---            ┆ ---            │
    │ i64    ┆ str            ┆ str            │
    ╞════════╪════════════════╪════════════════╡
    │ 1      ┆ cat            ┆ x              │
    │ 0      ┆ dog            ┆ x              │
    │ 1      ┆ cat            ┆ y              │
    │ 1      ┆ dog            ┆ y              │
    │ 0      ┆ cat            ┆ x              │
    └────────┴────────────────┴────────────────┘

    >>> encoder = RareCategoryEncoder(drop_columns=False, inplace=False)
    >>> _ = encoder.fit(X)
    >>> transformed_X =encoder.transform(X)
    >>> print(transformed_X)
    shape: (5, 5)
    ┌─────┬─────┬────────┬────────────────┬────────────────┐
    │ A   ┆ B   ┆ target ┆ A__encode_rare ┆ B__encode_rare │
    │ --- ┆ --- ┆ ---    ┆ ---            ┆ ---            │
    │ str ┆ str ┆ i64    ┆ str            ┆ str            │
    ╞═════╪═════╪════════╪════════════════╪════════════════╡
    │ cat ┆ x   ┆ 1      ┆ cat            ┆ x              │
    │ dog ┆ x   ┆ 0      ┆ dog            ┆ x              │
    │ cat ┆ y   ┆ 1      ┆ cat            ┆ y              │
    │ dog ┆ y   ┆ 1      ┆ dog            ┆ y              │
    │ cat ┆ x   ┆ 0      ┆ cat            ┆ x              │
    └─────┴─────┴────────┴────────────────┴────────────────┘

    >>> encoder = RareCategoryEncoder(subset=['A'], inplace=False)
    >>> _ = encoder.fit(X)
    >>> transformed_X =encoder.transform(X)
    >>> print(transformed_X)
    shape: (5, 3)
    ┌─────┬────────┬────────────────┐
    │ B   ┆ target ┆ A__encode_rare │
    │ --- ┆ ---    ┆ ---            │
    │ str ┆ i64    ┆ str            │
    ╞═════╪════════╪════════════════╡
    │ x   ┆ 1      ┆ cat            │
    │ x   ┆ 0      ┆ dog            │
    │ y   ┆ 1      ┆ cat            │
    │ y   ┆ 1      ┆ dog            │
    │ x   ┆ 0      ┆ cat            │
    └─────┴────────┴────────────────┘
    """

    subset: ColumnSelection | None = None
    mapping_: dict[str, dict[str, str]] = Field(default_factory=dict)
    default: str = "__RARE__"
    _column_mapping: dict[str, list[str]] = PrivateAttr(default_factory=dict)
    min_count: PositiveInt | PositiveFloat = 2
    drop_columns: bool = True
    inplace: bool = True
    _CAT_DTYPES = {pl.String, pl.Categorical, pl.Enum}

    def fit(
        self, X: pl.DataFrame, y: pl.Series | None = None, sample_weight: Any = None
    ) -> "RareCategoryEncoder":
        """Fit the transformer by identifying rare categories.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame with categorical columns.
        y : pl.Series, default=None
            Target series (not used, present for sklearn compatibility).
        sample_weight : array-like of float, default=None
            One non-negative weight per row; a row of weight 0 is ignored. If None, every
            row counts equally. A ``min_count`` of 1
            or more is then compared with the total weight of a category.

        Returns
        -------
        RareCategoryEncoder
            The fitted transformer instance.
        """
        weights = None
        if sample_weight is not None:
            X, y, weights = weighted_rows(X, y, sample_weight)
        if not self._subset:
            self._subset = [
                col
                for col, dtype in zip(X.columns, X.dtypes, strict=False)
                if dtype.base_type() in self._CAT_DTYPES
            ]

        self.mapping_ = {
            col: dict(zip(d[col].to_list(), d[COUNT].to_list(), strict=False))
            for col, d in zip(
                self._subset, _category_counts(X, self._subset, weights=weights), strict=True
            )
            if not d.is_empty()
        }

        n = float(weights.sum()) if weights is not None else len(X)
        min_threshold_count = _count_threshold(self.min_count, n)

        self.mapping_ = {
            col: {k: self.default for k, v in counts.items() if float(v) < min_threshold_count}
            for col, counts in self.mapping_.items()
        }

        if not self.inplace:
            self._column_mapping = {col: [f"{col}__encode_rare"] for col in self._subset}
            self._output_dtypes = {
                new: pl.String for names in self._column_mapping.values() for new in names
            }

        return self

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Transform the input DataFrame by replacing rare categories with the default value.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame with categorical columns.

        Returns
        -------
        pl.DataFrame
            DataFrame with rare categories replaced.
        """
        if self.inplace:
            transformations = [
                pl.col(col).replace(mapping) for col, mapping in self.mapping_.items()
            ]
            return X.with_columns(transformations)

        transformations = [
            pl.col(col).replace(mapping).alias(self._column_mapping[col][0])
            for col, mapping in self.mapping_.items()
        ]
        X = X.with_columns(transformations)
        if self.drop_columns and self._subset:
            X = X.drop(self._subset)
        return X
