# SPDX-License-Identifier: Apache-2.0
from typing import ClassVar

import numpy as np
import polars as pl

from ._table_encoder import _digit_codes, _TableEncoder


class BinaryEncoder(_TableEncoder):
    """
    Encodes categorical values using binary representation.

    Each category is first encoded as an integer, then converted to binary,
    with each binary digit becoming a separate column. This is more compact
    than one-hot encoding for high cardinality features.

    Parameters
    ----------
    subset : list[str], default=None
        List of categorical columns to encode. If None, all string, boolean, and categorical columns are selected.
    min_count : int | float, default=1
        Minimum count threshold for encoding categories. If >= 1, treated as absolute count; if < 1, treated as frequency.
    inplace : bool, default=True
        If True, replace original columns with encoded values.
        If False, create new columns with suffix '__binary_enc_{bit_index}'.
    drop_columns : bool, default=True
        If inplace=False, whether to drop the original columns after encoding.
        Ignored when inplace=True.

    Examples
    --------
    Initialize and use `BinaryEncoder`.

    Example with `drop_columns=True` and `columns=None`:

    >>> import polars as pl
    >>> from gators.encoders import BinaryEncoder
    >>> X = pl.DataFrame({
    ...     "category": ["A", "B", "C", "D", "A", "B"],
    ...     "value": [1, 2, 3, 4, 5, 6]
    ... })
    >>> encoder = BinaryEncoder(min_count=1, inplace=False, drop_columns=True)
    >>> _ = encoder.fit(X)
    >>> transformed_X = encoder.transform(X)
    >>> print(transformed_X)
    shape: (6, 3)
    ┌───────┬────────────────────────┬────────────────────────┐
    │ value ┆ category__binary_enc_0 ┆ category__binary_enc_1 │
    │ ---   ┆ ---                    ┆ ---                    │
    │ i64   ┆ f64                    ┆ f64                    │
    ╞═══════╪════════════════════════╪════════════════════════╡
    │ 1     ┆ 0.0                    ┆ 0.0                    │
    │ 2     ┆ 1.0                    ┆ 0.0                    │
    │ 3     ┆ 0.0                    ┆ 1.0                    │
    │ 4     ┆ 1.0                    ┆ 1.0                    │
    │ 5     ┆ 0.0                    ┆ 0.0                    │
    │ 6     ┆ 1.0                    ┆ 0.0                    │
    └───────┴────────────────────────┴────────────────────────┘

    Example with `drop_columns=False`:

    >>> X = pl.DataFrame({
    ...     "category": ["A", "B", "C", "D", "A", "B"],
    ...     "value": [1, 2, 3, 4, 5, 6]
    ... })
    >>> encoder = BinaryEncoder(subset=["category"], inplace=False, drop_columns=False)
    >>> _ = encoder.fit(X)
    >>> transformed_X = encoder.transform(X)
    >>> print(transformed_X)
    shape: (6, 4)
    ┌──────────┬───────┬────────────────────────┬────────────────────────┐
    │ category ┆ value ┆ category__binary_enc_0 ┆ category__binary_enc_1 │
    │ ---      ┆ ---   ┆ ---                    ┆ ---                    │
    │ str      ┆ i64   ┆ f64                    ┆ f64                    │
    ╞══════════╪═══════╪════════════════════════╪════════════════════════╡
    │ A        ┆ 1     ┆ 0.0                    ┆ 0.0                    │
    │ B        ┆ 2     ┆ 1.0                    ┆ 0.0                    │
    │ C        ┆ 3     ┆ 0.0                    ┆ 1.0                    │
    │ D        ┆ 4     ┆ 1.0                    ┆ 1.0                    │
    │ A        ┆ 5     ┆ 0.0                    ┆ 0.0                    │
    │ B        ┆ 6     ┆ 1.0                    ┆ 0.0                    │
    └──────────┴───────┴────────────────────────┴────────────────────────┘
    """

    n_bits_: dict[str, int] = {}

    # Nulls always get bits, whatever handle_missing (unchanged behaviour).
    _null_level_always: ClassVar[bool] = True

    def _codes(self, n_levels: int) -> np.ndarray:
        return _digit_codes(n_levels, 2)

    def _suffix(self) -> str:
        return "binary_enc"

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> "BinaryEncoder":
        """Fit the transformer by computing binary encoding mappings.

        Categories are numbered from 0 in order of first appearance and each bit of the
        number (least significant first) becomes a column.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame with categorical columns.
        y : pl.Series, default=None
            Target series (not used, present for sklearn compatibility).

        Returns
        -------
        BinaryEncoder
            The fitted transformer instance.
        """
        super().fit(X, y)
        self.n_bits_ = {col: len(names) for col, names in self._column_mapping.items()}
        return self

    def inverse_transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Map the bit columns back to the original categories.

        See ``_BaseEncoder.inverse_transform``. The first category is encoded as all
        zeros, which is also the default encoding of unknown categories: with
        ``unknown_value`` left at 0, unknown rows invert to the first category. Use
        ``handle_unknown="null"`` or a non-binary ``unknown_value`` to invert them to null.

        Parameters
        ----------
        X : pl.DataFrame
            Output of ``transform``.

        Returns
        -------
        pl.DataFrame
            Frame with the bit columns mapped back to categories.
        """
        return super().inverse_transform(X)
