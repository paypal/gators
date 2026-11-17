# SPDX-License-Identifier: Apache-2.0
import math

import polars as pl

from ._base_encoder import InverseTables, _BaseEncoder


class BinaryEncoder(_BaseEncoder):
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
    │ 1     ┆ 1.0                    ┆ 1.0                    │
    │ 2     ┆ 1.0                    ┆ 0.0                    │
    │ 3     ┆ 0.0                    ┆ 0.0                    │
    │ 4     ┆ 0.0                    ┆ 1.0                    │
    │ 5     ┆ 1.0                    ┆ 1.0                    │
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

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> "BinaryEncoder":
        """Fit the transformer by computing binary encoding mappings.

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
        if not self._subset:
            self._subset = [
                col
                for col, dtype in zip(X.columns, X.dtypes, strict=False)
                if dtype.base_type() in self._CAT_DTYPES
            ]

        min_threshold_count = self.min_count if self.min_count >= 1 else self.min_count * len(X)

        self.n_bits_ = {}
        self.mapping_ = {}

        for col in self._subset:
            # Get unique categories that meet min_count threshold
            value_counts = X[col].value_counts()
            if value_counts.is_empty():
                continue

            valid_categories = [
                cat
                for cat, count in zip(
                    value_counts[col].to_list(), value_counts["count"].to_list(), strict=False
                )
                if count >= min_threshold_count
            ]

            if not valid_categories:
                continue

            # Calculate number of bits needed
            n_categories = len(valid_categories)
            n_bits = math.ceil(math.log2(n_categories)) if n_categories > 1 else 1
            self.n_bits_[col] = n_bits

            # Create binary encoding for each category
            for idx, category in enumerate(valid_categories):
                # Convert index to binary representation
                binary_str = format(idx, f"0{n_bits}b")

                # Store each bit as a separate mapping
                for bit_idx, bit in enumerate(reversed(binary_str)):
                    bit_col = f"{col}__binary_enc_{bit_idx}"
                    if bit_col not in self.mapping_:
                        self.mapping_[bit_col] = {}
                    self.mapping_[bit_col][category] = float(bit)

        # Column mapping for drop_columns functionality
        self._column_mapping = {
            col: [f"{col}__binary_enc_{bit_idx}" for bit_idx in range(n_bits)]
            for col, n_bits in self.n_bits_.items()
        }
        self._declare_output_dtypes(
            [new for names in self._column_mapping.values() for new in names]
        )

        return self

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Transform the input DataFrame by applying binary encoding to categorical columns.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame with categorical columns.

        Returns
        -------
        pl.DataFrame
            DataFrame with binary encoded columns (each bit as a separate column).
        """
        expressions = []
        if self._subset is None:
            return X  # pragma: no cover
        # Every bit mapping of a column holds the same categories, so bit 0 lists them.
        self._validate(X, {col: self.mapping_[f"{col}__binary_enc_0"] for col in self.n_bits_})
        for col in self._subset:
            if col not in self.n_bits_:
                continue

            for bit_idx in range(self.n_bits_[col]):
                bit_col = f"{col}__binary_enc_{bit_idx}"
                if bit_col in self.mapping_:
                    expressions.append(
                        self._encode_expr(col, self.mapping_[bit_col]).alias(bit_col)
                    )

        X = X.with_columns(expressions)

        if self.drop_columns and self._subset:
            X = X.drop(self._subset)

        return X

    def _inverse_tables(self) -> InverseTables:
        """Return the bit columns and the bits of every category of each column.

        The first category is encoded as all zeros, which is also the default encoding
        of unknown categories: with ``unknown_value`` left at 0, unknown rows invert to
        the first category. Use ``handle_unknown="null"`` or a non-binary
        ``unknown_value`` to invert them to null.
        """
        keep_null = self.handle_missing == "category"
        tables: InverseTables = {}
        for col, names in self._column_mapping.items():
            cats = self.mapping_[names[0]]
            tables[col] = (
                names,
                {
                    cat: tuple(self.mapping_[name][cat] for name in names)
                    for cat in cats
                    if cat is not None or keep_null
                },
            )
        return tables
