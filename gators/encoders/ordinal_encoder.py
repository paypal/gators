# SPDX-License-Identifier: Apache-2.0
import polars as pl

from ._base_encoder import _BaseEncoder


class OrdinalEncoder(_BaseEncoder):
    """
    Encodes categorical values as ordinal.

    Parameters
    ----------
    subset : list[str], default=None
        List of categorical columns to encode. If None, all string, categorical, and enum
        columns are selected. Boolean columns are not auto-detected - cast them to String
        first if you want them encoded.
    min_count : int | float, default=1
        Minimum count threshold for encoding categories. If >= 1, treated as absolute count; if < 1, treated as frequency.
    inplace : bool, default=True
        If True, replace original columns with encoded values.
        If False, create new columns with suffix '__ordinal_enc'.
    drop_columns : bool, default=True
        If inplace=False, whether to drop the original columns after encoding.
        Ignored when inplace=True.

    Examples
    --------
    Basic usage:

    >>> from gators.encoders import OrdinalEncoder
    >>> import polars as pl
    >>> X = pl.DataFrame({
    ...     "A": ["foo", "bar", "foo", "bar", "baz"],
    ...     "B": [True, False, True, True, False],
    ... })
    >>> encoder = OrdinalEncoder(inplace=False)
    >>> _ = encoder.fit(X)
    >>> transformed_X = encoder.transform(X)
    >>> print(transformed_X)
    shape: (5, 2)
    ┌───────────────┬───────────────┐
    │ A__ordinal_enc│ B__ordinal_enc│
    │ f64           │ f64           │
    ╞═══════════════╪═══════════════╡
    │ 3.0           │ 2.0           │
    │ 2.0           │ 1.0           │
    │ 3.0           │ 2.0           │
    │ 2.0           │ 2.0           │
    │ 1.0           │ 1.0           │
    └───────────────┴───────────────┘

    Drop columns:

    >>> encoder = OrdinalEncoder(drop_columns=False, inplace=False)
    >>> _ = encoder.fit(X)
    >>> transformed_X = encoder.transform(X)
    >>> print(transformed_X)
    shape: (5, 4)
    ┌──────────────┬──────────────┬──────────────┬──────────────┐
    │ A            │        B     │A__ordinal_enc│B__ordinal_enc│
    │ str          │        bool  │f64           │ f64          │
    ╞══════════════╪══════════════╪══════════════╪══════════════╡
    │ foo          │        true  │3.0           │ 2.0          │
    │ bar          │        false │2.0           │ 1.0          │
    │ foo          │        true  │3.0           │ 2.0          │
    │ bar          │        true  │2.0           │ 2.0          │
    │ baz          │        false │1.0           │ 1.0          │
    └──────────────┴──────────────┴──────────────┴──────────────┘

    Subset of columns:

    >>> encoder = OrdinalEncoder(subset=["A"], inplace=False)
    >>> _ = encoder.fit(X)
    >>> transformed_X = encoder.transform(X)
    >>> print(transformed_X)
    shape: (5, 1)
    ┌───────────────┐
    │ A__ordinal_enc│
    │ f64           │
    ╞═══════════════╡
    │ 3.0           │
    │ 2.0           │
    │ 3.0           │
    │ 2.0           │
    │ 1.0           │
    └───────────────┘

    """

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> "OrdinalEncoder":
        """Fit the transformer by computing ordinal mappings based on category frequency.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame with categorical columns.
        y : pl.Series, default=None
            Target series (not used, present for sklearn compatibility).

        Returns
        -------
        OrdinalEncoder
            The fitted transformer instance.
        """
        if not self._subset:
            self._subset = [
                col for col, dtype in X.schema.items() if dtype.base_type() in self._CAT_DTYPES
            ]
        self.mapping_ = {}
        n = len(X)
        for col in self._subset:
            counts = X[col].value_counts().sort(["count", col])
            if self.min_count >= 1:
                counts = counts.filter(pl.col("count") >= self.min_count)
            else:
                counts = counts.filter(pl.col("count") / n >= self.min_count)

            values = [float(i) for i in range(1, len(counts) + 1)]
            self.mapping_[col] = dict(zip(counts[col], values, strict=False))
        self._column_mapping = {col: [f"{col}__ordinal_enc"] for col in self._subset}
        targeted = (
            self._column_mapping.keys()
            if self.inplace
            else [name for names in self._column_mapping.values() for name in names]
        )
        self._output_dtypes = dict.fromkeys(targeted, pl.Float64)

        return self
