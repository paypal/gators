# SPDX-License-Identifier: Apache-2.0
from typing import Any

import polars as pl

from ..transformer._weights import weighted_rows
from ._base_encoder import COUNT, _BaseEncoder, _category_counts, _count_threshold


class CountEncoder(_BaseEncoder):
    """
    Encodes categorical values with their occurrence counts.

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
        If False, create new columns with suffix '__count_enc'.
    drop_columns : bool, default=True
        If inplace=False, whether to drop the original columns after encoding.
        Ignored when inplace=True.
    normalize : bool, default=False
        If True, encode each category with its frequency (count divided by the number
        of rows seen in ``fit``) instead of its raw count, so encodings stay comparable
        across datasets of different size. ``min_count`` filters on the raw counts
        either way.

    Examples
    --------
    Initialize and use `CountEncoder`.

    Example with `drop_columns=True` and `columns=None`:

    >>> import polars as pl
    >>> from gators.encoders import CountEncoder
    >>> X = pl.DataFrame({
    ...     "category": ["A", "B", "A", "C", "C", "A", "B"],
    ...     "value": [1, 2, 3, 4, 5, 6, 7],
    ...     "other": ["foo", "bar", "baz", "qux", "quux", "corge", "grault"]
    ... })
    >>> encoder = CountEncoder(min_count=1, inplace=False)
    >>> _ = encoder.fit(X)
    >>> transformed_X = encoder.transform(X)
    >>> print(transformed_X)
    shape: (7, 3)
    ┌───────┬─────────────────────┬──────────────────┐
    │ value ┆ category__count_enc ┆ other__count_enc │
    │ ---   ┆ ---                 ┆ ---              │
    │ i64   ┆ f64                 ┆ f64              │
    ╞═══════╪═════════════════════╪══════════════════╡
    │ 1     ┆ 3.0                 ┆ 1.0              │
    │ 2     ┆ 2.0                 ┆ 1.0              │
    │ 3     ┆ 3.0                 ┆ 1.0              │
    │ 4     ┆ 2.0                 ┆ 1.0              │
    │ 5     ┆ 2.0                 ┆ 1.0              │
    │ 6     ┆ 3.0                 ┆ 1.0              │
    │ 7     ┆ 2.0                 ┆ 1.0              │
    └───────┴─────────────────────┴──────────────────┘

    Example with `drop_columns=True` and `columns` as a subset:

    >>> X = pl.DataFrame({
    ...     "category": ["A", "B", "A", "C", "C", "A", "B"],
    ...     "value": [1, 2, 3, 4, 5, 6, 7],
    ...     "other": ["foo", "bar", "baz", "qux", "quux", "corge", "grault"]
    ... })
    >>> encoder = CountEncoder(subset=["category"], min_count=1, drop_columns=True, inplace=False)
    >>> _ = encoder.fit(X)
    >>> transformed_X = encoder.transform(X)
    >>> print(transformed_X)
    shape: (7, 3)
    ┌───────┬────────┬─────────────────────┐
    │ value ┆ other  ┆ category__count_enc │
    │ ---   ┆ ---    ┆ ---                 │
    │ i64   ┆ str    ┆ f64                 │
    ╞═══════╪════════╪═════════════════════╡
    │ 1     ┆ foo    ┆ 3.0                 │
    │ 2     ┆ bar    ┆ 2.0                 │
    │ 3     ┆ baz    ┆ 3.0                 │
    │ 4     ┆ qux    ┆ 2.0                 │
    │ 5     ┆ quux   ┆ 2.0                 │
    │ 6     ┆ corge  ┆ 3.0                 │
    │ 7     ┆ grault ┆ 2.0                 │
    └───────┴────────┴─────────────────────┘

    Example with `drop_columns=False` and `columns=None`:

    >>> import polars as pl
    >>> from gators.encoders import CountEncoder
    >>> X = pl.DataFrame({
    ...     "category": ["A", "B", "A", "C", "C", "A", "B"],
    ...     "value": [1, 2, 3, 4, 5, 6, 7],
    ...     "other": ["foo", "bar", "baz", "qux", "quux", "corge", "grault"]
    ... })
    >>> encoder = CountEncoder(min_count=1, drop_columns=False, inplace=False)
    >>> _ = encoder.fit(X)
    >>> transformed_X = encoder.transform(X)
    >>> print(transformed_X)
    shape: (7, 5)
    ┌──────────┬───────┬────────┬─────────────────────┬──────────────────┐
    │ category ┆ value ┆ other  ┆ category__count_enc ┆ other__count_enc │
    │ ---      ┆ ---   ┆ ---    ┆ ---                 ┆ ---              │
    │ str      ┆ i64   ┆ str    ┆ f64                 ┆ f64              │
    ╞══════════╪═══════╪════════╪═════════════════════╪══════════════════╡
    │ A        ┆ 1     ┆ foo    ┆ 3.0                 ┆ 1.0              │
    │ B        ┆ 2     ┆ bar    ┆ 2.0                 ┆ 1.0              │
    │ A        ┆ 3     ┆ baz    ┆ 3.0                 ┆ 1.0              │
    │ C        ┆ 4     ┆ qux    ┆ 2.0                 ┆ 1.0              │
    │ C        ┆ 5     ┆ quux   ┆ 2.0                 ┆ 1.0              │
    │ A        ┆ 6     ┆ corge  ┆ 3.0                 ┆ 1.0              │
    │ B        ┆ 7     ┆ grault ┆ 2.0                 ┆ 1.0              │
    └──────────┴───────┴────────┴─────────────────────┴──────────────────┘

    >>> X = pl.DataFrame({"A": ["a", "a", "b", "a"]})
    >>> CountEncoder(normalize=True).fit_transform(X)["A"].to_list()
    [0.75, 0.75, 0.25, 0.75]
    """

    normalize: bool = False

    def fit(
        self, X: pl.DataFrame, y: pl.Series | None = None, sample_weight: Any = None
    ) -> "CountEncoder":
        """Fit the transformer by computing count statistics for each category.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame with categorical columns.
        y : pl.Series, default=None
            Target series (not used, present for sklearn compatibility).
        sample_weight : array-like of float, default=None
            One non-negative weight per row; a row of weight 0 is ignored. If None, every
            row counts equally. A ``min_count`` above 1
            is then compared with the total weight of a category.

        Returns
        -------
        CountEncoder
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
            col: {
                k: (v / n if self.normalize else v)
                for k, v in counts.items()
                if v >= min_threshold_count
            }
            for col, counts in self.mapping_.items()
        }
        self._column_mapping = {col: [f"{col}__count_enc"] for col in self._subset}
        targeted = (
            self._column_mapping.keys()
            if self.inplace
            else [name for names in self._column_mapping.values() for name in names]
        )
        self._declare_output_dtypes(targeted)

        return self
