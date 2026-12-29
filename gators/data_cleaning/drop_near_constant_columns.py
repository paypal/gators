# SPDX-License-Identifier: Apache-2.0
from typing import Annotated

import polars as pl
from pydantic import Field, PrivateAttr

from ..transformer._base_transformer import ColumnSelection, _BaseTransformer

# Largest magnitude up to which every integer is exactly representable as a float64.
_FLOAT64_EXACT_INT = 2**53


def _majority_counts(
    X: pl.DataFrame, columns: list[str], include_na: bool
) -> tuple[list[int], list[int]]:
    """Count each column's majority value without hashing, plus its non-null count.

    A value holding more than half of the non-null rows of a column fills the middle of
    the sorted non-null values, so the lower median is the only candidate worth counting
    (NaN and null are counted separately). The count is exact for that majority value;
    for a column without one it is a lower bound on the mode count that stays at or
    below half, which is all a ``max_ratio > 0.5`` threshold needs. Floats and integers
    that a float64 represents exactly use an O(n) selection (``quantile``); other dtypes
    sort.

    Returns
    -------
    tuple[list[int], list[int]]
        Per column: the majority count (including null when ``include_na``) and the
        non-null count.
    """
    schema = X.schema
    wide = [c for c in columns if schema[c] in (pl.Int64, pl.UInt64)]
    exact_wide: set[str] = set()
    if wide:
        bounds = X.select(
            [pl.col(c).min().alias(f"{i}_lo") for i, c in enumerate(wide)]
            + [pl.col(c).max().alias(f"{i}_hi") for i, c in enumerate(wide)]
        ).row(0)
        exact_wide = {
            c
            for c, lo, hi in zip(wide, bounds[: len(wide)], bounds[len(wide) :], strict=True)
            if lo is None or (abs(lo) <= _FLOAT64_EXACT_INT and abs(hi) <= _FLOAT64_EXACT_INT)
        }

    def _count(col: str) -> pl.Expr:
        dtype = schema[col]
        c = pl.col(col)
        values = c.drop_nulls()
        candidates = []
        if dtype.is_float():
            values = values.drop_nans()
            candidates.append(c.is_nan().sum())
        if dtype.is_float() or (
            dtype.is_integer() and (dtype not in (pl.Int64, pl.UInt64) or col in exact_wide)
        ):
            median = values.quantile(0.5, "lower")
        else:
            middle = ((values.len() - 1) // 2).clip(lower_bound=0)
            median = values.sort().slice(middle, 1).first()
        candidates.append((c == median).sum())
        if include_na:
            candidates.append(c.null_count())
        return pl.max_horizontal(candidates).fill_null(0)

    stats = X.select(
        [_count(c).alias(f"{i}_m") for i, c in enumerate(columns)]
        + [pl.col(c).count().alias(f"{i}_n") for i, c in enumerate(columns)]
    ).row(0)
    return list(stats[: len(columns)]), list(stats[len(columns) :])


class DropNearConstantColumns(_BaseTransformer):
    """
    Removes columns where a single value dominates almost all rows.

    A column is *near-constant* when its most frequent value's share is at
    least ``max_ratio``. ``max_ratio=1.0`` drops exactly the same columns as
    :class:`DropConstantColumns` (for both ``include_na`` settings); lower
    values progressively catch columns where one value merely dominates (e.g.
    ``max_ratio=0.99`` drops any column whose top value covers 99%+ of rows).

    Parameters
    ----------
    max_ratio : float, default=0.99
        Maximum allowed share of rows the most frequent value may occupy
        before the column is dropped. Must be in the range ``[0.0, 1.0]``.
    subset : list[str], polars selector or None, default=None
        Columns to evaluate. When ``None`` all columns are evaluated.
    include_na : bool, default=True
        Whether null values count as their own category when determining the
        most frequent value. When ``True`` the share is computed over all rows
        (an all-null column counts as 100% one value: null). When ``False``
        nulls are excluded from BOTH the numerator and the denominator: the
        share is the dominant value's count among non-null rows only. A
        column with no non-null values at all has no value to be dominant, so
        it is treated as constant (dropped) regardless of ``max_ratio``,
        matching :class:`DropConstantColumns`.

    Examples
    --------
    **Example 1: Drop near-constant numeric column**

    >>> from gators.data_cleaning import DropNearConstantColumns
    >>> import polars as pl
    >>> X = pl.DataFrame({
    ...     'id': list(range(100)),
    ...     'near_const': [42] * 99 + [0],
    ...     'varying': list(range(100)),
    ... })
    >>> remover = DropNearConstantColumns(max_ratio=0.98)
    >>> result = remover.fit_transform(X)
    >>> result.columns
    ['id', 'varying']

    **Example 2: Drop near-constant categorical column**

    >>> X = pl.DataFrame({
    ...     'country': ['USA'] * 9 + ['UK'],
    ...     'city': ['NYC', 'LA', 'Chicago', 'Boston', 'Seattle',
    ...              'Denver', 'Miami', 'Austin', 'Portland', 'Dallas'],
    ... })
    >>> remover = DropNearConstantColumns(max_ratio=0.8)
    >>> result = remover.fit_transform(X)
    >>> result.columns
    ['city']

    **Example 3: Handle NaN values (with include_na=True)**

    >>> X = pl.DataFrame({
    ...     'mostly_null': [None] * 9 + [1],
    ...     'varying': list(range(10)),
    ... })
    >>> remover = DropNearConstantColumns(max_ratio=0.8, include_na=True)
    >>> result = remover.fit_transform(X)
    >>> result.columns
    ['varying']

    **Example 4: Handle NaN values (with include_na=False)**

    >>> X = pl.DataFrame({
    ...     'same_non_null': [1] * 9 + [None],
    ...     'varying': list(range(10)),
    ... })
    >>> remover = DropNearConstantColumns(max_ratio=0.8, include_na=False)
    >>> result = remover.fit_transform(X)
    >>> result.columns
    ['varying']

    **Example 5: Subset of columns**

    >>> X = pl.DataFrame({
    ...     'col1': [1] * 9 + [2],
    ...     'col2': [5] * 9 + [6],
    ...     'col3': list(range(10)),
    ... })
    >>> remover = DropNearConstantColumns(max_ratio=0.8, subset=['col1', 'col2'])
    >>> result = remover.fit_transform(X)
    >>> result.columns
    ['col3']
    """

    max_ratio: Annotated[float, Field(ge=0.0, le=1.0)] = 0.99
    subset: ColumnSelection | None = None
    include_na: bool = True
    _to_drop: list[str] = PrivateAttr(default_factory=list)

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> "DropNearConstantColumns":
        """Fit the transformer by identifying near-constant columns.

        A column is near-constant when its most frequent value's share of
        rows is at least ``max_ratio``.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame.
        y : pl.Series, default=None
            Target variable. Not used, present here for API compatibility.

        Returns
        -------
        DropNearConstantColumns
            Fitted transformer instance.
        """
        columns_to_check = self._subset if self._subset is not None else X.columns
        n_rows = len(X)
        if n_rows == 0:
            self._to_drop = []
            return self

        columns_to_check = list(columns_to_check)
        if not columns_to_check:
            self._to_drop = []
            return self

        if self.max_ratio > 0.5:
            mode_counts, non_null_counts = _majority_counts(X, columns_to_check, self.include_na)
            denominators = [n_rows] * len(columns_to_check) if self.include_na else non_null_counts
            self._to_drop = [
                col
                for col, count, denom in zip(
                    columns_to_check, mode_counts, denominators, strict=True
                )
                # No non-null values at all -> no signal, treated as constant (dropped).
                if denom == 0 or count / denom >= self.max_ratio
            ]
            return self

        # unique_counts() gives the per-value counts without building the value/count
        # struct of value_counts(), which is several times cheaper.
        if self.include_na:
            mode_counts = list(
                X.select([pl.col(c).unique_counts().max().alias(c) for c in columns_to_check]).row(
                    0
                )
            )
            self._to_drop = [
                col
                for col, mode_count in zip(columns_to_check, mode_counts, strict=False)
                if (mode_count / n_rows) >= self.max_ratio
            ]
        else:
            # Denominator is the NON-null count, so nulls are fully excluded from the
            # population being judged (matching DropConstantColumns' include_na=False
            # behaviour) instead of diluting the share by rows that carry no signal.
            n_cols = len(columns_to_check)
            stats = X.select(
                [
                    pl.col(c).drop_nulls().unique_counts().max().fill_null(0).alias(f"{i}_m")
                    for i, c in enumerate(columns_to_check)
                ]
                + [pl.col(c).count().alias(f"{i}_n") for i, c in enumerate(columns_to_check)]
            ).row(0)
            mode_counts, non_null_counts = list(stats[:n_cols]), list(stats[n_cols:])
            self._to_drop = [
                col
                for col, mode_count, non_null_count in zip(
                    columns_to_check, mode_counts, non_null_counts, strict=False
                )
                # No non-null values at all -> no signal, treated as constant (dropped).
                if non_null_count == 0 or (mode_count / non_null_count) >= self.max_ratio
            ]
        return self

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Transform the DataFrame by removing near-constant columns.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame to transform.

        Returns
        -------
        pl.DataFrame
            Transformed DataFrame with near-constant columns removed.
        """
        if self._to_drop:
            return X.drop(self._to_drop)
        return X
