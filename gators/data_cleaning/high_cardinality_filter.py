# SPDX-License-Identifier: Apache-2.0
import polars as pl
from pydantic import PrivateAttr, field_validator

from ..transformer._base_transformer import ColumnSelection, _BaseTransformer


class HighCardinalityFilter(_BaseTransformer):
    """
    Removes columns with too many unique values (high cardinality).

    Identifies and removes columns with excessive cardinality, which can cause
    issues for tree-based models (memory, overfitting) and create sparse encodings.
    Common use case: remove ID-like columns, timestamps, or free-text fields.

    Opposite of DropLowCardinality. Can filter by absolute count threshold
    or by ratio of unique values to total rows.

    Parameters
    ----------
    subset : list[str], polars selector or None, default=None
        List of columns to check for high cardinality. If None, all columns
        are checked.
    max_unique : int, default=None
        Maximum number of unique values allowed. Columns with more unique
        values will be removed. If None, no absolute threshold is applied.
    max_ratio : float, default=None
        Maximum ratio of unique values to total rows. Must be between 0 and 1.
        For example, 0.9 means columns where >90% of rows are unique will be
        removed. If None, no ratio threshold is applied.
    ignore_na : bool, default=True
        Whether to ignore NaN/null values when counting unique values.
        If True, NaN is not counted as a unique value.

    Examples
    --------
    **Example 1: Remove by absolute count**

    >>> from gators.data_cleaning import HighCardinalityFilter
    >>> import polars as pl
    >>> X = pl.DataFrame({
    ...     'user_id': range(1000),
    ...     'country': ['USA'] * 500 + ['UK'] * 500,
    ...     'transaction_id': [f'tx_{i}' for i in range(1000)]
    ... })
    >>> filter = HighCardinalityFilter(max_unique=100)
    >>> result = filter.fit_transform(X)
    >>> print(result)
    shape: (1_000, 1)
    ┌─────────┐
    │ country │
    │ ---     │
    │ str     │
    ╞═════════╡
    │ USA     │
    │ USA     │
    │ USA     │
    │ USA     │
    │ USA     │
    │ …       │
    │ UK      │
    │ UK      │
    │ UK      │
    │ UK      │
    │ UK      │
    └─────────┘

    **Example 2: Remove by ratio**

    >>> X = pl.DataFrame({
    ...     'id': range(100),
    ...     'category': ['A', 'B', 'C'] * 33 + ['A'],
    ...     'subcategory': ['X', 'Y'] * 50
    ... })
    >>> filter = HighCardinalityFilter(max_ratio=0.95)
    >>> result = filter.fit_transform(X)
    >>> print(result.columns)
    ['category', 'subcategory']

    **Example 3: Combined thresholds**

    >>> X = pl.DataFrame({
    ...     'col1': range(50),  # 50 unique, ratio=1.0
    ...     'col2': list(range(25)) * 2,  # 25 unique, ratio=0.5
    ...     'col3': ['A', 'B'] * 25  # 2 unique, ratio=0.04
    ... })
    >>> filter = HighCardinalityFilter(max_unique=30, max_ratio=0.8)
    >>> result = filter.fit_transform(X)
    >>> print(result.columns)
    ['col2', 'col3']

    **Example 4: Handling NaN**

    >>> X = pl.DataFrame({
    ...     'col1': [1, 2, 3, None, None] * 20,  # 3 unique + NaN
    ...     'col2': list(range(90)) + [None] * 10  # 90 unique + NaN
    ... })
    >>> filter = HighCardinalityFilter(max_unique=50, ignore_na=True)
    >>> result = filter.fit_transform(X)
    >>> print(result.columns)
    ['col1']

    **Example 5: Subset of columns**

    >>> X = pl.DataFrame({
    ...     'id1': range(100),
    ...     'id2': range(100),
    ...     'feature': ['A', 'B'] * 50
    ... })
    >>> filter = HighCardinalityFilter(subset=['id1', 'id2'], max_unique=50)
    >>> result = filter.fit_transform(X)
    >>> print(result.columns)
    ['feature']
    """

    subset: ColumnSelection | None = None
    max_unique: int | None = None
    max_ratio: float | None = None
    ignore_na: bool = True
    _to_drop: list[str] = PrivateAttr(default_factory=list)

    @field_validator("max_unique")
    @classmethod
    def validate_max_unique(cls, v: int) -> int:
        if v is not None and v < 1:
            raise ValueError("max_unique must be >= 1")
        return v

    @field_validator("max_ratio")
    @classmethod
    def validate_max_ratio(cls, v: float) -> float:
        if v is not None and (v < 0 or v > 1):
            raise ValueError("max_ratio must be between 0 and 1")
        return v

    def model_post_init(self, __context):
        """Validate that at least one threshold is provided."""
        if self.max_unique is None and self.max_ratio is None:
            raise ValueError("At least one of max_unique or max_ratio must be provided")

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> "HighCardinalityFilter":
        """Fit the transformer by identifying high-cardinality columns.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame.
        y : pl.Series, default=None
            Target variable. Not used, present here for compatibility.

        Returns
        -------
        HighCardinalityFilter
            Fitted transformer instance.
        """
        # Use all columns if not specified
        columns_to_check = list(self._subset if self._subset is not None else X.columns)

        self._to_drop = []
        n_rows = len(X)
        if not columns_to_check:
            return self

        schema = X.collect_schema()
        n_cols = len(columns_to_check)
        # One pass: a HyperLogLog estimate of the distinct count for every column it supports
        # (exact for nested/object dtypes), plus null counts. The estimate shares n_unique's
        # semantics (null is one value, NaN payloads and +-0.0 collapse).
        exact = [schema[c].is_nested() or schema[c] == pl.Object for c in columns_to_check]
        stats = X.select(
            [
                (pl.col(c).n_unique() if exact[i] else pl.col(c).approx_n_unique()).alias(f"{i}_u")
                for i, c in enumerate(columns_to_check)
            ]
            + [pl.col(c).null_count().alias(f"{i}_n") for i, c in enumerate(columns_to_check)]
        ).row(0)

        def drops(n_unique: int) -> bool:
            exceeds_count = self.max_unique is not None and n_unique > self.max_unique
            ratio = n_unique / n_rows if n_rows > 0 else 0
            exceeds_ratio = self.max_ratio is not None and ratio > self.max_ratio
            return exceeds_count or exceeds_ratio

        # null counts as one distinct value; drop it from the count when ignoring NA.
        offsets = [int(self.ignore_na and stats[n_cols + i] > 0) for i in range(n_cols)]
        decisions: dict[int, bool] = {}
        borderline = []
        for i in range(n_cols):
            null_count = stats[n_cols + i]
            if exact[i]:
                decisions[i] = drops(stats[i] - offsets[i])
                continue
            # The true count lies far inside this band (HLL error is ~1%, the band is ~20%), and
            # never above the number of non-null rows (+1 for null). Only a column whose band
            # straddles the threshold needs an exact count.
            ceiling = n_rows - null_count + (null_count > 0)
            low = max(int(stats[i] * 0.8) - 64, 0) - offsets[i]
            high = min(int(stats[i] * 1.25) + 64, ceiling) - offsets[i]
            if drops(max(low, 0)) == drops(high):
                decisions[i] = drops(high)
            else:
                borderline.append(i)
        if borderline:
            counts = X.select(
                [pl.col(columns_to_check[i]).n_unique().alias(str(i)) for i in borderline]
            ).row(0)
            for i, n_unique in zip(borderline, counts, strict=True):
                decisions[i] = drops(n_unique - offsets[i])

        self._to_drop = [c for i, c in enumerate(columns_to_check) if decisions[i]]
        return self

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Transform the DataFrame by removing high-cardinality columns.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame to transform.

        Returns
        -------
        pl.DataFrame
            Transformed DataFrame with high-cardinality columns removed.
        """
        if self._to_drop:
            return X.drop(self._to_drop)
        return X
