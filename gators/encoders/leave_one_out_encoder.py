# SPDX-License-Identifier: Apache-2.0
from typing import Any, cast

import polars as pl
from pydantic import Field

from ..transformer._weights import WEIGHT, weight_sum, weighted_mean, weighted_rows
from ._base_encoder import COUNT, _BaseEncoder, _count_threshold, _per_column


class LeaveOneOutEncoder(_BaseEncoder):
    """
    Encodes categorical values using leave-one-out target encoding.

    For each row, this encoder calculates the mean of the target variable for
    the category, excluding the current row. This reduces overfitting compared
    to standard target encoding by preventing the target value from influencing
    its own encoding.

    Parameters
    ----------
    subset : list[str], default=None
        List of categorical columns to encode. If None, all string, boolean, and categorical columns are selected.
    min_count : int | float, default=1
        Minimum count threshold for encoding categories. If >= 1, treated as absolute count; if < 1, treated as frequency.
    smoothing : float, default=0.0
        Smoothing parameter for regularization toward the global mean. Higher values increase regularization. Use 0 for no smoothing.
    inplace : bool, default=True
        If True, replace original columns with encoded values.
        If False, create new columns with suffix '__encode_loo'.
    drop_columns : bool, default=True
        If inplace=False, whether to drop the original columns after encoding.
        Ignored when inplace=True.

    Examples
    --------
    Initialize and use `LeaveOneOutEncoder`.

    >>> import polars as pl
    >>> from gators.encoders import LeaveOneOutEncoder
    >>> X = pl.DataFrame({
    ...     "category": ["A", "B", "A", "C", "A", "B", "C"],
    ...     "target": [1, 0, 1, 0, 0, 1, 1],
    ...     "value": [1, 2, 3, 4, 5, 6, 7]
    ... })
    >>> encoder = LeaveOneOutEncoder(subset=["category"], smoothing=1.0)
    >>> _ = encoder.fit(X, y=X["target"])
    >>> transformed_X = encoder.transform(X)
    >>> print(transformed_X)
    shape: (7, 3)
    ┌────────┬───────┬───────────────────┐
    │ target ┆ value ┆ category__loo_enc │
    │ ---    ┆ ---   ┆ ---               │
    │ i64    ┆ i64   ┆ f64               │
    ╞════════╪═══════╪═══════════════════╡
    │ 1      ┆ 1     ┆ 0.634921          │
    │ 0      ┆ 2     ┆ 0.535714          │
    │ 1      ┆ 3     ┆ 0.634921          │
    │ 0      ┆ 4     ┆ 0.535714          │
    │ 0      ┆ 5     ┆ 0.634921          │
    │ 1      ┆ 6     ┆ 0.535714          │
    │ 1      ┆ 7     ┆ 0.535714          │
    └────────┴───────┴───────────────────┘

    Example with no smoothing:

    >>> X = pl.DataFrame({
    ...     "category": ["A", "A", "A", "B", "B"],
    ...     "target": [1, 0, 1, 0, 1],
    ...     "value": [1, 2, 3, 4, 5]
    ... })
    >>> encoder = LeaveOneOutEncoder(subset=["category"], smoothing=0.0)
    >>> _ = encoder.fit(X, y=X["target"])
    >>> transformed_X = encoder.transform(X)
    >>> print(transformed_X)
    shape: (5, 3)
    ┌────────┬───────┬───────────────────┐
    │ target ┆ value ┆ category__loo_enc │
    │ ---    ┆ ---   ┆ ---               │
    │ i64    ┆ i64   ┆ f64               │
    ╞════════╪═══════╪═══════════════════╡
    │ 1      ┆ 1     ┆ 0.666667          │
    │ 0      ┆ 2     ┆ 0.666667          │
    │ 1      ┆ 3     ┆ 0.666667          │
    │ 0      ┆ 4     ┆ 0.5               │
    │ 1      ┆ 5     ┆ 0.5               │
    └────────┴───────┴───────────────────┘
    """

    smoothing: float = Field(default=0.0, ge=0.0)
    global_mean_: float = 0.0

    def _default_fill_value(self) -> float:
        """Encode unknown categories as the target mean unless ``unknown_value`` is set."""
        return self.global_mean_

    def fit(self, X: pl.DataFrame, y: pl.Series, sample_weight: Any = None) -> "LeaveOneOutEncoder":
        """Fit the transformer by computing leave-one-out target statistics.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame with categorical columns.
        y : pl.Series
            Target series (binary or continuous). Required for LeaveOneOutEncoder.
        sample_weight : array-like of float, default=None
            One non-negative weight per row; a row of weight 0 is ignored. If None, every
            row counts equally. The row itself is left
            out of its own encoding whatever its weight, so a weight of 2 is not the same as
            two copies of the row, each of which would see the other.

        Returns
        -------
        LeaveOneOutEncoder
            The fitted transformer instance.

        Raises
        ------
        ValueError
            If y is None.
        """
        if y is None:
            raise ValueError("LeaveOneOutEncoder requires a target variable (y) for fitting.")

        weights = None
        if sample_weight is not None:
            X, y, weights = weighted_rows(X, y, sample_weight)
        if not self._subset:
            self._subset = [
                col
                for col, dtype in zip(X.columns, X.dtypes, strict=False)
                if dtype.base_type() in self._CAT_DTYPES
            ]

        # Calculate global mean
        X_y = X.select(self._subset).with_columns(y.alias("__target__"))
        if weights is None:
            self.global_mean_ = cast(float, y.mean())
        else:
            X_y = X_y.with_columns(weights)
            self.global_mean_ = X_y.select(weighted_mean(pl.col("__target__"))).item()

        n = float(weights.sum()) if weights is not None else len(X)
        min_threshold_count = _count_threshold(self.min_count, n)

        # The mean over a category's rows of the leave-one-out value
        # (S - y_r + a * P) / (n - 1 + a) is (S - S / n + a * P) / (n - 1 + a), with S the
        # target sum and n the target count of the category, so one aggregation suffices.
        total = pl.col("__sum__")
        count = pl.col(COUNT)
        if self.smoothing > 0:
            encoding = (total - total / count + self.smoothing * self.global_mean_) / (
                count - 1 + self.smoothing
            )
        else:
            encoding = (total - total / count) / pl.when(count > 1).then(count - 1).otherwise(1)

        aggs = [pl.col("__target__").sum().alias("__sum__")]
        aggs.append(pl.col("__target__").count().alias(COUNT))
        if weights is not None:
            # Average the leave-one-out values themselves: they no longer share a denominator.
            target, w = pl.col("__target__"), pl.col(WEIGHT)
            weight = weight_sum(target)
            others = weight - w + self.smoothing
            left_out = (target * w).sum() - target * w + self.smoothing * self.global_mean_
            value = pl.when(others > 0).then(left_out / others).otherwise(0.0)
            aggs = [
                weight.alias(COUNT),
                (value * w).filter(target.is_not_null()).sum().alias("__sum__"),
            ]
            encoding = total / count

        def query(lf: pl.LazyFrame, col: str) -> pl.LazyFrame:
            return (
                lf.drop_nulls(col)
                .group_by(col)
                .agg(aggs)
                .filter((count >= min_threshold_count) & (count > 0))
                .select(pl.col(col), encoding.alias("__encoding__"))
                .drop_nulls("__encoding__")
            )

        self.mapping_ = {
            col: dict(zip(d[col].to_list(), d["__encoding__"].to_list(), strict=True))
            for col, d in zip(self._subset, _per_column(X_y, self._subset, query), strict=True)
            if not d.is_empty()
        }

        self._column_mapping = {col: [f"{col}__loo_enc"] for col in self.mapping_.keys()}
        targeted = (
            self._column_mapping.keys()
            if self.inplace
            else [name for names in self._column_mapping.values() for name in names]
        )
        self._declare_output_dtypes(targeted)

        return self

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Transform the input DataFrame using leave-one-out encoding.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame to transform.

        Returns
        -------
        pl.DataFrame
            Transformed DataFrame with leave-one-out encoded columns.
        """
        self._validate(X, self.mapping_)
        expressions = [
            self._encode_expr(col, mapping).alias(self._column_mapping[col][0])
            for col, mapping in self.mapping_.items()
        ]

        X = X.with_columns(expressions)

        if self.drop_columns and self._subset:
            X = X.drop(self._subset)

        return X

    def inverse_transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Not supported: leave-one-out encodings of the training rows are row-dependent.

        Raises
        ------
        NotImplementedError
            Always.
        """
        raise NotImplementedError(
            "LeaveOneOutEncoder does not support inverse_transform: its training "
            "encodings depend on the row's own target, not only on the category."
        )
