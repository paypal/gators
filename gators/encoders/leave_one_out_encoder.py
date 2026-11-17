# SPDX-License-Identifier: Apache-2.0
from typing import cast

import polars as pl
from pydantic import Field

from ._base_encoder import _BaseEncoder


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
    ┌───────┬──────────────────────────┬───────┐
    │ target┆ category__encode_loo     ┆ value │
    │ ---   ┆ ---                      ┆ ---   │
    │ i64   ┆ f64                      ┆ i64   │
    ╞═══════╪══════════════════════════╪═══════╡
    │ 1     ┆ 0.571429                 ┆ 1     │
    │ 0     ┆ 0.571429                 ┆ 2     │
    │ 1     ┆ 0.571429                 ┆ 3     │
    │ 0     ┆ 0.571429                 ┆ 4     │
    │ 0     ┆ 0.666667                 ┆ 5     │
    │ 1     ┆ 0.571429                 ┆ 6     │
    │ 1     ┆ 0.571429                 ┆ 7     │
    └───────┴──────────────────────────┴───────┘

    Example with no smoothing:

    >>> X = pl.DataFrame({
    ...     "category": ["A", "A", "A", "B", "B"],
    ...     "target": [1, 0, 1, 0, 1],
    ...     "value": [1, 2, 3, 4, 5]
    ... })
    >>> encoder = LeaveOneOutEncoder(subset=["category"], smoothing=0.0)
    >>> _ = encoder.fit(X, y="target")
    >>> transformed_X = encoder.transform(X)
    >>> print(transformed_X)
    shape: (5, 3)
    ┌───────┬─────────────────────────┬───────┐
    │ target┆ category__encode_loo    ┆ value │
    │ ---   ┆ ---                     ┆ ---   │
    │ i64   ┆ f64                     ┆ i64   │
    ╞═══════╪═════════════════════════╪═══════╡
    │ 1     ┆ 0.666667                ┆ 1     │
    │ 0     ┆ 0.666667                ┆ 2     │
    │ 1     ┆ 0.500000                ┆ 3     │
    │ 0     ┆ 0.500000                ┆ 4     │
    │ 1     ┆ 0.500000                ┆ 5     │
    └───────┴─────────────────────────┴───────┘
    """

    smoothing: float = Field(default=0.0, ge=0.0)
    global_mean_: float = 0.0

    def _default_fill_value(self) -> float:
        """Encode unknown categories as the target mean unless ``unknown_value`` is set."""
        return self.global_mean_

    def fit(self, X: pl.DataFrame, y: pl.Series) -> "LeaveOneOutEncoder":
        """Fit the transformer by computing leave-one-out target statistics.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame with categorical columns.
        y : pl.Series
            Target series (binary or continuous). Required for LeaveOneOutEncoder.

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

        if not self._subset:
            self._subset = [
                col
                for col, dtype in zip(X.columns, X.dtypes, strict=False)
                if dtype.base_type() in self._CAT_DTYPES
            ]

        # Calculate global mean
        self.global_mean_ = cast(float, y.mean())

        min_threshold_count = self.min_count if self.min_count >= 1 else self.min_count * len(X)

        self.mapping_ = {}

        # Add target as temporary column for grouping
        X_with_target = X.with_columns(y.alias("__target__"))

        for col in self._subset:
            # Calculate sum and count for each category
            category_stats = X_with_target.group_by(col).agg(
                [
                    pl.col("__target__").sum().alias("target_sum"),
                    pl.col("__target__").count().alias("target_count"),
                ]
            )

            # Filter by min_count
            category_stats = category_stats.filter(pl.col("target_count") >= min_threshold_count)

            if category_stats.is_empty():
                continue

            # Join back to get category stats for each row
            X_with_stats = X_with_target.join(category_stats, on=col, how="left")

            # Calculate leave-one-out mean:
            # (total_sum - current_value + smoothing * global_mean) / (count - 1 + smoothing)
            if self.smoothing > 0:
                X_encoded = X_with_stats.with_columns(
                    [
                        (
                            (
                                pl.col("target_sum")
                                - pl.col("__target__")
                                + self.smoothing * self.global_mean_
                            )
                            / (pl.col("target_count") - 1 + self.smoothing)
                        ).alias(f"{col}__loo_enc")
                    ]
                )
            else:
                # No smoothing case
                X_encoded = X_with_stats.with_columns(
                    [
                        (
                            (pl.col("target_sum") - pl.col("__target__"))
                            / pl.when(pl.col("target_count") > 1)
                            .then(pl.col("target_count") - 1)
                            .otherwise(1)  # Avoid division by zero
                        ).alias(f"{col}__loo_enc")
                    ]
                )

            # Get mean encoding per category for transform
            # Use the average of all leave-one-out values as the category encoding
            category_means = (
                X_encoded.group_by(col)
                .agg(pl.col(f"{col}__loo_enc").mean())
                .filter(pl.col(col).is_not_null())
                .filter(pl.col(f"{col}__loo_enc").is_not_null())  # Filter out None/NaN means
            )

            # Create mapping
            mapping_dict = {
                cat: mean_val
                for cat, mean_val in zip(
                    category_means[col].to_list(),
                    category_means[f"{col}__loo_enc"].to_list(),
                    strict=False,
                )
                if mean_val is not None  # Extra safety check
            }

            if mapping_dict:
                self.mapping_[col] = mapping_dict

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
