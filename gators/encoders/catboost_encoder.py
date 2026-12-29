# SPDX-License-Identifier: Apache-2.0
from typing import Any, cast

import polars as pl
from pydantic import Field, PositiveFloat

from ..transformer._weights import WEIGHT, weighted_mean, weighted_rows
from ._base_encoder import COUNT, _BaseEncoder, _count_threshold, _per_column


class CatBoostEncoder(_BaseEncoder):
    """
    Encodes categorical values using CatBoost target encoding with ordered statistics.

    This encoder implements the CatBoost algorithm's approach to target encoding,
    which uses ordered target statistics to prevent target leakage and overfitting.
    For each category, it calculates the cumulative mean of the target up to (but
    not including) the current row.

    Parameters
    ----------
    subset : list[str], default=None
        List of categorical columns to encode. If None, all string, boolean, and categorical columns are selected.
    min_count : int | float, default=1
        Minimum count threshold for encoding categories. If >= 1, treated as absolute count; if < 1, treated as frequency.
    smoothing : float, default=1.0
        Smoothing parameter for regularization toward the global mean. Higher values increase regularization.
    inplace : bool, default=True
        If True, replace original columns with encoded values.
        If False, create new columns with suffix '__encode_catboost'.
    drop_columns : bool, default=True
        If inplace=False, whether to drop the original columns after encoding.
        Ignored when inplace=True.

    Examples
    --------
    Initialize and use `CatBoostEncoder`.

    >>> import polars as pl
    >>> from gators.encoders import CatBoostEncoder
    >>> X = pl.DataFrame({
    ...     "category": ["A", "B", "A", "C", "A", "B", "C"],
    ...     "value": [1, 2, 3, 4, 5, 6, 7]
    ... })
    >>> y = pl.Series("target", [1, 0, 1, 0, 0, 1, 1])
    >>> encoder = CatBoostEncoder(subset=["category"], smoothing=1.0, inplace=False, drop_columns=True)
    >>> _ = encoder.fit(X, y)
    >>> transformed_X = encoder.transform(X)
    >>> print(transformed_X)
    shape: (7, 2)
    ┌───────┬────────────────────────┐
    │ value ┆ category__catboost_enc │
    │ ---   ┆ ---                    │
    │ i64   ┆ f64                    │
    ╞═══════╪════════════════════════╡
    │ 1     ┆ 0.738095               │
    │ 2     ┆ 0.428571               │
    │ 3     ┆ 0.738095               │
    │ 4     ┆ 0.428571               │
    │ 5     ┆ 0.738095               │
    │ 6     ┆ 0.428571               │
    │ 7     ┆ 0.428571               │
    └───────┴────────────────────────┘
    """

    smoothing: PositiveFloat = Field(default=1.0)
    global_mean_: float = 0.0

    def _default_fill_value(self) -> float:
        """Encode unknown categories as the target mean unless ``unknown_value`` is set."""
        return self.global_mean_

    def fit(
        self, X: pl.DataFrame, y: pl.Series | None = None, sample_weight: Any = None
    ) -> "CatBoostEncoder":
        """Fit the transformer by computing CatBoost ordered target statistics.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame with categorical columns.
        y : pl.Series, default=None
            Target series (binary or continuous). Required for CatBoostEncoder.
        sample_weight : array-like of float, default=None
            One non-negative weight per row; a row of weight 0 is ignored. If None, every
            row counts equally. A row sees the total weight
            of the rows before it, so a weight of 2 is not the same as two copies of the
            row, the second of which would see the first.

        Returns
        -------
        CatBoostEncoder
            The fitted transformer instance.

        Raises
        ------
        ValueError
            If y is None.
        """
        if y is None:
            raise ValueError("CatBoostEncoder requires a target variable 'y'")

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

        prior = self.smoothing * self.global_mean_
        target = pl.col("__target__")

        if weights is None:
            earlier, seen = target.cum_sum(), target.cum_count()
            own, one = target, pl.lit(1)
            aggs = [pl.col("__encoding__").mean(), pl.len().alias(COUNT)]
        else:
            one = pl.when(target.is_not_null()).then(pl.col(WEIGHT))
            own = target * pl.col(WEIGHT)
            earlier, seen = own.cum_sum(), one.cum_sum()
            aggs = [weighted_mean(pl.col("__encoding__")), pl.col(WEIGHT).sum().alias(COUNT)]
        kept = [WEIGHT] if weights is not None else []

        def query(lf: pl.LazyFrame, col: str) -> pl.LazyFrame:
            # Ordered statistic of each row: smoothed target mean of the earlier rows of
            # its category (the cumulative sums minus the row's own target).
            ordered = (earlier.over(col) - own + prior) / (seen.over(col) - one + self.smoothing)
            return (
                lf.select(pl.col(col), ordered.alias("__encoding__"), *kept)
                .group_by(col)
                .agg(aggs)
                .filter(pl.col(COUNT) >= min_threshold_count)
            )

        self.mapping_ = {
            col: dict(zip(d[col].to_list(), d["__encoding__"].to_list(), strict=True))
            for col, d in zip(self._subset, _per_column(X_y, self._subset, query), strict=True)
            if not d.is_empty()
        }

        self._column_mapping = {col: [f"{col}__catboost_enc"] for col in self.mapping_.keys()}
        targeted = (
            self._column_mapping.keys()
            if self.inplace
            else [name for names in self._column_mapping.values() for name in names]
        )
        self._declare_output_dtypes(targeted)

        return self

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Transform the input DataFrame using CatBoost encoding.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame to transform.

        Returns
        -------
        pl.DataFrame
            Transformed DataFrame with CatBoost encoded columns.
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
        """Not supported: CatBoost encodings of the training rows are row-dependent.

        Raises
        ------
        NotImplementedError
            Always.
        """
        raise NotImplementedError(
            "CatBoostEncoder does not support inverse_transform: its ordered training "
            "encodings depend on the row, not only on the category."
        )
