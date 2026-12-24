# SPDX-License-Identifier: Apache-2.0
from typing import Annotated, Any

import polars as pl
from pydantic import Field, PositiveFloat, PositiveInt

from ..transformer._base_transformer import ColumnSelection
from ..transformer._weights import WEIGHT, weight_sum, weighted_rows
from ._base_encoder import _BaseEncoder, _count_threshold, _per_column


def compute_woe_iv(
    X: pl.DataFrame,
    y: pl.Series,
    regularization: Annotated[float, Field(ge=0.0, le=1.0)] = 0.01,
    weights: pl.Series | None = None,
) -> pl.DataFrame:
    # Pre-compute target statistics for better performance
    reg = regularization if regularization is not None else 0.01
    # y.sum() is typed as the broad polars PythonLiteral union; y is always a 0/1 target here.
    num_1s = float(y.sum())
    num_0s = len(y) - num_1s
    target = pl.col("__target__")
    ones, total = target.sum(), target.count()
    added = [y.alias("__target__")]
    if weights is not None:
        num_1s = float((y.cast(pl.Float64) * weights).sum())
        num_0s = float(weights.sum()) - num_1s
        ones, total = (target.cast(pl.Float64) * pl.col(WEIGHT)).sum(), weight_sum(target)
        added.append(weights)
    denom_1 = num_1s + 2 * reg
    denom_0 = num_0s + 2 * reg

    # Cast Enum/Categorical columns to String so the per-column statistics share a
    # value type (the common supertype, as an unpivot of the columns would give).
    enum_cols = [c for c, d in X.schema.items() if isinstance(d, pl.Enum | pl.Categorical)]
    if enum_cols:
        X = X.with_columns([pl.col(c).cast(pl.String) for c in enum_cols])

    if X.columns:
        counts = pl.concat(
            _per_column(
                X.with_columns(added),
                X.columns,
                lambda lf, col: (
                    lf.group_by(pl.col(col).alias("value"))
                    .agg(ones.alias("1"), total.alias("N"))
                    .select(pl.lit(col).alias("variable"), pl.all())
                ),
            ),
            how="vertical_relaxed",
        )
    else:
        counts = (
            X.with_columns(added)
            .unpivot(index=[s.name for s in added])
            .group_by(["variable", "value"])
            .agg(ones.alias("1"), total.alias("N"))
        )

    # Compute WOE and IV statistics in optimized chain
    stats = (
        counts.with_columns(
            [
                (pl.col("N") - pl.col("1")).alias("0"),
                ((pl.col("1") + reg) / denom_1).alias("distrib_1"),
                ((pl.col("N") - pl.col("1") + reg) / denom_0).alias("distrib_0"),
            ]
        )
        .with_columns((pl.col("distrib_1") / pl.col("distrib_0")).log().alias("woe"))
        .with_columns(((pl.col("distrib_1") - pl.col("distrib_0")) * pl.col("woe")).alias("iv"))
        .sort("woe", descending=True)
    )
    return stats


class WOEEncoder(_BaseEncoder):
    """
    Weight of Evidence (WOE) encodes categorical variables.

    Parameters
    ----------
    subset : list[str], polars selector or None, default=None
        List of categorical columns to encode. If None, all string, categorical, and enum
        columns are selected. Boolean columns are not auto-detected - cast them to String
        first if you want them encoded.
    regularization : float, default=0.01
        Regularization term (0.0-1.0) to prevent division by zero in WOE calculation.
    default : float, default=0.0
        Default WOE value for categories with insufficient counts or unseen categories.
    min_count : PositiveInt | PositiveFloat, default=1
        Minimum count threshold for categories. If >= 1, treated as absolute count; if < 1, treated as frequency.
    inplace : bool, default=True
        If True, replace original columns with encoded values.
        If False, create new columns with suffix '__encode_woe'.
    drop_columns : bool, default=True
        If inplace=False, whether to drop the original columns after encoding.
        Ignored when inplace=True.

    Examples
    --------
    >>> import polars as pl
    >>> from gators.encoders import WOEEncoder

    >>> # Sample data
    >>> X = pl.DataFrame({
    ...     'A': ['cat', 'dog', 'cat', 'dog', 'cat'],
    ...     'B': ['x', 'x', 'y', 'y', 'x']
    ... })
    >>> y = pl.Series('target', [1, 0, 1, 1, 0])

    >>> encoder = WOEEncoder(inplace=False, drop_columns=True)
    >>> _ = encoder.fit(X, y)
    >>> transformed_X =encoder.transform(X)
    >>> print(transformed_X)
    shape: (5, 2)
    ┌───────────────┬───────────────┐
    │ A__encode_woe ┆ B__encode_woe │
    │ ---           ┆ ---           │
    │ f64           ┆ f64           │
    ╞═══════════════╪═══════════════╡
    │ 0.286025      ┆ -1.090344     │
    │ -0.402159     ┆ -1.090344     │
    │ 0.286025      ┆ 4.901146      │
    │ -0.402159     ┆ 4.901146      │
    │ 0.286025      ┆ -1.090344     │
    └───────────────┴───────────────┘

    >>> # Encoding with drop_columns=False
    >>> encoder = WOEEncoder(inplace=False, drop_columns=False)
    >>> _ = encoder.fit(X, y)
    >>> transformed_X =encoder.transform(X)
    >>> print(transformed_X)
    shape: (5, 4)
    ┌─────┬─────┬───────────────┬───────────────┐
    │ A   ┆ B   ┆ A__encode_woe ┆ B__encode_woe │
    │ --- ┆ --- ┆ ---           ┆ ---           │
    │ str ┆ str ┆ f64           ┆ f64           │
    ╞═════╪═════╪═══════════════╪═══════════════╡
    │ cat ┆ x   ┆ 0.286025      ┆ -1.090344     │
    │ dog ┆ x   ┆ -0.402159     ┆ -1.090344     │
    │ cat ┆ y   ┆ 0.286025      ┆ 4.901146      │
    │ dog ┆ y   ┆ -0.402159     ┆ 4.901146      │
    │ cat ┆ x   ┆ 0.286025      ┆ -1.090344     │
    └─────┴─────┴───────────────┴───────────────┘

    >>> # Encoding with columns as a subset
    >>> encoder = WOEEncoder(subset=['A'], inplace=False, drop_columns=False)
    >>> _ = encoder.fit(X, y)
    >>> transformed_X =encoder.transform(X)
    >>> print(transformed_X)
    shape: (5, 3)
    ┌─────┬─────┬───────────────┐
    │ A   ┆ B   ┆ A__encode_woe │
    │ --- ┆ --- ┆ ---           │
    │ str ┆ str ┆ f64           │
    ╞═════╪═════╪═══════════════╡
    │ cat ┆ x   ┆ 0.286025      │
    │ dog ┆ x   ┆ -0.402159     │
    │ cat ┆ y   ┆ 0.286025      │
    │ dog ┆ y   ┆ -0.402159     │
    │ cat ┆ x   ┆ 0.286025      │
    └─────┴─────┴───────────────┘
    """

    subset: ColumnSelection | None = None
    regularization: Annotated[float, Field(ge=0.0, le=1.0)] = 0.01
    default: float = 0.0
    min_count: PositiveInt | PositiveFloat = 1
    drop_columns: bool = True

    def _default_fill_value(self) -> float:
        """Encode unknown categories as ``default`` unless ``unknown_value`` is set."""
        return self.default

    def fit(self, X: pl.DataFrame, y: pl.Series, sample_weight: Any = None) -> "WOEEncoder":
        """Fit the transformer by computing Weight of Evidence values for each category.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame with categorical columns.
        y : pl.Series
            Binary target series (must contain 0s and 1s).
        sample_weight : array-like of float, default=None
            One non-negative weight per row; a row of weight 0 is ignored. If None, every
            row counts equally. A ``min_count`` above 1
            is then compared with the total weight of a category.

        Returns
        -------
        WOEEncoder
            The fitted transformer instance.
        """
        # Validate that y is provided
        if y is None:
            raise ValueError(
                "WOEEncoder requires a target variable 'y' for fitting. "
                "Please provide y when calling fit() or fit_transform(), e.g., "
                "encoder.fit(X, y=y_train) or pipeline.fit_transform(X, y=y_train)"
            )

        weights = None
        if sample_weight is not None:
            X, y, weights = weighted_rows(X, y, sample_weight)
        if not self._subset:
            self._subset = [
                col
                for col, dtype in zip(X.columns, X.dtypes, strict=False)
                if dtype.base_type() in self._CAT_DTYPES
            ]
        stats = compute_woe_iv(
            X=X.select(self._subset),
            y=y,
            regularization=self.regularization,
            weights=weights,
        )
        self.mapping_ = {}
        n = float(weights.sum()) if weights is not None else len(X)
        min_count_threshold = _count_threshold(self.min_count, n)
        raw_mapping: dict = {}
        stats = stats.filter(pl.col("N") >= min_count_threshold)
        for key, group_df in stats.partition_by("variable", as_dict=True).items():
            col = key[0]
            # Keep a real null category as the dict key None (like CountEncoder/OrdinalEncoder),
            # not str(None) - _BaseEncoder.transform()'s replace_strict() only matches a null
            # input against a literal None key; a "MISSING_"/"None" string key can never match,
            # silently falling back to the unseen-category default instead of the learned WOE.
            raw_mapping[col] = {
                (None if cat is None else str(cat)): float(val)
                for cat, val in zip(
                    group_df["value"].to_list(), group_df["woe"].to_list(), strict=True
                )
            }
        # Preserve subset order so transform() adds columns in a deterministic sequence
        self.mapping_ = {col: raw_mapping.get(col, {}) for col in self._subset}
        self._column_mapping = {col: [f"{col}__encode_woe"] for col in self._subset}
        targeted = (
            self._column_mapping.keys()
            if self.inplace
            else [name for names in self._column_mapping.values() for name in names]
        )
        self._declare_output_dtypes(targeted)
        return self
