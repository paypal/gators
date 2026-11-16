# SPDX-License-Identifier: Apache-2.0
import polars as pl
from pydantic import PrivateAttr, field_validator

from ..transformer._base_transformer import ColumnSelection, _BaseTransformer


class MinmaxScaler(_BaseTransformer):
    """
    Scales numeric features to a given range (default [0, 1]) using min-max normalization.

    Transforms features by scaling each feature to ``feature_range`` based on
    the minimum and maximum values observed during fitting. The transformation
    is given by: X_scaled = (X - X_min) / (X_max - X_min) * (max - min) + min,
    where ``(min, max) = feature_range``. A constant column maps to ``min``.

    Parameters
    ----------
    feature_range : tuple[float, float], default=(0.0, 1.0)
        Desired range ``(min, max)`` of the scaled data; ``min`` must be smaller
        than ``max``. Use ``(-1.0, 1.0)`` for symmetric scaling.
    subset : list[str], polars selector or None, default=None
        List of numeric column names to scale. If None, all numeric columns
        (Float64, Int64, Float32, Int32) are automatically selected.
    inplace : bool, default=True
        If True, scale values in the original columns (keep original column names).
        If False, create new columns with suffix ``__minmax_scale``.
    drop_columns : bool, default=True
        If ``inplace=False``, whether to drop the original columns after scaling.
        Ignored when ``inplace=True``.

    Examples
    --------
    Create an instance of the MinmaxScaler class:

    >>> import polars as pl
    >>> from gators.scalers import MinmaxScaler
    >>> scaler = MinmaxScaler(subset=["age", "income"])

    Fit the transformer:

    >>> X = pl.DataFrame({"age": [20, 30, 40, 50],
    ...                    "income": [20000, 40000, 60000, 80000]})
    >>> scaler.fit(X)

    Transform the DataFrame:

    >>> transformed_X = scaler.transform(X)
    >>> print(transformed_X)
    shape: (4, 2)
    ┌───────────────────┬─────────────────────┐
    │ age__minmax_scale ┆ income__minmax_scale│
    │ ---               ┆ ---                 │
    │ f64               ┆ f64                 │
    ├───────────────────┼─────────────────────┤
    │ 0.0               ┆ 0.0                 │
    │ 0.333             ┆ 0.333               │
    │ 0.667             ┆ 0.667               │
    │ 1.0               ┆ 1.0                 │
    └───────────────────┴─────────────────────┘

    Scale to [-1, 1] instead:

    >>> MinmaxScaler(feature_range=(-1.0, 1.0)).fit_transform(X)["age"].to_list()
    [-1.0, -0.33333333333333337, 0.33333333333333326, 1.0]

    """

    feature_range: tuple[float, float] = (0.0, 1.0)
    subset: ColumnSelection | None = None
    inplace: bool = True
    drop_columns: bool = True
    _offset: dict[str, float] = PrivateAttr(default_factory=dict)
    _scale: dict[str, float] = PrivateAttr(default_factory=dict)
    _column_mapping: dict[str, list[str]] = PrivateAttr(default_factory=dict)

    @field_validator("feature_range")
    @classmethod
    def _check_feature_range(cls, value: tuple[float, float]) -> tuple[float, float]:
        if not value[0] < value[1]:
            raise ValueError(
                f"feature_range minimum must be smaller than maximum, got {value}."
            )
        return value

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> "MinmaxScaler":
        """Fit the transformer by computing min and max values.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame to fit.
        y : pl.Series, default=None
            Target series (not used, present for sklearn compatibility).

        Returns
        -------
        MinmaxScaler
            The fitted transformer instance.
        """
        if not self._subset:
            self._subset = [
                col
                for col, dtype in zip(X.columns, X.dtypes, strict=False)
                if dtype.is_numeric()
            ]
        if not self.inplace:
            self._column_mapping = {col: [f"{col}__minmax_scale"] for col in self._subset}
            self._output_dtypes = {new: X.schema[old] for old, news in self._column_mapping.items() for new in news}

        # Single-pass min/max computation - build all expressions at once
        min_max_exprs = []
        for col in self._subset:
            min_max_exprs.append(pl.col(col).min().alias(f"{col}__min"))
            min_max_exprs.append(pl.col(col).max().alias(f"{col}__max"))

        stats = X.select(min_max_exprs).row(0)

        self._offset = {}
        self._scale = {}
        out_min, out_max = self.feature_range
        for i, col in enumerate(self._subset):
            min_val = stats[i * 2]
            max_val = stats[i * 2 + 1]
            self._offset[col] = min_val if min_val is not None else 0.0
            range_val = (
                (max_val - min_val) if (max_val is not None and min_val is not None) else 0.0
            )
            self._scale[col] = (out_max - out_min) / range_val if range_val else 0.0

        return self

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Transform the input DataFrame by applying min-max scaling.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame to transform.

        Returns
        -------
        pl.DataFrame
            Transformed DataFrame with scaled columns.
        """
        out_min = self.feature_range[0]

        def _expr(col: str, name: str) -> pl.Expr:
            expr = self._scale[col] * (pl.col(col) - self._offset[col])
            return (expr + out_min if out_min else expr).alias(name)

        if self.inplace:
            assert self._subset is not None
            return X.with_columns([_expr(col, col) for col in self._subset])

        transformations = [_expr(col, new) for col, [new] in self._column_mapping.items()]
        X = X.with_columns(transformations)
        if self.drop_columns:
            assert self._subset is not None
            return X.drop(self._subset)
        return X

    def inverse_transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Reverse the min-max scaling.

        Parameters
        ----------
        X : pl.DataFrame
            DataFrame with scaled columns (output of ``transform``).

        Returns
        -------
        pl.DataFrame
            DataFrame with columns restored to their original scale.
        """
        out_min = self.feature_range[0]

        def _inv_expr(scaled_col: str, orig_col: str) -> pl.Expr:
            scale = self._scale[orig_col]
            offset = self._offset[orig_col]
            if scale == 0.0:
                return pl.lit(offset).alias(orig_col)
            return ((pl.col(scaled_col) - out_min) / scale + offset).alias(orig_col)

        if self.inplace:
            assert self._subset is not None
            exprs = [_inv_expr(col, col) for col in self._subset]
            return X.with_columns(exprs)
        reverse_map = {v: k for k, values in self._column_mapping.items() for v in values}
        exprs = [_inv_expr(new, orig) for new, orig in reverse_map.items() if new in X.columns]
        X = X.with_columns(exprs)
        if self.drop_columns:
            return X.drop([c for c in reverse_map if c in X.columns])
        return X
