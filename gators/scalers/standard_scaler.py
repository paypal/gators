# SPDX-License-Identifier: Apache-2.0
from typing import Any

import polars as pl
from pydantic import PrivateAttr

from ..transformer._base_transformer import ColumnSelection, _BaseTransformer
from ..transformer._weights import weighted_mean, weighted_rows, weighted_var


class StandardScaler(_BaseTransformer):
    """
    Standardizes numeric features by removing the mean and scaling to unit variance.

    Transforms features by centering them around zero and scaling by the standard
    deviation. The transformation is given by: X_scaled = (X - mean) / std.
    This is also known as z-score normalization. ``std`` is the population standard
    deviation (``ddof=0``), as in ``sklearn.preprocessing.StandardScaler``.

    Parameters
    ----------
    subset : list[str], polars selector or None, default=None
        List of numeric column names to standardize. If None, all numeric columns
        (Float64, Int64, Float32, Int32) are automatically selected.
    inplace : bool, default=True
        If True, standardize values in the original columns (keep original column names).
        If False, create new columns with suffix ``__standard_scale``.
    drop_columns : bool, default=True
        If ``inplace=False``, whether to drop the original columns after standardizing.
        Ignored when ``inplace=True``.

    Examples
    --------
    Create an instance of the StandardScaler class:

    >>> import polars as pl
    >>> from gators.scalers import StandardScaler
    >>> scaler = StandardScaler(subset=["age", "income"])

    Fit the transformer:

    >>> X = pl.DataFrame({"age": [20, 30, 40, 50],
    ...                    "income": [20000, 40000, 60000, 80000]})
    >>> _ = scaler.fit(X)

    Transform the DataFrame:

    >>> transformed_X = scaler.transform(X)
    >>> print(transformed_X)
    shape: (4, 2)
    ┌───────────┬───────────┐
    │ age       ┆ income    │
    │ ---       ┆ ---       │
    │ f64       ┆ f64       │
    ╞═══════════╪═══════════╡
    │ -1.341641 ┆ -1.341641 │
    │ -0.447214 ┆ -0.447214 │
    │ 0.447214  ┆ 0.447214  │
    │ 1.341641  ┆ 1.341641  │
    └───────────┴───────────┘

    """

    subset: ColumnSelection | None = None
    inplace: bool = True
    drop_columns: bool = True
    _offset: dict[str, float] = PrivateAttr(default_factory=dict)
    _scale: dict[str, float] = PrivateAttr(default_factory=dict)
    _column_mapping: dict[str, list[str]] = PrivateAttr(default_factory=dict)

    def fit(
        self, X: pl.DataFrame, y: pl.Series | None = None, sample_weight: Any = None
    ) -> "StandardScaler":
        """Fit the transformer by computing mean and standard deviation.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame to fit.
        y : pl.Series, default=None
            Target series (not used, present for sklearn compatibility).
        sample_weight : array-like of float, default=None
            One non-negative weight per row; a row of weight 0 is ignored. If None, every
            row counts equally.

        Returns
        -------
        StandardScaler
            The fitted transformer instance.
        """
        weights = None
        if sample_weight is not None:
            X, y, weights = weighted_rows(X, y, sample_weight)
        if not self._subset:
            self._subset = [
                col
                for col, dtype in zip(X.columns, X.dtypes, strict=False)
                if dtype.is_numeric()
            ]
        if not self.inplace:
            self._column_mapping = {col: [f"{col}__standard_scale"] for col in self._subset}
            self._output_dtypes = {new: X.schema[old] for old, news in self._column_mapping.items() for new in news}

        mean_std_exprs = []
        for col in self._subset:
            x = pl.col(col)
            mean = x.mean() if weights is None else weighted_mean(x)
            std = x.std(ddof=0) if weights is None else weighted_var(x).sqrt()
            mean_std_exprs += [mean.alias(f"{col}__mean"), std.alias(f"{col}__std")]

        if weights is not None:
            X = X.with_columns(weights)
        stats = X.select(mean_std_exprs).row(0)

        self._offset = {}
        self._scale = {}
        for i, col in enumerate(self._subset):
            mean_val = stats[i * 2]
            std_val = stats[i * 2 + 1]
            self._offset[col] = mean_val if mean_val is not None else 0.0
            self._scale[col] = 1.0 / std_val if std_val else 0.0

        return self

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Transform the input DataFrame by applying standard scaling.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame to transform.

        Returns
        -------
        pl.DataFrame
            Transformed DataFrame with standardized columns.
        """
        if self.inplace:
            assert self._subset is not None
            transformations = [
                (self._scale[col] * (pl.col(col) - self._offset[col])).alias(col)
                for col in self._subset
            ]
            return X.with_columns(transformations)

        transformations = [
            (self._scale[col] * (pl.col(col) - self._offset[col])).alias(new)
            for col, [new] in self._column_mapping.items()
        ]
        X = X.with_columns(transformations)
        if self.drop_columns:
            assert self._subset is not None
            return X.drop(self._subset)
        return X

    def inverse_transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Reverse the standard scaling.

        Parameters
        ----------
        X : pl.DataFrame
            DataFrame with scaled columns (output of ``transform``).

        Returns
        -------
        pl.DataFrame
            DataFrame with columns restored to their original scale.
        """
        def _inv_expr(scaled_col: str, orig_col: str) -> pl.Expr:
            scale = self._scale[orig_col]
            offset = self._offset[orig_col]
            if scale == 0.0:
                return pl.lit(offset).alias(orig_col)
            return (pl.col(scaled_col) / scale + offset).alias(orig_col)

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
