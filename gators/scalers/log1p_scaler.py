# SPDX-License-Identifier: Apache-2.0
from typing import Literal

import polars as pl
from pydantic import PrivateAttr

from ..transformer._base_transformer import ColumnSelection, _BaseTransformer


class Log1pScaler(_BaseTransformer):
    """
    Applies log1p transformation log(1+x) with choice of base.

    Log1p transformation is useful for:

    - Reducing right skewness in data
    - Stabilizing variance
    - Converting multiplicative relationships to additive
    - Compressing large value ranges while handling zero values

    Supports three bases:

    - 'e': Natural log1p ln(1+X)
    - '10': Base-10 log1p log10(1+X)
    - '2': Base-2 log1p log2(1+X)

    Note: Values must be greater than -1. Values of -1 or below will
    result in null/inf values.

    Parameters
    ----------
    subset : list[str], polars selector or None, default=None
        List of numeric column names to transform. If None, all numeric columns
        (Float64, Int64, Float32, Int32) are automatically selected.
    base : Literal['e', '10', '2'], default='e'
        The logarithm base to use:
        - 'e': ln(1+X)
        - '10': log10(1+X)
        - '2': log2(1+X)
    inplace : bool, default=True
        If True, transform values in the original columns (keep original column names).
        If False, create new columns with a suffix based on the base
        (``__log1p``, ``__log1p_10``, or ``__log1p_2``).
    drop_columns : bool, default=True
        If ``inplace=False``, whether to drop the original columns after transformation.
        Ignored when ``inplace=True``.

    Examples
    --------
    Create an instance of the Log1pScaler class with natural log:

    >>> import polars as pl
    >>> from gators.scalers import Log1pScaler
    >>> scaler = Log1pScaler(subset=["sales", "revenue"], base="e")

    Fit the transformer:

    >>> X = pl.DataFrame({
    ...     "sales": [1, 10, 100, 1000],
    ...     "revenue": [10, 100, 1000, 10000]
    ... })
    >>> _ = scaler.fit(X)

    Transform the DataFrame:

    >>> transformed_X = scaler.transform(X)
    >>> print(transformed_X)
    shape: (4, 2)
    ┌──────────┬──────────┐
    │ sales    ┆ revenue  │
    │ ---      ┆ ---      │
    │ f64      ┆ f64      │
    ╞══════════╪══════════╡
    │ 0.693147 ┆ 2.397895 │
    │ 2.397895 ┆ 4.615121 │
    │ 4.615121 ┆ 6.908755 │
    │ 6.908755 ┆ 9.21044  │
    └──────────┴──────────┘

    >>> # Using log10
    >>> scaler10 = Log1pScaler(subset=["count"], base="10")
    >>> X2 = pl.DataFrame({"count": [1, 10, 100, 1000]})
    >>> _ = scaler10.fit(X2)
    >>> scaler10.transform(X2)
    shape: (4, 1)
    ┌──────────┐
    │ count    │
    │ ---      │
    │ f64      │
    ╞══════════╡
    │ 0.30103  │
    │ 1.041393 │
    │ 2.004321 │
    │ 3.000434 │
    └──────────┘

    >>> # Using log2
    >>> scaler2 = Log1pScaler(subset=["size"], base="2")
    >>> X3 = pl.DataFrame({"size": [1, 2, 4, 8, 16]})
    >>> _ = scaler2.fit(X3)
    >>> scaler2.transform(X3)
    shape: (5, 1)
    ┌──────────┐
    │ size     │
    │ ---      │
    │ f64      │
    ╞══════════╡
    │ 1.0      │
    │ 1.584963 │
    │ 2.321928 │
    │ 3.169925 │
    │ 4.087463 │
    └──────────┘
    """

    subset: ColumnSelection | None = None
    base: Literal["e", "10", "2"] = "e"
    inplace: bool = True
    drop_columns: bool = True
    _column_mapping: dict[str, list[str]] = PrivateAttr(default_factory=dict)

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> "Log1pScaler":
        """Fit the transformer by storing column names.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame to fit.
        y : pl.Series, default=None
            Target series (not used, present for sklearn compatibility).

        Returns
        -------
        Log1pScaler
            The fitted transformer instance.
        """
        if not self._subset:
            # Use set for O(1) dtype lookup instead of list O(n) lookup
            self._subset = [
                col for col, dtype in zip(X.columns, X.dtypes, strict=False) if dtype.is_numeric()
            ]

        # Create suffix based on base
        if self.base == "e":
            suffix = "log1p"
        elif self.base == "10":
            suffix = "log1p_10"
        else:  # '2'
            suffix = "log1p_2"

        if not self.inplace:
            self._column_mapping = {col: [f"{col}__{suffix}"] for col in self._subset}
            self._output_dtypes = {
                new: X.schema[old] for old, news in self._column_mapping.items() for new in news
            }
        return self

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Transform the input DataFrame by applying logarithm.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame to transform. Values should be positive.

        Returns
        -------
        pl.DataFrame
            Transformed DataFrame with log-transformed columns.

        Notes
        -----
        Zero and negative values will result in null or -inf values.
        """
        if self.base == "e":

            def log_func(col):
                return (pl.col(col) + 1).log()
        elif self.base == "10":

            def log_func(col):
                return (pl.col(col) + 1).log(base=10)
        else:  # '2'

            def log_func(col):
                return (pl.col(col) + 1).log(base=2)

        if self.inplace:
            assert self._subset is not None
            transformations = [log_func(col).alias(col) for col in self._subset]
            return X.with_columns(transformations)

        # Build all transformations using pre-selected function
        transformations = [log_func(col).alias(new) for col, [new] in self._column_mapping.items()]
        X = X.with_columns(transformations)
        if self.drop_columns:
            assert self._subset is not None
            return X.drop(self._subset)
        return X

    def inverse_transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Reverse the log1p transformation.

        Parameters
        ----------
        X : pl.DataFrame
            DataFrame with log-transformed columns (output of ``transform``).

        Returns
        -------
        pl.DataFrame
            DataFrame with columns restored to their original scale.
        """
        if self.inplace:
            assert self._subset is not None
            if self.base == "e":
                exprs = [(pl.col(col).exp() - 1).alias(col) for col in self._subset]
            elif self.base == "10":
                exprs = [(pl.lit(10.0) ** pl.col(col) - 1).alias(col) for col in self._subset]
            else:  # "2"
                exprs = [(pl.lit(2.0) ** pl.col(col) - 1).alias(col) for col in self._subset]
            return X.with_columns(exprs)
        reverse_map = {v: k for k, values in self._column_mapping.items() for v in values}
        if self.base == "e":
            exprs = [
                (pl.col(new).exp() - 1).alias(orig)
                for new, orig in reverse_map.items()
                if new in X.columns
            ]
        elif self.base == "10":
            exprs = [
                (pl.lit(10.0) ** pl.col(new) - 1).alias(orig)
                for new, orig in reverse_map.items()
                if new in X.columns
            ]
        else:  # "2"
            exprs = [
                (pl.lit(2.0) ** pl.col(new) - 1).alias(orig)
                for new, orig in reverse_map.items()
                if new in X.columns
            ]
        X = X.with_columns(exprs)
        if self.drop_columns:
            return X.drop([c for c in reverse_map if c in X.columns])
        return X
