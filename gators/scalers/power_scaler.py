# SPDX-License-Identifier: Apache-2.0
import polars as pl
from pydantic import PrivateAttr

from ..transformer._base_transformer import ColumnSelection, _BaseTransformer


class PowerScaler(_BaseTransformer):
    """
    Scales numeric features using power transformation X^power.

    Applies a power transformation to selected features. Useful for reducing
    skewness or adjusting the scale of features. Common power values:

    - power < 1: compress large values (e.g., 0.5 for square root)
    - power > 1: expand large values (e.g., 2 for squaring)

    Parameters
    ----------
    subset : list[str], polars selector or None, default=None
        List of numeric column names to transform. If None, all numeric columns
        (Float64, Int64, Float32, Int32) are automatically selected.
    power : float, default=0.5
        The power exponent to apply. Default is 0.5 (square root).
    inplace : bool, default=True
        If True, transform values in the original columns (keep original column names).
        If False, create new columns with suffix ``__power_{power}``.
    drop_columns : bool, default=True
        If ``inplace=False``, whether to drop the original columns after transformation.
        Ignored when ``inplace=True``.

    Examples
    --------
    Create an instance of the PowerScaler class:

    >>> import polars as pl
    >>> from gators.scalers import PowerScaler
    >>> scaler = PowerScaler(subset=["sales", "revenue"], power=0.5)

    Fit the transformer:

    >>> X = pl.DataFrame({"sales": [100, 400, 900, 1600],
    ...                    "revenue": [1000, 4000, 9000, 16000]})
    >>> scaler.fit(X)

    Transform the DataFrame:

    >>> transformed_X = scaler.transform(X)
    >>> print(transformed_X)
    shape: (4, 2)
    ┌──────────────────┬─────────────────────┐
    │ sales__power_0.5 ┆ revenue__power_0.5  │
    │ ---              ┆ ---                 │
    │ f64              ┆ f64                 │
    ├──────────────────┼─────────────────────┤
    │ 10.0             ┆ 31.62               │
    │ 20.0             ┆ 63.25               │
    │ 30.0             ┆ 94.87               │
    │ 40.0             ┆ 126.49              │
    └──────────────────┴─────────────────────┘

    >>> # Square transformation
    >>> scaler2 = PowerScaler(subset=["count"], power=2.0)
    >>> X2 = pl.DataFrame({"count": [1, 2, 3, 4]})
    >>> scaler2.fit(X2)
    >>> scaler2.transform(X2)
    shape: (4, 1)
    ┌────────────────┐
    │ count__power_2 │
    │ ---            │
    │ f64            │
    ├────────────────┤
    │ 1.0            │
    │ 4.0            │
    │ 9.0            │
    │ 16.0           │
    └────────────────┘
    """

    subset: ColumnSelection | None = None
    power: float = 0.5
    inplace: bool = True
    drop_columns: bool = True
    _column_mapping: dict[str, list[str]] = PrivateAttr(default_factory=dict)

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> "PowerScaler":
        """Fit the transformer by storing column names.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame to fit.
        y : pl.Series, default=None
            Target series (not used, present for sklearn compatibility).

        Returns
        -------
        PowerScaler
            The fitted transformer instance.
        """
        if not self._subset:
            # Use set for O(1) dtype lookup instead of list O(n) lookup
            self._subset = [
                col for col, dtype in zip(X.columns, X.dtypes, strict=False) if dtype.is_numeric()
            ]

        # Format power value for column naming
        power_str = str(self.power).replace(".", "_")
        if not self.inplace:
            self._column_mapping = {col: [f"{col}__power_{power_str}"] for col in self._subset}
            self._output_dtypes = {new: X.schema[old] for old, news in self._column_mapping.items() for new in news}
        return self

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Transform the input DataFrame by applying power transformation.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame to transform.

        Returns
        -------
        pl.DataFrame
            Transformed DataFrame with power-transformed columns.
        """
        if self.inplace:
            assert self._subset is not None
            transformations = [
                (pl.col(col) ** self.power).alias(col) for col in self._subset
            ]
            return X.with_columns(transformations)

        transformations = [
            (pl.col(col) ** self.power).alias(new) for col, [new] in self._column_mapping.items()
        ]
        X = X.with_columns(transformations)
        if self.drop_columns:
            assert self._subset is not None
            return X.drop(self._subset)
        return X

    def inverse_transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Reverse the power transformation.

        Parameters
        ----------
        X : pl.DataFrame
            DataFrame with power-transformed columns (output of ``transform``).

        Returns
        -------
        pl.DataFrame
            DataFrame with columns restored to their original scale.

        Raises
        ------
        ValueError
            If ``power`` is 0 (transformation is not invertible).
        """
        if self.power == 0:
            raise ValueError("Cannot invert PowerScaler with power=0.")
        if self.inplace:
            assert self._subset is not None
            exprs = [
                (pl.col(col) ** (1.0 / self.power)).alias(col) for col in self._subset
            ]
            return X.with_columns(exprs)
        reverse_map = {v: k for k, values in self._column_mapping.items() for v in values}
        exprs = [
            (pl.col(new) ** (1.0 / self.power)).alias(orig)
            for new, orig in reverse_map.items()
            if new in X.columns
        ]
        X = X.with_columns(exprs)
        if self.drop_columns:
            return X.drop([c for c in reverse_map if c in X.columns])
        return X
