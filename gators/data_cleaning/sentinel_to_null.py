# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import math
from typing import Annotated, Any

import polars as pl
from pydantic import Field, PrivateAttr

from ..transformer._base_transformer import ColumnSelection, _BaseTransformer


def _is_string_like(dtype: Any) -> bool:
    return dtype == pl.String or isinstance(dtype, (pl.Categorical, pl.Enum))


class SentinelToNull(_BaseTransformer):
    """Convert sentinel values such as ``-999``, ``"N/A"`` or ``inf`` to null.

    Real data often encodes missing values with a placeholder. The imputers and
    ``IsNull`` only see nulls, so this transformer turns the placeholders into nulls
    first. Each column is matched only against the sentinels of its own kind:

    - numeric sentinels apply to numeric columns (integer columns only match whole
      numbers); ``float("nan")`` turns NaN into null in float columns and
      ``float("inf")`` / ``float("-inf")`` match infinities;
    - string sentinels apply to String, Categorical and Enum columns (an Enum
      column only matches sentinels that are among its categories).

    Matching is exact: strings are compared as they are, without stripping or
    case folding. Column dtypes are preserved.

    Parameters
    ----------
    values : list[int | float | str]
        Sentinel values to convert to null. Must not be empty.
    subset : list[str], polars selector or None, default=None
        Columns to clean. When ``None``, every numeric column is selected if
        ``values`` holds a number, and every String, Categorical and Enum column is
        selected if ``values`` holds a string.

    Examples
    --------
    >>> import polars as pl
    >>> from gators.data_cleaning import SentinelToNull
    >>> X = pl.DataFrame({
    ...     "A": [1.0, -999.0, float("inf"), 4.0],
    ...     "B": [1, -999, 3, 4],
    ...     "C": ["x", "N/A", "", "y"],
    ... })
    >>> transformer = SentinelToNull(values=[-999, float("inf"), "N/A", ""])
    >>> transformer.fit_transform(X)
    shape: (4, 3)
    ┌──────┬──────┬──────┐
    │ A    ┆ B    ┆ C    │
    │ ---  ┆ ---  ┆ ---  │
    │ f64  ┆ i64  ┆ str  │
    ╞══════╪══════╪══════╡
    │ 1.0  ┆ 1    ┆ x    │
    │ null ┆ null ┆ null │
    │ null ┆ 3    ┆ null │
    │ 4.0  ┆ 4    ┆ y    │
    └──────┴──────┴──────┘
    """

    values: Annotated[list[int | float | str], Field(min_length=1)]
    subset: ColumnSelection | None = None
    _sentinels: dict[str, list[Any]] = PrivateAttr(default_factory=dict)
    _nan_columns: list[str] = PrivateAttr(default_factory=list)
    _string_columns: list[str] = PrivateAttr(default_factory=list)

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> SentinelToNull:
        """Fit the transformer by matching each column with its applicable sentinels.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame.
        y : pl.Series, default=None
            Target series (not used, present for sklearn compatibility).

        Returns
        -------
        SentinelToNull
            The fitted transformer instance.
        """
        numbers = [v for v in self.values if not isinstance(v, str)]
        strings = [v for v in self.values if isinstance(v, str)]
        has_nan = any(isinstance(v, float) and math.isnan(v) for v in numbers)
        finite_or_inf = [v for v in numbers if not (isinstance(v, float) and math.isnan(v))]
        whole = [int(v) for v in finite_or_inf if not math.isinf(v) and float(v).is_integer()]

        if self._subset is None:
            self._subset = [
                col
                for col, dtype in X.schema.items()
                if (numbers and dtype.is_numeric()) or (strings and _is_string_like(dtype))
            ]

        self._sentinels = {}
        self._nan_columns = []
        self._string_columns = []
        for col in self._subset:
            dtype = X.schema[col]
            if dtype.is_float():
                matched: list[Any] = [float(v) for v in finite_or_inf]
                if has_nan:
                    self._nan_columns.append(col)
            elif dtype.is_integer():
                matched = whole
            elif isinstance(dtype, pl.Enum):
                categories = set(dtype.categories.to_list())
                matched = [v for v in strings if v in categories]
                self._string_columns.append(col)
            elif _is_string_like(dtype):
                matched = list(strings)
                self._string_columns.append(col)
            else:
                matched = []
            if matched:
                self._sentinels[col] = matched
        return self

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Replace the sentinel values with null.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame.

        Returns
        -------
        pl.DataFrame
            DataFrame with sentinel values replaced by null.
        """
        exprs = []
        for col in dict.fromkeys([*self._sentinels, *self._nan_columns]):
            mask: pl.Expr | None = None
            if col in self._sentinels:
                mask = pl.col(col).is_in(self._sentinels[col])
            if col in self._nan_columns:
                mask = pl.col(col).is_nan() if mask is None else mask | pl.col(col).is_nan()
            assert mask is not None
            exprs.append(pl.when(mask).then(None).otherwise(pl.col(col)).alias(col))
        return X.with_columns(exprs)
