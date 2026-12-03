# SPDX-License-Identifier: Apache-2.0
from itertools import combinations_with_replacement

import polars as pl
from pydantic import Field

from ..transformer._base_transformer import ColumnSelection, _BaseTransformer


class PolynomialFeatures(_BaseTransformer):
    """
    Generates polynomial and interaction features.

    Parameters
    ----------
    subset : list[str], polars selector or None, default=None
        Subset of columns to transform. If None, all columns
        except strings and booleans.
    degree : int, default=2
        The degree of the polynomial features.
    interaction_only : bool, default=False
        If True, only interaction features are produced.
    include_bias : bool, default=True
        If True, include a bias column (column of ones).

    Examples
    --------
    **Example 1: Degree 2 polynomial with bias term**

    >>> from gators.feature_generation import PolynomialFeatures
    >>> import polars as pl
    >>> X = pl.DataFrame({'A': [1, 2], 'B': [3, 4]})
    >>> transformer = PolynomialFeatures(degree=2, include_bias=True)
    >>> _ = transformer.fit(X)
    >>> transformer.transform(X)
    shape: (2, 6)
    ┌─────┬─────┬──────┬──────┬──────┬──────┐
    │ A   ┆ B   ┆ bias ┆ A__A ┆ A__B ┆ B__B │
    │ --- ┆ --- ┆ ---  ┆ ---  ┆ ---  ┆ ---  │
    │ i64 ┆ i64 ┆ i32  ┆ f64  ┆ f64  ┆ f64  │
    ╞═════╪═════╪══════╪══════╪══════╪══════╡
    │ 1   ┆ 3   ┆ 1    ┆ 1.0  ┆ 3.0  ┆ 9.0  │
    │ 2   ┆ 4   ┆ 1    ┆ 4.0  ┆ 8.0  ┆ 16.0 │
    └─────┴─────┴──────┴──────┴──────┴──────┘

    **Example 2: Polynomial on subset of columns**

    >>> transformer = PolynomialFeatures(subset=['A'], degree=2)
    >>> _ = transformer.fit(X)
    >>> transformer.transform(X)
    shape: (2, 3)
    ┌─────┬─────┬──────┐
    │ A   ┆ B   ┆ A__A │
    │ --- ┆ --- ┆ ---  │
    │ i64 ┆ i64 ┆ f64  │
    ╞═════╪═════╪══════╡
    │ 1   ┆ 3   ┆ 1.0  │
    │ 2   ┆ 4   ┆ 4.0  │
    └─────┴─────┴──────┘

    **Example 3: Interaction features only**

    >>> transformer = PolynomialFeatures(degree=2, interaction_only=True)
    >>> _ = transformer.fit(X)
    >>> transformer.transform(X)
    shape: (2, 3)
    ┌─────┬─────┬──────┐
    │ A   ┆ B   ┆ A__B │
    │ --- ┆ --- ┆ ---  │
    │ i64 ┆ i64 ┆ f64  │
    ╞═════╪═════╪══════╡
    │ 1   ┆ 3   ┆ 3.0  │
    │ 2   ┆ 4   ┆ 8.0  │
    └─────┴─────┴──────┘
    """

    subset: ColumnSelection | None = None
    degree: int = Field(default=2, gt=1)
    interaction_only: bool = False
    include_bias: bool = False
    _poly_terms: list[tuple[str, tuple[str, ...]]] = []

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> "PolynomialFeatures":
        """Fit the transformer by identifying columns to transform.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame.
        y : pl.Series, default=None
            Target variable. Not used, present here for compatibility.

        Returns
        -------
        PolynomialFeatures
            Fitted transformer instance.
        """
        if not self._subset:
            self._subset = [
                col
                for col, dtype in zip(X.columns, X.dtypes, strict=False)
                if dtype not in [pl.String, pl.Boolean]
            ]

        self._poly_terms = [
            ("__".join(combination), combination)
            for i in range(2, self.degree + 1)
            for combination in combinations_with_replacement(self._subset, i)
            if not self.interaction_only or len(set(combination)) == i
        ]
        self._output_dtypes = dict.fromkeys((name for name, _ in self._poly_terms), pl.Float64)
        if self.include_bias:
            self._output_dtypes["bias"] = pl.Int32
        return self

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Transform the input DataFrame by extracting specified components.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame to transform.

        Returns
        -------
        pl.DataFrame
            Transformed DataFrame.
        """
        transformations = []

        if self.include_bias:
            transformations.append(pl.lit(1).alias("bias"))

        if self._subset is None:
            return X  # pragma: no cover

        for new_col_name, combination in self._poly_terms:
            new_col_expr = pl.col(combination[0])
            for col in combination[1:]:
                new_col_expr = new_col_expr * pl.col(col)
            transformations.append(new_col_expr.cast(pl.Float64).alias(new_col_name))

        return X.with_columns(transformations)
