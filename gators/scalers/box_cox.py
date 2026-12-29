# SPDX-License-Identifier: Apache-2.0
from typing import Any

import polars as pl
from pydantic import PrivateAttr

from ..transformer._base_transformer import ColumnSelection, _BaseTransformer
from ..transformer._weights import weighted_rows
from ._power_lambda import estimate_lambdas, resolve_power_columns


class BoxCox(_BaseTransformer):
    """
    Applies the Box-Cox power transformation to numeric features.

    The Box-Cox transformation is a family of power transformations that
    can help normalize skewed data and stabilize variance. Unlike Yeo-Johnson,
    Box-Cox requires all values to be strictly positive (x > 0).

    For each feature x with parameter lambda:

    - If lambda != 0: (x^lambda - 1) / lambda
    - If lambda == 0: log(x)

    Lambdas that are not given are estimated in ``fit`` by maximum likelihood,
    as ``sklearn.preprocessing.PowerTransformer(method="box-cox")`` does. The
    lambdas used are available after fitting as ``lambdas_``.

    Parameters
    ----------
    lambdas : dict[str, int | float] or None, default=None
        Fixed lambda (power) per column. Lambda values typically range from -2 to 2.
        Columns listed here keep the given lambda; every other column to transform
        gets a lambda estimated from the data.
    subset : list[str], polars selector or None, default=None
        Columns to transform. If None, the keys of ``lambdas`` are used, or all
        numeric columns when ``lambdas`` is also None. Columns of ``lambdas`` that are
        not in ``subset`` are transformed too.
    inplace : bool, default=True
        If True, transform values in the original columns (keep original column names).
        If False, create new columns with suffix ``__boxcox``.
    drop_columns : bool, default=True
        If ``inplace=False``, whether to drop the original columns after transformation.
        Ignored when ``inplace=True``.

    Examples
    --------
    Create an instance of the BoxCox class:

    >>> import polars as pl
    >>> from gators.scalers import BoxCox
    >>> transformer = BoxCox(lambdas={"sales": 0.5, "price": 0.0})

    Fit the transformer:

    >>> X = pl.DataFrame({"sales": [10, 20, 30, 40],
    ...                    "price": [5, 15, 25, 35]})
    >>> _ = transformer.fit(X)

    Transform the DataFrame:

    >>> transformed_X = transformer.transform(X)
    >>> print(transformed_X)
    shape: (4, 2)
    ┌───────────┬──────────┐
    │ sales     ┆ price    │
    │ ---       ┆ ---      │
    │ f64       ┆ f64      │
    ╞═══════════╪══════════╡
    │ 4.324555  ┆ 1.609438 │
    │ 6.944272  ┆ 2.70805  │
    │ 8.954451  ┆ 3.218876 │
    │ 10.649111 ┆ 3.555348 │
    └───────────┴──────────┘

    Estimate the lambdas from the data instead:

    >>> transformer = BoxCox().fit(X)
    >>> sorted(transformer.lambdas_)
    ['price', 'sales']

    Notes
    -----
    All input values must be strictly positive (> 0). Negative or zero values
    will produce invalid results, and ``fit`` raises a ``ValueError`` when it has
    to estimate a lambda for such a column. Use Yeo-Johnson transformation if you
    need to handle zero or negative values. A column with fewer than two distinct
    non-null values gets an estimated lambda of 1.
    """

    lambdas: dict[str, int | float] | None = None
    subset: ColumnSelection | None = None
    inplace: bool = True
    drop_columns: bool = True
    _lambdas: dict[str, float] = PrivateAttr(default_factory=dict)
    _column_mapping: dict[str, list[str]] = PrivateAttr(default_factory=dict)

    def fit(
        self, X: pl.DataFrame, y: pl.Series | None = None, sample_weight: Any = None
    ) -> "BoxCox":
        """Fit the transformer by resolving the columns and estimating missing lambdas.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame to fit. All values in specified columns must be positive.
        y : pl.Series, default=None
            Target series (not used, present for sklearn compatibility).
        sample_weight : array-like of float, default=None
            One non-negative weight per row; a row of weight 0 is ignored. If None, every
            row counts equally.

        Returns
        -------
        BoxCox
            The fitted transformer instance.
        """
        weights = None
        if sample_weight is not None:
            X, y, weights = weighted_rows(X, y, sample_weight)
        self._subset = resolve_power_columns(X, self._subset, self.lambdas)
        fixed = self.lambdas or {}
        to_estimate = [col for col in self._subset if col not in fixed]
        if to_estimate:
            minima = X.select([pl.col(c).min() for c in to_estimate]).row(0)
            bad = [c for c, m in zip(to_estimate, minima, strict=True) if m is not None and m <= 0]
            if bad:
                raise ValueError(
                    f"BoxCox: cannot estimate lambda for columns with non-positive values: {bad}. "
                    "Use YeoJohnson or pass their lambdas explicitly."
                )
        estimated = estimate_lambdas(X, to_estimate, method="box-cox", weights=weights)
        self._lambdas = {
            col: float(fixed[col]) if col in fixed else estimated[col] for col in self._subset
        }
        self._column_mapping = {}
        if not self.inplace:
            self._column_mapping = {col: [f"{col}__boxcox"] for col in self._subset}
            self._output_dtypes = {
                new: X.schema[old] for old, news in self._column_mapping.items() for new in news
            }
        return self

    @property
    def lambdas_(self) -> dict[str, float]:
        """Lambda used for each column: the given one, or the one estimated by ``fit``.

        Raises
        ------
        NotFittedError
            If the transformer has not been fitted yet.
        """
        self.check_is_fitted()
        return dict(self._lambdas)

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Transform the input DataFrame by applying Box-Cox transformation.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame to transform. All values in specified columns
            must be strictly positive (> 0).

        Returns
        -------
        pl.DataFrame
            Transformed DataFrame with power-transformed columns.
        """
        if self.inplace:
            exprs = [
                (
                    pl.col(col).log().alias(col)
                    if lmbda == 0
                    else ((pl.col(col) ** lmbda - 1) / lmbda).alias(col)
                )
                for col, lmbda in self._lambdas.items()
            ]
            return X.with_columns(exprs)

        # Build all transformation expressions
        exprs = [
            (
                pl.col(col).log().alias(self._column_mapping[col][0])
                if lmbda == 0
                else ((pl.col(col) ** lmbda - 1) / lmbda).alias(self._column_mapping[col][0])
            )
            for col, lmbda in self._lambdas.items()
        ]
        X = X.with_columns(exprs)
        if self.drop_columns:
            return X.drop(self._subset)
        return X

    def inverse_transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Reverse the Box-Cox transformation.

        Parameters
        ----------
        X : pl.DataFrame
            DataFrame with Box-Cox-transformed columns (output of ``transform``).

        Returns
        -------
        pl.DataFrame
            DataFrame with columns restored to their original scale.
        """
        if self.inplace:
            exprs = []
            for col, lmbda in self._lambdas.items():
                if col not in X.columns:
                    continue
                if lmbda == 0:
                    expr = pl.col(col).exp().alias(col)
                else:
                    expr = ((pl.col(col) * lmbda + 1) ** (1.0 / lmbda)).alias(col)
                exprs.append(expr)
            return X.with_columns(exprs)
        reverse_map = {v: k for k, values in self._column_mapping.items() for v in values}
        exprs = []
        for new_col, orig_col in reverse_map.items():
            if new_col not in X.columns:
                continue
            lmbda = self._lambdas[orig_col]
            if lmbda == 0:
                expr = pl.col(new_col).exp().alias(orig_col)
            else:
                expr = ((pl.col(new_col) * lmbda + 1) ** (1.0 / lmbda)).alias(orig_col)
            exprs.append(expr)
        X = X.with_columns(exprs)
        if self.drop_columns:
            return X.drop([c for c in reverse_map if c in X.columns])
        return X
