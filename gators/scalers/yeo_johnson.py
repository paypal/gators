# SPDX-License-Identifier: Apache-2.0
from typing import Any

import polars as pl
from pydantic import PrivateAttr

from ..transformer._base_transformer import ColumnSelection, _BaseTransformer
from ..transformer._weights import weighted_rows
from ._power_lambda import estimate_lambdas, resolve_power_columns


class YeoJohnson(_BaseTransformer):
    """
    Applies the Yeo-Johnson power transformation to numeric features.

    The Yeo-Johnson transformation is a family of power transformations that
    can be applied to both positive and negative values (unlike Box-Cox which
    requires positive values). It can help normalize skewed data and stabilize
    variance.

    For each feature x with parameter lambda:

    - If x >= 0 and lambda != 0: ((x + 1)^lambda - 1) / lambda
    - If x >= 0 and lambda == 0: log(x + 1)
    - If x < 0 and lambda != 2: -((-x + 1)^(2-lambda) - 1) / (2 - lambda)
    - If x < 0 and lambda == 2: -log(-x + 1)

    Lambdas that are not given are estimated in ``fit`` by maximum likelihood,
    as ``sklearn.preprocessing.PowerTransformer(method="yeo-johnson")`` does. The
    lambdas used are available after fitting as ``lambdas_``. A column with fewer
    than two distinct non-null values gets an estimated lambda of 1 (identity).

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
        If False, create new columns with suffix ``__yeojohnson``.
    drop_columns : bool, default=True
        If ``inplace=False``, whether to drop the original columns after transformation.
        Ignored when ``inplace=True``.

    Examples
    --------
    Create an instance of the YeoJohnson class:

    >>> import polars as pl
    >>> from gators.scalers import YeoJohnson
    >>> transformer = YeoJohnson(lambdas={"sales": 0.5, "profit": 0.0})

    Fit the transformer:

    >>> X = pl.DataFrame({"sales": [10, 20, 30, 40],
    ...                    "profit": [-5, 5, 15, 25]})
    >>> _ = transformer.fit(X)

    Transform the DataFrame:

    >>> transformed_X = transformer.transform(X)
    >>> print(transformed_X)
    shape: (4, 2)
    ┌───────────┬──────────┐
    │ sales     ┆ profit   │
    │ ---       ┆ ---      │
    │ f64       ┆ f64      │
    ╞═══════════╪══════════╡
    │ 4.63325   ┆ -17.5    │
    │ 7.165151  ┆ 1.791759 │
    │ 9.135529  ┆ 2.772589 │
    │ 10.806248 ┆ 3.258097 │
    └───────────┴──────────┘

    Estimate the lambdas from the data instead:

    >>> transformer = YeoJohnson().fit(X)
    >>> sorted(transformer.lambdas_)
    ['profit', 'sales']

    """

    lambdas: dict[str, int | float] | None = None
    subset: ColumnSelection | None = None
    inplace: bool = True
    drop_columns: bool = True
    _lambdas: dict[str, float] = PrivateAttr(default_factory=dict)
    _column_mapping: dict[str, list[str]] = PrivateAttr(default_factory=dict)

    def fit(
        self, X: pl.DataFrame, y: pl.Series | None = None, sample_weight: Any = None
    ) -> "YeoJohnson":
        """Fit the transformer by resolving the columns and estimating missing lambdas.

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
        YeoJohnson
            The fitted transformer instance.
        """
        weights = None
        if sample_weight is not None:
            X, y, weights = weighted_rows(X, y, sample_weight)
        self._subset = resolve_power_columns(X, self._subset, self.lambdas)
        fixed = self.lambdas or {}
        estimated = estimate_lambdas(
            X,
            [col for col in self._subset if col not in fixed],
            method="yeo-johnson",
            weights=weights,
        )
        self._lambdas = {
            col: float(fixed[col]) if col in fixed else estimated[col] for col in self._subset
        }
        self._column_mapping = {}
        if not self.inplace:
            self._column_mapping = {col: [f"{col}__yeojohnson"] for col in self._subset}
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
        """Transform the input DataFrame by applying Yeo-Johnson transformation.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame to transform.

        Returns
        -------
        pl.DataFrame
            Transformed DataFrame with power-transformed columns.
        """
        exprs = []
        for col, lmbda in self._lambdas.items():
            new = self._column_mapping.get(col, [col])[0]  # inplace uses original name
            if lmbda == 0:
                expr = (
                    pl.when(pl.col(col) >= 0)
                    .then(pl.col(col).log1p())
                    .otherwise(-((-pl.col(col) + 1) ** (2 - lmbda) - 1) / (2 - lmbda))
                    .alias(new)
                )
            elif lmbda == 2:
                expr = (
                    pl.when(pl.col(col) >= 0)
                    .then(((pl.col(col) + 1) ** lmbda - 1) / lmbda)
                    .otherwise(-(-pl.col(col)).log1p())
                    .alias(new)
                )
            else:
                expr = (
                    pl.when(pl.col(col) >= 0)
                    .then(((pl.col(col) + 1) ** lmbda - 1) / lmbda)
                    .otherwise(-((-pl.col(col) + 1) ** (2 - lmbda) - 1) / (2 - lmbda))
                    .alias(new)
                )
            exprs.append(expr)

        X = X.with_columns(exprs)

        if not self.inplace and self.drop_columns:
            return X.drop(self._subset)
        return X

    def inverse_transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Reverse the Yeo-Johnson transformation.

        Parameters
        ----------
        X : pl.DataFrame
            DataFrame with Yeo-Johnson-transformed columns (output of ``transform``).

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
                y = pl.col(col)
                if lmbda == 0:
                    pos_branch = y.exp() - 1
                    neg_branch = 1 - (1 - 2 * y).sqrt()
                elif lmbda == 2:
                    pos_branch = (2 * y + 1).sqrt() - 1
                    neg_branch = 1 - (-y).exp()
                else:
                    pos_branch = (y * lmbda + 1) ** (1.0 / lmbda) - 1
                    neg_branch = 1 - (1 - y * (2 - lmbda)) ** (1.0 / (2 - lmbda))
                exprs.append(pl.when(y >= 0).then(pos_branch).otherwise(neg_branch).alias(col))
            return X.with_columns(exprs)
        reverse_map = {v: k for k, values in self._column_mapping.items() for v in values}
        exprs = []
        for new_col, orig_col in reverse_map.items():
            if new_col not in X.columns:
                continue
            lmbda = self._lambdas[orig_col]
            y = pl.col(new_col)
            if lmbda == 0:
                pos_branch = y.exp() - 1
                neg_branch = 1 - (1 - 2 * y).sqrt()
            elif lmbda == 2:
                pos_branch = (2 * y + 1).sqrt() - 1
                neg_branch = 1 - (-y).exp()
            else:
                pos_branch = (y * lmbda + 1) ** (1.0 / lmbda) - 1
                neg_branch = 1 - (1 - y * (2 - lmbda)) ** (1.0 / (2 - lmbda))
            exprs.append(pl.when(y >= 0).then(pos_branch).otherwise(neg_branch).alias(orig_col))
        X = X.with_columns(exprs)
        if self.drop_columns:
            return X.drop([c for c in reverse_map if c in X.columns])
        return X
