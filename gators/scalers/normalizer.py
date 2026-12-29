# SPDX-License-Identifier: Apache-2.0
from typing import Literal

import polars as pl
from pydantic import PrivateAttr

from ..transformer._base_transformer import ColumnSelection, _BaseTransformer


class Normalizer(_BaseTransformer):
    """
    Rescales each row of the selected columns to unit norm.

    Each row vector formed by the ``subset`` columns is divided by its norm:
    the sum of absolute values (``"l1"``), the Euclidean length (``"l2"``) or the
    largest absolute value (``"max"``). Rows with a zero norm are left unchanged.
    Equivalent to ``sklearn.preprocessing.Normalizer``. ``fit`` learns nothing
    beyond the columns, so the transform is stateless and row-wise.

    Parameters
    ----------
    norm : {"l1", "l2", "max"}, default="l2"
        Norm used to rescale each row.
    subset : list[str], polars selector or None, default=None
        Columns forming the row vector. If None, all numeric columns are used.
    inplace : bool, default=True
        If True, overwrite the original columns.
        If False, create new columns with suffix ``__normalized``.
    drop_columns : bool, default=True
        If ``inplace=False``, whether to drop the original columns after transformation.
        Ignored when ``inplace=True``.

    Examples
    --------
    >>> import polars as pl
    >>> from gators.scalers import Normalizer
    >>> X = pl.DataFrame({"A": [3.0, 1.0, 0.0], "B": [4.0, -1.0, 0.0]})
    >>> print(Normalizer().fit_transform(X))
    shape: (3, 2)
    ┌──────────┬───────────┐
    │ A        ┆ B         │
    │ ---      ┆ ---       │
    │ f64      ┆ f64       │
    ╞══════════╪═══════════╡
    │ 0.6      ┆ 0.8       │
    │ 0.707107 ┆ -0.707107 │
    │ 0.0      ┆ 0.0       │
    └──────────┴───────────┘

    Notes
    -----
    Nulls are ignored when computing the norm and stay null in the output.
    The transformed columns are Float64.
    """

    norm: Literal["l1", "l2", "max"] = "l2"
    subset: ColumnSelection | None = None
    inplace: bool = True
    drop_columns: bool = True
    _column_mapping: dict[str, list[str]] = PrivateAttr(default_factory=dict)

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> "Normalizer":
        """Fit the transformer by resolving the columns forming the row vector.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame to fit.
        y : pl.Series, default=None
            Target series (not used, present for sklearn compatibility).

        Returns
        -------
        Normalizer
            The fitted transformer instance.
        """
        if not self._subset:
            self._subset = [col for col, dtype in X.schema.items() if dtype.is_numeric()]
        self._column_mapping = {}
        if not self.inplace:
            self._column_mapping = {col: [f"{col}__normalized"] for col in self._subset}
        self._output_dtypes = {
            self._column_mapping.get(col, [col])[0]: pl.Float64 for col in self._subset
        }
        return self

    def _norm_expr(self) -> pl.Expr:
        assert self._subset is not None
        cols = [pl.col(c).cast(pl.Float64) for c in self._subset]
        if self.norm == "l1":
            norm = pl.sum_horizontal([c.abs() for c in cols])
        elif self.norm == "l2":
            norm = pl.sum_horizontal([c * c for c in cols]).sqrt()
        else:
            norm = pl.max_horizontal([c.abs() for c in cols]).fill_null(0.0)
        return pl.when(norm == 0).then(1.0).otherwise(norm)

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Transform the input DataFrame by dividing each row by its norm.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame to transform.

        Returns
        -------
        pl.DataFrame
            Transformed DataFrame.
        """
        assert self._subset is not None
        if not self._subset:
            return X
        names = {col: self._column_mapping.get(col, [col])[0] for col in self._subset}
        # Compute the row norm once in a temporary column: inlining it in every
        # output expression recomputes it per column (len(subset) times slower).
        norm = "__gators_row_norm__"
        while norm in X.columns:
            norm += "_"
        X = (
            X.lazy()
            .with_columns(self._norm_expr().alias(norm))
            .with_columns(
                [(pl.col(c).cast(pl.Float64) / pl.col(norm)).alias(names[c]) for c in self._subset]
            )
            .drop(norm)
            .collect()
        )
        if not self.inplace and self.drop_columns:
            return X.drop(self._subset)
        return X
