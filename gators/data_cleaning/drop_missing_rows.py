# SPDX-License-Identifier: Apache-2.0
import math
from typing import Any, Literal

import polars as pl
from pydantic import Field

from ..transformer._base_transformer import (
    ColumnSelection,
    _BaseTransformer,
    _keep_all_rows,
    _RowFilterMixin,
    _schema,
)


class DropMissingRows(_RowFilterMixin, _BaseTransformer):
    """
    Remove rows with missing values, keeping ``X`` and ``y`` aligned.

    A value is missing when it is null, or NaN in a float column (as in
    ``NumericImputer``). The equivalent of ``feature_engine.imputation.DropMissingData``.

    Parameters
    ----------
    subset : list[str], polars selector or None, default=None
        Columns checked for missing values. If None, every column is checked, or only
        the columns with missing values in ``fit`` when ``missing_only=True``.
    how : {'any', 'all'}, default='any'
        Drop a row if any checked value is missing, or only if all of them are.
        Ignored when ``threshold`` is set.
    threshold : float or None, default=None
        Keep a row only if at least this fraction of its checked values are present,
        in (0, 1]. ``threshold=1`` is ``how='any'``; ``threshold=0.5`` keeps rows with
        at least half of the checked values present. Cannot be combined with
        ``how='all'``.
    missing_only : bool, default=False
        With ``subset=None``, check only the columns that had missing values in the
        frame passed to ``fit``. Ignored when ``subset`` is given. feature-engine
        defaults to True; gators defaults to plain complete-case filtering.

    Notes
    -----
    Use ``transform_x_y(X, y)`` to get the kept rows of ``y`` as well; ``gators.Pipeline``
    does this in ``fit``, ``fit_transform`` and ``transform_x_y``. ``transform(X)``
    removes the rows of ``X`` only, at training and at inference alike. There is no ONNX
    converter: removing rows cannot be expressed row by row.

    Examples
    --------
    >>> import polars as pl
    >>> from gators.data_cleaning import DropMissingRows
    >>> X = pl.DataFrame({
    ...     "a": [1.0, None, 3.0, float("nan")],
    ...     "b": ["x", "y", None, None],
    ... })
    >>> y = pl.Series("y", [0, 1, 0, 1])
    >>> dropper = DropMissingRows().fit(X, y)
    >>> Xt, yt = dropper.transform_x_y(X, y)
    >>> Xt["a"].to_list(), yt.to_list()
    ([1.0], [0])

    Drop only the rows where every checked value is missing:

    >>> DropMissingRows(how="all").fit_transform(X)["a"].to_list()
    [1.0, None, 3.0]

    Keep the rows with at least half of their values present:

    >>> DropMissingRows(threshold=0.5).fit_transform(X)["a"].to_list()
    [1.0, None, 3.0]
    """

    subset: ColumnSelection | None = None
    how: Literal["any", "all"] = "any"
    threshold: float | None = Field(default=None, gt=0.0, le=1.0)
    missing_only: bool = False

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> "DropMissingRows":
        """Resolve the columns checked for missing values.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame.
        y : pl.Series, default=None
            Target variable. Not used, present here for compatibility.

        Returns
        -------
        DropMissingRows
            Fitted transformer instance.

        Raises
        ------
        ValueError
            If ``threshold`` is combined with ``how='all'``, or a ``subset`` column is
            not in ``X``.
        """
        if self.threshold is not None and self.how == "all":
            raise ValueError("DropMissingRows: set either how='all' or threshold, not both.")
        if self._subset is not None:
            missing_cols = [c for c in self._subset if c not in X.columns]
            if missing_cols:
                raise ValueError(f"Subset columns {missing_cols} not found in DataFrame")
        elif self.missing_only:
            # null_count is metadata; only float columns need a NaN scan.
            counts = X.select(
                (_missing(c, dtype).sum() if dtype.is_float() else pl.col(c).null_count()).alias(c)
                for c, dtype in X.schema.items()
            ).row(0)
            self._subset = [c for c, n in zip(X.columns, counts, strict=True) if n]
        else:
            self._subset = list(X.columns)
        return self

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Remove the rows with missing values.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame.

        Returns
        -------
        pl.DataFrame
            The kept rows.
        """
        return X.filter(self._keep_expr(_schema(X)))

    def _keep_expr(self, schema: Any) -> pl.Expr:
        """Return an expression that is True for the rows ``transform`` keeps."""
        columns = self._subset or []
        if not columns:
            return _keep_all_rows()
        n_missing = pl.sum_horizontal(_missing(c, schema[c]).cast(pl.UInt32) for c in columns)
        if self.threshold is not None:
            # Integer count of present values needed, robust to float rounding (0.7 * 10).
            required = math.ceil(round(self.threshold * len(columns), 9))
            keep = (len(columns) - n_missing) >= required
        elif self.how == "all":
            keep = n_missing < len(columns)
        else:
            keep = n_missing == 0
        return keep


def _missing(column: str, dtype: pl.DataType) -> pl.Expr:
    """Return an expression that is True where ``column`` is null, or NaN for floats."""
    expr = pl.col(column).is_null()
    if dtype.is_float():
        expr = expr | pl.col(column).is_nan().fill_null(False)
    return expr
