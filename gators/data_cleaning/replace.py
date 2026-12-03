# SPDX-License-Identifier: Apache-2.0
import polars as pl
from pydantic import PrivateAttr

from ..transformer._base_transformer import _BaseTransformer


class Replace(_BaseTransformer):
    """
    Replaces values in specified columns.

    Parameters
    ----------
    to_replace : dict[str, dict[str, any]]
        Nested dictionary specifying replacement mappings. Outer keys are column names,
        inner dictionaries map old values to new values.
    inplace : bool, default=True
        If True, replace values in the original columns.
        If False, create new columns with suffix '__replace'.
    drop_columns : bool, default=True
        If inplace=False, whether to drop the original columns after replacement.
        Ignored when inplace=True.

    Notes
    -----
    Each key of an inner dictionary is a regular expression, and every match is replaced.
    The replacements of a column are applied in order, each to the output of the previous
    one, so a later pattern can match text written by an earlier replacement.

    Examples
    --------
    >>> import polars as pl
    >>> from gators.data_cleaning import Replace
    >>> X = pl.DataFrame({
    ...     "col1": ["a", "a", "b", "c"],
    ...     "col2": ["x", "x", "x", "y"],
    ...     "col3": [1, 2, 3, 4]
    ... })

    Replace in place (the default). Only the columns in ``to_replace`` change:

    >>> replace_map = {
    ...     "col1": {"a": "alpha", "b": "bravo"},
    ...     "col2": {"x": "ex", "y": "why"}
    ... }
    >>> transformer = Replace(to_replace=replace_map)
    >>> _ = transformer.fit(X)
    >>> print(transformer.transform(X))
    shape: (4, 3)
    ┌───────┬──────┬──────┐
    │ col1  ┆ col2 ┆ col3 │
    │ ---   ┆ ---  ┆ ---  │
    │ str   ┆ str  ┆ i64  │
    ╞═══════╪══════╪══════╡
    │ alpha ┆ ex   ┆ 1    │
    │ alpha ┆ ex   ┆ 2    │
    │ bravo ┆ ex   ┆ 3    │
    │ c     ┆ why  ┆ 4    │
    └───────┴──────┴──────┘

    With ``inplace=False``, the replaced values go to new ``__replace`` columns; keep the
    original columns with ``drop_columns=False``:

    >>> transformer = Replace(
    ...     to_replace={"col1": {"a": "alpha", "b": "bravo"}}, inplace=False, drop_columns=False
    ... )
    >>> _ = transformer.fit(X)
    >>> print(transformer.transform(X))
    shape: (4, 4)
    ┌──────┬──────┬──────┬───────────────┐
    │ col1 ┆ col2 ┆ col3 ┆ col1__replace │
    │ ---  ┆ ---  ┆ ---  ┆ ---           │
    │ str  ┆ str  ┆ i64  ┆ str           │
    ╞══════╪══════╪══════╪═══════════════╡
    │ a    ┆ x    ┆ 1    ┆ alpha         │
    │ a    ┆ x    ┆ 2    ┆ alpha         │
    │ b    ┆ x    ┆ 3    ┆ bravo         │
    │ c    ┆ y    ┆ 4    ┆ c             │
    └──────┴──────┴──────┴───────────────┘
    """

    to_replace: dict[str, dict[str, str]]
    inplace: bool = True
    drop_columns: bool = True
    _column_mapping: dict[str, list[str]] = PrivateAttr(default_factory=dict)
    _columns: list[str] = PrivateAttr(default_factory=list)

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> "Replace":
        """Fit the transformer.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame.
        y : pl.Series, default=None
            Name of the target column (if needed).

        Returns
        -------
        Self
            The fitted transformer instance.
        """
        available_columns = X.columns
        self._columns = [col for col in list(self.to_replace.keys()) if col in available_columns]
        if not self.inplace:
            self._column_mapping = {col: [f"{col}__replace"] for col in self._columns}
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
        if self.inplace:
            transformations = []
            for col in self._columns:
                expr = pl.col(col)
                for old_val, new_val in self.to_replace[col].items():
                    expr = expr.str.replace_all(old_val, new_val)
                transformations.append(expr)
            return X.with_columns(transformations)

        transformations = []
        for col in self._columns:
            expr = pl.col(col)
            for old_val, new_val in self.to_replace[col].items():
                expr = expr.str.replace_all(old_val, new_val)
            transformations.append(expr.alias(self._column_mapping[col][0]))
        X = X.with_columns(transformations)
        if self.drop_columns:
            return X.drop(self._columns)
        return X
