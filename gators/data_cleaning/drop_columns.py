# SPDX-License-Identifier: Apache-2.0
import polars as pl

from ..transformer._base_transformer import ColumnSelection, _BaseTransformer


class DropColumns(_BaseTransformer):
    """
    Drops specified columns from a DataFrame.

    Parameters
    ----------
    subset : list[str] or polars selector
        List of column names to drop.

    Examples
    --------
    Create an instance of the DropColumns class:

    >>> import polars as pl
    >>> from gators.data_cleaning import DropColumns
    >>> drop_columns = DropColumns(subset=["col1", "col2"])

    Fit the transformer:

    >>> X = pl.DataFrame({"col1": [1, 2, 3],
    ...                    "col2": ["A", "B", "C"],
    ...                    "col3": [True, False, True]})
    >>> _ = drop_columns.fit(X)

    Transform the DataFrame:

    >>> transformed_X = drop_columns.transform(X)
    >>> print(transformed_X)
    shape: (3, 1)
    ┌───────┐
    │ col3  │
    │ ---   │
    │ bool  │
    ╞═══════╡
    │ true  │
    │ false │
    │ true  │
    └───────┘

    """

    subset: ColumnSelection

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> "DropColumns":
        """Fit the transformer (no-op for DropColumns).

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame.
        y : pl.Series, default=None
            Target series (not used, present for sklearn compatibility).

        Returns
        -------
        DropColumns
            The fitted transformer instance.
        """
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
        return X.drop(self._subset)
