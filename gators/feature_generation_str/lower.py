# SPDX-License-Identifier: Apache-2.0
import polars as pl
from pydantic import PrivateAttr

from ..transformer._base_transformer import ColumnSelection, _BaseTransformer


class Lower(_BaseTransformer):
    """
    Converts string and Boolean columns to lowercase.

    Examples
    --------
    Create an instance of the Lower class:

    >>> import polars as pl
    >>> from gators.feature_generation_str import Lower
    >>> lower = Lower(subset=["col1"], drop_columns=False, inplace=False)

    Fit the transformer:

    >>> X = pl.DataFrame({"col1": ["Hello", "WORLD"], "col2": [True, False]})
    >>> _ = lower.fit(X)

    Transform the dataframe:

    >>> transformed_X = lower.transform(X)
    >>> print(transformed_X)
    shape: (2, 3)
    ┌───────┬───────┬─────────────┐
    │ col1  ┆ col2  ┆ col1__lower │
    │ ---   ┆ ---   ┆ ---         │
    │ str   ┆ bool  ┆ str         │
    ╞═══════╪═══════╪═════════════╡
    │ Hello ┆ true  ┆ hello       │
    │ WORLD ┆ false ┆ world       │
    └───────┴───────┴─────────────┘

    If drop_columns is True, the original columns are dropped:

    >>> lower.drop_columns = True
    >>> transformed_X = lower.transform(X)
    >>> print(transformed_X)
    shape: (2, 2)
    ┌───────┬─────────────┐
    │ col2  ┆ col1__lower │
    │ ---   ┆ ---         │
    │ bool  ┆ str         │
    ╞═══════╪═════════════╡
    │ true  ┆ hello       │
    │ false ┆ world       │
    └───────┴─────────────┘

    """

    subset: ColumnSelection | None = None
    drop_columns: bool = True
    inplace: bool = True
    _column_mapping: dict[str, list[str]] = PrivateAttr(default_factory=dict)

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> "Lower":
        """Fit the transformer by identifying categorical columns and generating column mappings.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame.
        y : pl.Series, default=None
            Target variable. Not used, present here for compatibility.

        Returns
        -------
        Lower
            Fitted transformer instance.
        """
        if not self._subset:
            self._subset = [
                col for col, dtype in X.schema.items() if dtype in [pl.String, pl.Boolean, pl.Enum]
            ]
        if not self.inplace:
            self._column_mapping = {col: [f"{col}__lower"] for col in self._subset}
            self._output_dtypes = {
                new: pl.String for names in self._column_mapping.values() for new in names
            }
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
        if self._subset is None:
            return X  # pragma: no cover

        if self.inplace:
            transformations = [
                pl.col(col).cast(pl.String).str.to_lowercase() for col in self._subset
            ]
            return X.with_columns(transformations)

        transformations = [
            pl.col(col).cast(pl.String).str.to_lowercase().alias(new_col)
            for col, [new_col] in self._column_mapping.items()
        ]
        X = X.with_columns(transformations)
        if self.drop_columns and self._subset is not None:
            return X.drop(self._subset)
        return X
