# SPDX-License-Identifier: Apache-2.0
import polars as pl
from pydantic import PrivateAttr

from ..encoders._base_encoder import OUTPUT_DTYPES, OutputDType
from ..transformer._base_transformer import ColumnSelection, _BaseTransformer


class IsNull(_BaseTransformer):
    """
    Creates boolean features indicating whether values are null for specified columns.

    Parameters
    ----------
    subset : list[str], polars selector or None, default=None
        List of column names to check for null values.
        If None, all columns in the DataFrame are used.
    dtype : str, default="float64"
        Data type of the indicator columns: "float64", "float32", "int8", "int16",
        "int32", "int64", "uint8", "uint16", "uint32", "uint64" or "boolean".

    Examples
    --------
    >>> from gators.feature_generation import IsNull
    >>> import polars as pl

    >>> X ={'A': [1, None, 3, 4],
    ...         'B': [4, 3, None, 1],
    ...         'C': [1, 2, 1, 2]}
    >>> X = pl.DataFrame(X)

    >>> transformer = IsNull(subset=['A', 'B'], dtype='boolean')
    >>> transformer.fit(X)
    IsNull(subset=['A', 'B'], dtype='boolean')
    >>> result = transformer.transform(X)
    >>> result
    shape: (4, 5)
    ┌──────┬──────┬─────┬────────────┬────────────┐
    │ A    ┆ B    ┆ C   ┆ A__is_null ┆ B__is_null │
    │ ---  ┆ ---  ┆ --- ┆ ---        ┆ ---        │
    │ i64  ┆ i64  ┆ i64 ┆ bool       ┆ bool       │
    ╞══════╪══════╪═════╪════════════╪════════════╡
    │ 1    ┆ 4    ┆ 1   ┆ false      ┆ false      │
    │ null ┆ 3    ┆ 2   ┆ true       ┆ false      │
    │ 3    ┆ null ┆ 1   ┆ false      ┆ true       │
    │ 4    ┆ 1    ┆ 2   ┆ false      ┆ false      │
    └──────┴──────┴─────┴────────────┴────────────┘
    """

    subset: ColumnSelection | None = None
    dtype: OutputDType = "float64"
    _column_mapping: dict[str, list[str]] = PrivateAttr(default_factory=dict)

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> "IsNull":
        """Fit the transformer by generating column name mappings.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame.
        y : pl.Series, default=None
            Target variable. Not used, present here for compatibility.

        Returns
        -------
        IsNull
            Fitted transformer instance.
        """
        if self._subset is None:
            self._subset = X.columns

        self._column_mapping = {col: [f"{col}__is_null"] for col in self._subset}
        self._output_dtypes = {
            new: OUTPUT_DTYPES[self.dtype]
            for names in self._column_mapping.values()
            for new in names
        }
        return self

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Transform the input DataFrame by adding is_null indicator columns.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame to transform.

        Returns
        -------
        pl.DataFrame
            Transformed DataFrame with additional is_null columns.
        """
        if self._subset is None:
            return X  # pragma: no cover
        dtype = OUTPUT_DTYPES[self.dtype]
        new_columns = [
            pl.col(col).is_null().cast(dtype).alias(self._column_mapping[col][0])
            for col in self._subset
        ]
        return X.with_columns(new_columns)
