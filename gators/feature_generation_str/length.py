# SPDX-License-Identifier: Apache-2.0
import polars as pl
from pydantic import PrivateAttr

from ..transformer._base_transformer import ColumnSelection, _BaseTransformer


class Length(_BaseTransformer):
    """
    Generates features based on the length of the variables.

    Parameters
    ----------
    subset : list[str], polars selector or None, default=None
        List of columns to calculate length for.

    Examples
    --------
    >>> import polars as pl
    >>> from gators.feature_generation_str import Length

    >>> # Sample data
    >>> X =pl.DataFrame({
    ...     'A': ['cat', 'dog', 'cat', 'dog', 'cat'],
    ...     'B': ['yes', 'no', 'yes', 'no', 'yes'],
    ...     'C': ['quick', 'brown', 'fox', 'jumps', 'over']
    ... })

    >>> # Calculate lengths with default parameters
    >>> encoder = Length()
    >>> _ = encoder.fit(X)
    >>> transformed_X =encoder.transform(X)
    >>> print(transformed_X)
    shape: (5, 6)
    ┌─────┬─────┬───────┬───────────┬───────────┬───────────┐
    │ A   ┆ B   ┆ C     ┆ A__length ┆ B__length ┆ C__length │
    │ --- ┆ --- ┆ ---   ┆ ---       ┆ ---       ┆ ---       │
    │ str ┆ str ┆ str   ┆ f64       ┆ f64       ┆ f64       │
    ╞═════╪═════╪═══════╪═══════════╪═══════════╪═══════════╡
    │ cat ┆ yes ┆ quick ┆ 3.0       ┆ 3.0       ┆ 5.0       │
    │ dog ┆ no  ┆ brown ┆ 3.0       ┆ 2.0       ┆ 5.0       │
    │ cat ┆ yes ┆ fox   ┆ 3.0       ┆ 3.0       ┆ 3.0       │
    │ dog ┆ no  ┆ jumps ┆ 3.0       ┆ 2.0       ┆ 5.0       │
    │ cat ┆ yes ┆ over  ┆ 3.0       ┆ 3.0       ┆ 4.0       │
    └─────┴─────┴───────┴───────────┴───────────┴───────────┘

    >>> # Calculate lengths with columns as a subset
    >>> encoder = Length(subset=['B'])
    >>> _ = encoder.fit(X)
    >>> transformed_X =encoder.transform(X)
    >>> print(transformed_X)
    shape: (5, 4)
    ┌─────┬─────┬───────┬───────────┐
    │ A   ┆ B   ┆ C     ┆ B__length │
    │ --- ┆ --- ┆ ---   ┆ ---       │
    │ str ┆ str ┆ str   ┆ f64       │
    ╞═════╪═════╪═══════╪═══════════╡
    │ cat ┆ yes ┆ quick ┆ 3.0       │
    │ dog ┆ no  ┆ brown ┆ 2.0       │
    │ cat ┆ yes ┆ fox   ┆ 3.0       │
    │ dog ┆ no  ┆ jumps ┆ 2.0       │
    │ cat ┆ yes ┆ over  ┆ 3.0       │
    └─────┴─────┴───────┴───────────┘
    """

    subset: ColumnSelection | None = None
    _column_mapping: dict[str, list[str]] = PrivateAttr(default_factory=dict)

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> "Length":
        """Fit the transformer by identifying categorical columns and generating column mappings.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame.
        y : pl.Series, default=None
            Target variable. Not used, present here for compatibility.

        Returns
        -------
        Length
            Fitted transformer instance.
        """
        if not self._subset:
            self._subset = [
                col for col, dtype in X.schema.items() if dtype in [pl.String, pl.Boolean, pl.Enum]
            ]
        self._column_mapping = {col: [f"{col}__length"] for col in self._subset}
        self._output_dtypes = {
            new: pl.Float64 for names in self._column_mapping.values() for new in names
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

        transformations = [
            pl.col(col).str.len_chars().cast(pl.Float64).alias(self._column_mapping[col][0])
            for col in self._subset
        ]
        return X.with_columns(transformations)
