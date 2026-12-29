# SPDX-License-Identifier: Apache-2.0
import polars as pl
from pydantic import PrivateAttr

from ..transformer._base_transformer import _BaseTransformer


class Startswith(_BaseTransformer):
    """
    Generates Boolean features to indicate if strings in the
    original columns start with specified substrings.

    Examples
    --------
    Create an instance of the Startswith class:

    >>> import polars as pl
    >>> from gators.feature_generation_str import Startswith
    >>> startswith_dict = {'col1': ['pre1', 'pre2'], 'col2': ['pre3']}
    >>> transformer = Startswith(startswith_dict=startswith_dict)

    Fit the transformer:

    >>> X = pl.DataFrame({"col1": ["pre1_sample", None, "pre2_sample"],
    ...                     "col2": [None, "pre3_sample", "no_match"]})
    >>> _ = transformer.fit(X)

    Transform the DataFrame:

    >>> transformed_X = transformer.transform(X)
    >>> print(transformed_X)
    shape: (3, 5)
    ┌─────────────┬─────────────┬───────────────────────┬───────────────────────┬──────────────────────┐
    │ col1        ┆ col2        ┆ col1__startswith_pre1 ┆ col1__startswith_pre2 ┆ col2__startswith_pre │
    │ ---         ┆ ---         ┆ ---                   ┆ ---                   ┆ 3                    │
    │ str         ┆ str         ┆ f64                   ┆ f64                   ┆ ---                  │
    │             ┆             ┆                       ┆                       ┆ f64                  │
    ╞═════════════╪═════════════╪═══════════════════════╪═══════════════════════╪══════════════════════╡
    │ pre1_sample ┆ null        ┆ 1.0                   ┆ 0.0                   ┆ null                 │
    │ null        ┆ pre3_sample ┆ null                  ┆ null                  ┆ 1.0                  │
    │ pre2_sample ┆ no_match    ┆ 0.0                   ┆ 1.0                   ┆ 0.0                  │
    └─────────────┴─────────────┴───────────────────────┴───────────────────────┴──────────────────────┘
    """

    startswith_dict: dict[str, list[str]]
    _column_mapping: dict[str, list[str]] = PrivateAttr(default_factory=dict)

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> "Startswith":
        """Fit the transformer (no-op, but required for sklearn compatibility).

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame.
        y : pl.Series, default=None
            Target variable. Not used, present here for compatibility.

        Returns
        -------
        Startswith
            Fitted transformer instance.
        """
        self._column_mapping = {
            col: [f"{col}__startswith_{prefix}" for prefix in prefixes]
            for col, prefixes in self.startswith_dict.items()
        }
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
        transformations = [
            pl.col(col)
            .str.starts_with(substring)
            .cast(pl.Float64)
            .alias(f"{col}__startswith_{substring}")
            for col, substrings in self.startswith_dict.items()
            for substring in substrings
        ]
        return X.with_columns(*transformations)
