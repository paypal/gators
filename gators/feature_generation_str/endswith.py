# SPDX-License-Identifier: Apache-2.0
import polars as pl
from pydantic import PrivateAttr

from ..transformer._base_transformer import _BaseTransformer


class Endswith(_BaseTransformer):
    """
    Generates Boolean features indicating if substrings are
    at the end of the original column values.

    Examples
    --------
    Create an instance of the Endswith class:

    >>> import polars as pl
    >>> from gators.feature_generation_str import Endswith
    >>> endswith_dict = {'col1': ['end1', 'end2'], 'col2': ['end3']}
    >>> transformer = Endswith(endswith_dict=endswith_dict)

    Fit the transformer:

    >>> X = pl.DataFrame({"col1": ["this end1", None, "that end2"],
    ...                    "col2": [None, "one end3", "another no end"]})
    >>> _ = transformer.fit(X)

    Transform the dataframe:

    >>> transformed_X = transformer.transform(X)
    >>> print(transformed_X)
    shape: (3, 5)
    ┌───────────┬────────────────┬─────────────────────┬─────────────────────┬─────────────────────┐
    │ col1      ┆ col2           ┆ col1__endswith_end1 ┆ col1__endswith_end2 ┆ col2__endswith_end3 │
    │ ---       ┆ ---            ┆ ---                 ┆ ---                 ┆ ---                 │
    │ str       ┆ str            ┆ f64                 ┆ f64                 ┆ f64                 │
    ╞═══════════╪════════════════╪═════════════════════╪═════════════════════╪═════════════════════╡
    │ this end1 ┆ null           ┆ 1.0                 ┆ 0.0                 ┆ null                │
    │ null      ┆ one end3       ┆ null                ┆ null                ┆ 1.0                 │
    │ that end2 ┆ another no end ┆ 0.0                 ┆ 1.0                 ┆ 0.0                 │
    └───────────┴────────────────┴─────────────────────┴─────────────────────┴─────────────────────┘
    """

    endswith_dict: dict[str, list[str]]
    _column_mapping: dict[str, list[str]] = PrivateAttr(default_factory=dict)

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> "Endswith":
        """Fit the transformer (no-op, but required for sklearn compatibility).

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame.
        y : pl.Series, default=None
            Target variable. Not used, present here for compatibility.

        Returns
        -------
        Endswith
            Fitted transformer instance.
        """
        self._column_mapping = {
            col: [f"{col}__endswith_{suffix}" for suffix in suffixes]
            for col, suffixes in self.endswith_dict.items()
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
            .str.ends_with(substring)
            .cast(pl.Float64)
            .alias(f"{col}__endswith_{substring}")
            for col, substrings in self.endswith_dict.items()
            for substring in substrings
        ]
        return X.with_columns(transformations)
