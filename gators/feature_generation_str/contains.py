# SPDX-License-Identifier: Apache-2.0
import polars as pl
from pydantic import PrivateAttr

from ..transformer._base_transformer import _BaseTransformer
from ._utils import apply_lazily


class Contains(_BaseTransformer):
    """
    Generates Boolean columns indicating if substrings are
    contained within the original column values.

    Parameters
    ----------
    contains_dict : dict[str, list[str]]
        Mapping of column name to the substrings to look for. Each pair adds a
        ``'{col}__contains_{substring}'`` column: ``1.0`` if present, ``0.0`` if
        not and ``null`` for a null value.
    regex : bool, default=False
        Treat the substrings as regular expressions instead of literal text.
        ONNX export supports literal substrings only.

    Examples
    --------
    Create an instance of the Contains class:

    >>> import polars as pl
    >>> from gators.feature_generation_str import Contains
    >>> contains_dict = {'col1': ['sub1', 'sub2'], 'col2': ['sub3']}
    >>> transformer = Contains(contains_dict=contains_dict)

    Fit the transformer:

    >>> X = pl.DataFrame({"col1": ["sub1 here", None, "sub2 here"],
    ...                    "col2": [None, "sub3 inside", "no match"]})
    >>> _ = transformer.fit(X)

    Transform the dataframe:

    >>> transformed_X = transformer.transform(X)
    >>> print(transformed_X)
    shape: (3, 5)
    ┌───────────┬─────────────┬─────────────────────┬─────────────────────┬─────────────────────┐
    │ col1      ┆ col2        ┆ col1__contains_sub1 ┆ col1__contains_sub2 ┆ col2__contains_sub3 │
    │ ---       ┆ ---         ┆ ---                 ┆ ---                 ┆ ---                 │
    │ str       ┆ str         ┆ f64                 ┆ f64                 ┆ f64                 │
    ╞═══════════╪═════════════╪═════════════════════╪═════════════════════╪═════════════════════╡
    │ sub1 here ┆ null        ┆ 1.0                 ┆ 0.0                 ┆ null                │
    │ null      ┆ sub3 inside ┆ null                ┆ null                ┆ 1.0                 │
    │ sub2 here ┆ no match    ┆ 0.0                 ┆ 1.0                 ┆ 0.0                 │
    └───────────┴─────────────┴─────────────────────┴─────────────────────┴─────────────────────┘
    """

    contains_dict: dict[str, list[str]]
    regex: bool = False
    _column_mapping: dict[str, list[str]] = PrivateAttr(default_factory=dict)

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> "Contains":
        """Fit the transformer (no-op, but required for sklearn compatibility).

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame.
        y : pl.Series, default=None
            Target variable. Not used, present here for compatibility.

        Returns
        -------
        Contains
            Fitted transformer instance.
        """
        self._column_mapping = {
            col: [f"{col}__contains_{substring}" for substring in substrings]
            for col, substrings in self.contains_dict.items()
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
            .str.contains(substring, literal=not self.regex)
            .cast(pl.Float64)
            .alias(f"{col}__contains_{substring}")
            for col, substrings in self.contains_dict.items()
            for substring in substrings
        ]
        return apply_lazily(X, transformations)
