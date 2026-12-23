# SPDX-License-Identifier: Apache-2.0
from typing import Literal

import polars as pl

from ._base_encoder import COUNT, _BaseEncoder, _category_counts, _per_column


class OrdinalEncoder(_BaseEncoder):
    """
    Encodes categorical values as ordinal.

    Parameters
    ----------
    subset : list[str], default=None
        List of categorical columns to encode. If None, all string, categorical, and enum
        columns are selected. Boolean columns are not auto-detected - cast them to String
        first if you want them encoded.
    min_count : int | float, default=1
        Minimum count threshold for encoding categories. If >= 1, treated as absolute count; if < 1, treated as frequency.
    inplace : bool, default=True
        If True, replace original columns with encoded values.
        If False, create new columns with suffix '__ordinal_enc'.
    drop_columns : bool, default=True
        If inplace=False, whether to drop the original columns after encoding.
        Ignored when inplace=True.
    encoding_method : {"frequency", "ordered"}, default="frequency"
        How learned categories are ordered. ``"frequency"`` numbers them from the
        least to the most frequent. ``"ordered"`` numbers them by increasing mean of
        the target ``y`` (feature-engine's ``encoding_method="ordered"``) and needs
        ``y`` in ``fit``. Ties are broken by category.
    column_categories : dict[str, list[str]] or None, default=None
        Explicit category order per column, for true ordinals such as
        ``{"size": ["low", "medium", "high"]}``: the first category is encoded as 1.0,
        the next as 2.0, and so on. ``min_count`` does not apply to these columns. If
        ``subset`` is None, only these columns are encoded; otherwise the other
        ``subset`` columns use ``encoding_method``.

    Codes start at 1.0 for every method; 0.0 is the default encoding of unknown
    categories (see ``handle_unknown``).

    Examples
    --------
    Basic usage:

    >>> from gators.encoders import OrdinalEncoder
    >>> import polars as pl
    >>> X = pl.DataFrame({
    ...     "A": ["foo", "bar", "foo", "bar", "baz"],
    ...     "B": [True, False, True, True, False],
    ... })
    >>> encoder = OrdinalEncoder(inplace=False)
    >>> _ = encoder.fit(X)
    >>> transformed_X = encoder.transform(X)
    >>> print(transformed_X)
    shape: (5, 2)
    ┌───────┬────────────────┐
    │ B     ┆ A__ordinal_enc │
    │ ---   ┆ ---            │
    │ bool  ┆ f64            │
    ╞═══════╪════════════════╡
    │ true  ┆ 3.0            │
    │ false ┆ 2.0            │
    │ true  ┆ 3.0            │
    │ true  ┆ 2.0            │
    │ false ┆ 1.0            │
    └───────┴────────────────┘

    Drop columns:

    >>> encoder = OrdinalEncoder(drop_columns=False, inplace=False)
    >>> _ = encoder.fit(X)
    >>> transformed_X = encoder.transform(X)
    >>> print(transformed_X)
    shape: (5, 3)
    ┌─────┬───────┬────────────────┐
    │ A   ┆ B     ┆ A__ordinal_enc │
    │ --- ┆ ---   ┆ ---            │
    │ str ┆ bool  ┆ f64            │
    ╞═════╪═══════╪════════════════╡
    │ foo ┆ true  ┆ 3.0            │
    │ bar ┆ false ┆ 2.0            │
    │ foo ┆ true  ┆ 3.0            │
    │ bar ┆ true  ┆ 2.0            │
    │ baz ┆ false ┆ 1.0            │
    └─────┴───────┴────────────────┘

    Subset of columns:

    >>> encoder = OrdinalEncoder(subset=["A"], inplace=False)
    >>> _ = encoder.fit(X)
    >>> transformed_X = encoder.transform(X)
    >>> print(transformed_X)
    shape: (5, 2)
    ┌───────┬────────────────┐
    │ B     ┆ A__ordinal_enc │
    │ ---   ┆ ---            │
    │ bool  ┆ f64            │
    ╞═══════╪════════════════╡
    │ true  ┆ 3.0            │
    │ false ┆ 2.0            │
    │ true  ┆ 3.0            │
    │ true  ┆ 2.0            │
    │ false ┆ 1.0            │
    └───────┴────────────────┘

    >>> encoder = OrdinalEncoder(column_categories={"A": ["foo", "bar", "baz"]})
    >>> encoder.fit_transform(X)["A"].to_list()
    [1.0, 2.0, 1.0, 2.0, 3.0]

    """

    encoding_method: Literal["frequency", "ordered"] = "frequency"
    column_categories: dict[str, list[str]] | None = None

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> "OrdinalEncoder":
        """Fit the transformer by computing the ordinal mapping of each column.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame with categorical columns.
        y : pl.Series, default=None
            Target series. Required by ``encoding_method="ordered"``, otherwise unused.

        Returns
        -------
        OrdinalEncoder
            The fitted transformer instance.
        """
        given = self.column_categories or {}
        if not self._subset:
            self._subset = (
                list(given)
                if given
                else [
                    col for col, dtype in X.schema.items() if dtype.base_type() in self._CAT_DTYPES
                ]
            )
        extra = [col for col in given if col not in self._subset]
        if extra:
            raise ValueError(f"column_categories has columns {extra} that are not in subset.")
        learned = [col for col in self._subset if col not in given]
        if self.encoding_method == "ordered" and learned and y is None:
            raise ValueError(
                "OrdinalEncoder(encoding_method='ordered') requires a target 'y' in fit()."
            )
        n = len(X)
        threshold = self.min_count if self.min_count >= 1 else self.min_count * n
        if self.encoding_method == "ordered" and learned:
            assert y is not None
            X_y = X.select(learned).with_columns(pl.Series("__target__", y))

            def query(lf: pl.LazyFrame, col: str) -> pl.LazyFrame:
                key = pl.col(col)
                if X.schema[col].base_type() in (pl.Categorical, pl.Enum):
                    key = key.cast(pl.String)
                return (
                    lf.select(key, pl.col("__target__"))
                    .group_by(col)
                    .agg(pl.col("__target__").mean().alias("__mean__"), pl.len().alias(COUNT))
                    .filter(pl.col(COUNT) >= threshold)
                    .sort(["__mean__", col], nulls_last=True)
                )

            stats = dict(zip(learned, _per_column(X_y, learned, query), strict=True))
        else:
            stats = {
                col: d.sort([COUNT, col]).filter(pl.col(COUNT) >= threshold)
                for col, d in zip(learned, _category_counts(X, learned), strict=True)
            }
        self.mapping_ = {}
        for col in self._subset:
            categories = list(given[col]) if col in given else stats[col][col].to_list()
            self.mapping_[col] = {cat: float(i) for i, cat in enumerate(categories, start=1)}
        self._column_mapping = {col: [f"{col}__ordinal_enc"] for col in self._subset}
        targeted = (
            self._column_mapping.keys()
            if self.inplace
            else [name for names in self._column_mapping.values() for name in names]
        )
        self._declare_output_dtypes(targeted)

        return self
