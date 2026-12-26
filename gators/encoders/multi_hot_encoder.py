# SPDX-License-Identifier: Apache-2.0
from typing import Any, Literal

import polars as pl
from pydantic import PositiveFloat, PositiveInt, PrivateAttr

from ..transformer._base_transformer import ColumnSelection, _BaseTransformer, _schema
from ..transformer._nested import inner_dtype, list_columns, list_expr
from ._base_encoder import COUNT, OUTPUT_DTYPES, OutputDType, _count_threshold, _per_column


class MultiHotEncoder(_BaseTransformer):
    """
    Multi-hot encodes list columns: one indicator column per distinct element.

    The counterpart of ``OneHotEncoder`` for columns that hold several categories per
    row, such as tags, and of ``sklearn.preprocessing.MultiLabelBinarizer``.

    Parameters
    ----------
    subset : list[str], polars selector or None, default=None
        List or Array columns to encode. If None, all List and Array columns are selected.
    column_categories : dict[str, list], default=None
        Pre-defined categories for each column. If None, they are learned in ``fit``.
        When given, its keys replace ``subset``.
    min_count : PositiveInt | PositiveFloat, default=1
        Minimum number of rows that contain a category for it to be encoded. If >= 1,
        treated as an absolute count; if < 1, as a fraction of the rows.
    max_categories : PositiveInt or None, default=None
        Keep at most this many categories per column, the most frequent first.
    drop_columns : bool, default=True
        Whether to drop the original columns after encoding.
    handle_unknown : {"ignore", "error"}, default="ignore"
        What to do with elements that have no indicator column. ``"ignore"`` leaves them
        out and ``"error"`` raises a ``ValueError`` in ``transform``.
    handle_missing : {"value", "null", "error"}, default="value"
        How to encode a null list. ``"value"`` sets every indicator to 0, as for an empty
        list, ``"null"`` sets them to null and ``"error"`` raises a ``ValueError`` in
        ``transform``. Null elements inside a list are always ignored.
    dtype : str, default="float64"
        Data type of the indicator columns: "float64", "float32", "int8", "int16",
        "int32", "int64", "uint8", "uint16", "uint32", "uint64" or "boolean".

    Notes
    -----
    Indicators are named ``{col}__{category}`` and ordered by decreasing frequency, ties
    by value. A category repeated within a row counts once. List columns cannot be fed to
    ONNX Runtime as tensors, so this transformer has no ONNX converter.

    Examples
    --------
    >>> import polars as pl
    >>> from gators.encoders import MultiHotEncoder
    >>> X = pl.DataFrame({"id": [1, 2, 3], "tags": [["a", "b"], ["a"], None]})
    >>> MultiHotEncoder(dtype="uint8").fit_transform(X)
    shape: (3, 3)
    ┌─────┬─────────┬─────────┐
    │ id  ┆ tags__a ┆ tags__b │
    │ --- ┆ ---     ┆ ---     │
    │ i64 ┆ u8      ┆ u8      │
    ╞═════╪═════════╪═════════╡
    │ 1   ┆ 1       ┆ 1       │
    │ 2   ┆ 1       ┆ 0       │
    │ 3   ┆ 0       ┆ 0       │
    └─────┴─────────┴─────────┘
    """

    subset: ColumnSelection | None = None
    column_categories: dict[str, list[Any]] | None = None
    min_count: PositiveInt | PositiveFloat = 1
    max_categories: PositiveInt | None = None
    drop_columns: bool = True
    handle_unknown: Literal["ignore", "error"] = "ignore"
    handle_missing: Literal["value", "null", "error"] = "value"
    dtype: OutputDType = "float64"
    _column_categories: dict[str, list[Any]] = PrivateAttr(default_factory=dict)
    _column_mapping: dict[str, list[str]] = PrivateAttr(default_factory=dict)

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> "MultiHotEncoder":
        """Learn the categories of each list column.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame.
        y : pl.Series, default=None
            Target series (not used, present for sklearn compatibility).

        Returns
        -------
        MultiHotEncoder
            The fitted transformer instance.

        Raises
        ------
        TypeError
            If a selected column is not a List or Array column, or holds nested elements.
        ValueError
            If an indicator would have the name of another output column.
        """
        name = type(self).__name__
        schema = _schema(X)
        if self.column_categories is not None:
            self._subset = list(self.column_categories)
        self._subset = list_columns(name, schema, self._subset)
        nested = [c for c in self._subset if inner_dtype(schema[c]).is_nested()]
        if nested:
            raise TypeError(f"{name}: the elements of {nested} are nested; flatten them first.")

        if self.column_categories is not None:
            self._column_categories = {
                col: list(dict.fromkeys(cats)) for col, cats in self.column_categories.items()
            }
        else:
            threshold = _count_threshold(self.min_count, len(X))

            def query(lf: pl.LazyFrame, col: str) -> pl.LazyFrame:
                out = (
                    lf.select(list_expr(col, schema[col]).list.unique().explode())
                    .drop_nulls()
                    .group_by(col)
                    .agg(pl.len().alias(COUNT))
                    .filter(pl.col(COUNT) >= threshold)
                    .sort([COUNT, col], descending=[True, False])
                )
                return out if self.max_categories is None else out.head(self.max_categories)

            self._column_categories = {
                col: d[col].to_list()
                for col, d in zip(self._subset, _per_column(X, self._subset, query), strict=True)
            }

        self._column_mapping = {
            col: [f"{col}__{cat}" for cat in cats] for col, cats in self._column_categories.items()
        }
        names = [n for new in self._column_mapping.values() for n in new]
        kept = [c for c in X.columns if not (self.drop_columns and c in self._subset)]
        clashes = sorted({n for n in names if names.count(n) > 1} | set(names) & set(kept))
        if clashes:
            raise ValueError(f"{name}: duplicate output columns {clashes}.")
        self._output_dtypes = dict.fromkeys(names, OUTPUT_DTYPES[self.dtype])
        return self

    def _validate(self, X: pl.DataFrame, lists: dict[str, pl.Expr]) -> None:
        """Raise on null lists or unknown elements that the encoder is set to reject."""
        checks: list[tuple[str, pl.Expr]] = []
        for col, expr in lists.items():
            if self.handle_missing == "error":
                checks.append((f"{col!r} has null lists", expr.is_null().any()))
            if self.handle_unknown == "error":
                elements = expr.explode().drop_nulls()
                known = elements.is_in(self._column_categories[col])
                checks.append((f"{col!r} has unknown categories", known.not_().any()))
        if not checks:
            return
        found = X.lazy().select(e.alias(str(i)) for i, (_, e) in enumerate(checks)).collect()
        problems = [text for (text, _), bad in zip(checks, found.row(0), strict=True) if bad]
        if problems:
            raise ValueError(f"{type(self).__name__}: {'; '.join(problems)}.")

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Replace each list column by its indicator columns.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame to transform.

        Returns
        -------
        pl.DataFrame
            Transformed DataFrame.

        Raises
        ------
        ValueError
            If ``handle_unknown="error"`` and ``X`` has unknown elements, or
            ``handle_missing="error"`` and ``X`` has null lists.
        """
        schema = _schema(X)
        lists = {c: list_expr(c, self._input_dtypes[c], schema[c]) for c in self._column_mapping}
        self._validate(X, lists)
        dtype = OUTPUT_DTYPES[self.dtype]
        exprs = []
        for col, names in self._column_mapping.items():
            for cat, name in zip(self._column_categories[col], names, strict=True):
                found = lists[col].list.contains(cat)
                if self.handle_missing != "null":
                    found = found.fill_null(False)
                exprs.append(found.cast(dtype).alias(name))
        X = X.with_columns(exprs)
        return X.drop(self._subset) if self.drop_columns and self._subset else X
