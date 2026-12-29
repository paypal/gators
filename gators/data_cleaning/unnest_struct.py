# SPDX-License-Identifier: Apache-2.0
from collections.abc import Iterator
from typing import Any

import polars as pl
from pydantic import PositiveInt, PrivateAttr

from ..transformer._base_transformer import ColumnSelection, _BaseTransformer, _schema


def _leaves(dtype: Any, depth: int | None) -> Iterator[tuple[str, ...]]:
    """Yield the path of every field of a struct, down to ``depth`` levels."""
    for field in dtype.fields:
        if isinstance(field.dtype, pl.Struct) and field.dtype.fields and depth != 1:
            for path in _leaves(field.dtype, None if depth is None else depth - 1):
                yield (field.name, *path)
        else:
            yield (field.name,)


class UnnestStruct(_BaseTransformer):
    """
    Flattens Struct columns into one column per field.

    Unlike ``DataFrame.unnest``, the new columns are prefixed with the name of their
    struct, nested structs are flattened too, and the fields are fixed in ``fit``.

    Parameters
    ----------
    subset : list[str], polars selector or None, default=None
        Struct columns to flatten. If None, all Struct columns are selected.
    separator : str, default="__"
        Text placed between the column name and the field names.
    max_depth : PositiveInt or None, default=None
        Number of struct levels to flatten. None flattens all of them.
    drop_columns : bool, default=True
        Whether to drop the original columns.

    Notes
    -----
    The fields of a null struct are null. New columns are appended after the existing
    ones. Struct columns cannot be fed to ONNX Runtime as tensors, so this transformer has
    no ONNX converter: use it before the exported part of a pipeline.

    Examples
    --------
    >>> import polars as pl
    >>> from gators.data_cleaning import UnnestStruct
    >>> X = pl.DataFrame({"user": [{"age": 31, "geo": {"country": "FR"}}]})
    >>> UnnestStruct().fit_transform(X)
    shape: (1, 2)
    ┌───────────┬────────────────────┐
    │ user__age ┆ user__geo__country │
    │ ---       ┆ ---                │
    │ i64       ┆ str                │
    ╞═══════════╪════════════════════╡
    │ 31        ┆ FR                 │
    └───────────┴────────────────────┘
    """

    subset: ColumnSelection | None = None
    separator: str = "__"
    max_depth: PositiveInt | None = None
    drop_columns: bool = True
    _column_mapping: dict[str, list[str]] = PrivateAttr(default_factory=dict)
    _paths: dict[str, list[list[str]]] = PrivateAttr(default_factory=dict)

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> "UnnestStruct":
        """Record the fields of each struct column.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame.
        y : pl.Series, default=None
            Target series (not used, present for sklearn compatibility).

        Returns
        -------
        UnnestStruct
            The fitted transformer instance.

        Raises
        ------
        TypeError
            If a selected column is not a Struct column.
        ValueError
            If a field would have the name of another output column.
        """
        name = type(self).__name__
        schema = _schema(X)
        if self._subset is None:
            self._subset = [c for c, dtype in schema.items() if isinstance(dtype, pl.Struct)]
        wrong = {c: schema[c] for c in self._subset if not isinstance(schema[c], pl.Struct)}
        if wrong:
            raise TypeError(f"{name}: expected Struct columns, got {wrong}.")

        self._paths = {
            c: [list(path) for path in _leaves(schema[c], self.max_depth)] for c in self._subset
        }
        self._column_mapping = {
            c: [self.separator.join([c, *path]) for path in paths]
            for c, paths in self._paths.items()
        }
        names = [n for new in self._column_mapping.values() for n in new]
        kept = [c for c in X.columns if not (self.drop_columns and c in self._subset)]
        clashes = sorted({n for n in names if names.count(n) > 1} | set(names) & set(kept))
        if clashes:
            raise ValueError(f"{name}: duplicate output columns {clashes}; change `separator`.")
        return self

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Replace each struct column by its fields.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame to transform.

        Returns
        -------
        pl.DataFrame
            Transformed DataFrame.
        """
        schema = _schema(X)
        exprs = []
        for col, names in self._column_mapping.items():
            # An all-null column may arrive without its struct dtype.
            source = pl.col(col)
            if schema[col] == pl.Null:
                source = source.cast(self._input_dtypes[col])
            for path, name in zip(self._paths[col], names, strict=True):
                expr = source
                for field in path:
                    expr = expr.struct.field(field)
                exprs.append(expr.alias(name))
        X = X.with_columns(exprs)
        return X.drop(self._subset) if self.drop_columns and self._subset else X
