# SPDX-License-Identifier: Apache-2.0
from collections.abc import Callable
from typing import Any, Literal

import polars as pl
from pydantic import PrivateAttr, model_validator

from ..transformer._base_transformer import ColumnSelection, _BaseTransformer, _schema
from ..transformer._nested import inner_dtype, list_columns, list_expr

ListFunction = Literal[
    "length", "n_unique", "sum", "mean", "median", "std", "min", "max", "first", "last"
]
_FUNCTIONS: dict[str, Callable[[pl.Expr], pl.Expr]] = {
    "length": lambda e: e.list.len(),
    "n_unique": lambda e: e.list.drop_nulls().list.n_unique(),
    "sum": lambda e: e.list.sum(),
    "mean": lambda e: e.list.mean(),
    "median": lambda e: e.list.median(),
    "std": lambda e: e.list.std(),
    "min": lambda e: e.list.min(),
    "max": lambda e: e.list.max(),
    "first": lambda e: e.list.first(),
    "last": lambda e: e.list.last(),
}
_NUMERIC = ("sum", "mean", "median", "std", "min", "max")


class ListFeatures(_BaseTransformer):
    """
    Generates one value per row from List and Array columns.

    Parameters
    ----------
    subset : list[str], polars selector or None, default=None
        List or Array columns to read. If None, all List and Array columns are selected.
    func : list[str], default=["length"]
        Values to compute, each in a column named ``{col}__{func}``:

        - ``"length"``: number of elements, nulls included
        - ``"n_unique"``: number of distinct non-null elements
        - ``"sum"``, ``"mean"``, ``"median"``, ``"std"``, ``"min"``, ``"max"``: statistics
          of the non-null elements. They need lists of numbers: with ``subset=None`` they
          are skipped for other lists
        - ``"first"``, ``"last"``: first and last element
    contains : dict[str, list], default=None
        Values to look for in each column. Each value gives a Boolean column named
        ``{col}__contains_{value}``. The columns must be in ``subset`` when it is given.
    drop_columns : bool, default=False
        Whether to drop the original columns.

    Notes
    -----
    Every feature of a null list is null. For an empty list the length, the number of
    distinct elements and the sum are 0, ``contains`` is false and the others are null.
    List columns cannot be fed to ONNX Runtime as tensors, so this transformer has no ONNX
    converter.

    Examples
    --------
    >>> import polars as pl
    >>> from gators.feature_generation import ListFeatures
    >>> X = pl.DataFrame({"amounts": [[10.0, 20.0], [5.0], []]})
    >>> ListFeatures(func=["length", "mean"], drop_columns=True).fit_transform(X)
    shape: (3, 2)
    ┌─────────────────┬───────────────┐
    │ amounts__length ┆ amounts__mean │
    │ ---             ┆ ---           │
    │ u32             ┆ f64           │
    ╞═════════════════╪═══════════════╡
    │ 2               ┆ 15.0          │
    │ 1               ┆ 5.0           │
    │ 0               ┆ null          │
    └─────────────────┴───────────────┘

    >>> X = pl.DataFrame({"tags": [["a", "b"], ["b"]]})
    >>> ListFeatures(func=[], contains={"tags": ["a"]}).fit_transform(X)["tags__contains_a"].to_list()
    [True, False]
    """

    subset: ColumnSelection | None = None
    func: list[ListFunction] = ["length"]
    contains: dict[str, list[Any]] | None = None
    drop_columns: bool = False
    _column_mapping: dict[str, list[str]] = PrivateAttr(default_factory=dict)
    _column_functions: dict[str, list[str]] = PrivateAttr(default_factory=dict)

    @model_validator(mode="after")
    def _check_features(self) -> "ListFeatures":
        if not self.func and not self.contains:
            raise ValueError("ListFeatures needs at least one entry in func or contains.")
        return self

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> "ListFeatures":
        """Resolve the list columns and the features of each.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame.
        y : pl.Series, default=None
            Target series (not used, present for sklearn compatibility).

        Returns
        -------
        ListFeatures
            The fitted transformer instance.

        Raises
        ------
        TypeError
            If a selected column is not a List or Array column, or a numeric function is
            asked for a selected list of another type.
        ValueError
            If ``contains`` names a column that is not selected.
        """
        name = type(self).__name__
        schema = _schema(X)
        auto = self._subset is None
        self._subset = list_columns(name, schema, self._subset)
        extra = [c for c in self.contains or {} if c not in self._subset]
        if extra:
            raise ValueError(f"{name}: contains names columns that are not selected: {extra}.")

        numeric = [f for f in self.func if f in _NUMERIC]
        self._column_functions = {}
        for col in self._subset:
            inner = inner_dtype(schema[col])
            usable = inner.is_numeric() or inner in (pl.Boolean, pl.Null)
            if numeric and not usable and not auto:
                raise TypeError(f"{name}: {numeric} need lists of numbers, {col!r} holds {inner}.")
            self._column_functions[col] = [f for f in self.func if usable or f not in _NUMERIC]
        self._column_mapping = {
            col: [f"{col}__{f}" for f in funcs]
            + [f"{col}__contains_{v}" for v in (self.contains or {}).get(col, [])]
            for col, funcs in self._column_functions.items()
        }
        return self

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Add the list features.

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
            values = list_expr(col, self._input_dtypes[col], schema[col])
            features = [_FUNCTIONS[f](values) for f in self._column_functions[col]]
            features += [values.list.contains(v) for v in (self.contains or {}).get(col, [])]
            exprs += [e.alias(n) for e, n in zip(features, names, strict=True)]
        X = X.with_columns(exprs)
        return X.drop(self._subset) if self.drop_columns and self._subset else X
