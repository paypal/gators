# SPDX-License-Identifier: Apache-2.0
"""Apply a named function, a Python callable or Polars expressions to a DataFrame."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

import polars as pl
from pydantic import PrivateAttr

from ..transformer._base_transformer import ColumnSelection, _BaseTransformer

NamedFunction = Literal[
    "abs",
    "exp",
    "log",
    "log1p",
    "log2",
    "log10",
    "sqrt",
    "cbrt",
    "square",
    "reciprocal",
    "sign",
    "sin",
    "cos",
    "tanh",
]

_NAMED_FUNCTIONS: dict[str, Callable[[pl.Expr], pl.Expr]] = {
    "abs": lambda e: e.abs(),
    "exp": lambda e: e.exp(),
    "log": lambda e: e.log(),
    "log1p": lambda e: e.log1p(),
    "log2": lambda e: e.log(2.0),
    "log10": lambda e: e.log10(),
    "sqrt": lambda e: e.sqrt(),
    "cbrt": lambda e: e.cbrt(),
    "square": lambda e: e * e,
    "reciprocal": lambda e: 1.0 / e,
    "sign": lambda e: e.sign(),
    "sin": lambda e: e.sin(),
    "cos": lambda e: e.cos(),
    "tanh": lambda e: e.tanh(),
}


class FunctionTransformer(_BaseTransformer):
    """Apply a stateless function or Polars expressions to a DataFrame.

    The escape hatch for one-off steps that do not deserve a class, in the
    spirit of ``sklearn.preprocessing.FunctionTransformer``. It works in one of
    two modes, chosen by which parameter is set:

    - ``func``: applied to every column of ``subset``. Either the name of a
      built-in function (``'log1p'``, ``'abs'``, ...), or a Python callable
      that takes a ``pl.Expr`` (the column) and returns a ``pl.Expr``.
    - ``exprs``: a mapping from output column name to a Polars expression,
      evaluated on the whole frame. A name that already exists is overwritten,
      any other name is appended.

    The transformer is stateless: ``fit`` learns nothing from the data apart
    from the output schema, so an aggregation inside an expression (for
    example ``pl.col('x') - pl.col('x').mean()``) is evaluated on the frame
    passed to ``transform``, not on the training frame.

    Parameters
    ----------
    func : str or callable, default=None
        Function applied to each column of ``subset``. A name from
        ``'abs'``, ``'exp'``, ``'log'``, ``'log1p'``, ``'log2'``, ``'log10'``,
        ``'sqrt'``, ``'cbrt'``, ``'square'``, ``'reciprocal'``, ``'sign'``,
        ``'sin'``, ``'cos'``, ``'tanh'`` (the column is cast to ``Float64``
        first), or a callable ``f(pl.Expr) -> pl.Expr`` (no cast is applied).
        Exactly one of ``func`` and ``exprs`` must be set.
    exprs : dict[str, pl.Expr], default=None
        Output column name mapped to the expression that computes it.
    subset : list[str] or polars selector, default=None
        Columns ``func`` is applied to. When ``None``, every numeric column.
        Must be ``None`` when ``exprs`` is used.
    inplace : bool, default=True
        With ``func``: overwrite the ``subset`` columns. When ``False``, append
        new columns named ``'{col}__{suffix}'`` instead.
    suffix : str, default=None
        Suffix of the new columns when ``inplace=False``. Defaults to the name
        of ``func`` (``'func'`` for a lambda).

    Notes
    -----
    **clone and pickle.** ``clone`` keeps the same ``func`` object and deep-copies
    ``exprs`` (Polars expressions support ``copy.deepcopy``). ``pickle`` (and so
    ``save``/``load``) works for a named function, for a module-level function
    (pickled by reference, so it must be importable when loading), and for
    ``exprs`` (Polars serialises them). A lambda or a nested function cannot be
    pickled by the standard library, and neither can an expression that wraps a
    Python function (``map_elements``, ``map_batches``) unless ``cloudpickle`` is
    installed. Prefer a named function or a native expression when the fitted
    transformer must be saved.

    **ONNX.** Only named functions export to ONNX. A callable or ``exprs`` raise
    ``OnnxNotSupportedError``, since an arbitrary Polars expression has no
    general ONNX equivalent.

    Examples
    --------
    >>> import polars as pl
    >>> from gators.feature_generation import FunctionTransformer
    >>> X = pl.DataFrame({"amount": [0.0, 9.0, 99.0], "n": [-1, 2, -3]})

    A named function on every numeric column, in place:

    >>> FunctionTransformer(func="log1p", subset=["amount"]).fit_transform(X)["amount"].round(4).to_list()
    [0.0, 2.3026, 4.6052]

    A callable, appending new columns:

    >>> t = FunctionTransformer(func=lambda e: e.abs() * 10, subset=["n"], inplace=False, suffix="abs10")
    >>> t.fit_transform(X).columns
    ['amount', 'n', 'n__abs10']

    Arbitrary named expressions:

    >>> t = FunctionTransformer(exprs={"amount_per_n": pl.col("amount") / pl.col("n").abs()})
    >>> t.fit_transform(X)["amount_per_n"].to_list()
    [0.0, 4.5, 33.0]
    """

    func: NamedFunction | Callable[[pl.Expr], pl.Expr] | None = None
    exprs: dict[str, pl.Expr] | None = None
    subset: ColumnSelection | None = None
    inplace: bool = True
    suffix: str | None = None

    _new_column_names: dict[str, str] = PrivateAttr(default_factory=dict)
    _feature_names_out: list[str] = PrivateAttr(default_factory=list)

    @property
    def new_column_names_(self) -> dict[str, str]:
        """Source column mapped to its generated column (``func`` with ``inplace=False``)."""
        self.check_is_fitted()
        return dict(self._new_column_names)

    def _suffix(self) -> str:
        if self.suffix is not None:
            return self.suffix
        if isinstance(self.func, str):
            return self.func
        name = getattr(self.func, "__name__", "func")
        return "func" if name == "<lambda>" else name

    def _expressions(self) -> list[pl.Expr]:
        """Build the expressions applied by ``transform``."""
        if self.exprs is not None:
            return [expr.alias(name) for name, expr in self.exprs.items()]
        assert self.func is not None
        exprs: list[pl.Expr] = []
        for col in self._subset:
            if isinstance(self.func, str):
                expr = _NAMED_FUNCTIONS[self.func](pl.col(col).cast(pl.Float64))
            else:
                expr = self.func(pl.col(col))
                if not isinstance(expr, pl.Expr):
                    raise TypeError(
                        "FunctionTransformer: func must return a polars expression, "
                        f"got {type(expr).__name__}."
                    )
            exprs.append(expr.alias(self._new_column_names.get(col, col)))
        return exprs

    def fit(self, X: pl.DataFrame, y: Any = None) -> FunctionTransformer:
        """Validate the parameters and record the output schema.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame. Only its schema is used.
        y : ignored
            Present for sklearn compatibility.

        Returns
        -------
        FunctionTransformer
            The fitted transformer.

        Raises
        ------
        ValueError
            If not exactly one of ``func`` and ``exprs`` is set, or if ``subset``
            is set together with ``exprs``.
        """
        if (self.func is None) == (self.exprs is None):
            raise ValueError("FunctionTransformer: set exactly one of `func` and `exprs`.")
        if self.exprs is not None:
            if self.subset is not None:
                raise ValueError(
                    "FunctionTransformer: `subset` applies to `func` only; "
                    "reference the columns inside `exprs` instead."
                )
            if not self.exprs:
                raise ValueError("FunctionTransformer: `exprs` must not be empty.")
            self._new_column_names = {}
        else:
            if self._subset is None:
                self._subset = [c for c, dt in X.schema.items() if dt.is_numeric()]
            suffix = self._suffix()
            self._new_column_names = (
                {} if self.inplace else {c: f"{c}__{suffix}" for c in self._subset}
            )
        # Evaluate on an empty frame: checks the expressions resolve and gives the schema.
        schema = X.head(0).with_columns(self._expressions()).schema
        self._feature_names_out = list(schema)
        changed = (
            list(self.exprs)
            if self.exprs is not None
            else [self._new_column_names.get(c, c) for c in self._subset]
        )
        self._output_dtypes = {c: schema[c] for c in changed}
        return self

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Apply the function or expressions.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame.

        Returns
        -------
        pl.DataFrame
            Transformed DataFrame.
        """
        return X.with_columns(self._expressions())

    def get_feature_names_out(self) -> list[str]:
        """Return the column names of the transformed DataFrame.

        Returns
        -------
        list[str]
            Output column names, as recorded by ``fit``.
        """
        self.check_is_fitted()
        return list(self._feature_names_out)
