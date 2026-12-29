# SPDX-License-Identifier: Apache-2.0
"""Final conversion of a transformed frame into the input format of a model."""

from typing import Any, ClassVar, Literal

import polars as pl
from pydantic import PrivateAttr

from ..transformer._base_transformer import ColumnSelection, _BaseTransformer, _schema

_FLOATS: dict[str, Any] = {"float32": pl.Float32, "float64": pl.Float64}


def _is_category(dtype: Any) -> bool:
    """Return True for the dtypes handed over as integer category codes."""
    return dtype == pl.String or dtype == pl.Categorical or isinstance(dtype, pl.Enum)


def _is_number(dtype: Any) -> bool:
    """Return True for the dtypes handed over as numbers (all-null columns included)."""
    return dtype.is_numeric() or dtype in (pl.Boolean, pl.Null)


class ModelHandoff(_BaseTransformer):
    """Convert a transformed frame into the input a model expects.

    ``fit`` records the column order and dtypes. ``transform`` selects the columns in
    that order, whatever the order of the incoming frame, and converts them, so training
    and serving hand over the same matrix.

    Parameters
    ----------
    output : {'numpy', 'codes', 'arrow'}, default='numpy'
        Format returned by ``transform``.

        - ``'numpy'``: C-contiguous 2D NumPy array of ``dtype``. Every column must be
          numeric or Boolean; ``fit`` raises on other columns.
        - ``'codes'``: same array, where String, Categorical and Enum columns hold the
          integer code of their category. Pass ``categorical_indices_`` to a model with
          native categorical support (``categorical_feature`` in LightGBM,
          ``categorical_features`` in scikit-learn's ``HistGradientBoosting*``).
        - ``'arrow'``: ``pyarrow.Table``. Numeric columns keep their fitted dtype,
          Boolean columns become ``uint8`` and category columns become ``int32`` codes.
          The table never holds a dictionary column, which aborts the Python process in
          LightGBM 4.7.
    dtype : {'float64', 'float32'}, default='float64'
        Float type of the array for ``'numpy'`` and ``'codes'``. ``'float32'`` halves the
        memory but holds integers exactly only up to 2**24. Ignored by ``'arrow'``.
    subset : list[str], polars selector or None, default=None
        Columns handed to the model, in this order. If None, every column seen in ``fit``.

    Notes
    -----
    Nulls become NaN in an array and stay null in an Arrow table. A category not seen in
    ``fit`` is handed over as missing. Codes follow the sorted categories, or the declared
    order for an Enum.

    For the array outputs a numeric column may arrive with another numeric dtype than in
    ``fit``, since it is converted to ``dtype`` anyway. Any other dtype change raises
    ``SchemaError``.

    Examples
    --------
    >>> import polars as pl
    >>> from gators.pipeline import ModelHandoff
    >>> X = pl.DataFrame({"a": [1, 2, None], "b": [True, False, True]})
    >>> handoff = ModelHandoff().fit(X)
    >>> handoff.transform(X.select("b", "a")).tolist()
    [[1.0, 1.0], [2.0, 0.0], [nan, 1.0]]

    Category columns as integer codes:

    >>> X = pl.DataFrame({"a": [0.5, 1.5], "city": ["Paris", "Lyon"]})
    >>> handoff = ModelHandoff(output="codes").fit(X)
    >>> handoff.transform(X).tolist()
    [[0.5, 1.0], [1.5, 0.0]]
    >>> handoff.categorical_features_, handoff.categorical_indices_
    (['city'], [1])
    """

    # The columns are selected before the collect, so a lazy pipeline reads only those.
    _lazy_transform: ClassVar[bool] = True

    output: Literal["numpy", "codes", "arrow"] = "numpy"
    dtype: Literal["float64", "float32"] = "float64"
    subset: ColumnSelection | None = None
    _columns: list[str] = PrivateAttr(default_factory=list)
    _categories: dict[str, list[str]] = PrivateAttr(default_factory=dict)

    def _required_columns(self) -> list[str] | None:
        """Return the columns handed to the model."""
        return self._columns

    def _validate_schema(self, X: Any) -> None:
        """Check the schema, accepting any numeric dtype where the output is a float array."""
        if self.output != "arrow" and isinstance(X, (pl.DataFrame, pl.LazyFrame)):
            fitted = self._input_dtypes
            X = pl.DataFrame(
                schema={
                    c: fitted[c]
                    if c in fitted and fitted[c].is_numeric() and dtype.is_numeric()
                    else dtype
                    for c, dtype in _schema(X).items()
                }
            )
        super()._validate_schema(X)

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> "ModelHandoff":
        """Record the column order, the dtypes and the categories.

        Parameters
        ----------
        X : pl.DataFrame or pl.LazyFrame
            Output of the last preprocessing step.
        y : pl.Series or None, default=None
            Not used.

        Returns
        -------
        ModelHandoff
            The fitted instance.

        Raises
        ------
        TypeError
            If a column cannot be handed to a model in the chosen format.
        """
        columns = X.columns if self._subset is None else self._subset
        categorical = [c for c in columns if _is_category(X.schema[c])]
        rejected = {
            c: str(X.schema[c])
            for c in columns
            if not _is_number(X.schema[c]) and (self.output == "numpy" or c not in categorical)
        }
        if rejected:
            raise TypeError(
                f"ModelHandoff(output={self.output!r}) cannot convert these columns: "
                f"{rejected}. Encode or drop them in an earlier step"
                + (
                    ", or use output='codes' to hand over categories as integer codes."
                    if any(c in categorical for c in rejected)
                    else "."
                )
            )
        observed = [c for c in categorical if not isinstance(X.schema[c], pl.Enum)]
        uniques = (
            X.select(
                pl.col(c).cast(pl.String).drop_nulls().unique().sort().implode() for c in observed
            ).row(0)
            if observed
            else ()
        )
        found = dict(zip(observed, uniques, strict=True))
        self._categories = {
            c: list(found[c]) if c in found else X.schema[c].categories.to_list()  # type: ignore[attr-defined]
            for c in categorical
        }
        self._columns = list(columns)
        self._subset = list(columns)
        return self

    @property
    def feature_names_in_(self) -> list[str]:
        """Columns handed to the model, in order."""
        self.check_is_fitted()
        return list(self._columns)

    @property
    def categorical_features_(self) -> list[str]:
        """Names of the columns handed over as category codes."""
        self.check_is_fitted()
        return list(self._categories)

    @property
    def categorical_indices_(self) -> list[int]:
        """Positions of ``categorical_features_`` in the output."""
        self.check_is_fitted()
        return [i for i, c in enumerate(self._columns) if c in self._categories]

    @property
    def categories_(self) -> dict[str, list[str]]:
        """Categories of each coded column; the position of a category is its code."""
        self.check_is_fitted()
        return {c: list(values) for c, values in self._categories.items()}

    def _compute_feature_names_out(self) -> list[str]:
        """Return the columns handed to the model."""
        return list(self._columns)

    def _column_expr(self, column: str) -> pl.Expr:
        """Return the expression producing one output column."""
        arrow = self.output == "arrow"
        dtype = pl.Int32 if arrow else _FLOATS[self.dtype]
        expr = pl.col(column)
        if column in self._categories:
            codes = {category: code for code, category in enumerate(self._categories[column])}
            return expr.cast(pl.String).replace_strict(codes, default=None, return_dtype=dtype)
        if not arrow:
            return expr.cast(dtype)
        fitted = self._input_dtypes[column]
        if fitted == pl.Null:
            return expr.cast(pl.Float64)
        return expr.cast(pl.UInt8 if fitted == pl.Boolean else fitted)

    def transform(self, X: pl.DataFrame | pl.LazyFrame) -> Any:
        """Convert ``X`` into the model input.

        Parameters
        ----------
        X : pl.DataFrame or pl.LazyFrame
            Frame with the columns seen in ``fit``, in any order. A LazyFrame is
            collected here.

        Returns
        -------
        numpy.ndarray or pyarrow.Table
            Model input, with the columns in the order of ``fit``.
        """
        out = X.lazy().select(self._column_expr(c) for c in self._columns).collect()
        if self.output == "arrow":
            return out.rechunk().to_arrow()
        return out.to_numpy(order="c")
