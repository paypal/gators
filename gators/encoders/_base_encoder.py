# SPDX-License-Identifier: Apache-2.0
from abc import ABCMeta
from collections.abc import Collection, Mapping
from typing import Any, Literal

import polars as pl
from pydantic import Field, PositiveFloat, PositiveInt, PrivateAttr

from ..transformer._base_transformer import ColumnSelection, _BaseTransformer

HandleUnknown = Literal["value", "error", "null"]
HandleMissing = Literal["category", "value", "error", "null"]
OutputDType = Literal[
    "float64",
    "float32",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "boolean",
]
# Polars dtype of each ``dtype`` option of the encoders and indicator transformers.
OUTPUT_DTYPES: dict[str, Any] = {
    "float64": pl.Float64,
    "float32": pl.Float32,
    "int8": pl.Int8,
    "int16": pl.Int16,
    "int32": pl.Int32,
    "int64": pl.Int64,
    "uint8": pl.UInt8,
    "uint16": pl.UInt16,
    "uint32": pl.UInt32,
    "uint64": pl.UInt64,
    "boolean": pl.Boolean,
}


def _validate_categories(
    name: str,
    X: pl.DataFrame,
    known: Mapping[str, Collection[Any]],
    handle_unknown: str,
    handle_missing: str,
) -> None:
    """Raise if ``X`` has unseen or missing values that the encoder is set to reject.

    Parameters
    ----------
    name : str
        Encoder name used in the error message.
    X : pl.DataFrame
        Data to check.
    known : dict[str, Collection]
        Encoded categories per column. ``None`` in a collection means a null is a
        known category.
    handle_unknown : str
        The encoder's ``handle_unknown``. Only ``"error"`` triggers a check.
    handle_missing : str
        The encoder's ``handle_missing``. ``"error"`` rejects any null; with
        ``"category"`` a null not in ``known`` counts as an unseen category.

    Raises
    ------
    ValueError
        If a rejected value is found.
    """
    if handle_unknown != "error" and handle_missing != "error":
        return
    exprs: list[pl.Expr] = []
    labels: list[tuple[str, str]] = []
    for col, cats in known.items():
        if col not in X.columns:
            continue
        dtype = X.schema[col]
        expr = pl.col(col)
        if dtype.base_type() in (pl.Categorical, pl.Enum):
            expr = expr.cast(pl.String)
        if handle_missing == "error":
            exprs.append(expr.is_null().any().alias(str(len(exprs))))
            labels.append(("missing", col))
        if handle_unknown == "error":
            keys = [c for c in cats if c is not None]
            unseen = expr.is_not_null() & ~expr.is_in(keys)
            if handle_missing == "category" and None not in cats:
                unseen = unseen | expr.is_null()
            exprs.append(unseen.any().alias(str(len(exprs))))
            labels.append(("unknown", col))
    if not exprs:
        return
    flags = X.select(exprs).row(0)
    found = [(kind, col) for (kind, col), flag in zip(labels, flags, strict=True) if flag]
    missing = [col for kind, col in found if kind == "missing"]
    unknown = [col for kind, col in found if kind == "unknown"]
    if missing:
        raise ValueError(
            f"{name} found missing values in columns {missing} and handle_missing='error'. "
            "Set handle_missing to 'category', 'value' or 'null' to encode them."
        )
    if unknown:
        raise ValueError(
            f"{name} found categories not seen during fit in columns {unknown} and "
            "handle_unknown='error'. Set handle_unknown to 'value' or 'null' to encode them."
        )


class _BaseEncoder(_BaseTransformer, metaclass=ABCMeta):
    """
    Base encoder class for encoding categorical columns.

    Parameters
    ----------
    subset : list[str], polars selector or None, default=None
        List of columns to encode. If None, all applicable columns are encoded.
    min_count : PositiveInt, PositiveFloat, default=1
        Minimum count or frequency for encoding categories.
    drop_columns : bool, default=True
        If True, the original columns are dropped after encoding.
    inplace : bool, default=True
        If True, replaces column values in-place. If False, creates new columns with suffix.
    handle_unknown : {"value", "error", "null"}, default="value"
        How to encode categories that have no learned encoding: categories not seen
        during ``fit`` and categories dropped by ``min_count``. ``"value"`` encodes them
        as ``unknown_value``, ``"error"`` raises a ``ValueError`` in ``transform`` and
        ``"null"`` returns a null.
    unknown_value : float or None, default=None
        Encoding of unknown categories when ``handle_unknown="value"``. ``None`` uses
        the encoder's own default: ``0.0``, the target mean for ``CatBoostEncoder`` and
        ``LeaveOneOutEncoder``, and ``default`` for ``WOEEncoder``.
    handle_missing : {"category", "value", "error", "null"}, default="category"
        How to encode nulls. ``"category"`` treats null as a category: it gets its
        learned encoding if nulls were seen during ``fit`` and is otherwise handled as
        an unknown category. ``"value"`` encodes nulls as ``missing_value``,
        ``"error"`` raises a ``ValueError`` in ``transform`` and ``"null"`` keeps them
        null.
    missing_value : float or None, default=None
        Encoding of nulls when ``handle_missing="value"``. ``None`` uses the encoding of
        unknown categories under ``handle_unknown="value"``.
    dtype : str, default="float64"
        Data type of the encoded columns: "float64", "float32", "int8", "int16",
        "int32", "int64", "uint8", "uint16", "uint32", "uint64" or "boolean".
        Integer and boolean types suit encoders whose values are whole numbers
        (ordinal, count, binary); an encoding that does not fit the type raises in
        ``transform``.

    Note
    ----
    _BaseEncoder is a base class and should not be used directly.
    Use one of the concrete encoder implementations instead.

    Boolean columns are not treated as categorical - cast them to String first
    (e.g. ``CastColumns(dtype=pl.String)``) if you want them encoded.

    In an ONNX export, ``"error"`` cannot raise: unknown categories get the
    ``handle_unknown="value"`` encoding and nulls (fed as ``""``) are handled like
    other strings. ``"null"`` becomes NaN.

    """

    subset: ColumnSelection | None = None
    mapping_: dict[str, dict[str, float]] = Field(default_factory=dict)
    _column_mapping: dict[str, list[str]] = PrivateAttr(default_factory=dict)
    min_count: PositiveInt | PositiveFloat = 1
    drop_columns: bool = True
    inplace: bool = True
    handle_unknown: HandleUnknown = "value"
    unknown_value: float | None = None
    handle_missing: HandleMissing = "category"
    missing_value: float | None = None
    dtype: OutputDType = "float64"

    _CAT_DTYPES: set = {pl.String, pl.Categorical, pl.Enum}

    def _default_fill_value(self) -> float:
        """Return the encoder's built-in encoding of unknown categories."""
        return 0.0

    def _value_fill(self, default: float | None = None) -> float:
        """Return the encoding of unknown categories under ``handle_unknown="value"``.

        ``default`` replaces ``_default_fill_value()`` for encoders whose built-in
        encoding differs per output column (``TargetEncoder`` priors).
        """
        if self.unknown_value is not None:
            return self.unknown_value
        return self._default_fill_value() if default is None else default

    def _unknown_fill(self, default: float | None = None) -> float | None:
        """Return the encoding of unknown categories (``None`` encodes them as null).

        ``handle_unknown="error"`` rejects them in ``transform``; the value returned
        then is what an ONNX export, which cannot raise, uses instead.
        """
        return None if self.handle_unknown == "null" else self._value_fill(default)

    def _missing_fill(self, default: float | None = None) -> float | None:
        """Return the encoding of nulls under ``handle_missing`` "value" or "null"."""
        if self.handle_missing == "null":
            return None
        return self._value_fill(default) if self.missing_value is None else self.missing_value

    def _effective_mapping(
        self, mapping: dict[Any, float], default: float | None = None
    ) -> dict[Any, float | None]:
        """Return ``mapping`` with its null key set by ``handle_missing``."""
        if self.handle_missing in ("value", "null"):
            # float() keeps the values one dtype when an encoder learned integers (counts).
            known = {k: float(v) for k, v in mapping.items() if k is not None}
            return {**known, None: self._missing_fill(default)}
        return dict(mapping)

    def _encode_expr(
        self, col: str, mapping: dict[Any, float], default: float | None = None
    ) -> pl.Expr:
        """Return the expression encoding ``col`` with ``mapping``."""
        return pl.col(col).replace_strict(
            self._effective_mapping(mapping, default),
            default=self._unknown_fill(default),
            return_dtype=OUTPUT_DTYPES[self.dtype],
        )

    def _declare_output_dtypes(self, columns: Collection[str]) -> None:
        """Declare ``dtype`` as the output type of ``columns`` in ``_output_dtypes``."""
        self._output_dtypes = dict.fromkeys(columns, OUTPUT_DTYPES[self.dtype])

    def _validate(self, X: pl.DataFrame, known: Mapping[str, Collection[Any]]) -> None:
        """Apply ``handle_unknown="error"`` and ``handle_missing="error"`` to ``X``."""
        _validate_categories(
            type(self).__name__, X, known, self.handle_unknown, self.handle_missing
        )

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Transform the input DataFrame by encoding the categorical columns.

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
            If ``handle_unknown="error"`` and ``X`` has unknown categories, or
            ``handle_missing="error"`` and ``X`` has nulls in an encoded column.
        """
        self._validate(X, self.mapping_)

        if self.inplace:
            return X.with_columns(
                [self._encode_expr(col, mapping) for col, mapping in self.mapping_.items()]
            )

        X = X.with_columns(
            [
                self._encode_expr(col, mapping).alias(self._column_mapping[col][0])
                for col, mapping in self.mapping_.items()
            ]
        )

        if self.drop_columns and self._subset:
            X = X.drop(self._subset)

        return X
