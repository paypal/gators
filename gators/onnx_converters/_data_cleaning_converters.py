# SPDX-License-Identifier: Apache-2.0
"""ONNX converters for gators.data_cleaning transformers.

Importing this module registers all supported converters.

Supported
---------
DropColumns            : drops transformer._subset columns (get_output_columns only)
SelectColumns          : keeps only transformer._subset columns (get_output_columns only)
DropConstantColumns    : drops _to_drop columns (get_output_columns only)
DropHighNaNRatio       : drops _to_drop columns (get_output_columns only)
DropNearConstantColumns: drops _to_drop columns (get_output_columns only)
DropDuplicateColumns   : drops columns_to_drop_ (get_output_columns only)
VarianceFilter         : drops _to_drop columns (get_output_columns only)
CorrelationFilter      : drops _to_drop columns (get_output_columns only)
RenameColumns          : renames via Identity nodes (changes output tensor names)
RoundDigits            : Round(Mul(X, 10^n)) / 10^n
CastColumns            : Cast node for numeric/boolean target dtypes.

Not supported
-------------
DropDuplicateRows  : requires row-level deduplication — no ONNX equivalent.
CastColumns (String target, numeric source): ONNX Cast→STRING format differs from
    Polars for numeric types (e.g. "-3" vs "-3.0"); raises OnnxNotSupportedError.
    Boolean→String is supported: both ONNX and Polars produce "true"/"false".
Replace            : string pass-through for unmatched values cannot be expressed cleanly.
HighCardinalityFilter: couldn't identify a stable API across versions.
DropLowCardinality : similar API instability.
"""

from __future__ import annotations

from typing import Any

import polars as pl

from ..data_cleaning.cast_columns import CastColumns
from ..data_cleaning.correlation_filter import CorrelationFilter
from ..data_cleaning.drop_columns import DropColumns
from ..data_cleaning.drop_constant_columns import DropConstantColumns
from ..data_cleaning.drop_duplicate_columns import DropDuplicateColumns
from ..data_cleaning.drop_high_nan_ratio import DropHighNaNRatio
from ..data_cleaning.drop_near_constant_columns import DropNearConstantColumns
from ..data_cleaning.rename_columns import RenameColumns
from ..data_cleaning.round_digits import RoundDigits
from ..data_cleaning.round_significant_digits import RoundSignificantDigits
from ..data_cleaning.select_columns import SelectColumns
from ..data_cleaning.variance_filter import VarianceFilter
from ._converters import (
    _POLARS_TO_ONNX,
    _onnx_type_to_numpy,
    get_input_onnx_type,
    get_output_onnx_type,
    to_onnx_nodes,
)
from ._exceptions import OnnxNotSupportedError
from ._output_columns import get_output_columns  # noqa: F401

try:
    import numpy as np
    import onnx
    import onnx.helper as oh
    import onnx.numpy_helper
    from onnx import TensorProto
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "The 'onnx' package is required for ONNX export. Install it with: pip install gators[onnx]"
    ) from exc


# ── Column-dropping transformers: get_output_columns only ─────────────────────
# These transformers produce no computation nodes; they only change the column
# schema.  get_output_columns removes the dropped columns; to_onnx_nodes emits
# Identity pass-through for every surviving column.


def _identity_passthrough(
    input_names: dict[str, str], output_names: dict[str, str]
) -> tuple[list[onnx.NodeProto], list]:
    return [
        oh.make_node("Identity", inputs=[v], outputs=[output_names[k]])
        for k, v in input_names.items()
        if k in output_names
    ], []


@to_onnx_nodes.register(DropColumns)
def _(transformer: DropColumns, input_names, output_names, errors="coerce"):
    return _identity_passthrough(input_names, output_names)


@to_onnx_nodes.register(SelectColumns)
def _(transformer: SelectColumns, input_names, output_names, errors="coerce"):
    return _identity_passthrough(input_names, output_names)


@to_onnx_nodes.register(DropConstantColumns)
def _(transformer: DropConstantColumns, input_names, output_names, errors="coerce"):
    return _identity_passthrough(input_names, output_names)


@to_onnx_nodes.register(DropHighNaNRatio)
def _(transformer: DropHighNaNRatio, input_names, output_names, errors="coerce"):
    return _identity_passthrough(input_names, output_names)


@to_onnx_nodes.register(DropNearConstantColumns)
def _(transformer: DropNearConstantColumns, input_names, output_names, errors="coerce"):
    return _identity_passthrough(input_names, output_names)


@to_onnx_nodes.register(DropDuplicateColumns)
def _(transformer: DropDuplicateColumns, input_names, output_names, errors="coerce"):
    return _identity_passthrough(input_names, output_names)


@to_onnx_nodes.register(VarianceFilter)
def _(transformer: VarianceFilter, input_names, output_names, errors="coerce"):
    return _identity_passthrough(input_names, output_names)


@to_onnx_nodes.register(CorrelationFilter)
def _(transformer: CorrelationFilter, input_names, output_names, errors="coerce"):
    return _identity_passthrough(input_names, output_names)


# ── RenameColumns: Identity with changed output tensor names ──────────────────


@get_input_onnx_type.register(RenameColumns)
def _rename_input_onnx_type(transformer: RenameColumns, col: str) -> int:
    # RenameColumns is a pure Identity/rename op: always report the column's CURRENT
    # graph tensor type (_input_dtypes), not the originally-fitted dtype. The two can
    # diverge (e.g. IsNull's null-indicator columns are hardcoded FLOAT in the graph
    # but declared Float64 at fit time), and using the stale fitted dtype here would
    # produce a type mismatch against the real upstream tensor.
    dtype = getattr(transformer, "_input_dtypes", {}).get(col)
    if dtype in (pl.String, pl.Utf8):
        return TensorProto.STRING
    if dtype is not None and dtype.is_temporal():
        return TensorProto.INT64
    return _POLARS_TO_ONNX.get(dtype, TensorProto.FLOAT)


@get_output_onnx_type.register(RenameColumns)
def _rename_output_onnx_type(transformer: RenameColumns, col: str) -> int:
    # Reverse the name mapping to find the original column and read its dtype.
    reverse = {v: k for k, v in transformer.column_mapping.items()}
    return get_input_onnx_type(transformer, reverse.get(col, col))


@to_onnx_nodes.register(RenameColumns)
def _rename_columns_to_onnx_nodes(
    transformer: RenameColumns, input_names, output_names, errors="coerce"
):
    """Emit Identity(old_tensor) → new_tensor_name for each renamed column."""
    nodes: list[onnx.NodeProto] = []
    for col, in_name in input_names.items():
        new_col = transformer.column_mapping.get(col, col)
        out_name = output_names.get(new_col, new_col)
        nodes.append(oh.make_node("Identity", inputs=[in_name], outputs=[out_name]))
    return nodes, []


# ── RoundDigits ───────────────────────────────────────────────────────────────


@to_onnx_nodes.register(RoundDigits)
def _round_digits_to_onnx_nodes(
    transformer: RoundDigits, input_names, output_names, errors="coerce"
):
    """Round(Mul(X, 10^n)) / 10^n — same column names (inplace)."""
    nodes: list[onnx.NodeProto] = []
    initializers: list[onnx.TensorProto] = []
    subset = set(transformer._subset or [])

    for col, in_name in input_names.items():
        if col not in subset:
            nodes.append(oh.make_node("Identity", inputs=[in_name], outputs=[output_names[col]]))

    factor = float(10**transformer.n_digits)
    for col in transformer._subset or []:
        if col not in input_names:  # pragma: no cover
            continue
        in_name = input_names[col]
        out_name = output_names[col]
        p = f"{in_name}__RoundDigits"
        factor_init = f"{p}__factor"
        mul_out = f"{p}__mul"
        round_out = f"{p}__round"
        initializers.append(
            onnx.numpy_helper.from_array(
                np.array(
                    [factor], dtype=_onnx_type_to_numpy(get_input_onnx_type(transformer, col))
                ),
                name=factor_init,
            )
        )
        nodes.append(oh.make_node("Mul", inputs=[in_name, factor_init], outputs=[mul_out]))
        nodes.append(oh.make_node("Round", inputs=[mul_out], outputs=[round_out]))
        nodes.append(oh.make_node("Div", inputs=[round_out, factor_init], outputs=[out_name]))

    return nodes, initializers


# ── CastColumns ───────────────────────────────────────────────────────────────

# Polars numeric/boolean dtypes that map cleanly to ONNX primitive types.
_CAST_DTYPE_TO_ONNX: dict[Any, int] = {
    pl.Float32: TensorProto.FLOAT,
    pl.Float64: TensorProto.DOUBLE,
    pl.Int8: TensorProto.INT8,
    pl.Int16: TensorProto.INT16,
    pl.Int32: TensorProto.INT32,
    pl.Int64: TensorProto.INT64,
    pl.UInt8: TensorProto.UINT8,
    pl.UInt16: TensorProto.UINT16,
    pl.UInt32: TensorProto.UINT32,
    pl.UInt64: TensorProto.UINT64,
    pl.Boolean: TensorProto.BOOL,
}


def _nullable_integer_target(transformer: CastColumns, src_dtype: Any) -> bool:
    """Whether a cast to an integer must stay a DOUBLE, because its source may hold nulls."""
    return (
        transformer.__dict__.get("_onnx_nullable", False)
        and transformer.dtype.is_integer()  # type: ignore[attr-defined]
        and src_dtype is not None
        and (src_dtype == pl.String or src_dtype.is_integer())
    )


def _replace_nulls(value_name: str, null_name: str, null: str, out_name: str) -> list:
    """Return the nodes giving the string ``null`` where ``null_name`` holds, else the value."""
    constant = f"{out_name}__null"
    return [
        oh.make_node("Constant", inputs=[], outputs=[constant], value_string=null),
        oh.make_node("Where", inputs=[null_name, constant, value_name], outputs=[out_name]),
    ]


@get_input_onnx_type.register(CastColumns)
def _cast_input_onnx_type(transformer: CastColumns, col: str) -> int:
    # Only the CAST TARGET columns need the ORIGINAL fitted dtype (to correctly decide
    # cast behavior, e.g. bool→string special-casing). Any other (pass-through) column
    # must report its CURRENT graph tensor type instead - using the stale original dtype
    # there can diverge from the real upstream tensor (e.g. IsNull's null-indicator
    # columns are hardcoded FLOAT in the graph but declared Float64 at fit time),
    # producing an invalid/mismatched ONNX graph.
    subset = set(transformer._subset or [])
    if col in subset:
        orig = transformer.__dict__.get("_onnx_orig_input_dtypes")
        dtype = (orig or getattr(transformer, "_input_dtypes", {})).get(col)
    else:
        dtype = getattr(transformer, "_input_dtypes", {}).get(col)
    if dtype in (pl.String, pl.Utf8):
        return TensorProto.STRING
    # Datetime/Date/Duration/Time: fed as their int64 physical value (FLOAT32 loses precision)
    if dtype is not None and dtype.is_temporal():
        return TensorProto.INT64
    # bool→string: INT64 with -1=null, 0=false, 1=true for null-safe encoding
    if dtype == pl.Boolean and transformer.dtype == pl.String and col in subset:
        return TensorProto.INT64
    return _POLARS_TO_ONNX.get(dtype, TensorProto.FLOAT)


@get_output_onnx_type.register(CastColumns)
def _cast_output_onnx_type(transformer: CastColumns, col: str) -> int:
    # Not using _output_dtypes here: for float sources cast to String, the ONNX node
    # coerces to Identity (preserving the original float type) since ONNX can't match
    # Polars' float-to-string formatting, which diverges from the true Polars output dtype.
    subset = set(transformer._subset or [])
    renamed_vals = {name for names in transformer._column_mapping.values() for name in names}
    if (transformer.inplace and col in subset) or col in renamed_vals:
        if transformer.dtype == pl.String:
            check_dtypes = transformer.__dict__.get("_onnx_orig_input_dtypes") or getattr(
                transformer, "_input_dtypes", {}
            )
            src_col = (
                col
                if transformer.inplace
                else {
                    v: k
                    for k, values in (transformer._column_mapping or {}).items()
                    for v in values
                }.get(col, col)
            )
            src_dtype = check_dtypes.get(src_col)
            if src_dtype == pl.Boolean:
                return TensorProto.STRING
            # Integer sources: Cast(→INT64)→Cast(→STRING) — properly supported
            _int_types = {
                pl.Int8,
                pl.Int16,
                pl.Int32,
                pl.Int64,
                pl.UInt8,
                pl.UInt16,
                pl.UInt32,
                pl.UInt64,
            }
            if src_dtype in _int_types:
                return TensorProto.STRING
            # Float sources: coerce to Identity — output type equals input type
            return get_input_onnx_type(transformer, col)
        # Datetime/Date/Duration: converter emits Identity (pass-through); output type = input type.
        # transformer.dtype is a polars dtype class at runtime (typed as plain `type` on the model).
        if transformer.dtype.base_type() in (pl.Datetime, pl.Date, pl.Duration, pl.Time):  # type: ignore[attr-defined]
            return get_input_onnx_type(transformer, col)
        # Unsupported dtype (e.g. Categorical): coerce path also uses Identity; output type = input type.
        if transformer.dtype not in _CAST_DTYPE_TO_ONNX:
            return get_input_onnx_type(transformer, col)
        orig = transformer.__dict__.get("_onnx_orig_input_dtypes", {})
        renamed = {v: k for k, values in transformer._column_mapping.items() for v in values}
        if _nullable_integer_target(transformer, orig.get(renamed.get(col, col))):
            return TensorProto.DOUBLE
        return _CAST_DTYPE_TO_ONNX.get(transformer.dtype, TensorProto.FLOAT)
    return get_input_onnx_type(transformer, col)


@to_onnx_nodes.register(CastColumns)
def _cast_columns_to_onnx_nodes(
    transformer: CastColumns,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "raise",
) -> tuple[list, list]:
    """ONNX Cast node for each subset column; Identity for all others.

    Raises OnnxNotSupportedError (or coerces to Identity) for non-boolean→String
    and Datetime/Date target dtypes, which have no reliable ONNX Cast equivalent.
    Boolean→String is allowed: both ONNX and Polars produce "true"/"false".
    """
    target_onnx_type = _CAST_DTYPE_TO_ONNX.get(transformer.dtype)
    if target_onnx_type is None:
        # Datetime/Date/Duration: int64 IS the physical form — passthrough unchanged.
        # EXCEPT when the source is a raw string (e.g. "2015-05-13 23:53:00"): that requires
        # an actual date-string parse, which has no ONNX equivalent (no generic strptime op).
        # transformer.dtype is a polars dtype class at runtime (typed as plain `type` on the model).
        if transformer.dtype.base_type() in (pl.Datetime, pl.Date, pl.Duration, pl.Time):  # type: ignore[attr-defined]
            check_dtypes = transformer.__dict__.get("_onnx_orig_input_dtypes") or getattr(
                transformer, "_input_dtypes", {}
            )
            string_sources = [
                c
                for c in (transformer._subset or [])
                if check_dtypes.get(c) in (pl.String, pl.Utf8)
            ]
            if string_sources:
                raise OnnxNotSupportedError(
                    f"CastColumns with dtype={transformer.dtype!r} cannot be exported to ONNX "
                    f"for string source columns {string_sources}: parsing a date/time string "
                    "has no ONNX equivalent (no generic string-to-datetime parse operator)."
                )
            # Converting a time zone keeps the int64 instant, so it stays a passthrough.
            # Localising naive values to a non-UTC source zone shifts the instant by
            # that zone's (DST-dependent) offset, which ONNX cannot express.
            source_tz = getattr(transformer, "source_time_zone", None)
            if source_tz not in (None, "UTC"):
                naive_sources = [
                    c
                    for c in (transformer._subset or [])
                    if getattr(check_dtypes.get(c), "time_zone", None) is None
                ]
                if naive_sources:
                    raise OnnxNotSupportedError(
                        f"CastColumns with source_time_zone={source_tz!r} cannot be exported "
                        f"to ONNX for naive columns {naive_sources}: localising to a non-UTC "
                        "zone needs time-zone offset rules that ONNX cannot express."
                    )
            return _identity_passthrough(input_names, output_names)
        if transformer.dtype == pl.String:
            # bool→string: safe via LabelEncoder ("false"/"true")
            # int→string:  Cast(→INT64)→Cast(→STRING) gives "1","2","3" format matching Polars
            # float→string: format mismatch ("1.0" vs "1") — coerce to Identity
            check_dtypes = transformer.__dict__.get("_onnx_orig_input_dtypes") or getattr(
                transformer, "_input_dtypes", {}
            )
            _int_types = {
                pl.Int8,
                pl.Int16,
                pl.Int32,
                pl.Int64,
                pl.UInt8,
                pl.UInt16,
                pl.UInt32,
                pl.UInt64,
            }
            non_bool_non_int = [
                c
                for c in (transformer._subset or [])
                if check_dtypes.get(c) not in {pl.Boolean} | _int_types
            ]
            if non_bool_non_int:
                msg = (
                    f"CastColumns with dtype=String cannot be exported to ONNX for "
                    f"float source columns {non_bool_non_int}. "
                    "ONNX Cast\u2192STRING format differs from Polars for float types."
                )
                if errors == "raise":
                    raise OnnxNotSupportedError(msg)
                return _identity_passthrough(input_names, output_names)
            nodes: list[onnx.NodeProto] = []
            subset_set = set(transformer._subset or [])
            for col, in_name in input_names.items():
                if col not in subset_set and col in output_names:
                    nodes.append(
                        oh.make_node("Identity", inputs=[in_name], outputs=[output_names[col]])
                    )
            if not transformer.inplace and not transformer.drop_columns:
                for col in transformer._subset or []:
                    if col in input_names and col in output_names:
                        nodes.append(
                            oh.make_node(
                                "Identity", inputs=[input_names[col]], outputs=[output_names[col]]
                            )
                        )
            for col in transformer._subset or []:
                if col not in input_names:  # pragma: no cover
                    continue
                in_name = input_names[col]
                if transformer.inplace:
                    out_name = output_names.get(col, col)
                else:
                    new_col = transformer._column_mapping.get(col, [col])[0]
                    out_name = output_names.get(new_col, new_col)
                src_dtype = check_dtypes.get(col)
                if src_dtype == pl.Boolean:
                    # Boolean: INT64 sentinel (-1=null, 0=false, 1=true) → string
                    nodes.append(
                        oh.make_node(
                            "LabelEncoder",
                            inputs=[in_name],
                            outputs=[out_name],
                            domain="ai.onnx.ml",
                            keys_int64s=[-1, 0, 1],
                            values_strings=["", "false", "true"],
                            default_string="",
                        )
                    )
                else:
                    # Integer: Cast(any → INT64) → Cast(INT64 → STRING)
                    int_name = f"{in_name}__CastToInt64"
                    nodes.append(
                        oh.make_node(
                            "Cast", inputs=[in_name], outputs=[int_name], to=TensorProto.INT64
                        )
                    )
                    if transformer._input_dtypes.get(col) not in (pl.Float32, pl.Float64):
                        nodes.append(
                            oh.make_node(
                                "Cast", inputs=[int_name], outputs=[out_name], to=TensorProto.STRING
                            )
                        )
                        continue
                    # Integer fed as floating point: a null is NaN, and a null string is "".
                    text_name, null_name = f"{out_name}__text", f"{out_name}__is_null"
                    nodes.append(
                        oh.make_node(
                            "Cast", inputs=[int_name], outputs=[text_name], to=TensorProto.STRING
                        )
                    )
                    nodes.append(oh.make_node("IsNaN", inputs=[in_name], outputs=[null_name]))
                    nodes += _replace_nulls(text_name, null_name, "", out_name)
            return nodes, []
        msg = (
            f"CastColumns with dtype={transformer.dtype!r} cannot be exported to ONNX. "
            "Only numeric and boolean target dtypes are supported."
        )
        if errors == "raise":
            raise OnnxNotSupportedError(msg)
        return _identity_passthrough(input_names, output_names)

    nodes = []
    subset = set(transformer._subset or [])

    for col, in_name in input_names.items():
        if col not in subset and col in output_names:
            nodes.append(oh.make_node("Identity", inputs=[in_name], outputs=[output_names[col]]))

    if not transformer.inplace and not transformer.drop_columns:
        for col in transformer._subset or []:
            if col in input_names and col in output_names:
                nodes.append(
                    oh.make_node("Identity", inputs=[input_names[col]], outputs=[output_names[col]])
                )

    for col in transformer._subset or []:
        if col not in input_names:  # pragma: no cover
            continue
        in_name = input_names[col]
        if transformer.inplace:
            out_name = output_names.get(col, col)
        else:
            new_col = transformer._column_mapping.get(col, [col])[0]
            out_name = output_names.get(new_col, new_col)
        src_dtype = transformer.__dict__.get("_onnx_orig_input_dtypes", {}).get(col)
        to = target_onnx_type
        if _nullable_integer_target(transformer, src_dtype):
            to = TensorProto.DOUBLE
        if src_dtype == pl.String and to in (TensorProto.FLOAT, TensorProto.DOUBLE):
            # A null string is "", which ONNX Runtime cannot parse: read it as "nan".
            code, null_name, text_name = (f"{out_name}__{s}" for s in ("code", "is_null", "text"))
            nodes.append(
                oh.make_node(
                    "LabelEncoder",
                    inputs=[in_name],
                    outputs=[code],
                    domain="ai.onnx.ml",
                    keys_strings=[""],
                    values_int64s=[1],
                    default_int64=0,
                )
            )
            nodes.append(
                oh.make_node("Cast", inputs=[code], outputs=[null_name], to=TensorProto.BOOL)
            )
            nodes += _replace_nulls(in_name, null_name, "nan", text_name)
            in_name = text_name
        nodes.append(oh.make_node("Cast", inputs=[in_name], outputs=[out_name], to=to))

    return nodes, []


# ── RoundSignificantDigits ────────────────────────────────────────────────────


@to_onnx_nodes.register(RoundSignificantDigits)
def _rsd_to_onnx_nodes(
    transformer: RoundSignificantDigits,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "coerce",
) -> tuple[list, list]:
    """Significant-figure rounding: round(x * 10^(n-1-floor(log10(|x|)))) / 10^(n-1-floor(log10(|x|))).

    Zero values are passed through unchanged via a Where node.
    """
    nodes: list[onnx.NodeProto] = []
    initializers: list[onnx.TensorProto] = []
    subset = set(transformer._subset or [])
    n = transformer.n_digits

    # Scalar constants reused across all columns
    ln10_name = "__rsd_ln10"
    ndig_name = f"__rsd_ndig_{n}"
    zero_name = "__rsd_zero"
    eps_name = "__rsd_eps"
    initializers += [
        onnx.numpy_helper.from_array(np.array([np.log(10.0)], dtype=np.float64), name=ln10_name),
        onnx.numpy_helper.from_array(np.array([float(n - 1)], dtype=np.float64), name=ndig_name),
        onnx.numpy_helper.from_array(np.array([0.0], dtype=np.float64), name=zero_name),
        onnx.numpy_helper.from_array(np.array([1e-300], dtype=np.float64), name=eps_name),
    ]

    for col, in_name in input_names.items():
        if col not in subset and col in output_names:
            nodes.append(oh.make_node("Identity", inputs=[in_name], outputs=[output_names[col]]))

    if not transformer.inplace and not transformer.drop_columns:
        for col in transformer._subset or []:
            if col in input_names and col in output_names:
                nodes.append(
                    oh.make_node("Identity", inputs=[input_names[col]], outputs=[output_names[col]])
                )

    for col in transformer._subset or []:
        if col not in input_names:  # pragma: no cover
            continue
        in_name = input_names[col]
        if transformer.inplace:
            out_name = output_names.get(col, col)
        else:
            new_col = transformer._column_mapping.get(col, [col])[0]
            out_name = output_names.get(new_col, new_col)

        p = f"{in_name}__rsd"
        # Cast to float64 for precision
        cast_name = f"{p}__f64"
        abs_name = f"{p}__abs"
        abs_safe_name = f"{p}__abs_safe"
        log_abs_name = f"{p}__log_abs"
        log10_name = f"{p}__log10"
        floor_name = f"{p}__floor"
        exp_name = f"{p}__exp"  # n_digits - 1 - floor(log10(|x|))
        ln_exp_name = f"{p}__ln_exp"
        factor_name = f"{p}__factor"
        scaled_name = f"{p}__scaled"
        rounded_name = f"{p}__rounded"
        result_name = f"{p}__result"
        is_zero_name = f"{p}__is_zero"

        nodes += [
            oh.make_node("Cast", inputs=[in_name], outputs=[cast_name], to=TensorProto.DOUBLE),
            oh.make_node("Abs", inputs=[cast_name], outputs=[abs_name]),
            # guard against log(0): max(|x|, eps)
            oh.make_node("Max", inputs=[abs_name, eps_name], outputs=[abs_safe_name]),
            oh.make_node("Log", inputs=[abs_safe_name], outputs=[log_abs_name]),
            oh.make_node("Div", inputs=[log_abs_name, ln10_name], outputs=[log10_name]),
            oh.make_node("Floor", inputs=[log10_name], outputs=[floor_name]),
            # exponent = (n_digits - 1) - floor(log10(|x|))
            oh.make_node("Sub", inputs=[ndig_name, floor_name], outputs=[exp_name]),
            # factor = 10^exponent = exp(exponent * ln(10))
            oh.make_node("Mul", inputs=[exp_name, ln10_name], outputs=[ln_exp_name]),
            oh.make_node("Exp", inputs=[ln_exp_name], outputs=[factor_name]),
            oh.make_node("Mul", inputs=[cast_name, factor_name], outputs=[scaled_name]),
            oh.make_node("Round", inputs=[scaled_name], outputs=[rounded_name]),
            oh.make_node("Div", inputs=[rounded_name, factor_name], outputs=[result_name]),
            # pass through zero unchanged
            oh.make_node("Equal", inputs=[cast_name, zero_name], outputs=[is_zero_name]),
            oh.make_node(
                "Where", inputs=[is_zero_name, zero_name, result_name], outputs=[out_name]
            ),
        ]

    return nodes, initializers


# ── DropLowCardinality, HighCardinalityFilter, Replace (ROADMAP G1) ───────────
# These supersede the "Not supported" notes in the module docstring for these three.
# The imports sit here so this block can be appended without touching the header.

from ..data_cleaning.drop_low_cardinality import DropLowCardinality  # noqa: E402
from ..data_cleaning.high_cardinality_filter import HighCardinalityFilter  # noqa: E402
from ..data_cleaning.replace import Replace  # noqa: E402


@to_onnx_nodes.register(DropLowCardinality)
def _drop_low_cardinality_to_onnx_nodes(
    transformer: DropLowCardinality, input_names, output_names, errors="coerce"
):
    return _identity_passthrough(input_names, output_names)


@to_onnx_nodes.register(HighCardinalityFilter)
def _high_cardinality_filter_to_onnx_nodes(
    transformer: HighCardinalityFilter, input_names, output_names, errors="coerce"
):
    return _identity_passthrough(input_names, output_names)


# Characters with a meaning in a Rust regex pattern (Polars ``str.replace_all`` is
# regex-based by default); a pattern without any of them is matched literally.
_REGEX_META = frozenset("\\.+*?()|[]{}^$#&-~")


def _replace_literal_supported(old: str, new: str) -> bool:
    """Return True when Polars' regex ``replace_all(old, new)`` equals a literal replace."""
    return bool(old) and not (set(old) & _REGEX_META) and "$" not in new


def _literal_replace_nodes(
    in_name: str, out_name: str, old: str, new: str, prefix: str
) -> tuple[list[onnx.NodeProto], list[onnx.TensorProto]]:
    """Replace every non-overlapping occurrence of ``old`` in ``in_name`` by ``new``.

    ``StringSplit`` (opset 20) cuts each string at ``old`` like Python's
    ``str.split``; a ``Loop`` then joins the pieces back with ``new``. The split
    output is padded with one empty column so it is at least one column wide,
    and pieces beyond each row's own split count are skipped.
    """

    def _str_init(name: str, value: str) -> onnx.TensorProto:
        return oh.make_tensor(name, TensorProto.STRING, [], [value.encode("utf-8")])

    def _i64_init(name: str, values: list[int], dims: list[int]) -> onnx.TensorProto:
        return oh.make_tensor(name, TensorProto.INT64, dims, values)

    p = prefix
    inits = [
        _str_init(f"{p}__empty", ""),
        _str_init(f"{p}__new", new),
        onnx.numpy_helper.from_array(np.array(False), name=f"{p}__false"),
        _i64_init(f"{p}__axis1", [1], [1]),
        _i64_init(f"{p}__zero", [0], []),
        _i64_init(f"{p}__one", [1], []),
        _i64_init(f"{p}__flat", [-1], [1]),
    ]
    nodes = [
        oh.make_node("StringSplit", [in_name], [f"{p}__parts", f"{p}__nsplit"], delimiter=old),
        # [N] column of "" (same length as the input), unsqueezed to [N, 1] as padding
        oh.make_node("Where", [f"{p}__false", in_name, f"{p}__empty"], [f"{p}__pad1d"]),
        oh.make_node("Unsqueeze", [f"{p}__pad1d", f"{p}__axis1"], [f"{p}__pad"]),
        oh.make_node("Concat", [f"{p}__parts", f"{p}__pad"], [f"{p}__padded"], axis=1),
        oh.make_node("Gather", [f"{p}__padded", f"{p}__zero"], [f"{p}__head"], axis=1),
        # trip count = padded width - 1 (as an int64 scalar)
        oh.make_node("Shape", [f"{p}__padded"], [f"{p}__shape"]),
        oh.make_node("Gather", [f"{p}__shape", f"{p}__one"], [f"{p}__width"], axis=0),
        oh.make_node("Sub", [f"{p}__width", f"{p}__one"], [f"{p}__trips"]),
    ]
    body = oh.make_graph(
        [
            oh.make_node("Add", [f"{p}__iter", f"{p}__one"], [f"{p}__k"]),
            oh.make_node("Gather", [f"{p}__padded", f"{p}__k"], [f"{p}__piece"], axis=1),
            oh.make_node("Less", [f"{p}__k", f"{p}__nsplit"], [f"{p}__valid"]),
            oh.make_node("StringConcat", [f"{p}__new", f"{p}__piece"], [f"{p}__joined"]),
            oh.make_node(
                "Where", [f"{p}__valid", f"{p}__joined", f"{p}__empty"], [f"{p}__addition"]
            ),
            oh.make_node("StringConcat", [f"{p}__acc_in", f"{p}__addition"], [f"{p}__acc_out"]),
            oh.make_node("Identity", [f"{p}__cond_in"], [f"{p}__cond_out"]),
        ],
        f"{p}__body",
        [
            oh.make_tensor_value_info(f"{p}__iter", TensorProto.INT64, []),
            oh.make_tensor_value_info(f"{p}__cond_in", TensorProto.BOOL, []),
            oh.make_tensor_value_info(f"{p}__acc_in", TensorProto.STRING, [None]),
        ],
        [
            oh.make_tensor_value_info(f"{p}__cond_out", TensorProto.BOOL, []),
            oh.make_tensor_value_info(f"{p}__acc_out", TensorProto.STRING, [None]),
        ],
    )
    nodes += [
        oh.make_node("Loop", [f"{p}__trips", "", f"{p}__head"], [f"{p}__looped"], body=body),
        # Shape inference loses the rank of a Loop output; Reshape restores it so a
        # following StringSplit (next replacement pair) can be type-checked.
        oh.make_node("Reshape", [f"{p}__looped", f"{p}__flat"], [out_name]),
    ]
    return nodes, inits


@to_onnx_nodes.register(Replace)
def _replace_to_onnx_nodes(
    transformer: Replace,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "raise",
) -> tuple[list[onnx.NodeProto], list[onnx.TensorProto]]:
    """Literal substring replacement via ``StringSplit`` + ``Loop`` + ``StringConcat``.

    Each ``(old, new)`` pair of a column is applied in order, like the chained
    ``str.replace_all`` calls of ``transform``. Polars treats ``old`` as a regex,
    so a pattern holding a regex metacharacter (or a ``new`` holding ``$``) cannot
    be reproduced: it raises ``OnnxNotSupportedError`` with ``errors='raise'`` and
    is passed through unchanged with ``errors='coerce'``. Null strings are fed as
    ``""``, the convention of the other string converters.
    """
    nodes: list[onnx.NodeProto] = []
    initializers: list[onnx.TensorProto] = []
    columns = set(transformer._columns)
    for col, in_name in input_names.items():
        if col in output_names and (col not in columns or not transformer.inplace):
            nodes.append(oh.make_node("Identity", [in_name], [output_names[col]]))

    for col in transformer._columns:
        if col not in input_names:  # pragma: no cover
            continue
        target = col if transformer.inplace else transformer._column_mapping[col][0]
        out_name = output_names.get(target, target)
        pairs = list(transformer.to_replace[col].items())
        unsupported = [old for old, new in pairs if not _replace_literal_supported(old, new)]
        if unsupported:
            if errors == "raise":
                raise OnnxNotSupportedError(
                    f"Replace: column '{col}' uses the pattern(s) {unsupported}, which Polars "
                    f"reads as regular expressions (or a replacement holding '$'). ONNX has no "
                    f"regex replace; only literal patterns can be exported. "
                    f"Use errors='coerce' to pass the column through unchanged."
                )
            nodes.append(oh.make_node("Identity", [input_names[col]], [out_name]))
            continue
        current = input_names[col]
        for i, (old, new) in enumerate(pairs):
            step_out = out_name if i == len(pairs) - 1 else f"{input_names[col]}__Replace{i}"
            step_nodes, step_inits = _literal_replace_nodes(
                current, step_out, old, new, prefix=f"{input_names[col]}__Replace{i}"
            )
            nodes += step_nodes
            initializers += step_inits
            current = step_out
        if not pairs:
            nodes.append(oh.make_node("Identity", [input_names[col]], [out_name]))
    return nodes, initializers


# ── SentinelToNull ────────────────────────────────────────────────────────────
# Float columns : Where(Or(Equal(x, s1), Equal(x, s2), ...), NaN, x)
# String columns: Where(LabelEncoder(x, keys=sentinels) == 1, "", x)
#                 (Polars null strings are "" at the ONNX boundary.)
# Integer columns with sentinels have no null representation in ONNX: raise, or
# pass through with errors='coerce'. NaN sentinels need no node (NaN is the null).

from ..data_cleaning.sentinel_to_null import SentinelToNull  # noqa: E402


@get_input_onnx_type.register(SentinelToNull)
def _sentinel_to_null_input_type(transformer: SentinelToNull, col: str) -> int:
    if col in transformer._string_columns:
        return TensorProto.STRING
    return get_input_onnx_type.dispatch(object)(transformer, col)


@get_output_onnx_type.register(SentinelToNull)
def _sentinel_to_null_output_type(transformer: SentinelToNull, col: str) -> int:
    if col in transformer._string_columns:
        return TensorProto.STRING
    return get_output_onnx_type.dispatch(object)(transformer, col)


@to_onnx_nodes.register(SentinelToNull)
def _sentinel_to_null_to_onnx_nodes(
    transformer: SentinelToNull,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "raise",
) -> tuple[list, list]:
    """Replace sentinel values with NaN (float columns) or "" (string columns)."""
    nodes: list[onnx.NodeProto] = []
    initializers: list[onnx.TensorProto] = []

    for col, in_name in input_names.items():
        if col not in output_names:  # pragma: no cover
            continue
        out_name = output_names[col]
        sentinels = transformer._sentinels.get(col)
        onnx_type = get_input_onnx_type(transformer, col)
        if not sentinels:
            nodes.append(oh.make_node("Identity", inputs=[in_name], outputs=[out_name]))
            continue

        prefix = f"{in_name}__SentinelToNull"
        if onnx_type == TensorProto.STRING:
            fill_init = f"{prefix}__fill"
            mask_i64 = f"{prefix}__mask_i64"
            mask_bool = f"{prefix}__mask_bool"
            # make_tensor's stub types vals as int|float; STRING tensors take bytes at runtime.
            initializers.append(oh.make_tensor(fill_init, TensorProto.STRING, [1], [b""]))  # type: ignore[list-item]
            nodes += [
                oh.make_node(
                    "LabelEncoder",
                    domain="ai.onnx.ml",
                    inputs=[in_name],
                    outputs=[mask_i64],
                    keys_strings=[str(s) for s in sentinels],
                    values_int64s=[1] * len(sentinels),
                    default_int64=0,
                ),
                oh.make_node("Cast", inputs=[mask_i64], outputs=[mask_bool], to=TensorProto.BOOL),
                oh.make_node("Where", inputs=[mask_bool, fill_init, in_name], outputs=[out_name]),
            ]
        elif onnx_type in (TensorProto.FLOAT, TensorProto.DOUBLE):
            np_dtype = _onnx_type_to_numpy(onnx_type)
            nan_init = f"{prefix}__nan"
            initializers.append(
                onnx.numpy_helper.from_array(np.array([np.nan], dtype=np_dtype), name=nan_init)
            )
            mask = ""
            for i, value in enumerate(sentinels):
                value_init = f"{prefix}__value{i}"
                eq_out = f"{prefix}__eq{i}"
                initializers.append(
                    onnx.numpy_helper.from_array(np.array([value], dtype=np_dtype), name=value_init)
                )
                nodes.append(oh.make_node("Equal", inputs=[in_name, value_init], outputs=[eq_out]))
                if mask:
                    or_out = f"{prefix}__or{i}"
                    nodes.append(oh.make_node("Or", inputs=[mask, eq_out], outputs=[or_out]))
                    mask = or_out
                else:
                    mask = eq_out
            nodes.append(
                oh.make_node("Where", inputs=[mask, nan_init, in_name], outputs=[out_name])
            )
        else:
            if errors == "raise":
                raise OnnxNotSupportedError(
                    f"SentinelToNull: column '{col}' is not a float or string column, so it "
                    f"has no null representation in ONNX and its sentinels cannot be "
                    f"converted. Cast it to a float dtype before SentinelToNull, or use "
                    f"errors='coerce' to pass it through unchanged."
                )
            nodes.append(oh.make_node("Identity", inputs=[in_name], outputs=[out_name]))

    return nodes, initializers
