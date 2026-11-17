# SPDX-License-Identifier: Apache-2.0
"""ONNX converters for gators.encoders transformers.

Importing this module registers all supported converters.

Supported
---------
_BaseEncoder subclasses (OrdinalEncoder, TargetEncoder, WOEEncoder, CountEncoder, …):
    ai.onnx.ml.LabelEncoder — string→float or float→float (boolean) lookup from mapping_.
    handle_unknown/handle_missing set the default and the "" (null) key; "error" cannot
    raise in ONNX and exports as the "value" encoding, "null" exports as NaN.
    A non-float ``dtype`` adds a Cast to INT64 (integer types) or BOOL.
OneHotEncoder:
    One ai.onnx.ml.LabelEncoder node per category: cat→1.0, others→0.0.
BinaryEncoder, BaseNEncoder, SumEncoder, HelmertEncoder, BackwardDifferenceEncoder,
PolynomialEncoder (_TableEncoder):
    One ai.onnx.ml.LabelEncoder per output column mapping the string category to its code
    (bit, base-N digit or contrast value).
RareCategoryEncoder:
    ai.onnx.ml.LabelEncoder (string→int64) indicator + Cast to bool + Constant default
    string + Where node to replace rare categories and pass through all others unchanged.
HashEncoder:
    ai.onnx.ml.LabelEncoder using the vocabulary→bucket mapping computed at fit time.
    Unknown values at inference time fall back to bucket 0.
TargetEncoder:
    The _BaseEncoder lookup, one LabelEncoder per output column (one per class for a
    multiclass target); with ``smooth`` set, unknown categories default to the prior.
    Out-of-fold encodings (``cv``) only concern ``fit_transform`` and are not exported.
"""

from __future__ import annotations

import polars as pl

from ..encoders._base_encoder import _BaseEncoder
from ..encoders._table_encoder import _TableEncoder
from ..encoders.hash_encoder import HashEncoder
from ..encoders.onehot_encoder import _MISSING, OneHotEncoder
from ..encoders.rare_category_encoder import RareCategoryEncoder
from ..encoders.target_encoder import TargetEncoder
from ._converters import (
    get_input_onnx_type,
    get_output_columns,
    get_output_onnx_type,
    resolve_declared_output_dtype,
    to_onnx_nodes,
)

try:
    import onnx
    import onnx.helper as oh
    from onnx import TensorProto
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "The 'onnx' package is required for ONNX export. Install it with: pip install gators[onnx]"
    ) from exc


def dtype_onnx_type(dtype: str) -> int:
    """Return the ONNX type of an encoder or indicator ``dtype`` option.

    Float options stay FLOAT (LabelEncoder emits float32), integers become INT64 and
    "boolean" becomes BOOL.
    """
    if dtype.startswith("float"):
        return TensorProto.FLOAT
    return TensorProto.BOOL if dtype == "boolean" else TensorProto.INT64


def _float_then_cast(out_name: str, dtype: str) -> tuple[str, list]:
    """Return the tensor a float LabelEncoder writes to and the Cast nodes that follow it.

    For a float ``dtype`` the LabelEncoder writes ``out_name`` directly. Otherwise it
    writes a temporary float tensor that a Cast turns into ``out_name``.
    """
    onnx_type = dtype_onnx_type(dtype)
    if onnx_type == TensorProto.FLOAT:
        return out_name, []
    tmp = f"{out_name}__float"
    return tmp, [oh.make_node("Cast", inputs=[tmp], outputs=[out_name], to=onnx_type)]


def _nan_if_none(value: float | None) -> float:
    """Return ``value`` as a float, with ``None`` (a Polars null) as NaN."""
    return float("nan") if value is None else float(value)


# ── _BaseEncoder: input/output type hooks ─────────────────────────────────────


@get_output_columns.register(_BaseEncoder)
def _encoder_output_columns(transformer: _BaseEncoder, input_columns: list[str]) -> list[str]:
    if transformer.inplace or not transformer._column_mapping:
        return list(input_columns)
    new_cols = [name for names in transformer._column_mapping.values() for name in names]
    if transformer.drop_columns:
        dropped = set(transformer._column_mapping)
        return [c for c in input_columns if c not in dropped] + new_cols
    return list(input_columns) + new_cols


@get_input_onnx_type.register(_BaseEncoder)
def _encoder_input_onnx_type(transformer: _BaseEncoder, col: str) -> int:
    if col not in transformer.mapping_:
        return TensorProto.FLOAT
    first_key = next((k for k in transformer.mapping_[col] if k is not None), None)
    if isinstance(first_key, str):
        # 'true'/'false' keys from a Boolean Polars column → FLOAT (0.0/1.0 in ONNX).
        # But if _input_dtypes says the column is actually String, keep STRING.
        if first_key.lower() in ("true", "false"):
            col_dtype = (transformer._input_dtypes or {}).get(col)
            if col_dtype != pl.String:
                return TensorProto.FLOAT
        return TensorProto.STRING
    return TensorProto.FLOAT


@get_output_onnx_type.register(_BaseEncoder)
def _encoder_output_onnx_type(transformer: _BaseEncoder, col: str) -> int:
    # Not using _output_dtypes here: LabelEncoder always emits float32 (values_floats=)
    # regardless of float_datatype, so the hardcoded FLOAT below reflects ONNX reality,
    # while _output_dtypes declares Float64 (true Polars dtype).
    # New renamed column (e.g. is_vaulted__encode_woe): always FLOAT
    if col in {name for names in (transformer._column_mapping or {}).values() for name in names}:
        return dtype_onnx_type(transformer.dtype)
    # Inplace-encoded column (same name, overwritten as FLOAT)
    if col in transformer.mapping_ and transformer.inplace:
        return dtype_onnx_type(transformer.dtype)
    # Original column kept as pass-through (inplace=False, drop_columns=False): preserve input type
    return get_input_onnx_type(transformer, col)


# ── OneHotEncoder: schema hooks ───────────────────────────────────────────────


@get_output_columns.register(OneHotEncoder)
def _ohe_output_columns(transformer: OneHotEncoder, input_columns: list[str]) -> list[str]:
    subset = set(transformer._subset or [])
    if transformer.drop_columns:
        result = [col for col in input_columns if col not in subset]
    else:
        result = list(input_columns)
    result += [name for names in transformer._column_mapping.values() for name in names]
    return result


@get_input_onnx_type.register(OneHotEncoder)
def _ohe_input_onnx_type(transformer: OneHotEncoder, col: str) -> int:
    return TensorProto.STRING if col in (transformer._subset or []) else TensorProto.FLOAT


@get_output_onnx_type.register(OneHotEncoder)
def _ohe_output_onnx_type(transformer: OneHotEncoder, col: str) -> int:
    # Not using _output_dtypes here: LabelEncoder always emits float32 regardless of
    # float_datatype, while _output_dtypes declares Float64 (true Polars dtype).
    # Pass-through columns: defer to the input-type hook.
    # Binary output columns: LabelEncoder with values_floats always outputs FLOAT.
    dtypes = getattr(transformer, "_input_dtypes", {})
    if col in dtypes:
        return get_input_onnx_type(transformer, col)
    return dtype_onnx_type(transformer.dtype)


def _lookup_nodes(
    transformer: _BaseEncoder,
    col: str,
    in_name: str,
    out_name: str,
    learned: dict,
    fill: float | None = None,
) -> list:
    """Return the LabelEncoder node looking up ``learned`` for source column ``col``.

    ``fill`` replaces the encoder's built-in encoding of unknown categories (as in
    ``_BaseEncoder._unknown_fill``), e.g. the per-column prior of a smoothed
    ``TargetEncoder``.
    """
    nodes: list[onnx.NodeProto] = []
    default = _nan_if_none(transformer._unknown_fill(fill))
    mapping = transformer._effective_mapping(learned, fill)
    first_key = next((k for k in mapping if k is not None), None)
    col_dtype = (transformer._input_dtypes or {}).get(col)
    # is_bool_str: keys 'true'/'false' from a Boolean column → FLOAT input; not for String columns
    is_bool_str = (
        isinstance(first_key, str)
        and first_key.lower() in ("true", "false")
        and col_dtype != pl.String
    )
    if isinstance(first_key, bool):
        nodes.append(
            oh.make_node(
                "LabelEncoder",
                inputs=[in_name],
                outputs=[out_name],
                domain="ai.onnx.ml",
                keys_floats=[0.0, 1.0],
                values_floats=[
                    _nan_if_none(mapping.get(False, default)),
                    _nan_if_none(mapping.get(True, default)),
                ],
                default_float=default,
            )
        )
    elif is_bool_str:
        # Boolean Polars column encoded as 'false'/'true' strings; ONNX tensor is FLOAT 0.0/1.0
        # Keys may be title-cased (str(True)/str(False)) or lowercase - match case-insensitively.
        lower_mapping = {str(k).lower(): v for k, v in mapping.items() if k is not None}
        nodes.append(
            oh.make_node(
                "LabelEncoder",
                inputs=[in_name],
                outputs=[out_name],
                domain="ai.onnx.ml",
                keys_floats=[0.0, 1.0],
                values_floats=[
                    _nan_if_none(lower_mapping.get("false", default)),
                    _nan_if_none(lower_mapping.get("true", default)),
                ],
                default_float=default,
            )
        )
    elif isinstance(first_key, str):
        nodes.append(
            oh.make_node(
                "LabelEncoder",
                inputs=[in_name],
                outputs=[out_name],
                domain="ai.onnx.ml",
                # A null category is fed to ONNX as "" (see the string input convention).
                keys_strings=["" if k is None else str(k) for k in mapping],
                values_floats=[_nan_if_none(v) for v in mapping.values()],
                default_float=default,
            )
        )
    else:
        # numeric (float/int) keys — e.g. WOE-encoded indicator columns
        nodes.append(
            oh.make_node(
                "LabelEncoder",
                inputs=[in_name],
                outputs=[out_name],
                domain="ai.onnx.ml",
                keys_floats=[float(k) for k in mapping if k is not None],
                values_floats=[_nan_if_none(v) for k, v in mapping.items() if k is not None],
                default_float=default,
            )
        )
    return nodes


# ── _BaseEncoder: to_onnx_nodes ───────────────────────────────────────────────


@to_onnx_nodes.register(_BaseEncoder)
def _base_encoder_to_onnx_nodes(
    transformer: _BaseEncoder,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "raise",
) -> tuple[list, list]:
    """ai.onnx.ml.LabelEncoder lookup from mapping_.

    Boolean-keyed columns use keys_floats (False=0.0, True=1.0).
    Numeric-keyed columns (float/int, non-bool) use keys_floats with actual values.
    String-keyed columns use keys_strings.
    Unknown categories get the ``handle_unknown`` encoding (NaN for "null"); for
    string keys a null (fed as "") gets the ``handle_missing`` encoding.
    """
    nodes: list[onnx.NodeProto] = []
    targeted = set(transformer.mapping_)

    for col, in_name in input_names.items():
        if col not in targeted and col in output_names:
            nodes.append(oh.make_node("Identity", inputs=[in_name], outputs=[output_names[col]]))

    for col, learned in transformer.mapping_.items():
        if col not in input_names:  # pragma: no cover
            continue
        in_name = input_names[col]
        # For inplace=False the output tensor uses the renamed column; for inplace=True it uses the same name.
        if transformer.inplace:
            actual_out = col
        else:
            actual_out = transformer._column_mapping.get(col, [col])[0]
            # If drop_columns=False the source col also passes through unchanged
            if not transformer.drop_columns and col in output_names:
                nodes.append(
                    oh.make_node("Identity", inputs=[in_name], outputs=[output_names[col]])
                )
        out_name, cast_nodes = _float_then_cast(
            output_names.get(actual_out, actual_out), transformer.dtype
        )
        nodes.extend(_lookup_nodes(transformer, col, in_name, out_name, learned))
        nodes.extend(cast_nodes)

    return nodes, []


# ── OneHotEncoder: to_onnx_nodes ──────────────────────────────────────────────


@to_onnx_nodes.register(OneHotEncoder)
def _ohe_to_onnx_nodes(
    transformer: OneHotEncoder,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "raise",
) -> tuple[list, list]:
    """One LabelEncoder per category: keys_strings=[cat], values_floats=[1.0], default=0.0."""
    nodes: list[onnx.NodeProto] = []
    subset = set(transformer._subset or [])

    for col, in_name in input_names.items():
        if col not in subset and col in output_names:
            nodes.append(oh.make_node("Identity", inputs=[in_name], outputs=[output_names[col]]))

    # drop_columns=False: the original subset column also passes through unchanged
    if not transformer.drop_columns:
        for col in transformer._subset or []:
            if col in input_names and col in output_names:
                nodes.append(
                    oh.make_node("Identity", inputs=[input_names[col]], outputs=[output_names[col]])
                )

    unknown_fill = transformer._unknown_fill()
    override_unknown = unknown_fill != 0.0
    override_missing = transformer.handle_missing in ("value", "null")
    missing_as_category = transformer.handle_missing == "category"
    for col, cats in (transformer._column_categories or {}).items():
        if col not in input_names:  # pragma: no cover
            continue
        in_name = input_names[col]
        ohe_cols = transformer._column_mapping.get(col, [])
        kept = transformer._indicator_categories(col)
        # Null strings are fed to ONNX as "": they belong to the MISSING__ category.
        aliases = {c: [c, ""] if missing_as_category and c == _MISSING else [c] for c in cats}
        for cat, ohe_col in zip(kept, ohe_cols, strict=True):
            out_name, cast_nodes = _float_then_cast(
                output_names.get(ohe_col, ohe_col), transformer.dtype
            )
            # Default path: only this category is listed and everything else is 0.0.
            # Otherwise every known category (dropped ones included) is listed so the
            # default only hits unknowns.
            listed = cats if override_unknown else [cat]
            values = {key: 1.0 if c == cat else 0.0 for c in listed for key in aliases[c]}
            if override_missing:
                values[""] = _nan_if_none(transformer._missing_fill())
            nodes.append(
                oh.make_node(
                    "LabelEncoder",
                    inputs=[in_name],
                    outputs=[out_name],
                    domain="ai.onnx.ml",
                    keys_strings=list(values),
                    values_floats=list(values.values()),
                    default_float=_nan_if_none(unknown_fill) if override_unknown else 0.0,
                )
            )
            nodes.extend(cast_nodes)

    return nodes, []


# ── RareCategoryEncoder: schema hooks ─────────────────────────────────────────


@get_output_columns.register(RareCategoryEncoder)
def _rare_encoder_output_columns(
    transformer: RareCategoryEncoder, input_columns: list[str]
) -> list[str]:
    if transformer.inplace or not transformer._column_mapping:
        return list(input_columns)
    new_cols = [name for names in transformer._column_mapping.values() for name in names]
    if transformer.drop_columns:
        dropped = set(transformer._column_mapping)
        return [c for c in input_columns if c not in dropped] + new_cols
    return list(input_columns) + new_cols


@get_input_onnx_type.register(RareCategoryEncoder)
def _rare_encoder_input_onnx_type(transformer: RareCategoryEncoder, col: str) -> int:
    return TensorProto.STRING if col in (transformer._subset or []) else TensorProto.FLOAT


@get_output_onnx_type.register(RareCategoryEncoder)
def _rare_encoder_output_onnx_type(transformer: RareCategoryEncoder, col: str) -> int:
    declared = resolve_declared_output_dtype(transformer, col)
    if declared is not None:
        return declared
    if transformer.inplace and col in (transformer._subset or []):
        return TensorProto.STRING
    return get_input_onnx_type(transformer, col)


# ── RareCategoryEncoder: to_onnx_nodes ────────────────────────────────────────


@to_onnx_nodes.register(RareCategoryEncoder)
def _rare_encoder_to_onnx_nodes(
    transformer: RareCategoryEncoder,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "raise",
) -> tuple[list, list]:
    """String→string replacement: rare categories → default, others pass through unchanged.

    LabelEncoder (string→int64) marks rare categories as 1, all others as 0.  Cast to bool
    then selects via Where between a broadcast default constant and the original input.
    """
    nodes: list[onnx.NodeProto] = []
    targeted = set(transformer.mapping_)

    for col, in_name in input_names.items():
        if col not in targeted and col in output_names:
            nodes.append(oh.make_node("Identity", inputs=[in_name], outputs=[output_names[col]]))

    for col, mapping in transformer.mapping_.items():
        if col not in input_names:  # pragma: no cover
            continue
        in_name = input_names[col]

        if transformer.inplace:
            actual_out = col
        else:
            actual_out = transformer._column_mapping.get(col, [col])[0]
            if not transformer.drop_columns and col in output_names:
                nodes.append(
                    oh.make_node("Identity", inputs=[in_name], outputs=[output_names[col]])
                )
        out_name = output_names.get(actual_out, actual_out)

        if not mapping:
            nodes.append(oh.make_node("Identity", inputs=[in_name], outputs=[out_name]))
            continue

        indicator = f"{col}__rare_indicator"
        is_rare = f"{col}__is_rare"
        default_const = f"{col}__rare_default_const"

        # integer indicator: 1 for rare categories, 0 for everything else
        nodes.append(
            oh.make_node(
                "LabelEncoder",
                inputs=[in_name],
                outputs=[indicator],
                domain="ai.onnx.ml",
                keys_strings=[str(k) for k in mapping],
                values_int64s=[1] * len(mapping),
                default_int64=0,
            )
        )
        nodes.append(
            oh.make_node("Cast", inputs=[indicator], outputs=[is_rare], to=TensorProto.BOOL)
        )
        # Scalar [1] default string; Where broadcasts it against the [N] input
        nodes.append(
            oh.make_node(
                "Constant",
                inputs=[],
                outputs=[default_const],
                value=oh.make_tensor(
                    f"{col}__rare_default_val",
                    TensorProto.STRING,
                    [1],
                    # onnx's make_tensor stub types vals as int|float only; STRING tensors accept bytes at runtime.
                    [transformer.default.encode()],  # type: ignore[list-item]
                ),
            )
        )
        # Non-rare categories pass through unchanged; rare ones get the default string
        nodes.append(
            oh.make_node("Where", inputs=[is_rare, default_const, in_name], outputs=[out_name])
        )

    return nodes, []


# ── HashEncoder ───────────────────────────────────────────────────────────────


@get_output_columns.register(HashEncoder)
def _hash_encoder_output_columns(transformer: HashEncoder, input_columns: list[str]) -> list[str]:
    if transformer.inplace or not transformer._column_mapping:
        return list(input_columns)
    new_cols = [name for names in transformer._column_mapping.values() for name in names]
    if transformer.drop_columns:
        dropped = set(transformer._column_mapping)
        return [c for c in input_columns if c not in dropped] + new_cols
    return list(input_columns) + new_cols


@get_input_onnx_type.register(HashEncoder)
def _hash_encoder_input_type(transformer: HashEncoder, col: str) -> int:
    return TensorProto.STRING if col in (transformer._subset or []) else TensorProto.FLOAT


@get_output_onnx_type.register(HashEncoder)
def _hash_encoder_output_type(transformer: HashEncoder, col: str) -> int:
    # Not using _output_dtypes here: LabelEncoder always emits float32 regardless of
    # float_datatype, while _output_dtypes declares Float64 (true Polars dtype).
    if col in {
        name for names in (transformer._column_mapping or {}).values() for name in names
    } or (transformer.inplace and col in (transformer._subset or [])):
        return TensorProto.FLOAT
    return get_input_onnx_type(transformer, col)


@to_onnx_nodes.register(HashEncoder)
def _hash_encoder_to_onnx_nodes(
    transformer: HashEncoder,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "raise",
) -> tuple[list, list]:
    """LabelEncoder from vocabulary→bucket mapping stored at fit time.

    Known values map to their exact Polars hash bucket.  Values unseen during
    fit fall back to bucket 0.0.
    """
    nodes: list[onnx.NodeProto] = []
    subset = set(transformer._subset or [])

    for col, in_name in input_names.items():
        if col not in subset and col in output_names:
            nodes.append(oh.make_node("Identity", inputs=[in_name], outputs=[output_names[col]]))

    for col in transformer._subset or []:
        if col not in input_names:  # pragma: no cover
            continue
        in_name = input_names[col]
        mapping = transformer._hash_mapping_.get(col, {})

        if transformer.inplace:
            out_name = output_names.get(col, col)
        else:
            actual_out = transformer._column_mapping.get(col, [col])[0]
            if not transformer.drop_columns and col in output_names:
                nodes.append(
                    oh.make_node("Identity", inputs=[in_name], outputs=[output_names[col]])
                )
            out_name = output_names.get(actual_out, actual_out)

        nodes.append(
            oh.make_node(
                "LabelEncoder",
                domain="ai.onnx.ml",
                inputs=[in_name],
                outputs=[out_name],
                keys_strings=list(mapping.keys()),
                values_floats=[float(v) for v in mapping.values()],
                default_float=0.0,
            )
        )

    return nodes, []


# ── BinaryEncoder, BaseNEncoder and contrast encoders (_TableEncoder) ─────────────────────────────────────────────────────────────


@get_output_columns.register(_TableEncoder)
def _binary_encoder_output_columns(
    transformer: _TableEncoder, input_columns: list[str]
) -> list[str]:
    subset = set(transformer._subset or [])
    result = (
        [c for c in input_columns if c not in subset]
        if transformer.drop_columns
        else list(input_columns)
    )
    for col in transformer._subset or []:
        result += transformer._column_mapping.get(col, [])
    return result


@get_input_onnx_type.register(_TableEncoder)
def _binary_encoder_input_onnx_type(transformer: _TableEncoder, col: str) -> int:
    return TensorProto.STRING if col in (transformer._subset or []) else TensorProto.FLOAT


@get_output_onnx_type.register(_TableEncoder)
def _binary_encoder_output_onnx_type(transformer: _TableEncoder, col: str) -> int:
    # Not using _output_dtypes here: LabelEncoder always emits float32 regardless of
    # float_datatype, while _output_dtypes declares Float64 (true Polars dtype).
    # Subset columns pass through as STRING when drop_columns=False; bit columns are FLOAT.
    if col in (transformer._subset or []):
        return TensorProto.STRING
    return dtype_onnx_type(transformer.dtype)


@to_onnx_nodes.register(_TableEncoder)
def _binary_encoder_to_onnx_nodes(
    transformer: _TableEncoder,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "raise",
) -> tuple[list, list]:
    """One LabelEncoder per output column: maps string categories to their code value."""
    nodes: list[onnx.NodeProto] = []
    subset = set(transformer._subset or [])

    for col, in_name in input_names.items():
        if col not in subset and col in output_names:
            nodes.append(oh.make_node("Identity", inputs=[in_name], outputs=[output_names[col]]))

    for col in transformer._subset or []:
        if col not in input_names:  # pragma: no cover
            continue
        in_name = input_names[col]

        if not transformer.drop_columns and col in output_names:
            nodes.append(oh.make_node("Identity", inputs=[in_name], outputs=[output_names[col]]))

        for bit_col in transformer._column_mapping.get(col, []):
            mapping = transformer._effective_mapping(transformer.mapping_.get(bit_col, {}))
            out_name, cast_nodes = _float_then_cast(
                output_names.get(bit_col, bit_col), transformer.dtype
            )
            nodes.append(
                oh.make_node(
                    "LabelEncoder",
                    domain="ai.onnx.ml",
                    inputs=[in_name],
                    outputs=[out_name],
                    keys_strings=["" if k is None else str(k) for k in mapping],
                    values_floats=[_nan_if_none(v) for v in mapping.values()],
                    default_float=_nan_if_none(transformer._unknown_fill()),
                )
            )
            nodes.extend(cast_nodes)

    return nodes, []


# ── TargetEncoder ─────────────────────────────────────────────────────────────


@get_output_columns.register(TargetEncoder)
def _target_encoder_output_columns(
    transformer: TargetEncoder, input_columns: list[str]
) -> list[str]:
    if not transformer._multiclass:
        return _encoder_output_columns(transformer, input_columns)
    new_cols = [name for names in transformer._column_mapping.values() for name in names]
    if transformer.inplace or transformer.drop_columns:
        dropped = set(transformer._column_mapping)
        return [c for c in input_columns if c not in dropped] + new_cols
    return list(input_columns) + new_cols


@get_input_onnx_type.register(TargetEncoder)
def _target_encoder_input_onnx_type(transformer: TargetEncoder, col: str) -> int:
    known = transformer._known_categories()
    if col not in known:
        return TensorProto.FLOAT
    first_key = next((k for k in known[col] if k is not None), None)
    if isinstance(first_key, str):
        if first_key.lower() in ("true", "false"):
            if (transformer._input_dtypes or {}).get(col) != pl.String:
                return TensorProto.FLOAT
        return TensorProto.STRING
    return TensorProto.FLOAT


@to_onnx_nodes.register(TargetEncoder)
def _target_encoder_to_onnx_nodes(
    transformer: TargetEncoder,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "raise",
) -> tuple[list, list]:
    """One LabelEncoder per output column, defaulting to the prior when ``smooth`` is set."""
    nodes: list[onnx.NodeProto] = []
    known = transformer._known_categories()
    keep_source = not transformer.inplace and not transformer.drop_columns
    for col, in_name in input_names.items():
        if (col not in known or keep_source) and col in output_names:
            nodes.append(oh.make_node("Identity", inputs=[in_name], outputs=[output_names[col]]))
    multiclass = transformer._multiclass
    for col in transformer._subset or []:
        if col not in known or col not in input_names:
            continue
        for name in transformer._column_mapping.get(col, []):
            key = name if multiclass else col
            if key not in transformer.mapping_:  # pragma: no cover
                continue
            out = col if transformer.inplace and not multiclass else name
            out_name, cast_nodes = _float_then_cast(output_names.get(out, out), transformer.dtype)
            nodes.extend(
                _lookup_nodes(
                    transformer,
                    col,
                    input_names[col],
                    out_name,
                    transformer.mapping_[key],
                    transformer._prior(key, transformer._priors),
                )
            )
            nodes.extend(cast_nodes)
    return nodes, []
