# SPDX-License-Identifier: Apache-2.0
"""ONNX converters for gators.scalers transformers.

Importing this module registers all supported converters.

Supported
---------
StandardScaler         : (X - mean) / std
MinmaxScaler           : (X - min) * ((b - a) / (max - min)) + a, feature_range=(a, b)
MaxAbsScaler           : X * (1 / max|X|)
RobustScaler           : (X - median) * scale
Log1pScaler            : log1p(X)  —  base e, 2, or 10
ArcSinhScaler          : Asinh(X)
ArcSinSquareRootScaler : Asin(Sqrt(X))
Normalizer             : X / row norm (l1, l2 or max)
PowerScaler            : Pow(X, power)
BoxCox                 : (X^λ - 1) / λ  (or Log(X) when λ=0)
QuantileTransformer    : interpolation over the stored quantiles (+ normal ppf, Acklam approximation)
YeoJohnson             : two-branch power transform; lambda given or estimated at fit time
"""

from __future__ import annotations

import math
from typing import Any

from ..scalers.arcsin_squareroot_scaler import ArcSinSquareRootScaler
from ..scalers.arcsinh_scaler import ArcSinhScaler
from ..scalers.box_cox import BoxCox
from ..scalers.log1p_scaler import Log1pScaler
from ..scalers.max_abs_scaler import MaxAbsScaler
from ..scalers.minmax_scaler import MinmaxScaler
from ..scalers.normalizer import Normalizer
from ..scalers.power_scaler import PowerScaler
from ..scalers.quantile_transformer import BOUNDS_THRESHOLD, QuantileTransformer
from ..scalers.robust_scaler import RobustScaler
from ..scalers.standard_scaler import StandardScaler
from ..scalers.yeo_johnson import YeoJohnson
from ._converters import (
    _onnx_type_to_numpy,
    col_out_name,
    get_input_onnx_type,
    get_output_onnx_type,
    is_passed_through,
    to_onnx_nodes,
)
from ._float_inputs import common_float_type, float_inputs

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


def _scaled_columns(transformer: Any) -> list[str]:
    return transformer._subset or []


@to_onnx_nodes.register(StandardScaler)
@float_inputs(_scaled_columns, per_column=True)
def _standard_scaler_to_onnx_nodes(
    transformer: StandardScaler,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "raise",
) -> tuple[list, list]:
    """(X - mean) / std  as  Mul(Sub(X, mean), 1/std).

    mean and 1/std are stored during fit() in _offset and _scale respectively.
    """
    nodes: list[onnx.NodeProto] = []
    initializers: list[onnx.TensorProto] = []
    targeted = set(transformer._subset or [])

    for col, in_name in input_names.items():
        if is_passed_through(transformer, col, targeted):
            nodes.append(oh.make_node("Identity", inputs=[in_name], outputs=[output_names[col]]))

    for col in transformer._subset or []:
        if col not in input_names:  # pragma: no cover
            continue
        in_name = input_names[col]
        out_name = col_out_name(transformer, col, output_names)
        prefix = f"{in_name}__StandardScaler"
        offset_init = f"{prefix}__offset"
        scale_init = f"{prefix}__scale"
        sub_out = f"{prefix}__sub"
        np_dtype = _onnx_type_to_numpy(get_input_onnx_type(transformer, col))
        initializers.append(
            onnx.numpy_helper.from_array(
                np.array([transformer._offset[col]], dtype=np_dtype), name=offset_init
            )
        )
        initializers.append(
            onnx.numpy_helper.from_array(
                np.array([transformer._scale[col]], dtype=np_dtype), name=scale_init
            )
        )
        nodes.append(oh.make_node("Sub", inputs=[in_name, offset_init], outputs=[sub_out]))
        nodes.append(oh.make_node("Mul", inputs=[sub_out, scale_init], outputs=[out_name]))

    return nodes, initializers


def _make_init(name: str, value: float, onnx_type: int) -> onnx.TensorProto:
    return onnx.numpy_helper.from_array(
        np.array([value], dtype=_onnx_type_to_numpy(onnx_type)), name=name
    )


def _col_passthrough_and_targeted(
    transformer: Any,
    input_names: dict[str, str],
    output_names: dict[str, str],
    targeted: set[str] | None = None,
) -> tuple[list[onnx.NodeProto], set[str]]:
    """Emit Identity nodes for passed-through columns; return set of targeted column names."""
    if targeted is None:
        targeted = set(transformer._subset or [])
    nodes = [
        oh.make_node("Identity", inputs=[v], outputs=[output_names[k]])
        for k, v in input_names.items()
        if is_passed_through(transformer, k, targeted)
    ]
    return nodes, targeted


# ── Output types ──────────────────────────────────────────────────────────────

_SCALERS = (
    ArcSinSquareRootScaler,
    ArcSinhScaler,
    BoxCox,
    Log1pScaler,
    MaxAbsScaler,
    MinmaxScaler,
    PowerScaler,
    QuantileTransformer,
    RobustScaler,
    StandardScaler,
    YeoJohnson,
)


def _scaled_source(transformer: Any, col: str) -> str | None:
    """Return the targeted input column that ``col`` is computed from, if any."""
    reverse = {v: k for k, values in transformer._column_mapping.items() for v in values}
    src = reverse.get(col, col)
    return src if src in (transformer._subset or []) else None


def _scaler_output_onnx_type(transformer: Any, col: str) -> int:
    # The converters compute a FLOAT input in FLOAT and any other in DOUBLE, so the output
    # follows the source tensor (FLOAT after an encoder), not the declared Float64.
    src = _scaled_source(transformer, col)
    if src is not None and (transformer.inplace or col != src):
        return common_float_type([get_input_onnx_type(transformer, src)])
    return get_output_onnx_type.dispatch(object)(transformer, col)


for _cls in _SCALERS:
    get_output_onnx_type.register(_cls)(_scaler_output_onnx_type)


@get_output_onnx_type.register(Normalizer)
def _normalizer_output_onnx_type(transformer: Normalizer, col: str) -> int:
    # Mirrors the converter: a single shared FLOAT/DOUBLE input type, otherwise DOUBLE.
    src = _scaled_source(transformer, col)
    if src is None or (col == src and not transformer.inplace):
        return get_output_onnx_type.dispatch(object)(transformer, col)
    types = {get_input_onnx_type(transformer, c) for c in transformer._subset or []}
    if len(types) == 1 and types <= {TensorProto.FLOAT, TensorProto.DOUBLE}:
        return types.pop()
    return TensorProto.DOUBLE


# ── MinmaxScaler ──────────────────────────────────────────────────────────────


@to_onnx_nodes.register(MinmaxScaler)
@float_inputs(_scaled_columns, per_column=True)
def _minmax_scaler_to_onnx_nodes(
    transformer: MinmaxScaler,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "coerce",
) -> tuple[list, list]:
    """(X - min) * ((b-a)/(max-min)) + a  as  Add(Mul(Sub(X, offset), scale), a).

    The Add node is only emitted when ``feature_range`` does not start at 0.
    """
    nodes, targeted = _col_passthrough_and_targeted(transformer, input_names, output_names)
    initializers: list = []
    out_min = transformer.feature_range[0]
    for col in transformer._subset or []:
        if col not in input_names:  # pragma: no cover
            continue
        in_name = input_names[col]
        out_name = col_out_name(transformer, col, output_names)
        p = f"{in_name}__MinmaxScaler"
        offset_init, scale_init, sub_out = f"{p}__offset", f"{p}__scale", f"{p}__sub"
        onnx_type = get_input_onnx_type(transformer, col)
        initializers.append(_make_init(offset_init, transformer._offset[col], onnx_type))
        initializers.append(_make_init(scale_init, transformer._scale[col], onnx_type))
        nodes.append(oh.make_node("Sub", inputs=[in_name, offset_init], outputs=[sub_out]))
        if not out_min:
            nodes.append(oh.make_node("Mul", inputs=[sub_out, scale_init], outputs=[out_name]))
            continue
        mul_out, min_init = f"{p}__mul", f"{p}__range_min"
        initializers.append(_make_init(min_init, out_min, onnx_type))
        nodes.append(oh.make_node("Mul", inputs=[sub_out, scale_init], outputs=[mul_out]))
        nodes.append(oh.make_node("Add", inputs=[mul_out, min_init], outputs=[out_name]))
    return nodes, initializers


# ── MaxAbsScaler ──────────────────────────────────────────────────────────────


@to_onnx_nodes.register(MaxAbsScaler)
@float_inputs(_scaled_columns, per_column=True)
def _max_abs_scaler_to_onnx_nodes(
    transformer: MaxAbsScaler,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "coerce",
) -> tuple[list, list]:
    """X * (1 / max|X|)  as  Mul(X, scale)."""
    nodes, _ = _col_passthrough_and_targeted(transformer, input_names, output_names)
    initializers: list = []
    for col in transformer._subset or []:
        if col not in input_names:  # pragma: no cover
            continue
        in_name = input_names[col]
        scale_init = f"{in_name}__MaxAbsScaler__scale"
        onnx_type = get_input_onnx_type(transformer, col)
        initializers.append(_make_init(scale_init, transformer._scale[col], onnx_type))
        nodes.append(
            oh.make_node(
                "Mul",
                inputs=[in_name, scale_init],
                outputs=[col_out_name(transformer, col, output_names)],
            )
        )
    return nodes, initializers


# ── RobustScaler ──────────────────────────────────────────────────────────────


@to_onnx_nodes.register(RobustScaler)
@float_inputs(_scaled_columns, per_column=True)
def _robust_scaler_to_onnx_nodes(
    transformer: RobustScaler,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "coerce",
) -> tuple[list, list]:
    """scale * (X - median)."""
    nodes, targeted = _col_passthrough_and_targeted(transformer, input_names, output_names)
    initializers: list = []
    for col in transformer._subset or []:
        if col not in input_names:  # pragma: no cover
            continue
        in_name = input_names[col]
        out_name = col_out_name(transformer, col, output_names)
        p = f"{in_name}__RobustScaler"
        median_init, scale_init, sub_out = f"{p}__median", f"{p}__scale", f"{p}__sub"
        onnx_type = get_input_onnx_type(transformer, col)
        initializers.append(_make_init(median_init, transformer._median[col], onnx_type))
        initializers.append(_make_init(scale_init, transformer._scale[col], onnx_type))
        nodes.append(oh.make_node("Sub", inputs=[in_name, median_init], outputs=[sub_out]))
        nodes.append(oh.make_node("Mul", inputs=[sub_out, scale_init], outputs=[out_name]))
    return nodes, initializers


# ── Log1pScaler ───────────────────────────────────────────────────────────────


@to_onnx_nodes.register(Log1pScaler)
@float_inputs(_scaled_columns, per_column=True)
def _log1p_scaler_to_onnx_nodes(
    transformer: Log1pScaler,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "coerce",
) -> tuple[list, list]:
    """log(X+1) for base e; divided by log(2) or log(10) for other bases."""
    nodes, targeted = _col_passthrough_and_targeted(transformer, input_names, output_names)
    initializers: list = []
    base = transformer.base
    for col in transformer._subset or []:
        if col not in input_names:  # pragma: no cover
            continue
        in_name = input_names[col]
        out_name = col_out_name(transformer, col, output_names)
        p = f"{in_name}__Log1pScaler"
        one_init, xp1_out, log_out = f"{p}__one", f"{p}__xp1", f"{p}__log"
        onnx_type = get_input_onnx_type(transformer, col)
        initializers.append(_make_init(one_init, 1.0, onnx_type))
        nodes.append(oh.make_node("Add", inputs=[in_name, one_init], outputs=[xp1_out]))
        if base == "e":
            nodes.append(oh.make_node("Log", inputs=[xp1_out], outputs=[out_name]))
        else:
            # log_b(x) = log(x) / log(b)
            divisor_val = math.log(2.0) if base == "2" else math.log(10.0)
            div_init = f"{p}__div"
            initializers.append(_make_init(div_init, divisor_val, onnx_type))
            nodes.append(oh.make_node("Log", inputs=[xp1_out], outputs=[log_out]))
            nodes.append(oh.make_node("Div", inputs=[log_out, div_init], outputs=[out_name]))
    return nodes, initializers


# ── ArcSinhScaler ─────────────────────────────────────────────────────────────


@to_onnx_nodes.register(ArcSinhScaler)
@float_inputs(_scaled_columns, per_column=True)
def _arcsinh_scaler_to_onnx_nodes(
    transformer: ArcSinhScaler,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "coerce",
) -> tuple[list, list]:
    """Asinh(X).  onnxruntime only supports Asinh for float32; Cast-bridges when input is float64."""
    nodes, _ = _col_passthrough_and_targeted(transformer, input_names, output_names)
    for col in transformer._subset or []:
        if col not in input_names:  # pragma: no cover
            continue
        in_name = input_names[col]
        out_name = col_out_name(transformer, col, output_names)
        if get_input_onnx_type(transformer, col) == TensorProto.DOUBLE:
            f32_in = f"{in_name}__ArcSinh__f32"
            f32_out = f"{in_name}__ArcSinh__asinh_f32"
            nodes.append(
                oh.make_node("Cast", inputs=[in_name], outputs=[f32_in], to=TensorProto.FLOAT)
            )
            nodes.append(oh.make_node("Asinh", inputs=[f32_in], outputs=[f32_out]))
            nodes.append(
                oh.make_node("Cast", inputs=[f32_out], outputs=[out_name], to=TensorProto.DOUBLE)
            )
        else:
            nodes.append(oh.make_node("Asinh", inputs=[in_name], outputs=[out_name]))
    return nodes, []


# ── ArcSinSquareRootScaler ────────────────────────────────────────────────────


@to_onnx_nodes.register(ArcSinSquareRootScaler)
@float_inputs(_scaled_columns, per_column=True)
def _arcsin_sqrt_scaler_to_onnx_nodes(
    transformer: ArcSinSquareRootScaler,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "coerce",
) -> tuple[list, list]:
    """Asin(Sqrt(X)).  onnxruntime only supports Asin for float32; Cast-bridges when input is float64."""
    nodes, _ = _col_passthrough_and_targeted(transformer, input_names, output_names)
    initializers: list = []
    for col in transformer._subset or []:
        if col not in input_names:  # pragma: no cover
            continue
        in_name = input_names[col]
        out_name = col_out_name(transformer, col, output_names)
        sqrt_out = f"{in_name}__ArcSinSqrt__sqrt"
        nodes.append(oh.make_node("Sqrt", inputs=[in_name], outputs=[sqrt_out]))
        if get_input_onnx_type(transformer, col) == TensorProto.DOUBLE:
            f32_in = f"{in_name}__ArcSinSqrt__f32"
            f32_out = f"{in_name}__ArcSinSqrt__asin_f32"
            nodes.append(
                oh.make_node("Cast", inputs=[sqrt_out], outputs=[f32_in], to=TensorProto.FLOAT)
            )
            nodes.append(oh.make_node("Asin", inputs=[f32_in], outputs=[f32_out]))
            nodes.append(
                oh.make_node("Cast", inputs=[f32_out], outputs=[out_name], to=TensorProto.DOUBLE)
            )
        else:
            nodes.append(oh.make_node("Asin", inputs=[sqrt_out], outputs=[out_name]))
    return nodes, initializers


# ── PowerScaler ───────────────────────────────────────────────────────────────


@to_onnx_nodes.register(PowerScaler)
@float_inputs(_scaled_columns, per_column=True)
def _power_scaler_to_onnx_nodes(
    transformer: PowerScaler,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "coerce",
) -> tuple[list, list]:
    """Pow(X, power)."""
    nodes, _ = _col_passthrough_and_targeted(transformer, input_names, output_names)
    initializers: list = []
    for col in transformer._subset or []:
        if col not in input_names:  # pragma: no cover
            continue
        in_name = input_names[col]
        out_name = col_out_name(transformer, col, output_names)
        p = f"{in_name}__PowerScaler"
        pow_init = f"{p}__pow"
        initializers.append(
            _make_init(pow_init, float(transformer.power), get_input_onnx_type(transformer, col))
        )
        nodes.append(oh.make_node("Pow", inputs=[in_name, pow_init], outputs=[out_name]))
    return nodes, initializers


# ── BoxCox ────────────────────────────────────────────────────────────────────


@to_onnx_nodes.register(BoxCox)
@float_inputs(_scaled_columns, per_column=True)
def _boxcox_to_onnx_nodes(
    transformer: BoxCox,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "coerce",
) -> tuple[list, list]:
    """(X^λ - 1) / λ  (or Log(X) when λ≈0).  λ is fixed at fit time."""
    nodes, _ = _col_passthrough_and_targeted(
        transformer, input_names, output_names, targeted=set(transformer._lambdas)
    )
    initializers: list = []
    for col in transformer._lambdas:
        if col not in input_names:  # pragma: no cover
            continue
        lam = transformer._lambdas[col]
        in_name = input_names[col]
        out_name = col_out_name(transformer, col, output_names)
        p = f"{in_name}__BoxCox"
        onnx_type = get_input_onnx_type(transformer, col)
        if abs(lam) < 1e-8:
            # λ ≈ 0 → Log(X)
            nodes.append(oh.make_node("Log", inputs=[in_name], outputs=[out_name]))
        else:
            lam_init = f"{p}__lam"
            one_init = f"{p}__one"
            pow_out = f"{p}__pow"
            m1_out = f"{p}__m1"
            initializers.append(_make_init(lam_init, float(lam), onnx_type))
            initializers.append(_make_init(one_init, 1.0, onnx_type))
            nodes.append(oh.make_node("Pow", inputs=[in_name, lam_init], outputs=[pow_out]))
            nodes.append(oh.make_node("Sub", inputs=[pow_out, one_init], outputs=[m1_out]))
            nodes.append(oh.make_node("Div", inputs=[m1_out, lam_init], outputs=[out_name]))
    return nodes, initializers


# ── YeoJohnson ────────────────────────────────────────────────────────────────


@to_onnx_nodes.register(YeoJohnson)
@float_inputs(_scaled_columns, per_column=True)
def _yeo_johnson_to_onnx_nodes(
    transformer: YeoJohnson,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "coerce",
) -> tuple[list, list]:
    """Two-branch power transform; λ is fixed at fit time.

    Positive branch (X ≥ 0):
        λ≠0: ((X+1)^λ - 1) / λ
        λ=0: log(X+1)
    Negative branch (X < 0):
        λ≠2: -((-X+1)^(2-λ) - 1) / (2-λ)
        λ=2: -log(-X+1)
    """
    nodes, _ = _col_passthrough_and_targeted(
        transformer, input_names, output_names, targeted=set(transformer._lambdas)
    )
    initializers: list = []
    for col in transformer._lambdas:
        if col not in input_names:  # pragma: no cover
            continue
        lam = transformer._lambdas[col]
        in_name = input_names[col]
        out_name = col_out_name(transformer, col, output_names)
        p = f"{in_name}__YeoJohnson"
        onnx_type = get_input_onnx_type(transformer, col)
        # Shared constants
        zero_init = f"{p}__zero"
        one_init = f"{p}__one"
        initializers.append(_make_init(zero_init, 0.0, onnx_type))
        initializers.append(_make_init(one_init, 1.0, onnx_type))
        ge0_out = f"{p}__ge0"  # bool mask: X >= 0
        nodes.append(oh.make_node("GreaterOrEqual", inputs=[in_name, zero_init], outputs=[ge0_out]))

        # ── Positive branch ───────────────────────────────────────────────────
        xp1_out = f"{p}__xp1"
        nodes.append(oh.make_node("Add", inputs=[in_name, one_init], outputs=[xp1_out]))
        if abs(lam) < 1e-8:
            pos_out = f"{p}__pos"
            nodes.append(oh.make_node("Log", inputs=[xp1_out], outputs=[pos_out]))
        else:
            lam_init = f"{p}__lam"
            initializers.append(_make_init(lam_init, float(lam), onnx_type))
            pow_p = f"{p}__powp"
            m1_p = f"{p}__m1p"
            pos_out = f"{p}__pos"
            nodes.append(oh.make_node("Pow", inputs=[xp1_out, lam_init], outputs=[pow_p]))
            nodes.append(oh.make_node("Sub", inputs=[pow_p, one_init], outputs=[m1_p]))
            nodes.append(oh.make_node("Div", inputs=[m1_p, lam_init], outputs=[pos_out]))

        # ── Negative branch ───────────────────────────────────────────────────
        neg_in = f"{p}__negin"  # -X
        neg1_out = f"{p}__neg1"  # -X + 1
        nodes.append(oh.make_node("Neg", inputs=[in_name], outputs=[neg_in]))
        nodes.append(oh.make_node("Add", inputs=[neg_in, one_init], outputs=[neg1_out]))
        two_m_lam = 2.0 - lam
        if abs(two_m_lam) < 1e-8:
            log_neg = f"{p}__logneg"
            neg_log = f"{p}__neglog"
            nodes.append(oh.make_node("Log", inputs=[neg1_out], outputs=[log_neg]))
            nodes.append(oh.make_node("Neg", inputs=[log_neg], outputs=[neg_log]))
            neg_out = neg_log
        else:
            tml_init = f"{p}__tml"
            initializers.append(_make_init(tml_init, float(two_m_lam), onnx_type))
            pow_n = f"{p}__pown"
            m1_n = f"{p}__m1n"
            div_n = f"{p}__divn"
            nodes.append(oh.make_node("Pow", inputs=[neg1_out, tml_init], outputs=[pow_n]))
            nodes.append(oh.make_node("Sub", inputs=[pow_n, one_init], outputs=[m1_n]))
            nodes.append(oh.make_node("Div", inputs=[m1_n, tml_init], outputs=[div_n]))
            neg_out_raw = f"{p}__negneg"
            nodes.append(oh.make_node("Neg", inputs=[div_n], outputs=[neg_out_raw]))
            neg_out = neg_out_raw

        # ── Merge branches ────────────────────────────────────────────────────
        nodes.append(oh.make_node("Where", inputs=[ge0_out, pos_out, neg_out], outputs=[out_name]))

    return nodes, initializers


# ── QuantileTransformer ───────────────────────────────────────────────────────

# Acklam's rational approximation of the inverse normal CDF (relative error < 1.2e-9).
_ACKLAM_A = (
    -3.969683028665376e01,
    2.209460984245205e02,
    -2.759285104469687e02,
    1.383577518672690e02,
    -3.066479806614716e01,
    2.506628277459239e00,
)
_ACKLAM_B = (
    -5.447609879822406e01,
    1.615858368580409e02,
    -1.556989798598866e02,
    6.680131188771972e01,
    -1.328068155288572e01,
    1.0,
)
_ACKLAM_C = (
    -7.784894002430293e-03,
    -3.223964580411365e-01,
    -2.400758277161838e00,
    -2.549732539343734e00,
    4.374664141464968e00,
    2.938163982698783e00,
)
_ACKLAM_D = (
    7.784695709041462e-03,
    3.224671290700398e-01,
    2.445134137142996e00,
    3.754408661907416e00,
    1.0,
)
_ACKLAM_P_LOW = 0.02425


class _GraphBuilder:
    """Collect nodes and initializers under one name prefix (unique tensor names)."""

    def __init__(self, prefix: str, onnx_type: int) -> None:
        self.prefix = prefix
        self.onnx_type = onnx_type
        self.np_dtype = _onnx_type_to_numpy(onnx_type)
        self.nodes: list[onnx.NodeProto] = []
        self.initializers: list[onnx.TensorProto] = []
        self._n = 0

    def name(self, tag: str) -> str:
        self._n += 1
        return f"{self.prefix}__{tag}{self._n}"

    def const(self, value: Any, tag: str = "c", dtype: Any = None) -> str:
        name = self.name(tag)
        arr = np.asarray(value, dtype=dtype or self.np_dtype)
        self.initializers.append(onnx.numpy_helper.from_array(arr, name=name))
        return name

    def op(self, op_type: str, *inputs: str, out: str | None = None, **attrs: Any) -> str:
        out = out or self.name(op_type.lower())
        self.nodes.append(oh.make_node(op_type, inputs=list(inputs), outputs=[out], **attrs))
        return out

    def poly(self, z: str, coeffs: tuple[float, ...]) -> str:
        """Horner evaluation of coeffs[0] * z^k + ... + coeffs[-1]."""
        acc = self.op("Mul", z, self.const([coeffs[0]]))
        for i, c in enumerate(coeffs[1:], start=1):
            acc = self.op("Add", acc, self.const([c]))
            if i < len(coeffs) - 1:
                acc = self.op("Mul", acc, z)
        return acc


def _count_below_nodes(g: _GraphBuilder, x2d: str, thresholds: np.ndarray, strict: bool) -> str:
    """Number of sorted ``thresholds`` ``<= x`` (``< x`` when ``strict``), by binary search.

    A balanced decision tree over the distinct thresholds, whose leaves hold the counts.
    """
    values, repeats = np.unique(thresholds, return_counts=True)
    counts = np.concatenate([[0], np.cumsum(repeats)])
    split: list[float] = []
    children: list[tuple[int, int]] = []  # (true, false) node ids, (0, 0) for a leaf
    leaves: list[tuple[int, int]] = []  # (node id, count)
    ranges = [(0, len(values))]  # leaves [lo, hi] below each node, breadth first
    for node, (lo, hi) in enumerate(ranges):
        if lo == hi:
            split.append(0.0)
            children.append((0, 0))
            leaves.append((node, int(counts[lo])))
            continue
        mid = (lo + hi) // 2
        split.append(values[mid])
        children.append((len(ranges), len(ranges) + 1))
        ranges += [(lo, mid), (mid + 1, hi)]  # the list grows while it is walked
    branch = "BRANCH_LEQ" if strict else "BRANCH_LT"
    size = len(ranges)
    double = g.np_dtype == np.float64
    thresholds_attr: dict[str, Any] = (
        {
            "nodes_values_as_tensor": onnx.numpy_helper.from_array(
                np.asarray(split, dtype=np.float64)
            )
        }
        if double
        else {"nodes_values": np.asarray(split, dtype=np.float32).tolist()}
    )
    weights = [float(count) for _, count in leaves]
    weights_attr: dict[str, Any] = (
        {"target_weights_as_tensor": onnx.numpy_helper.from_array(np.asarray(weights))}
        if double
        else {"target_weights": weights}
    )
    found = g.op(
        "TreeEnsembleRegressor",
        x2d,
        domain="ai.onnx.ml",
        n_targets=1,
        nodes_treeids=[0] * size,
        nodes_nodeids=list(range(size)),
        nodes_featureids=[0] * size,
        nodes_modes=["LEAF" if pair == (0, 0) else branch for pair in children],
        nodes_truenodeids=[pair[0] for pair in children],
        nodes_falsenodeids=[pair[1] for pair in children],
        target_treeids=[0] * len(leaves),
        target_nodeids=[node for node, _ in leaves],
        target_ids=[0] * len(leaves),
        **thresholds_attr,
        **weights_attr,
    )
    flat = g.op("Squeeze", found, g.const([1], dtype=np.int64))
    return g.op("Cast", flat, to=TensorProto.INT64)


def _quantile_uniform_nodes(
    g: _GraphBuilder, x: str, transformer: QuantileTransformer, col: str
) -> str:
    """Map ``x`` to [0, 1] by interpolating over the fitted quantiles.

    Mirrors sklearn: mean of the ascending and descending ``np.interp`` (so repeated
    quantiles map to the middle of their range), then the bound rules.
    """

    q = np.asarray(transformer._quantiles[col], dtype=np.float64)
    r = np.asarray(transformer._references, dtype=np.float64)
    n = len(q)
    zero, one = g.const([0.0]), g.const([1.0])
    if n >= 2:
        dq = np.diff(q)
        slope = np.divide(np.diff(r), dq, out=np.zeros(n - 1), where=dq > 0)
        q_lo, r_lo, slope_init = g.const(q[:-1]), g.const(r[:-1]), g.const(slope)
        x2d = g.op("Unsqueeze", x, g.const([1], dtype=np.int64))
        minus1 = g.const([-1], dtype=np.int64)
        lo_idx, hi_idx = g.const([0], dtype=np.int64), g.const([n - 2], dtype=np.int64)

        def _interp(strict: bool) -> str:
            # segment index = (number of quantiles q <= x, or < x) - 1, clamped
            count = _count_below_nodes(g, x2d, q.astype(g.np_dtype), strict)
            idx = g.op("Max", g.op("Min", g.op("Add", count, minus1), hi_idx), lo_idx)
            q_k = g.op("Gather", q_lo, idx, axis=0)
            r_k = g.op("Gather", r_lo, idx, axis=0)
            s_k = g.op("Gather", slope_init, idx, axis=0)
            return g.op("Add", r_k, g.op("Mul", g.op("Sub", x, q_k), s_k))

        forward = _interp(strict=False)  # last q <= x, as np.interp ascending
        backward = _interp(strict=True)  # first q >= x, as np.interp descending
        mid = g.op("Mul", g.op("Add", forward, backward), g.const([0.5]))
    else:
        mid = g.const([r[0]])
    q_first, q_last = g.const([q[0]]), g.const([q[-1]])
    # np.interp returns the end references outside the quantile range
    mid = g.op(
        "Where",
        g.op("Greater", x, q_last),
        g.const([r[-1]]),
        g.op("Where", g.op("Less", x, q_first), g.const([r[0]]), mid),
    )
    if transformer.output_distribution == "normal":
        t = g.const([BOUNDS_THRESHOLD])
        is_lo = g.op("Less", g.op("Sub", x, t), q_first)
        is_hi = g.op("Greater", g.op("Add", x, t), q_last)
    else:
        is_lo = g.op("Equal", x, q_first)
        is_hi = g.op("Equal", x, q_last)
    # sklearn assigns the upper bound first, so the lower bound wins when both apply
    return g.op("Where", is_lo, zero, g.op("Where", is_hi, one, mid))


def _norm_ppf_nodes(g: _GraphBuilder, p: str, out: str) -> str:
    """Inverse normal CDF of ``p``, clipped as sklearn's QuantileTransformer does."""
    from scipy import stats

    eps = BOUNDS_THRESHOLD - np.spacing(1)
    p = g.op("Clip", p, g.const(eps), g.const(1 - eps))
    one, minus2 = g.const([1.0]), g.const([-2.0])
    # central region
    qc = g.op("Sub", p, g.const([0.5]))
    rc = g.op("Mul", qc, qc)
    central = g.op("Div", g.op("Mul", g.poly(rc, _ACKLAM_A), qc), g.poly(rc, _ACKLAM_B))
    # lower tail, and upper tail by symmetry
    ql = g.op("Sqrt", g.op("Mul", g.op("Log", p), minus2))
    lower = g.op("Div", g.poly(ql, _ACKLAM_C), g.poly(ql, _ACKLAM_D))
    qu = g.op("Sqrt", g.op("Mul", g.op("Log", g.op("Sub", one, p)), minus2))
    upper = g.op("Neg", g.op("Div", g.poly(qu, _ACKLAM_C), g.poly(qu, _ACKLAM_D)))
    is_low = g.op("Less", p, g.const([_ACKLAM_P_LOW]))
    is_high = g.op("Greater", p, g.const([1 - _ACKLAM_P_LOW]))
    z = g.op("Where", is_low, lower, g.op("Where", is_high, upper, central))
    clip_min, clip_max = stats.norm.ppf(eps), stats.norm.ppf(1 - eps)
    return g.op("Clip", z, g.const(clip_min), g.const(clip_max), out=out)


@to_onnx_nodes.register(QuantileTransformer)
def _quantile_transformer_to_onnx_nodes(
    transformer: QuantileTransformer,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "coerce",
) -> tuple[list, list]:
    """Piecewise-linear interpolation over the stored quantiles, then optionally the normal ppf.

    The segment of each value is found by binary search over the quantiles. The normal
    ppf uses Acklam's approximation (relative error below 1.2e-9). Integer inputs are cast to double.
    """
    nodes, _ = _col_passthrough_and_targeted(transformer, input_names, output_names)
    initializers: list = []
    for col in transformer._subset or []:
        if col not in input_names:  # pragma: no cover
            continue
        in_name = input_names[col]
        out_name = col_out_name(transformer, col, output_names)
        onnx_type = get_input_onnx_type(transformer, col)
        float_type = (
            onnx_type
            if onnx_type in (TensorProto.FLOAT, TensorProto.DOUBLE)
            else TensorProto.DOUBLE
        )
        g = _GraphBuilder(f"{in_name}__QuantileTransformer", float_type)
        x = in_name if float_type == onnx_type else g.op("Cast", in_name, to=float_type)
        uniform = _quantile_uniform_nodes(g, x, transformer, col)
        if transformer.output_distribution == "normal":
            _norm_ppf_nodes(g, uniform, out_name)
        else:
            g.op("Identity", uniform, out=out_name)
        nodes += g.nodes
        initializers += g.initializers
    return nodes, initializers


# ── Normalizer ────────────────────────────────────────────────────────────────


@to_onnx_nodes.register(Normalizer)
def _normalizer_to_onnx_nodes(
    transformer: Normalizer,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "coerce",
) -> tuple[list, list]:
    """X / norm(row) with norm = Sum(|x|), Sqrt(Sum(x*x)) or Max(|x|); zero norm -> 1.

    NaN (how nulls reach ONNX) counts as 0 in the norm and stays NaN in the output.
    Integer inputs are cast to double.
    """
    nodes, _ = _col_passthrough_and_targeted(transformer, input_names, output_names)
    cols = [c for c in (transformer._subset or []) if c in input_names]
    if not cols:
        return nodes, []
    types = {get_input_onnx_type(transformer, c) for c in cols}
    float_type = (
        types.pop()
        if len(types) == 1 and types <= {TensorProto.FLOAT, TensorProto.DOUBLE}
        else TensorProto.DOUBLE
    )
    g = _GraphBuilder(f"{input_names[cols[0]]}__Normalizer", float_type)
    zero, one = g.const([0.0]), g.const([1.0])
    xs, terms = {}, []
    for col in cols:
        x = input_names[col]
        if get_input_onnx_type(transformer, col) != float_type:
            x = g.op("Cast", x, to=float_type)
        xs[col] = x
        clean = g.op("Where", g.op("IsNaN", x), zero, x)
        terms.append(g.op("Mul", clean, clean) if transformer.norm == "l2" else g.op("Abs", clean))
    if transformer.norm == "max":
        norm = g.op("Max", *terms)
    else:
        norm = g.op("Sum", *terms)
        if transformer.norm == "l2":
            norm = g.op("Sqrt", norm)
    norm = g.op("Where", g.op("Equal", norm, zero), one, norm)
    for col in cols:
        g.op("Div", xs[col], norm, out=col_out_name(transformer, col, output_names))
    return nodes + g.nodes, g.initializers
