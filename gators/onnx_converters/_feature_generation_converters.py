# SPDX-License-Identifier: Apache-2.0
"""ONNX converters for gators.feature_generation transformers.

Importing this module registers all supported converters on the
``to_onnx_nodes`` and ``get_output_columns`` singledispatch functions.

Supported
---------
ScalarMathFeatures       : col OP scalar  (+, -, *, /, **, //, %)
IsNull                   : is_null() → IsNaN (numeric) or Equal(x,"") (string) → Cast(FLOAT)
RatioFeatures            : num / (denom + 1)  (Laplace smoothing)
WeightedSumFeatures      : sum(coeff_i * col_i) + bias
AsymmetryIndexFeatures   : x² / (y * (x + y))  ± smoothing
FourierFeatures          : sin/cos harmonics
PolynomialFeatures       : degree-N products and interactions
ComparisonFeatures       : >, <, >=, <=, ==, !=, is_null, is_not_null
ConditionFeatures        : per-condition scalar/column/unary → bool → Cast(FLOAT)
RuleFeatures             : AND/OR of per-condition booleans → Cast(FLOAT)
MathFeatures             : row-wise sum/mean/min/max/range across column groups
RowStatisticsFeatures    : row-wise sum/mean/min/max/range/std/count (not median)
ConcentrationIndexFeatures : num / (sum(denoms) [+ 1])
GeneralizedRatioFeatures : weighted-linear-num / (weighted-linear-denom + ε)
PlanRotationFeatures     : x·cos(θ) ± y·sin(θ) per angle
DistanceFeatures         : euclidean, manhattan, haversine

HHIFeatures              : sum of squared market-share terms
EntropyFeatures          : -sum(share * ln(share)), 0*ln(0):=0 (Shannon entropy)
FunctionTransformer      : named functions only (abs, exp, log, log1p, log2, log10, sqrt,
                           cbrt, square, reciprocal, sign, sin, cos, tanh)
SplineFeatures           : B-spline basis as per-interval Horner polynomials + Where chain
                           ('error' extrapolation evaluates like 'continue')
GroupStatisticsFeatures  : LabelEncoder(group->int64 index) + Gather(float64 table) lookup,
                           then arithmetic for mean/std/median/min/max/sum/count/count_null/
                           range/mean_ratio/median_ratio/zscore/minmax. Uses training-time
                           group statistics (not batch-time .over()).

Not supported (require window/partition ops absent from ONNX)
------------------------------------------------------------
GroupLagFeatures, RollingStatisticsFeatures
FunctionTransformer with a Python callable or ``exprs`` (arbitrary Polars expressions)
ExpandingWindowFeatures, EWMFeatures (window ops over previous rows)

Partial support
---------------
RowStatisticsFeatures : 'median' raises OnnxNotSupportedError (no ONNX median op)
GroupStatisticsFeatures : 'rank'/'pct_rank' raise OnnxNotSupportedError (order statistics
                          are computed live relative to a whole batch, not a frozen
                          per-group lookup, and have no meaning for single-row inference)
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from itertools import combinations_with_replacement
from typing import Any

import polars as pl

from ..feature_generation.asymmetry_index_features import AsymmetryIndexFeatures
from ..feature_generation.comparison_features import ComparisonFeatures
from ..feature_generation.concentration_index_features import ConcentrationIndexFeatures
from ..feature_generation.condition_features import ConditionFeatures
from ..feature_generation.distance_features import EARTH_RADIUS, DistanceFeatures
from ..feature_generation.entropy_features import EntropyFeatures
from ..feature_generation.fourier_features import FourierFeatures
from ..feature_generation.function_transformer import FunctionTransformer
from ..feature_generation.generalized_ratio_features import GeneralizedRatioFeatures
from ..feature_generation.group_statistics_features import GroupStatisticsFeatures
from ..feature_generation.hhi_features import HHIFeatures
from ..feature_generation.is_null import IsNull
from ..feature_generation.math_features import MathFeatures
from ..feature_generation.plan_rotation_features import PlanRotationFeatures
from ..feature_generation.polynomial_features import PolynomialFeatures
from ..feature_generation.ratio_features import RatioFeatures
from ..feature_generation.row_statistics_features import RowStatisticsFeatures
from ..feature_generation.rule_features import RuleFeatures
from ..feature_generation.scalar_math_features import ScalarMathFeatures
from ..feature_generation.spline_features import SplineFeatures
from ..feature_generation.weighted_sum_features import WeightedSumFeatures
from ._converters import (
    _POLARS_TO_ONNX,
    _onnx_type_to_numpy,
    get_input_onnx_type,
    get_output_onnx_type,
    to_onnx_nodes,
)
from ._encoder_converters import dtype_onnx_type
from ._exceptions import OnnxNotSupportedError
from ._float_inputs import (
    common_float_type,
    comparable_inputs,
    float_inputs,
    register_float_output,
)
from ._output_columns import _cmp_col_name, get_output_columns  # noqa: F401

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


# ── internal helpers ──────────────────────────────────────────────────────────


def _make_init(name: str, value: float, onnx_type: int) -> onnx.TensorProto:
    """Scalar initializer that broadcasts in element-wise ops."""
    return onnx.numpy_helper.from_array(
        np.array([value], dtype=_onnx_type_to_numpy(onnx_type)), name=name
    )


def _passthrough(input_names: dict, output_names: dict) -> list[onnx.NodeProto]:
    """Identity nodes for all original columns that survive into the output."""
    return [
        oh.make_node("Identity", inputs=[v], outputs=[output_names[k]])
        for k, v in input_names.items()
        if k in output_names
    ]


def _cast_numeric(bool_tensor: str, out: str, onnx_type: int) -> onnx.NodeProto:
    return oh.make_node("Cast", inputs=[bool_tensor], outputs=[out], to=onnx_type)


# ── missing values ────────────────────────────────────────────────────────────
# A null reaches the graph as NaN in float tensors and as "" in string tensors. Integer and
# boolean tensors have no missing value.


def _fill_missing(
    names: list[str],
    fill: float,
    prefix: str,
    onnx_type: int,
    nodes: list,
    initializers: list,
    sources: list[str] | None = None,
) -> list[str]:
    """Replace each float tensor by ``fill`` where it (or its tensor in ``sources``) is NaN."""
    fill_init = f"{prefix}__fill"
    initializers.append(_make_init(fill_init, fill, onnx_type))
    filled = []
    for i, (name, source) in enumerate(zip(names, sources or names, strict=True)):
        isnan, out = f"{prefix}__fill_isnan{i}", f"{prefix}__filled{i}"
        nodes.append(oh.make_node("IsNaN", inputs=[source], outputs=[isnan]))
        nodes.append(oh.make_node("Where", inputs=[isnan, fill_init, name], outputs=[out]))
        filled.append(out)
    return filled


def _nan_where(
    condition: str, value: str, out: str, prefix: str, onnx_type: int, nodes: list, inits: list
) -> None:
    """Write ``value`` to ``out``, with NaN (null) where ``condition`` holds."""
    nan_init = f"{prefix}__nan"
    inits.append(_make_init(nan_init, math.nan, onnx_type))
    nodes.append(oh.make_node("Where", inputs=[condition, nan_init, value], outputs=[out]))


def _bool_chain(op: str, names: list[str], prefix: str, nodes: list) -> str:
    """Chain And/Or nodes over ``names`` and return the name of the result."""
    running = names[0]
    for i, name in enumerate(names[1:]):
        out = f"{prefix}__{op.lower()}{i}"
        nodes.append(oh.make_node(op, inputs=[running, name], outputs=[out]))
        running = out
    return running


def _missing_flag(
    names: list[str], onnx_type: int, prefix: str, nodes: list, initializers: list
) -> str | None:
    """Return a boolean tensor telling where any tensor is missing (None if none can be)."""
    if onnx_type not in (TensorProto.FLOAT, TensorProto.DOUBLE, TensorProto.STRING):
        return None
    empty = f"{prefix}__empty"
    if onnx_type == TensorProto.STRING:
        initializers.append(oh.make_tensor(empty, TensorProto.STRING, [1], [b""]))
    flags = []
    for i, name in enumerate(names):
        flag = f"{prefix}__missing{i}"
        if onnx_type == TensorProto.STRING:
            nodes.append(oh.make_node("Equal", inputs=[name, empty], outputs=[flag]))
        else:
            nodes.append(oh.make_node("IsNaN", inputs=[name], outputs=[flag]))
        flags.append(flag)
    return _bool_chain("Or", flags, f"{prefix}__any_missing", nodes)


def _compare(
    transformer: Any,
    col: str,
    op: str,
    input_names: dict[str, str],
    prefix: str,
    nodes: list,
    initializers: list,
    other_column: str | None = None,
    value: float | None = None,
) -> tuple[str, str | None]:
    """Compare a column with another one or a value.

    Returns the boolean result and a boolean tensor telling where an operand is missing.
    """
    bool_out = f"{prefix}__bool"
    if other_column is not None:
        operands, onnx_type = comparable_inputs(
            transformer, [col, other_column], input_names, prefix, nodes
        )
        columns = operands
    else:
        assert value is not None
        columns, onnx_type = comparable_inputs(
            transformer, [col], input_names, prefix, nodes, value=value
        )
        scalar_init = f"{prefix}__scalar"
        initializers.append(_make_init(scalar_init, value, onnx_type))
        operands = [*columns, scalar_init]
    if op == "!=":
        eq_out = f"{prefix}__eq"
        nodes.append(oh.make_node("Equal", inputs=operands, outputs=[eq_out]))
        nodes.append(oh.make_node("Not", inputs=[eq_out], outputs=[bool_out]))
    else:
        nodes.append(oh.make_node(_CMP_ONNX_OPS[op], inputs=operands, outputs=[bool_out]))
    return bool_out, _missing_flag(columns, onnx_type, prefix, nodes, initializers)


def _cast_with_missing(
    bool_tensor: str,
    missing: str | None,
    out: str,
    prefix: str,
    onnx_type: int,
    nodes: list,
    initializers: list,
) -> None:
    """Cast a boolean to 0/1, with NaN (null) where ``missing`` holds."""
    if missing is None:
        nodes.append(_cast_numeric(bool_tensor, out, onnx_type))
        return
    cast_out = f"{prefix}__cast"
    nodes.append(_cast_numeric(bool_tensor, cast_out, onnx_type))
    _nan_where(missing, cast_out, out, prefix, onnx_type, nodes, initializers)


def _null_check(
    transformer: Any,
    col: str,
    op: str,
    input_names: dict[str, str],
    out: str,
    prefix: str,
    nodes: list,
) -> None:
    """Write 1 to ``out`` where ``col`` is missing (``is_null``) or present (``is_not_null``)."""
    in_name, onnx_type = input_names[col], get_input_onnx_type(transformer, col)
    if op == "is_null":
        nodes += _missing_indicator_nodes(in_name, out, onnx_type, TensorProto.FLOAT)
        return
    missing, present = f"{prefix}__missing", f"{prefix}__present"
    nodes += _missing_indicator_nodes(in_name, missing, onnx_type, TensorProto.BOOL)
    nodes.append(oh.make_node("Not", inputs=[missing], outputs=[present]))
    nodes.append(_cast_numeric(present, out, TensorProto.FLOAT))


# ── ScalarMathFeatures ────────────────────────────────────────────────────────


def _flatten(groups: Iterable[Iterable[str]]) -> list[str]:
    return [col for group in groups for col in group]


# Columns each transformer does arithmetic on: its converter reads them as floats.
_COMPUTED_COLUMNS: dict[type, Callable[[Any], Iterable[str]]] = {
    ScalarMathFeatures: lambda t: [op["column"] for op in t.operations],
    WeightedSumFeatures: lambda t: _flatten(t.column_groups),
    AsymmetryIndexFeatures: lambda t: [*t.x_columns, *t.y_columns],
    FourierFeatures: lambda t: t._subset,
    PolynomialFeatures: lambda t: t._subset,
    HHIFeatures: lambda t: _flatten(t.column_groups),
    EntropyFeatures: lambda t: _flatten(t.column_groups),
    RowStatisticsFeatures: lambda t: _flatten(t.column_groups.values()),
    ConcentrationIndexFeatures: lambda t: [*t.numerator_columns, *_flatten(t.denominator_columns)],
    GeneralizedRatioFeatures: lambda t: _flatten([*t.numerator_columns, *t.denominator_columns]),
    PlanRotationFeatures: lambda t: _flatten(t.columns),
    DistanceFeatures: lambda t: [*t.lats, *t.longs],
    GroupStatisticsFeatures: lambda t: t._subset,
}

for _cls, _columns in _COMPUTED_COLUMNS.items():
    if _cls is not GroupStatisticsFeatures:  # has its own output types, for its `by` columns
        register_float_output(_cls, _columns)


@to_onnx_nodes.register(ScalarMathFeatures)
@float_inputs(_COMPUTED_COLUMNS[ScalarMathFeatures])
def _smf_to_onnx(
    transformer: ScalarMathFeatures,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "raise",
) -> tuple[list, list]:
    """col OP scalar  using Add/Sub/Mul/Div/Pow/Floor nodes."""
    nodes = _passthrough(input_names, output_names)
    initializers: list[onnx.TensorProto] = []

    out_cols = transformer.new_column_names or transformer._generated_column_names

    for op_dict, out_col in zip(transformer.operations, out_cols, strict=False):
        col = op_dict["column"]
        op = op_dict["op"]
        scalar = float(op_dict["scalar"])
        if col not in input_names:  # pragma: no cover
            continue
        in_name = input_names[col]
        out_name = output_names.get(out_col, out_col)
        p = f"{in_name}__SMF__{out_col}"
        s_init = f"{p}__s"
        initializers.append(_make_init(s_init, scalar, get_input_onnx_type(transformer, col)))

        if op == "+":
            nodes.append(oh.make_node("Add", inputs=[in_name, s_init], outputs=[out_name]))
        elif op == "-":
            nodes.append(oh.make_node("Sub", inputs=[in_name, s_init], outputs=[out_name]))
        elif op == "*":
            nodes.append(oh.make_node("Mul", inputs=[in_name, s_init], outputs=[out_name]))
        elif op == "/":
            nodes.append(oh.make_node("Div", inputs=[in_name, s_init], outputs=[out_name]))
        elif op == "**":
            if scalar == 0:  # Pow(NaN, 0) is 1, but a null stays null
                pow_out, missing = f"{p}__pow", f"{p}__missing"
                nodes.append(oh.make_node("Pow", inputs=[in_name, s_init], outputs=[pow_out]))
                nodes.append(oh.make_node("IsNaN", inputs=[in_name], outputs=[missing]))
                onnx_type = get_input_onnx_type(transformer, col)
                _nan_where(missing, pow_out, out_name, p, onnx_type, nodes, initializers)
            else:
                nodes.append(oh.make_node("Pow", inputs=[in_name, s_init], outputs=[out_name]))
        elif op == "//":
            # floor(x / scalar)
            div_out = f"{p}__div"
            nodes.append(oh.make_node("Div", inputs=[in_name, s_init], outputs=[div_out]))
            nodes.append(oh.make_node("Floor", inputs=[div_out], outputs=[out_name]))
        elif op == "%":
            # x - scalar * floor(x / scalar)
            div_out = f"{p}__div"
            floor_out = f"{p}__floor"
            mul_out = f"{p}__mul"
            nodes.append(oh.make_node("Div", inputs=[in_name, s_init], outputs=[div_out]))
            nodes.append(oh.make_node("Floor", inputs=[div_out], outputs=[floor_out]))
            nodes.append(oh.make_node("Mul", inputs=[floor_out, s_init], outputs=[mul_out]))
            nodes.append(oh.make_node("Sub", inputs=[in_name, mul_out], outputs=[out_name]))

    return nodes, initializers


# ── IsNull ────────────────────────────────────────────────────────────────────


@get_input_onnx_type.register(IsNull)
def _isnull_input_onnx_type(transformer: IsNull, col: str) -> int:
    dtype = getattr(transformer, "_input_dtypes", {}).get(col)
    if dtype in (pl.String, pl.Utf8):
        return TensorProto.STRING
    return _POLARS_TO_ONNX.get(dtype, TensorProto.FLOAT)


@get_output_onnx_type.register(IsNull)
def _isnull_output_onnx_type(transformer: IsNull, col: str) -> int:
    # Not using _output_dtypes here: null indicators are hardcoded to FLOAT (0.0/1.0)
    # regardless of float_datatype, while _output_dtypes declares Float64.
    if col in {name for names in transformer._column_mapping.values() for name in names}:
        return dtype_onnx_type(transformer.dtype)
    return _isnull_input_onnx_type(transformer, col)


def _missing_indicator_nodes(in_name: str, out_name: str, in_type: int, out_type: int) -> list:
    """Return the nodes that write 1 where ``in_name`` is missing and 0 elsewhere."""
    nodes = []
    # Named after the output too: IsNull and an imputer may flag the same tensor.
    bool_name = f"{in_name}__{out_name}__bool"
    if in_type == TensorProto.STRING:
        # Null strings arrive as "" after fill_null(""); map "" → 1, others → 0
        nodes.append(
            oh.make_node(
                "LabelEncoder",
                inputs=[in_name],
                outputs=[bool_name],
                domain="ai.onnx.ml",
                keys_strings=[""],
                values_int64s=[1],
                default_int64=0,
            )
        )
    elif in_type in (TensorProto.FLOAT, TensorProto.DOUBLE):
        nodes.append(oh.make_node("IsNaN", inputs=[in_name], outputs=[bool_name]))
    else:
        # ONNX IsNaN only accepts float tensors; integer columns carry no null
        # representation once exported, so cast first (always evaluates to False).
        float_name = f"{in_name}__{out_name}__f32"
        nodes.append(
            oh.make_node("Cast", inputs=[in_name], outputs=[float_name], to=TensorProto.FLOAT)
        )
        nodes.append(oh.make_node("IsNaN", inputs=[float_name], outputs=[bool_name]))
    # cast_type must never be STRING or DOUBLE
    nodes.append(_cast_numeric(bool_name, out_name, out_type))
    return nodes


@to_onnx_nodes.register(IsNull)
def _isnull_to_onnx(
    transformer: IsNull,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "raise",
) -> tuple[list, list]:
    """is_null(): string columns use LabelEncoder(""→1) → Cast(FLOAT); numeric use IsNaN → Cast(FLOAT)."""
    nodes = _passthrough(input_names, output_names)
    for orig_col, [null_col] in transformer._column_mapping.items():
        if orig_col not in input_names:  # pragma: no cover
            continue
        in_name = input_names[orig_col]
        out_name = output_names.get(null_col, null_col)
        onnx_type = get_input_onnx_type(transformer, orig_col)
        nodes += _missing_indicator_nodes(
            in_name, out_name, onnx_type, dtype_onnx_type(transformer.dtype)
        )
    return nodes, []


# ── RatioFeatures ─────────────────────────────────────────────────────────────


@get_output_onnx_type.register(RatioFeatures)
def _ratio_output_onnx_type(transformer: RatioFeatures, col: str) -> int:
    # Not using _output_dtypes here: it declares a fixed Float64, but the Div node always
    # inherits the type the denominator is computed in (see _ratio_to_onnx, which casts
    # integers to DOUBLE and the numerator to match). Report that instead, so pipeline
    # type-tracking stays accurate.
    out_cols = [name for names in transformer._column_mapping.values() for name in names]
    for denom_col, out_col in zip(transformer.denominator_columns, out_cols, strict=False):
        if out_col == col:
            return _compute_float_type(transformer, denom_col)
    return get_input_onnx_type(transformer, col)


@to_onnx_nodes.register(RatioFeatures)
def _ratio_to_onnx(
    transformer: RatioFeatures,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "raise",
) -> tuple[list, list]:
    """num / (denom + 1) — Laplace smoothing via Add(denom, 1) + Div."""
    nodes = _passthrough(input_names, output_names)
    initializers: list[onnx.TensorProto] = []

    for num_col, denom_col, out_col in zip(
        transformer.numerator_columns,
        transformer.denominator_columns,
        [name for names in transformer._column_mapping.values() for name in names],
        strict=False,
    ):
        if num_col not in input_names or denom_col not in input_names:  # pragma: no cover
            continue
        num_name = input_names[num_col]
        den_name = input_names[denom_col]
        out_name = output_names.get(out_col, out_col)
        p = f"{num_name}__Ratio__{den_name}"
        one_init = f"{p}__one"
        den_p1 = f"{p}__dep1"
        # An integer denominator is cast to float: Div on integers would truncate.
        den_name, denom_type = _to_float(transformer, denom_col, den_name, f"{p}__den", nodes)
        initializers.append(_make_init(one_init, 1.0, denom_type))
        nodes.append(oh.make_node("Add", inputs=[den_name, one_init], outputs=[den_p1]))
        # Div requires both operands to share a type; cast the numerator to the
        # denominator's type if they differ (e.g. one Int64, the other Float).
        if get_input_onnx_type(transformer, num_col) != denom_type:
            num_cast = f"{p}__numcast"
            nodes.append(oh.make_node("Cast", inputs=[num_name], outputs=[num_cast], to=denom_type))
            num_name = num_cast
        nodes.append(oh.make_node("Div", inputs=[num_name, den_p1], outputs=[out_name]))

    return nodes, initializers


# ── WeightedSumFeatures ───────────────────────────────────────────────────────


@to_onnx_nodes.register(WeightedSumFeatures)
@float_inputs(_COMPUTED_COLUMNS[WeightedSumFeatures])
def _wsum_to_onnx(
    transformer: WeightedSumFeatures,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "raise",
) -> tuple[list, list]:
    """sum(coeff_i * col_i) + bias — chained Mul + Add nodes."""
    nodes = _passthrough(input_names, output_names)
    initializers: list[onnx.TensorProto] = []

    assert transformer.coefficients is not None and transformer.biases is not None
    for group, coeffs, bias, out_col in zip(
        transformer.column_groups,
        transformer.coefficients,
        transformer.biases,
        [name for names in transformer._column_mapping.values() for name in names],
        strict=False,
    ):
        out_name = output_names.get(out_col, out_col)
        p = f"WSum__{'_'.join(group)}"

        # Compute each weighted term: col_i * coeff_i (a missing value counts as 0)
        term_names: list[str] = []
        present = [
            (col, coeff) for col, coeff in zip(group, coeffs, strict=False) if col in input_names
        ]
        filled = _fill_missing(
            [input_names[col] for col, _ in present],
            0.0,
            p,
            get_input_onnx_type(transformer, group[0]),
            nodes,
            initializers,
        )
        for (col, coeff), in_name in zip(present, filled, strict=True):
            coeff_init = f"{in_name}__{p}__c"
            term_out = f"{in_name}__{p}__term"
            initializers.append(
                _make_init(coeff_init, float(coeff), get_input_onnx_type(transformer, col))
            )
            nodes.append(oh.make_node("Mul", inputs=[in_name, coeff_init], outputs=[term_out]))
            term_names.append(term_out)

        if not term_names:  # pragma: no cover
            continue

        # Pairwise Add to sum the terms
        running = term_names[0]
        for i, term in enumerate(term_names[1:]):
            new_sum = f"{p}__sum{i}"
            nodes.append(oh.make_node("Add", inputs=[running, term], outputs=[new_sum]))
            running = new_sum

        # Add bias
        bias_init = f"{p}__bias"
        initializers.append(
            _make_init(bias_init, float(bias), get_input_onnx_type(transformer, group[0]))
        )
        nodes.append(oh.make_node("Add", inputs=[running, bias_init], outputs=[out_name]))

    return nodes, initializers


# ── AsymmetryIndexFeatures ────────────────────────────────────────────────────


@to_onnx_nodes.register(AsymmetryIndexFeatures)
@float_inputs(_COMPUTED_COLUMNS[AsymmetryIndexFeatures])
def _asym_to_onnx(
    transformer: AsymmetryIndexFeatures,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "raise",
) -> tuple[list, list]:
    """x² / (y * (x + y))  ±smoothing — using Mul/Add/Div."""
    nodes = _passthrough(input_names, output_names)
    initializers: list[onnx.TensorProto] = []

    for x_col, y_col, out_col in zip(
        transformer.x_columns,
        transformer.y_columns,
        [name for names in transformer._column_mapping.values() for name in names],
        strict=False,
    ):
        if x_col not in input_names or y_col not in input_names:  # pragma: no cover
            continue
        x_in = input_names[x_col]
        y_in = input_names[y_col]
        out_name = output_names.get(out_col, out_col)
        p = f"Asym__{x_in}__{y_in}"

        if transformer.smoothing:
            one_init = f"{p}__one"
            initializers.append(_make_init(one_init, 1.0, get_input_onnx_type(transformer, x_col)))
            xs = f"{p}__xs"
            ys = f"{p}__ys"
            nodes.append(oh.make_node("Add", inputs=[x_in, one_init], outputs=[xs]))
            nodes.append(oh.make_node("Add", inputs=[y_in, one_init], outputs=[ys]))
        else:
            xs, ys = x_in, y_in

        # x² / (y * (x + y))
        xsq = f"{p}__xsq"
        xpy = f"{p}__xpy"
        yts = f"{p}__yts"
        nodes.append(oh.make_node("Mul", inputs=[xs, xs], outputs=[xsq]))
        nodes.append(oh.make_node("Add", inputs=[xs, ys], outputs=[xpy]))
        nodes.append(oh.make_node("Mul", inputs=[ys, xpy], outputs=[yts]))
        nodes.append(oh.make_node("Div", inputs=[xsq, yts], outputs=[out_name]))

    return nodes, initializers


# ── FourierFeatures ───────────────────────────────────────────────────────────


@to_onnx_nodes.register(FourierFeatures)
@float_inputs(_COMPUTED_COLUMNS[FourierFeatures])
def _fourier_to_onnx(
    transformer: FourierFeatures,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "raise",
) -> tuple[list, list]:
    """sin/cos(2π·k·col/T) — Mul(col, factor) + Sin/Cos."""
    nodes = _passthrough(input_names, output_names)
    initializers: list[onnx.TensorProto] = []

    two_pi = 2.0 * math.pi
    for col in transformer._subset:
        if col not in input_names:  # pragma: no cover
            continue
        in_name = input_names[col]
        onnx_type = get_input_onnx_type(transformer, col)
        for period in transformer._column_periods[col]:
            period_str = f"{period:g}"
            for k in range(1, transformer.n_harmonics + 1):
                factor = two_pi * k / period
                p = f"{in_name}__Fourier_p{period_str}_k{k}"
                factor_init = f"{p}__factor"
                scaled = f"{p}__scaled"
                sin_col = f"{col}__fourier_sin_p{period_str}_k{k}"
                cos_col = f"{col}__fourier_cos_p{period_str}_k{k}"
                sin_out = output_names.get(sin_col, sin_col)
                cos_out = output_names.get(cos_col, cos_col)

                initializers.append(_make_init(factor_init, factor, onnx_type))
                nodes.append(oh.make_node("Mul", inputs=[in_name, factor_init], outputs=[scaled]))
                nodes.append(oh.make_node("Sin", inputs=[scaled], outputs=[sin_out]))
                # onnxruntime does not support Cos for float64; use a Cast bridge.
                if onnx_type == TensorProto.DOUBLE:
                    cos_f32_in = f"{p}__cos_f32_in"
                    cos_f32_out = f"{p}__cos_f32_out"
                    nodes.append(
                        oh.make_node(
                            "Cast", inputs=[scaled], outputs=[cos_f32_in], to=TensorProto.FLOAT
                        )
                    )
                    nodes.append(oh.make_node("Cos", inputs=[cos_f32_in], outputs=[cos_f32_out]))
                    nodes.append(
                        oh.make_node(
                            "Cast", inputs=[cos_f32_out], outputs=[cos_out], to=TensorProto.DOUBLE
                        )
                    )
                else:
                    nodes.append(oh.make_node("Cos", inputs=[scaled], outputs=[cos_out]))

    return nodes, initializers


# ── PolynomialFeatures ────────────────────────────────────────────────────────


@to_onnx_nodes.register(PolynomialFeatures)
@float_inputs(_COMPUTED_COLUMNS[PolynomialFeatures])
def _poly_to_onnx(
    transformer: PolynomialFeatures,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "raise",
) -> tuple[list, list]:
    """Products of column combinations — chained Mul nodes."""
    nodes = _passthrough(input_names, output_names)
    initializers: list[onnx.TensorProto] = []

    if transformer._subset is None:  # pragma: no cover
        return nodes, initializers

    if transformer.include_bias:
        bias_out = output_names.get("bias", "bias")
        # Produce a vector of 1.0 with the same length as the first input column:
        # 0 * col + 1.0  avoids needing to know N at graph-build time.
        any_col = next((c for c in transformer._subset if c in input_names), None)
        if any_col is not None:
            in_name = input_names[any_col]
            zero_init = "PolyFeatures__bias_zero"
            one_init = "PolyFeatures__bias_one"
            zero_mul = "PolyFeatures__bias_zero_mul"
            onnx_type = get_input_onnx_type(transformer, any_col)
            initializers.append(_make_init(zero_init, 0.0, onnx_type))
            initializers.append(_make_init(one_init, 1.0, onnx_type))
            nodes.append(oh.make_node("Mul", inputs=[in_name, zero_init], outputs=[zero_mul]))
            nodes.append(oh.make_node("Add", inputs=[zero_mul, one_init], outputs=[bias_out]))

    for deg in range(2, transformer.degree + 1):
        for combo in combinations_with_replacement(transformer._subset, deg):
            if transformer.interaction_only and len(set(combo)) != deg:
                continue
            if not all(c in input_names for c in combo):  # pragma: no cover
                continue
            out_col = "__".join(combo)
            out_name = output_names.get(out_col, out_col)
            p = f"Poly__{'_'.join(combo)}"

            # Chain: combo[0] * combo[1] * ... * combo[-1]
            product = input_names[combo[0]]
            for mul_idx, c in enumerate(combo[1:]):
                is_last = mul_idx == len(combo) - 2
                mul_out = out_name if is_last else f"{p}__m{mul_idx}"
                nodes.append(
                    oh.make_node("Mul", inputs=[product, input_names[c]], outputs=[mul_out])
                )
                product = mul_out

    return nodes, initializers


# ── ComparisonFeatures ────────────────────────────────────────────────────────

_CMP_ONNX_OPS = {
    ">": "Greater",
    "<": "Less",
    ">=": "GreaterOrEqual",
    "<=": "LessOrEqual",
    "==": "Equal",
}


@get_output_onnx_type.register(ComparisonFeatures)
def _cmp_output_onnx_type(transformer: ComparisonFeatures, col: str) -> int:
    # The comparison result is always Cast to FLOAT (see _cmp_to_onnx), regardless of the
    # source columns' type (e.g. STRING columns being compared). Report that so pipeline
    # type-tracking stays accurate instead of falling through to the UNDEFINED default.
    for a, b, op in zip(
        transformer.subset_a, transformer.subset_b, transformer.operators, strict=False
    ):
        if _cmp_col_name(a, b, op) == col:
            return TensorProto.FLOAT
    return get_input_onnx_type(transformer, col)


@to_onnx_nodes.register(ComparisonFeatures)
def _cmp_to_onnx(
    transformer: ComparisonFeatures,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "raise",
) -> tuple[list, list]:
    """Comparison ops → bool → Cast(FLOAT), null if an operand is."""
    nodes = _passthrough(input_names, output_names)
    initializers: list[onnx.TensorProto] = []

    for col_a, col_b, op in zip(
        transformer.subset_a, transformer.subset_b, transformer.operators, strict=False
    ):
        if col_a not in input_names:  # pragma: no cover
            continue
        out_col = _cmp_col_name(col_a, col_b, op)
        out_name = output_names.get(out_col, out_col)
        p = f"{input_names[col_a]}__Cmp__{out_col}"

        if op in ("is_null", "is_not_null"):
            _null_check(transformer, col_a, op, input_names, out_name, p, nodes)
        elif col_b not in input_names:  # pragma: no cover
            continue
        else:
            compared, missing = _compare(
                transformer, col_a, op, input_names, p, nodes, initializers, other_column=col_b
            )
            _cast_with_missing(
                compared, missing, out_name, p, TensorProto.FLOAT, nodes, initializers
            )

    return nodes, initializers


# ── ConditionFeatures ─────────────────────────────────────────────────────────


@get_output_onnx_type.register(ConditionFeatures)
def _cond_output_onnx_type(transformer: ConditionFeatures, col: str) -> int:
    # The condition result is always Cast to FLOAT (see _cond_to_onnx, matching
    # ConditionFeatures.transform()'s `.cast(pl.Float64)`), regardless of the source
    # column's actual type. Report that so pipeline type-tracking stays accurate instead
    # of falling through to the UNDEFINED default.
    if col in transformer._generated_column_names:
        return TensorProto.FLOAT
    return get_input_onnx_type(transformer, col)


@to_onnx_nodes.register(ConditionFeatures)
def _cond_to_onnx(
    transformer: ConditionFeatures,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "raise",
) -> tuple[list, list]:
    """Per-condition comparison → bool → Cast(FLOAT).

    Scalar comparisons use a Constant initializer; column comparisons use the
    second column tensor directly; unary ops use IsNaN / Not(IsNaN).
    """
    nodes = _passthrough(input_names, output_names)
    initializers: list[onnx.TensorProto] = []

    for cond, out_col in zip(
        transformer.conditions, transformer._generated_column_names, strict=False
    ):
        col = cond["column"]
        op = cond["op"]
        if col not in input_names:  # pragma: no cover
            continue
        out_name = output_names.get(out_col, out_col)
        p = f"{input_names[col]}__Cond__{out_col}"

        if op in ("is_null", "is_not_null"):
            _null_check(transformer, col, op, input_names, out_name, p, nodes)
        else:
            other_col = cond.get("other_column")
            if other_col is not None and other_col not in input_names:  # pragma: no cover
                continue
            compared, missing = _compare(
                transformer,
                col,
                op,
                input_names,
                p,
                nodes,
                initializers,
                other_column=other_col,
                value=None if other_col is not None else float(cond["value"]),
            )
            _cast_with_missing(
                compared, missing, out_name, p, TensorProto.FLOAT, nodes, initializers
            )

    return nodes, initializers


# ── HHIFeatures ───────────────────────────────────────────────────────────────


@to_onnx_nodes.register(HHIFeatures)
@float_inputs(_COMPUTED_COLUMNS[HHIFeatures])
def _hhi_to_onnx_nodes(
    transformer: HHIFeatures,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "raise",
) -> tuple[list, list]:
    """Herfindahl-Hirschman Index: sum((col_i / (sum(group) + ε))²).

    For each group, computes:
        total = col1 + col2 + ... + colN + epsilon
        hhi   = (col1/total)² + (col2/total)² + ... + (colN/total)²
    """
    nodes: list = []
    initializers: list = []
    source_cols = {c for group in transformer.column_groups for c in group}

    for col, in_name in input_names.items():
        if col not in source_cols and col in output_names:
            nodes.append(oh.make_node("Identity", inputs=[in_name], outputs=[output_names[col]]))
        elif col in source_cols and not transformer.drop_columns and col in output_names:
            nodes.append(oh.make_node("Identity", inputs=[in_name], outputs=[output_names[col]]))

    for group, hhi_col in zip(
        transformer.column_groups, transformer.new_column_names or [], strict=False
    ):
        if not all(c in input_names for c in group):  # pragma: no cover
            continue
        out_name = output_names.get(hhi_col, hhi_col)
        p = f"HHI__{out_name}"  # unique per output — groups may share identical column sets
        eps_init = f"{p}__eps"
        initializers.append(
            _make_init(
                eps_init, float(transformer.epsilon), get_input_onnx_type(transformer, group[0])
            )
        )

        # Sum all group columns (a missing value counts as 0)
        group_type = get_input_onnx_type(transformer, group[0])
        sources = [input_names[col] for col in group]
        filled = _fill_missing(sources, 0.0, p, group_type, nodes, initializers)
        running = f"{p}__gsum"
        _add_chain(filled, p, "gsum", running, nodes)

        # Add epsilon → total
        total_out = f"{p}__total"
        nodes.append(oh.make_node("Add", inputs=[running, eps_init], outputs=[total_out]))

        # Compute (col_i / total)² for each column in group
        sq_terms: list[str] = []
        for i, col in enumerate(group):
            share_out = f"{p}__share{i}"
            sq_out = f"{p}__sq{i}"
            nodes.append(
                oh.make_node("Div", inputs=[input_names[col], total_out], outputs=[share_out])
            )
            nodes.append(oh.make_node("Mul", inputs=[share_out, share_out], outputs=[sq_out]))
            sq_terms.append(sq_out)

        # A missing column has no share
        sq_terms = _fill_missing(
            sq_terms, 0.0, f"{p}__sq", group_type, nodes, initializers, sources=sources
        )

        # Sum the squared shares → HHI output
        if len(sq_terms) == 1:  # pragma: no cover  (column_groups requires ≥2 cols)
            nodes.append(oh.make_node("Identity", inputs=[sq_terms[0]], outputs=[out_name]))
        else:
            running_hhi = sq_terms[0]
            for i, sq in enumerate(sq_terms[1:]):
                is_last = i == len(sq_terms) - 2
                add_out = out_name if is_last else f"{p}__hhi{i}"
                nodes.append(oh.make_node("Add", inputs=[running_hhi, sq], outputs=[add_out]))
                running_hhi = add_out

    return nodes, initializers


# ── EntropyFeatures ───────────────────────────────────────────────────────────


@to_onnx_nodes.register(EntropyFeatures)
@float_inputs(_COMPUTED_COLUMNS[EntropyFeatures])
def _entropy_to_onnx_nodes(
    transformer: EntropyFeatures,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "raise",
) -> tuple[list, list]:
    """Shannon entropy: -sum(share_i * ln(share_i)), share_i = col_i / (sum(group) + ε).

    Mirrors HHIFeatures' converter exactly except the per-term computation is
    ``share * Log(share)`` (guarded to 0 when ``share <= 0``) instead of ``share²``,
    and the final reduction is negated.
    """
    nodes: list = []
    initializers: list = []
    source_cols = {c for group in transformer.column_groups for c in group}

    for col, in_name in input_names.items():
        if col not in source_cols and col in output_names:
            nodes.append(oh.make_node("Identity", inputs=[in_name], outputs=[output_names[col]]))
        elif col in source_cols and not transformer.drop_columns and col in output_names:
            nodes.append(oh.make_node("Identity", inputs=[in_name], outputs=[output_names[col]]))

    for group, entropy_col in zip(
        transformer.column_groups, transformer.new_column_names or [], strict=False
    ):
        if not all(c in input_names for c in group):  # pragma: no cover
            continue
        out_name = output_names.get(entropy_col, entropy_col)
        p = f"Entropy__{out_name}"  # unique per output — groups may share identical column sets
        eps_init = f"{p}__eps"
        initializers.append(
            _make_init(
                eps_init, float(transformer.epsilon), get_input_onnx_type(transformer, group[0])
            )
        )

        # Sum all group columns (a missing value counts as 0)
        group_type = get_input_onnx_type(transformer, group[0])
        sources = [input_names[col] for col in group]
        filled = _fill_missing(sources, 0.0, p, group_type, nodes, initializers)
        running = f"{p}__gsum"
        _add_chain(filled, p, "gsum", running, nodes)

        # Add epsilon → total
        total_out = f"{p}__total"
        nodes.append(oh.make_node("Add", inputs=[running, eps_init], outputs=[total_out]))

        # Compute share_i * ln(share_i), guarded to 0 when share_i <= 0 (0*ln(0):=0)
        onnx_type = get_input_onnx_type(transformer, group[0])
        zero_init = f"{p}__zero"
        initializers.append(_make_init(zero_init, 0.0, onnx_type))
        terms: list[str] = []
        for i, col in enumerate(group):
            share_out = f"{p}__share{i}"
            log_out = f"{p}__log{i}"
            term_out = f"{p}__term{i}"
            pos_out = f"{p}__pos{i}"
            guarded_out = f"{p}__guarded{i}"
            nodes.append(
                oh.make_node("Div", inputs=[input_names[col], total_out], outputs=[share_out])
            )
            nodes.append(oh.make_node("Log", inputs=[share_out], outputs=[log_out]))
            nodes.append(oh.make_node("Mul", inputs=[share_out, log_out], outputs=[term_out]))
            nodes.append(oh.make_node("Greater", inputs=[share_out, zero_init], outputs=[pos_out]))
            nodes.append(
                oh.make_node("Where", inputs=[pos_out, term_out, zero_init], outputs=[guarded_out])
            )
            terms.append(guarded_out)

        # Sum the terms then negate → entropy output
        if len(terms) == 1:  # pragma: no cover  (column_groups requires ≥2 cols)
            sum_out = terms[0]
        else:
            running_sum = terms[0]
            for i, term in enumerate(terms[1:]):
                is_last = i == len(terms) - 2
                add_out = f"{p}__sum" if is_last else f"{p}__sum{i}"
                nodes.append(oh.make_node("Add", inputs=[running_sum, term], outputs=[add_out]))
                running_sum = add_out
            sum_out = running_sum
        nodes.append(oh.make_node("Neg", inputs=[sum_out], outputs=[out_name]))

    return nodes, initializers


# ── shared helpers for row-wise aggregation ops ───────────────────────────────


def _add_chain(names: list[str], prefix: str, suffix: str, final_out: str, nodes: list) -> None:
    """Chain Add nodes over *names*; last node writes to *final_out*."""
    if len(names) == 1:
        nodes.append(oh.make_node("Identity", inputs=[names[0]], outputs=[final_out]))
        return
    running = names[0]
    for i, nm in enumerate(names[1:]):
        is_last = i == len(names) - 2
        out = final_out if is_last else f"{prefix}__{suffix}{i}"
        nodes.append(oh.make_node("Add", inputs=[running, nm], outputs=[out]))
        running = out


def _mk_zero(prefix: str, onnx_type: int, initializers: list) -> str:
    """Add a scalar 0.0 initializer and return its name."""
    name = f"{prefix}__zero"
    initializers.append(_make_init(name, 0.0, onnx_type))
    return name


def _cos_node(inp: str, out: str, onnx_type: int, prefix: str, nodes: list) -> None:
    """Emit Cos, routing through float32 for double inputs (onnxruntime limitation)."""
    if onnx_type == TensorProto.DOUBLE:
        f32_in = f"{prefix}__cos_f32in"
        f32_out = f"{prefix}__cos_f32out"
        nodes.append(oh.make_node("Cast", inputs=[inp], outputs=[f32_in], to=TensorProto.FLOAT))
        nodes.append(oh.make_node("Cos", inputs=[f32_in], outputs=[f32_out]))
        nodes.append(oh.make_node("Cast", inputs=[f32_out], outputs=[out], to=TensorProto.DOUBLE))
    else:
        nodes.append(oh.make_node("Cos", inputs=[inp], outputs=[out]))


def _asin_node(inp: str, out: str, onnx_type: int, prefix: str, nodes: list) -> None:
    """Emit Asin, routing through float32 for double inputs."""
    if onnx_type == TensorProto.DOUBLE:
        f32_in = f"{prefix}__asin_f32in"
        f32_out = f"{prefix}__asin_f32out"
        nodes.append(oh.make_node("Cast", inputs=[inp], outputs=[f32_in], to=TensorProto.FLOAT))
        nodes.append(oh.make_node("Asin", inputs=[f32_in], outputs=[f32_out]))
        nodes.append(oh.make_node("Cast", inputs=[f32_out], outputs=[out], to=TensorProto.DOUBLE))
    else:
        nodes.append(oh.make_node("Asin", inputs=[inp], outputs=[out]))


def _emit_row_agg(
    op: str,
    group: list[str],
    input_names: dict[str, str],
    out_name: str,
    prefix: str,
    onnx_type: int,
    nodes: list,
    initializers: list,
) -> None:
    """Emit ONNX nodes for one row-wise aggregation (sum/mean/min/max/range/std/…)."""
    n = len(group)
    ins = [input_names[c] for c in group]

    def filled(value: float) -> list[str]:
        return _fill_missing(ins, value, prefix, onnx_type, nodes, initializers)

    def count_present(out: str) -> None:
        casts: list[str] = []
        for i, nm in enumerate(ins):
            isnan, not_, cast = (f"{prefix}__cnt_{part}{i}" for part in ("isnan", "not", "cast"))
            nodes.append(oh.make_node("IsNaN", inputs=[nm], outputs=[isnan]))
            nodes.append(oh.make_node("Not", inputs=[isnan], outputs=[not_]))
            nodes.append(oh.make_node("Cast", inputs=[not_], outputs=[cast], to=onnx_type))
            casts.append(cast)
        _add_chain(casts, prefix, "cnt_add", out, nodes)

    # As in Polars, missing values are skipped, and a row with nothing else gives null (NaN)
    # except for a sum or a count.
    if op == "sum":
        _add_chain(filled(0.0), prefix, "s", out_name, nodes)

    elif op == "mean":
        sum_out, count_out = f"{prefix}__msum", f"{prefix}__mcount"
        _add_chain(filled(0.0), prefix, "ms", sum_out, nodes)
        count_present(count_out)
        nodes.append(oh.make_node("Div", inputs=[sum_out, count_out], outputs=[out_name]))

    elif op in ("min", "max", "range"):
        bounds: list[str] = []
        for onnx_op, fill in (("Max", -math.inf), ("Min", math.inf)):
            if op in (onnx_op.lower(), "range"):
                bound, bound_prefix = f"{prefix}__{onnx_op}", f"{prefix}__{onnx_op}_in"
                values = _fill_missing(ins, fill, bound_prefix, onnx_type, nodes, initializers)
                nodes.append(oh.make_node(onnx_op, inputs=values, outputs=[bound]))
                bounds.append(bound)
        result = bounds[0]
        if op == "range":
            result = f"{prefix}__rng"
            nodes.append(oh.make_node("Sub", inputs=bounds, outputs=[result]))
        flags = [f"{prefix}__isnan{i}" for i in range(n)]
        for nm, flag in zip(ins, flags, strict=True):
            nodes.append(oh.make_node("IsNaN", inputs=[nm], outputs=[flag]))
        all_missing = _bool_chain("And", flags, f"{prefix}__all_missing", nodes)
        _nan_where(all_missing, result, out_name, prefix, onnx_type, nodes, initializers)

    elif op == "minus":
        if n == 1:
            nodes.append(oh.make_node("Identity", inputs=[ins[0]], outputs=[out_name]))
        else:
            running = ins[0]
            for i, nm in enumerate(ins[1:]):
                is_last = i == n - 2
                curr = out_name if is_last else f"{prefix}__sub{i}"
                nodes.append(oh.make_node("Sub", inputs=[running, nm], outputs=[curr]))
                running = curr

    elif op == "mul":
        if n == 1:
            nodes.append(oh.make_node("Identity", inputs=[ins[0]], outputs=[out_name]))
        else:
            running = ins[0]
            for i, nm in enumerate(ins[1:]):
                is_last = i == n - 2
                curr = out_name if is_last else f"{prefix}__mul{i}"
                nodes.append(oh.make_node("Mul", inputs=[running, nm], outputs=[curr]))
                running = curr

    elif op == "div":
        if n == 1:
            nodes.append(oh.make_node("Identity", inputs=[ins[0]], outputs=[out_name]))
        else:
            running = ins[0]
            for i, nm in enumerate(ins[1:]):
                is_last = i == n - 2
                curr = out_name if is_last else f"{prefix}__div{i}"
                nodes.append(oh.make_node("Div", inputs=[running, nm], outputs=[curr]))
                running = curr

    elif op == "abs_diff":
        if n == 1:
            nodes.append(oh.make_node("Identity", inputs=[ins[0]], outputs=[out_name]))
        else:
            running = ins[0]
            for i, nm in enumerate(ins[1:]):
                is_last = i == n - 2
                sub_out = f"{prefix}__ad_sub{i}"
                curr = out_name if is_last else f"{prefix}__ad{i}"
                nodes.append(oh.make_node("Sub", inputs=[running, nm], outputs=[sub_out]))
                nodes.append(oh.make_node("Abs", inputs=[sub_out], outputs=[curr]))
                running = curr

    elif op in ("std", "var"):
        mean_sum, count_out = f"{prefix}__sv_msum", f"{prefix}__sv_n"
        mean_out = f"{prefix}__sv_mean"
        _add_chain(filled(0.0), prefix, "sv_ms", mean_sum, nodes)
        count_present(count_out)
        nodes.append(oh.make_node("Div", inputs=[mean_sum, count_out], outputs=[mean_out]))
        sq_outs: list[str] = []
        for i, nm in enumerate(ins):
            diff = f"{prefix}__sv_diff{i}"
            sq = f"{prefix}__sv_sq{i}"
            nodes.append(oh.make_node("Sub", inputs=[nm, mean_out], outputs=[diff]))
            nodes.append(oh.make_node("Mul", inputs=[diff, diff], outputs=[sq]))
            sq_outs.append(sq)
        sq_outs = _fill_missing(
            sq_outs, 0.0, f"{prefix}__sv_sq", onnx_type, nodes, initializers, sources=ins
        )
        sq_sum = f"{prefix}__sv_sqsum"
        _add_chain(sq_outs, prefix, "sv_sqadd", sq_sum, nodes)
        # Fewer than two values: 0 / 0 gives NaN
        one_init, n_minus_1 = f"{prefix}__sv_one", f"{prefix}__sv_n1"
        dof_out, var_out = f"{prefix}__sv_dof", f"{prefix}__sv_var"
        initializers.append(_make_init(one_init, 1.0, onnx_type))
        zero_init = _mk_zero(f"{prefix}__sv", onnx_type, initializers)
        nodes.append(oh.make_node("Sub", inputs=[count_out, one_init], outputs=[n_minus_1]))
        nodes.append(oh.make_node("Max", inputs=[n_minus_1, zero_init], outputs=[dof_out]))
        nodes.append(oh.make_node("Div", inputs=[sq_sum, dof_out], outputs=[var_out]))
        if op == "var":
            nodes.append(oh.make_node("Identity", inputs=[var_out], outputs=[out_name]))
        else:
            nodes.append(oh.make_node("Sqrt", inputs=[var_out], outputs=[out_name]))

    elif op == "count_null":
        null_casts: list[str] = []
        for i, nm in enumerate(ins):
            isnan = f"{prefix}__cnu_isnan{i}"
            cast = f"{prefix}__cnu_cast{i}"
            nodes.append(oh.make_node("IsNaN", inputs=[nm], outputs=[isnan]))
            nodes.append(oh.make_node("Cast", inputs=[isnan], outputs=[cast], to=onnx_type))
            null_casts.append(cast)
        _add_chain(null_casts, prefix, "cnu_add", out_name, nodes)

    elif op == "count_zero":
        zero_init = _mk_zero(prefix + "__czr", onnx_type, initializers)
        zero_casts: list[str] = []
        for i, nm in enumerate(ins):
            eq = f"{prefix}__czr_eq{i}"
            cast = f"{prefix}__czr_cast{i}"
            nodes.append(oh.make_node("Equal", inputs=[nm, zero_init], outputs=[eq]))
            nodes.append(oh.make_node("Cast", inputs=[eq], outputs=[cast], to=onnx_type))
            zero_casts.append(cast)
        _add_chain(zero_casts, prefix, "czr_add", out_name, nodes)

    elif op == "count_nonzero":
        zero_init = _mk_zero(prefix + "__cnz", onnx_type, initializers)
        nz_casts: list[str] = []
        for i, nm in enumerate(filled(0.0)):
            eq = f"{prefix}__cnz_eq{i}"
            not_ = f"{prefix}__cnz_not{i}"
            cast = f"{prefix}__cnz_cast{i}"
            nodes.append(oh.make_node("Equal", inputs=[nm, zero_init], outputs=[eq]))
            nodes.append(oh.make_node("Not", inputs=[eq], outputs=[not_]))
            nodes.append(oh.make_node("Cast", inputs=[not_], outputs=[cast], to=onnx_type))
            nz_casts.append(cast)
        _add_chain(nz_casts, prefix, "cnz_add", out_name, nodes)

    elif op == "count":
        # count non-null values per row (RowStatisticsFeatures)
        count_present(out_name)

    elif op == "median":
        raise OnnxNotSupportedError("op='median' is not supported in ONNX (no standard median op).")


# ── MathFeatures ──────────────────────────────────────────────────────────────


@get_output_onnx_type.register(MathFeatures)
def _math_output_onnx_type(transformer: MathFeatures, col: str) -> int:
    # gators' transform() always casts every generated column to Float64 regardless of op,
    # so the ONNX node output is always DOUBLE (see _math_to_onnx). Pass-through columns
    # keep their own input type.
    for group in transformer.groups:
        group_key = "_".join(group)
        mapped = transformer._column_mapping.get(group_key, [group_key])[0]
        for op in transformer.func:
            if f"{mapped}_{op}" == col:
                return TensorProto.DOUBLE
    return get_input_onnx_type(transformer, col)


@to_onnx_nodes.register(MathFeatures)
def _math_to_onnx(
    transformer: MathFeatures,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "raise",
) -> tuple[list, list]:
    """Row-wise math operations (sum/mean/min/max/range/…) across static column groups."""
    nodes = _passthrough(input_names, output_names)
    initializers: list[onnx.TensorProto] = []

    for group in transformer.groups:
        if not all(c in input_names for c in group):  # pragma: no cover
            continue
        group_key = "_".join(group)
        mapped = transformer._column_mapping.get(group_key, [group_key])[0]
        # gators' transform() always casts the result to Float64; match that in the graph.
        onnx_type = TensorProto.DOUBLE
        # Cast any mismatched group inputs to onnx_type so binary ops see a uniform type.
        group_input_names = dict(input_names)
        for col in group:
            if get_input_onnx_type(transformer, col) != onnx_type:
                cast_out = f"Math__cast__{col}__{group_key}"
                nodes.append(
                    oh.make_node(
                        "Cast", inputs=[input_names[col]], outputs=[cast_out], to=onnx_type
                    )
                )
                group_input_names[col] = cast_out
        for op in transformer.func:
            out_col = f"{mapped}_{op}"
            out_name = output_names.get(out_col, out_col)
            prefix = f"Math__{'_'.join(group)}__{op}"
            _emit_row_agg(
                op, group, group_input_names, out_name, prefix, onnx_type, nodes, initializers
            )

    return nodes, initializers


# ── RowStatisticsFeatures ─────────────────────────────────────────────────────


@to_onnx_nodes.register(RowStatisticsFeatures)
@float_inputs(_COMPUTED_COLUMNS[RowStatisticsFeatures])
def _rowstats_to_onnx(
    transformer: RowStatisticsFeatures,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "raise",
) -> tuple[list, list]:
    """Row-level statistics (sum/mean/min/max/range/std/count) across column groups."""
    nodes = _passthrough(input_names, output_names)
    initializers: list[onnx.TensorProto] = []

    col_map = transformer._column_mapping
    for group_name, cols in transformer.column_groups.items():
        if not all(c in input_names for c in cols):  # pragma: no cover
            continue
        onnx_type = get_input_onnx_type(transformer, cols[0])
        for f in transformer.func:
            default_col = f"{group_name}__{f}"
            out_col = col_map.get(default_col, [default_col])[0]
            out_name = output_names.get(out_col, out_col)
            prefix = f"RowStats__{group_name}__{f}"
            _emit_row_agg(f, cols, input_names, out_name, prefix, onnx_type, nodes, initializers)

    return nodes, initializers


# ── ConcentrationIndexFeatures ────────────────────────────────────────────────


@to_onnx_nodes.register(ConcentrationIndexFeatures)
@float_inputs(_COMPUTED_COLUMNS[ConcentrationIndexFeatures])
def _conc_to_onnx(
    transformer: ConcentrationIndexFeatures,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "raise",
) -> tuple[list, list]:
    """num / (denom₁ + denom₂ + … [+ 1]) with optional Laplace smoothing."""
    nodes = _passthrough(input_names, output_names)
    initializers: list[onnx.TensorProto] = []

    for num_col, denom_cols, out_col in zip(
        transformer.numerator_columns,
        transformer.denominator_columns,
        transformer.new_column_names or [],
        strict=False,
    ):
        if num_col not in input_names or not all(
            d in input_names for d in denom_cols
        ):  # pragma: no cover
            continue
        num_in = input_names[num_col]
        out_name = output_names.get(out_col, out_col)
        p = f"Conc__{num_col}__{'_'.join(denom_cols)}"
        onnx_type = get_input_onnx_type(transformer, num_col)

        denom_sum = f"{p}__dsum"
        denoms = _fill_missing(
            [input_names[d] for d in denom_cols], 0.0, p, onnx_type, nodes, initializers
        )
        _add_chain(denoms, p, "ds", denom_sum, nodes)

        if transformer.smoothing:
            one_init = f"{p}__one"
            denom_total = f"{p}__dtot"
            initializers.append(_make_init(one_init, 1.0, onnx_type))
            nodes.append(oh.make_node("Add", inputs=[denom_sum, one_init], outputs=[denom_total]))
        else:
            denom_total = denom_sum

        nodes.append(oh.make_node("Div", inputs=[num_in, denom_total], outputs=[out_name]))

    return nodes, initializers


# ── GeneralizedRatioFeatures ──────────────────────────────────────────────────


@to_onnx_nodes.register(GeneralizedRatioFeatures)
@float_inputs(_COMPUTED_COLUMNS[GeneralizedRatioFeatures])
def _gratio_to_onnx(
    transformer: GeneralizedRatioFeatures,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "raise",
) -> tuple[list, list]:
    """(bias + Σ aᵢ·xᵢ) / (Σ bⱼ·yⱼ + ε) — chained Mul + Add + Div nodes."""
    nodes = _passthrough(input_names, output_names)
    initializers: list[onnx.TensorProto] = []

    assert (
        transformer.numerator_coefficients is not None
        and transformer.denominator_coefficients is not None
        and transformer.numerator_biases is not None
    )
    for num_cols, denom_cols, num_coeffs, denom_coeffs, bias, out_col in zip(
        transformer.numerator_columns,
        transformer.denominator_columns,
        transformer.numerator_coefficients,
        transformer.denominator_coefficients,
        transformer.numerator_biases,
        transformer.new_column_names or [],
        strict=False,
    ):
        if not all(c in input_names for c in denom_cols):  # pragma: no cover
            continue
        out_name = output_names.get(out_col, out_col)
        onnx_type = get_input_onnx_type(transformer, denom_cols[0])
        p = f"GRatio__{out_col}"

        # A missing value counts as 0 in both sums.
        denom_ins = _fill_missing(
            [input_names[c] for c in denom_cols], 0.0, f"{p}__d", onnx_type, nodes, initializers
        )

        # ── numerator ──
        if num_cols:
            if not all(c in input_names for c in num_cols):  # pragma: no cover
                continue
            num_ins = _fill_missing(
                [input_names[c] for c in num_cols], 0.0, f"{p}__n", onnx_type, nodes, initializers
            )
            num_terms: list[str] = []
            for i, (in_name, coeff) in enumerate(zip(num_ins, num_coeffs, strict=False)):
                if coeff == 1.0:
                    num_terms.append(in_name)
                else:
                    c_init = f"{p}__nc{i}"
                    term = f"{p}__nt{i}"
                    initializers.append(_make_init(c_init, float(coeff), onnx_type))
                    nodes.append(oh.make_node("Mul", inputs=[in_name, c_init], outputs=[term]))
                    num_terms.append(term)
            num_sum = f"{p}__nsum"
            _add_chain(num_terms, p, "ns", num_sum, nodes)
            if bias != 0.0:
                bias_init = f"{p}__bias"
                num_total = f"{p}__ntot"
                initializers.append(_make_init(bias_init, float(bias), onnx_type))
                nodes.append(oh.make_node("Add", inputs=[num_sum, bias_init], outputs=[num_total]))
            else:
                num_total = num_sum
        else:
            # constant numerator: bias tensor shaped like input via col*0 + bias
            zero_init = f"{p}__czero"
            bias_init = f"{p}__cbias"
            zero_mul = f"{p}__czero_mul"
            num_total = f"{p}__ntot"
            initializers.append(_make_init(zero_init, 0.0, onnx_type))
            initializers.append(_make_init(bias_init, float(bias), onnx_type))
            nodes.append(oh.make_node("Mul", inputs=[denom_ins[0], zero_init], outputs=[zero_mul]))
            nodes.append(oh.make_node("Add", inputs=[zero_mul, bias_init], outputs=[num_total]))

        # ── denominator ──
        denom_terms: list[str] = []
        for i, (in_name, coeff) in enumerate(zip(denom_ins, denom_coeffs, strict=False)):
            if coeff == 1.0:
                denom_terms.append(in_name)
            else:
                c_init = f"{p}__dc{i}"
                term = f"{p}__dt{i}"
                initializers.append(_make_init(c_init, float(coeff), onnx_type))
                nodes.append(oh.make_node("Mul", inputs=[in_name, c_init], outputs=[term]))
                denom_terms.append(term)
        denom_sum = f"{p}__dsum"
        _add_chain(denom_terms, p, "ds", denom_sum, nodes)
        eps_init = f"{p}__eps"
        denom_total = f"{p}__dtot"
        initializers.append(_make_init(eps_init, float(transformer.epsilon), onnx_type))
        nodes.append(oh.make_node("Add", inputs=[denom_sum, eps_init], outputs=[denom_total]))

        nodes.append(oh.make_node("Div", inputs=[num_total, denom_total], outputs=[out_name]))

    return nodes, initializers


# ── PlanRotationFeatures ──────────────────────────────────────────────────────


@to_onnx_nodes.register(PlanRotationFeatures)
@float_inputs(_COMPUTED_COLUMNS[PlanRotationFeatures])
def _planrot_to_onnx(
    transformer: PlanRotationFeatures,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "raise",
) -> tuple[list, list]:
    """x·cos(θ) − y·sin(θ)  /  x·sin(θ) + y·cos(θ) with baked-in scalar constants."""
    nodes = _passthrough(input_names, output_names)
    initializers: list[onnx.TensorProto] = []

    col_name_idx = 0
    for x_col, y_col in transformer.columns:
        if x_col not in input_names or y_col not in input_names:  # pragma: no cover
            col_name_idx += 2 * len(transformer.angles)
            continue
        x_in = input_names[x_col]
        y_in = input_names[y_col]
        onnx_type = get_input_onnx_type(transformer, x_col)

        for theta in transformer.angles:
            cos_theta = math.cos(theta * math.pi / 180.0)
            sin_theta = math.sin(theta * math.pi / 180.0)
            x_out_col = transformer.column_names[col_name_idx]
            y_out_col = transformer.column_names[col_name_idx + 1]
            col_name_idx += 2

            x_out = output_names.get(x_out_col, x_out_col)
            y_out = output_names.get(y_out_col, y_out_col)
            p = f"Rot__{x_col}{y_col}_{theta}"

            cos_init = f"{p}__cos"
            sin_init = f"{p}__sin"
            initializers.append(_make_init(cos_init, cos_theta, onnx_type))
            initializers.append(_make_init(sin_init, sin_theta, onnx_type))

            # x_rot = x*cos - y*sin
            xc, ys = f"{p}__xc", f"{p}__ys"
            nodes.append(oh.make_node("Mul", inputs=[x_in, cos_init], outputs=[xc]))
            nodes.append(oh.make_node("Mul", inputs=[y_in, sin_init], outputs=[ys]))
            nodes.append(oh.make_node("Sub", inputs=[xc, ys], outputs=[x_out]))

            # y_rot = x*sin + y*cos
            xs, yc = f"{p}__xs", f"{p}__yc"
            nodes.append(oh.make_node("Mul", inputs=[x_in, sin_init], outputs=[xs]))
            nodes.append(oh.make_node("Mul", inputs=[y_in, cos_init], outputs=[yc]))
            nodes.append(oh.make_node("Add", inputs=[xs, yc], outputs=[y_out]))

    return nodes, initializers


# ── DistanceFeatures ──────────────────────────────────────────────────────────


@to_onnx_nodes.register(DistanceFeatures)
@float_inputs(_COMPUTED_COLUMNS[DistanceFeatures])
def _dist_to_onnx(
    transformer: DistanceFeatures,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "raise",
) -> tuple[list, list]:
    """Euclidean / Manhattan / Haversine distance between consecutive lat-long pairs."""
    nodes = _passthrough(input_names, output_names)
    initializers: list[onnx.TensorProto] = []

    for i in range(len(transformer.lats) - 1):
        lat1_col, lat2_col = transformer.lats[i], transformer.lats[i + 1]
        long1_col, long2_col = transformer.longs[i], transformer.longs[i + 1]

        if not all(
            c in input_names for c in (lat1_col, lat2_col, long1_col, long2_col)
        ):  # pragma: no cover
            continue

        default_name = (
            f"distance__{lat1_col}_to_{lat2_col}__{transformer.method}_{transformer.unit}"
        )
        out_col = (transformer._column_mapping or {}).get(default_name, [default_name])[0]
        out_name = output_names.get(out_col, out_col)
        p = f"Dist__{lat1_col}_{lat2_col}"
        onnx_type = get_input_onnx_type(transformer, lat1_col)

        lat1 = input_names[lat1_col]
        lat2 = input_names[lat2_col]
        long1 = input_names[long1_col]
        long2 = input_names[long2_col]

        if transformer.method == "euclidean":
            dlat, dlong = f"{p}__dlat", f"{p}__dlong"
            dlat_sq, dlong_sq, sum_sq = f"{p}__dlat_sq", f"{p}__dlong_sq", f"{p}__sum_sq"
            nodes.append(oh.make_node("Sub", inputs=[lat2, lat1], outputs=[dlat]))
            nodes.append(oh.make_node("Sub", inputs=[long2, long1], outputs=[dlong]))
            nodes.append(oh.make_node("Mul", inputs=[dlat, dlat], outputs=[dlat_sq]))
            nodes.append(oh.make_node("Mul", inputs=[dlong, dlong], outputs=[dlong_sq]))
            nodes.append(oh.make_node("Add", inputs=[dlat_sq, dlong_sq], outputs=[sum_sq]))
            nodes.append(oh.make_node("Sqrt", inputs=[sum_sq], outputs=[out_name]))

        elif transformer.method == "manhattan":
            dlat, dlong = f"{p}__dlat", f"{p}__dlong"
            abs_dlat, abs_dlong = f"{p}__abs_dlat", f"{p}__abs_dlong"
            nodes.append(oh.make_node("Sub", inputs=[lat2, lat1], outputs=[dlat]))
            nodes.append(oh.make_node("Sub", inputs=[long2, long1], outputs=[dlong]))
            nodes.append(oh.make_node("Abs", inputs=[dlat], outputs=[abs_dlat]))
            nodes.append(oh.make_node("Abs", inputs=[dlong], outputs=[abs_dlong]))
            nodes.append(oh.make_node("Add", inputs=[abs_dlat, abs_dlong], outputs=[out_name]))

        elif transformer.method == "haversine":
            deg2rad = math.pi / 180.0
            d2r, half, two, r_init = f"{p}__d2r", f"{p}__half", f"{p}__two", f"{p}__r"
            initializers.append(_make_init(d2r, deg2rad, onnx_type))
            initializers.append(_make_init(half, 0.5, onnx_type))
            initializers.append(_make_init(two, 2.0, onnx_type))
            initializers.append(
                _make_init(r_init, float(EARTH_RADIUS[transformer.unit]), onnx_type)
            )

            lat1_rad, lat2_rad = f"{p}__lat1r", f"{p}__lat2r"
            long1_rad, long2_rad = f"{p}__long1r", f"{p}__long2r"
            nodes.append(oh.make_node("Mul", inputs=[lat1, d2r], outputs=[lat1_rad]))
            nodes.append(oh.make_node("Mul", inputs=[lat2, d2r], outputs=[lat2_rad]))
            nodes.append(oh.make_node("Mul", inputs=[long1, d2r], outputs=[long1_rad]))
            nodes.append(oh.make_node("Mul", inputs=[long2, d2r], outputs=[long2_rad]))

            dlat, dlong = f"{p}__dlat", f"{p}__dlong"
            hdlat, hdlong = f"{p}__hdlat", f"{p}__hdlong"
            nodes.append(oh.make_node("Sub", inputs=[lat2_rad, lat1_rad], outputs=[dlat]))
            nodes.append(oh.make_node("Sub", inputs=[long2_rad, long1_rad], outputs=[dlong]))
            nodes.append(oh.make_node("Mul", inputs=[dlat, half], outputs=[hdlat]))
            nodes.append(oh.make_node("Mul", inputs=[dlong, half], outputs=[hdlong]))

            sin_hdlat, sin_hdlong = f"{p}__sin_hdlat", f"{p}__sin_hdlong"
            sq_shdlat, sq_shdlong = f"{p}__sq_shdlat", f"{p}__sq_shdlong"
            nodes.append(oh.make_node("Sin", inputs=[hdlat], outputs=[sin_hdlat]))
            nodes.append(oh.make_node("Sin", inputs=[hdlong], outputs=[sin_hdlong]))
            nodes.append(oh.make_node("Mul", inputs=[sin_hdlat, sin_hdlat], outputs=[sq_shdlat]))
            nodes.append(oh.make_node("Mul", inputs=[sin_hdlong, sin_hdlong], outputs=[sq_shdlong]))

            cos_lat1, cos_lat2 = f"{p}__cos_lat1", f"{p}__cos_lat2"
            _cos_node(lat1_rad, cos_lat1, onnx_type, f"{p}__cl1", nodes)
            _cos_node(lat2_rad, cos_lat2, onnx_type, f"{p}__cl2", nodes)

            cos_prod, a_t2, a = f"{p}__cos_prod", f"{p}__at2", f"{p}__a"
            sqrt_a, asin_out, c = f"{p}__sqrt_a", f"{p}__asin", f"{p}__c"
            nodes.append(oh.make_node("Mul", inputs=[cos_lat1, cos_lat2], outputs=[cos_prod]))
            nodes.append(oh.make_node("Mul", inputs=[cos_prod, sq_shdlong], outputs=[a_t2]))
            nodes.append(oh.make_node("Add", inputs=[sq_shdlat, a_t2], outputs=[a]))
            nodes.append(oh.make_node("Sqrt", inputs=[a], outputs=[sqrt_a]))
            _asin_node(sqrt_a, asin_out, onnx_type, p, nodes)
            nodes.append(oh.make_node("Mul", inputs=[two, asin_out], outputs=[c]))
            nodes.append(oh.make_node("Mul", inputs=[c, r_init], outputs=[out_name]))

    return nodes, initializers


# ── RuleFeatures ──────────────────────────────────────────────────────────────


@get_output_onnx_type.register(RuleFeatures)
def _rule_output_onnx_type(transformer: RuleFeatures, col: str) -> int:
    """A rule is reported in the float type of the first column it reads."""
    for rule, out_col in zip(transformer.rules, transformer.new_column_names, strict=False):
        if out_col == col:
            return common_float_type([get_input_onnx_type(transformer, rule[0]["column"])])
    return get_input_onnx_type(transformer, col)


@to_onnx_nodes.register(RuleFeatures)
def _rule_to_onnx(
    transformer: RuleFeatures,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "raise",
) -> tuple[list, list]:
    """AND/OR of per-condition boolean comparisons → Cast(FLOAT) per rule.

    As in Polars, a missing operand makes the rule null unless another condition decides it:
    a false one for AND, a true one for OR.
    """
    nodes = _passthrough(input_names, output_names)
    initializers: list[onnx.TensorProto] = []

    logic_op = "And" if transformer.rule_logic == "and" else "Or"

    for rule_idx, (rule, out_col) in enumerate(
        zip(transformer.rules, transformer.new_column_names, strict=False)
    ):
        first_col = rule[0]["column"]
        if first_col not in input_names:  # pragma: no cover
            continue
        out_name = output_names.get(out_col, out_col)
        p = f"Rule{rule_idx}__{out_col}"

        cond_bools: list[str] = []
        missing_flags: list[str] = []
        skip_rule = False

        for cond_idx, cond in enumerate(rule):
            col = cond["column"]
            op = cond["op"]
            if col not in input_names:  # pragma: no cover
                skip_rule = True
                break
            cp = f"{p}__c{cond_idx}"
            other_col = cond.get("other_column")
            if other_col is not None and other_col not in input_names:  # pragma: no cover
                skip_rule = True
                break
            # bool values: True→1.0, False→0.0 for float comparison
            compared, missing = _compare(
                transformer,
                col,
                op,
                input_names,
                cp,
                nodes,
                initializers,
                other_column=other_col,
                value=None if other_col is not None else float(cond["value"]),
            )
            if missing is not None:
                # A missing condition is neutral here: true for AND, false for OR
                missing_flags.append(missing)
                known = f"{cp}__known"
                if logic_op == "And":
                    nodes.append(oh.make_node("Or", inputs=[compared, missing], outputs=[known]))
                else:
                    present = f"{cp}__present"
                    nodes.append(oh.make_node("Not", inputs=[missing], outputs=[present]))
                    nodes.append(oh.make_node("And", inputs=[compared, present], outputs=[known]))
                compared = known
            cond_bools.append(compared)

        if skip_rule:  # pragma: no cover
            continue

        combined = _bool_chain(logic_op, cond_bools, f"{p}__logic", nodes)
        undecided = None
        if missing_flags:
            any_missing = _bool_chain("Or", missing_flags, f"{p}__missing", nodes)
            undecided, open_ = f"{p}__undecided", combined
            if logic_op == "Or":
                open_ = f"{p}__none_true"
                nodes.append(oh.make_node("Not", inputs=[combined], outputs=[open_]))
            nodes.append(oh.make_node("And", inputs=[open_, any_missing], outputs=[undecided]))
        onnx_type = _rule_output_onnx_type(transformer, out_col)
        _cast_with_missing(combined, undecided, out_name, p, onnx_type, nodes, initializers)

    return nodes, initializers


# ── GroupStatisticsFeatures ───────────────────────────────────────────────────


@get_input_onnx_type.register(GroupStatisticsFeatures)
def _gsf_input_onnx_type(transformer: GroupStatisticsFeatures, col: str) -> int:
    if col in transformer.by:
        return TensorProto.STRING
    dtype = getattr(transformer, "_input_dtypes", {}).get(col)
    if dtype in (pl.String, pl.Utf8):
        return TensorProto.STRING
    return _POLARS_TO_ONNX.get(dtype, TensorProto.FLOAT)


@get_output_onnx_type.register(GroupStatisticsFeatures)
def _gsf_output_onnx_type(transformer: GroupStatisticsFeatures, col: str) -> int:
    # Not using _output_dtypes here: _output_dtypes declares a fixed Float64, but the
    # ONNX node casts the float64 Gather-table lookup to match the subset column's input
    # precision instead.
    if col in {name for names in transformer._column_mapping.values() for name in names}:
        # The converter casts the DOUBLE Gather output to the type the subset is computed in.
        return common_float_type(
            _gsf_input_onnx_type(transformer, num_col) for num_col in transformer._subset or []
        )
    return _gsf_input_onnx_type(transformer, col)


@to_onnx_nodes.register(GroupStatisticsFeatures)
@float_inputs(_COMPUTED_COLUMNS[GroupStatisticsFeatures])
def _gsf_to_onnx_nodes(
    transformer: GroupStatisticsFeatures,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "raise",
) -> tuple[list, list]:
    """LabelEncoder(group->int64 index) + Gather(float64 table) lookup, then arithmetic
    for all 12 aggregation functions.

    Uses training-time group statistics stored in _group_stats. The lookup is int64-indexed
    into a float64 Gather table rather than ai.onnx.ml LabelEncoder's values_floats (which the
    ONNX spec defines as float32-only), so full double precision is preserved end-to-end.
    Unknown groups at inference time fall back to NaN for absolute stats (matching the
    native transform()'s left-join null fallback) and to fill_value for relative stats
    (matching the zero/null-denominator behaviour of the Polars transform).
    """
    nodes: list[onnx.NodeProto] = []
    initializers: list[onnx.TensorProto] = []

    generated = {name for names in transformer._column_mapping.values() for name in names}
    subset_set = set(transformer._subset or [])
    by_set = set(transformer.by)

    # Passthrough: columns not in subset, not in by, and not a generated feature column
    for col, in_name in input_names.items():
        if (
            col not in subset_set
            and col not in by_set
            and col in output_names
            and col not in generated
        ):
            nodes.append(oh.make_node("Identity", inputs=[in_name], outputs=[output_names[col]]))

    # Passthrough for groupby (by) columns — emit once, outside the subset loop
    for groupby_col in transformer.by:
        if groupby_col in input_names and groupby_col in output_names:
            nodes.append(
                oh.make_node(
                    "Identity",
                    inputs=[input_names[groupby_col]],
                    outputs=[output_names[groupby_col]],
                )
            )

    for num_col in transformer._subset:
        if num_col not in input_names:  # pragma: no cover
            continue
        num_in = input_names[num_col]
        onnx_type = get_input_onnx_type(transformer, num_col)
        np_dtype = _onnx_type_to_numpy(onnx_type)

        if not transformer.drop_columns and num_col in output_names:
            nodes.append(oh.make_node("Identity", inputs=[num_in], outputs=[output_names[num_col]]))

        for groupby_col in transformer.by:
            if groupby_col not in input_names:  # pragma: no cover
                continue
            grp_in = input_names[groupby_col]
            stats = transformer._group_stats.get((num_col, groupby_col), {})

            for fun in transformer.func:
                default_name = f"{fun}_{num_col}__per_{groupby_col}"
                out_col = transformer._column_mapping[default_name][0]
                out_name = output_names.get(out_col, out_col)
                p = f"{num_in}__GSF__{groupby_col}__{fun}"

                def _lookup(
                    stat_name: str,
                    suffix: str = "",
                    stats=stats,
                    p=p,
                    grp_in=grp_in,
                    onnx_type=onnx_type,
                ) -> str:
                    stat_map = stats.get(stat_name, {})
                    keys = list(stat_map.keys())
                    values = [float(v) for v in stat_map.values()]
                    idx_name = f"{p}__{stat_name}{suffix}_idx"
                    # LabelEncoder maps group string -> int64 row index; unseen groups map to
                    # a sentinel index one past the table (default_int64=len(keys)).
                    nodes.append(
                        oh.make_node(
                            "LabelEncoder",
                            domain="ai.onnx.ml",
                            inputs=[grp_in],
                            outputs=[idx_name],
                            keys_strings=keys,
                            values_int64s=list(range(len(keys))),
                            default_int64=len(keys),
                        )
                    )
                    table_name = f"{p}__{stat_name}{suffix}_table"
                    # NaN padding row for unseen groups — matches the native transform()'s
                    # left-join null fallback for absolute stats. Relative stats (ratio/
                    # zscore/minmax) already guard on IsNaN(denom) below, so this correctly
                    # routes unseen groups to fill_value there too.
                    initializers.append(
                        onnx.numpy_helper.from_array(
                            np.array(values + [np.nan], dtype=np.float64), name=table_name
                        )
                    )
                    f64 = f"{p}__{stat_name}{suffix}_f64"
                    nodes.append(
                        oh.make_node("Gather", inputs=[table_name, idx_name], outputs=[f64], axis=0)
                    )
                    if onnx_type != TensorProto.DOUBLE:
                        casted = f"{p}__{stat_name}{suffix}"
                        nodes.append(
                            oh.make_node("Cast", inputs=[f64], outputs=[casted], to=onnx_type)
                        )
                        return casted
                    return f64

                def _zero_init(name: str, np_dtype=np_dtype) -> str:
                    initializers.append(
                        onnx.numpy_helper.from_array(np.array([0.0], dtype=np_dtype), name=name)
                    )
                    return name

                def _fill_init(name: str, np_dtype=np_dtype) -> str:
                    initializers.append(
                        onnx.numpy_helper.from_array(
                            np.array([transformer.fill_value], dtype=np_dtype), name=name
                        )
                    )
                    return name

                def _guard(denom: str, p=p) -> str:
                    zero = _zero_init(f"{p}__zero")
                    eq_out, nan_out, or_out = f"{p}__eq", f"{p}__nan", f"{p}__guard"
                    nodes.append(oh.make_node("Equal", inputs=[denom, zero], outputs=[eq_out]))
                    nodes.append(oh.make_node("IsNaN", inputs=[denom], outputs=[nan_out]))
                    nodes.append(oh.make_node("Or", inputs=[eq_out, nan_out], outputs=[or_out]))
                    return or_out

                if fun in {"rank", "pct_rank"}:
                    raise OnnxNotSupportedError(
                        f"func='{fun}' is not supported in ONNX: order statistics are computed "
                        "live relative to the whole batch passed to transform(), not looked up "
                        "from a frozen per-group table, and have no well-defined meaning for "
                        "single-row inference."
                    )

                if fun in {"mean", "std", "median", "min", "max", "sum", "count", "count_null"}:
                    nodes.append(
                        oh.make_node("Identity", inputs=[_lookup(fun)], outputs=[out_name])
                    )

                elif fun == "range":
                    mn, mx = _lookup("min", "_mn"), _lookup("max", "_mx")
                    nodes.append(oh.make_node("Sub", inputs=[mx, mn], outputs=[out_name]))

                elif fun in {"mean_ratio", "median_ratio"}:
                    stat = "mean" if fun == "mean_ratio" else "median"
                    denom = _lookup(stat)
                    fill = _fill_init(f"{p}__fill")
                    ratio = f"{p}__ratio"
                    nodes.append(oh.make_node("Div", inputs=[num_in, denom], outputs=[ratio]))
                    nodes.append(
                        oh.make_node(
                            "Where", inputs=[_guard(denom), fill, ratio], outputs=[out_name]
                        )
                    )

                elif fun == "zscore":
                    mean_v = _lookup("mean", "_m")
                    std_v = _lookup("std", "_s")
                    fill = _fill_init(f"{p}__fill")
                    sub_out, z_out = f"{p}__sub", f"{p}__z"
                    nodes.append(oh.make_node("Sub", inputs=[num_in, mean_v], outputs=[sub_out]))
                    nodes.append(oh.make_node("Div", inputs=[sub_out, std_v], outputs=[z_out]))
                    nodes.append(
                        oh.make_node(
                            "Where", inputs=[_guard(std_v), fill, z_out], outputs=[out_name]
                        )
                    )

                elif fun == "minmax":
                    mn = _lookup("min", "_mn")
                    mx = _lookup("max", "_mx")
                    fill = _fill_init(f"{p}__fill")
                    range_t, sub_t, mm_t = f"{p}__range", f"{p}__sub", f"{p}__mm"
                    zero = _zero_init(f"{p}__zero_mm")
                    eq_mm, nan_mm, or_mm = f"{p}__eq_mm", f"{p}__nan_mm", f"{p}__or_mm"
                    nodes.append(oh.make_node("Sub", inputs=[mx, mn], outputs=[range_t]))
                    nodes.append(oh.make_node("Equal", inputs=[range_t, zero], outputs=[eq_mm]))
                    nodes.append(oh.make_node("IsNaN", inputs=[range_t], outputs=[nan_mm]))
                    nodes.append(oh.make_node("Or", inputs=[eq_mm, nan_mm], outputs=[or_mm]))
                    nodes.append(oh.make_node("Sub", inputs=[num_in, mn], outputs=[sub_t]))
                    nodes.append(oh.make_node("Div", inputs=[sub_t, range_t], outputs=[mm_t]))
                    nodes.append(
                        oh.make_node("Where", inputs=[or_mm, fill, mm_t], outputs=[out_name])
                    )

    return nodes, initializers


# ── FunctionTransformer ───────────────────────────────────────────────────────


def _compute_float_type(transformer, col: str) -> int:
    """Float type a row-wise numeric feature of ``col`` is computed in.

    Float inputs keep their precision; integer and boolean inputs are cast to DOUBLE,
    matching the ``Float64`` cast the Polars transformers apply.
    """
    in_type = get_input_onnx_type(transformer, col)
    return in_type if in_type in (TensorProto.FLOAT, TensorProto.DOUBLE) else TensorProto.DOUBLE


def _to_float(transformer, col: str, in_name: str, prefix: str, nodes: list) -> tuple[str, int]:
    """Return ``(tensor, float_type)`` for ``col``, adding a Cast node for non-float inputs."""
    float_type = _compute_float_type(transformer, col)
    if get_input_onnx_type(transformer, col) == float_type:
        return in_name, float_type
    cast_out = f"{prefix}__as_float"
    nodes.append(oh.make_node("Cast", inputs=[in_name], outputs=[cast_out], to=float_type))
    return cast_out, float_type


def _ft_check_supported(transformer: FunctionTransformer) -> None:
    if not isinstance(transformer.func, str):
        raise OnnxNotSupportedError(
            "FunctionTransformer: only named functions (func='log1p', ...) export to ONNX; "
            "a Python callable or `exprs` has no general ONNX equivalent."
        )


@get_output_onnx_type.register(FunctionTransformer)
def _ft_output_onnx_type(transformer: FunctionTransformer, col: str) -> int:
    if isinstance(transformer.func, str):
        # Generated (or overwritten) columns only; with inplace=False the sources pass through.
        sources = (
            {c: c for c in transformer._subset or []}
            if not transformer._new_column_names
            else {v: k for k, v in transformer._new_column_names.items()}
        )
        if col in sources:
            return _compute_float_type(transformer, sources[col])
    declared = transformer._output_dtypes.get(col)
    if declared is not None:  # pragma: no cover - only a callable ``func``, which has no converter
        return _POLARS_TO_ONNX.get(declared, TensorProto.UNDEFINED)
    return get_input_onnx_type(transformer, col)


def _emit_named_function(
    func: str, x: str, out: str, prefix: str, float_type: int, nodes: list, initializers: list
) -> None:
    """Emit the nodes computing ``out = func(x)`` for a FunctionTransformer named function."""
    unary = {
        "abs": "Abs",
        "exp": "Exp",
        "log": "Log",
        "sqrt": "Sqrt",
        "reciprocal": "Reciprocal",
        "sign": "Sign",
        "sin": "Sin",
        "tanh": "Tanh",
    }
    if func in unary:
        nodes.append(oh.make_node(unary[func], inputs=[x], outputs=[out]))
    elif func == "cos":
        # onnxruntime has no double Cos kernel; bridge through float32 as FourierFeatures does.
        if float_type == TensorProto.DOUBLE:
            f32_in, f32_out = f"{prefix}__cos_f32_in", f"{prefix}__cos_f32_out"
            nodes.append(oh.make_node("Cast", inputs=[x], outputs=[f32_in], to=TensorProto.FLOAT))
            nodes.append(oh.make_node("Cos", inputs=[f32_in], outputs=[f32_out]))
            nodes.append(
                oh.make_node("Cast", inputs=[f32_out], outputs=[out], to=TensorProto.DOUBLE)
            )
        else:
            nodes.append(oh.make_node("Cos", inputs=[x], outputs=[out]))
    elif func == "square":
        nodes.append(oh.make_node("Mul", inputs=[x, x], outputs=[out]))
    elif func == "log1p":
        one, shifted = f"{prefix}__one", f"{prefix}__plus1"
        initializers.append(_make_init(one, 1.0, float_type))
        nodes.append(oh.make_node("Add", inputs=[x, one], outputs=[shifted]))
        nodes.append(oh.make_node("Log", inputs=[shifted], outputs=[out]))
    elif func in ("log2", "log10"):
        ln_base, ln_x = f"{prefix}__ln_base", f"{prefix}__ln"
        initializers.append(
            _make_init(ln_base, math.log(2.0 if func == "log2" else 10.0), float_type)
        )
        nodes.append(oh.make_node("Log", inputs=[x], outputs=[ln_x]))
        nodes.append(oh.make_node("Div", inputs=[ln_x, ln_base], outputs=[out]))
    elif func == "cbrt":
        # sign(x) * |x| ** (1/3): Pow of a negative base to a fractional exponent is NaN.
        third, abs_x, pow_x, sign_x = (
            f"{prefix}__third",
            f"{prefix}__abs",
            f"{prefix}__pow",
            f"{prefix}__sign",
        )
        initializers.append(_make_init(third, 1.0 / 3.0, float_type))
        nodes.append(oh.make_node("Abs", inputs=[x], outputs=[abs_x]))
        nodes.append(oh.make_node("Pow", inputs=[abs_x, third], outputs=[pow_x]))
        nodes.append(oh.make_node("Sign", inputs=[x], outputs=[sign_x]))
        nodes.append(oh.make_node("Mul", inputs=[sign_x, pow_x], outputs=[out]))
    else:  # pragma: no cover - guarded by the NamedFunction Literal
        raise OnnxNotSupportedError(f"FunctionTransformer: no ONNX mapping for func={func!r}.")


@to_onnx_nodes.register(FunctionTransformer)
def _ft_to_onnx(
    transformer: FunctionTransformer,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "raise",
) -> tuple[list, list]:
    """Named function per column: Abs/Exp/Log/Sqrt/... nodes on a float tensor."""
    _ft_check_supported(transformer)
    func = transformer.func
    assert isinstance(func, str)
    out_cols = {transformer._new_column_names.get(c, c) for c in transformer._subset}
    nodes = [
        oh.make_node("Identity", inputs=[v], outputs=[output_names[k]])
        for k, v in input_names.items()
        if k in output_names and k not in out_cols
    ]
    initializers: list[onnx.TensorProto] = []
    for col in transformer._subset:
        if col not in input_names:  # pragma: no cover
            continue
        out_col = transformer._new_column_names.get(col, col)
        out_name = output_names.get(out_col, out_col)
        prefix = f"{input_names[col]}__Function_{func}"
        x, float_type = _to_float(transformer, col, input_names[col], prefix, nodes)
        _emit_named_function(func, x, out_name, prefix, float_type, nodes, initializers)
    return nodes, initializers


# ── SplineFeatures ────────────────────────────────────────────────────────────


@get_output_onnx_type.register(SplineFeatures)
def _spline_output_onnx_type(transformer: SplineFeatures, col: str) -> int:
    for src, names in transformer._column_mapping.items():
        if col in names:
            return _compute_float_type(transformer, src)
    return get_input_onnx_type(transformer, col)


@to_onnx_nodes.register(SplineFeatures)
def _spline_to_onnx(
    transformer: SplineFeatures,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "raise",
) -> tuple[list, list]:
    """Piecewise polynomials: Horner per knot interval, selected by a Where chain on Less.

    ``extrapolation='error'`` cannot raise inside a graph and evaluates like ``'continue'``.
    """
    nodes = _passthrough(input_names, output_names)
    initializers: list[onnx.TensorProto] = []

    for col in transformer._subset:
        if col not in input_names:  # pragma: no cover
            continue
        p = f"{input_names[col]}__Spline"
        x, ft = _to_float(transformer, col, input_names[col], p, nodes)
        base, coef = transformer._knots[col], transformer._coef[col]
        n_intervals = len(base) - 1

        def const(name: str, value: float, ft: int = ft) -> str:
            initializers.append(_make_init(name, float(value), ft))
            return name

        def node(op: str, inputs: list[str], out: str) -> str:
            nodes.append(oh.make_node(op, inputs=inputs, outputs=[out]))
            return out

        knot = [const(f"{p}__k{j}", b) for j, b in enumerate(base)]
        if transformer.extrapolation == "periodic":
            # x <- b0 + (x - b0) - floor((x - b0) / period) * period  (floored modulo)
            period = const(f"{p}__period", base[-1] - base[0])
            shifted = node("Sub", [x, knot[0]], f"{p}__px")
            floor = node("Floor", [node("Div", [shifted, period], f"{p}__pdiv")], f"{p}__pfloor")
            offset = node("Mul", [floor, period], f"{p}__pmul")
            wrapped = node("Sub", [shifted, offset], f"{p}__pmod")
            x = node("Add", [wrapped, knot[0]], f"{p}__x")
        below = [node("Less", [x, knot[j]], f"{p}__lt{j}") for j in range(1, n_intervals)]
        local = [node("Sub", [x, knot[j]], f"{p}__u{j}") for j in range(n_intervals)]
        if col in transformer._extrapolation_values:
            lo_mask = node("Less", [x, knot[0]], f"{p}__lo")
            hi_mask = node("Greater", [x, knot[-1]], f"{p}__hi")
            hi_dist = node("Sub", [x, knot[-1]], f"{p}__uhi")

        for i, name in enumerate(transformer._column_mapping[col]):
            q = f"{p}{i}"
            pieces = []
            for j in range(n_intervals):
                c = coef[j, i]
                # Start from u * c_top so every piece is a full-length tensor (zero pieces too).
                top = const(f"{q}__c{j}_top", c[-1] if len(c) > 1 else 0.0)
                acc = node("Mul", [local[j], top], f"{q}__h{j}_top")
                for power in range(len(c) - 2, -1, -1):
                    acc = node(
                        "Add", [acc, const(f"{q}__c{j}_{power}", c[power])], f"{q}__h{j}_a{power}"
                    )
                    if power:
                        acc = node("Mul", [acc, local[j]], f"{q}__h{j}_m{power}")
                if len(c) == 1:
                    acc = node("Add", [acc, const(f"{q}__c{j}_0", c[0])], f"{q}__h{j}_a0")
                pieces.append(acc)
            out = output_names.get(name, name)
            has_ext = col in transformer._extrapolation_values
            result = pieces[-1]
            for j in range(n_intervals - 2, -1, -1):
                target = out if (j == 0 and not has_ext) else f"{q}__w{j}"
                result = node("Where", [below[j], pieces[j], result], target)
            if has_ext:
                lo, lo_s, hi, hi_s = transformer._extrapolation_values[col][:, i]
                lo_m = node("Mul", [local[0], const(f"{q}__los", lo_s)], f"{q}__lom")
                lo_v = node("Add", [lo_m, const(f"{q}__lo", lo)], f"{q}__lov")
                hi_m = node("Mul", [hi_dist, const(f"{q}__his", hi_s)], f"{q}__him")
                hi_v = node("Add", [hi_m, const(f"{q}__hi", hi)], f"{q}__hiv")
                result = node("Where", [hi_mask, hi_v, result], f"{q}__wh")
                result = node("Where", [lo_mask, lo_v, result], out)
            elif n_intervals == 1:
                node("Identity", [result], out)
    return nodes, initializers
