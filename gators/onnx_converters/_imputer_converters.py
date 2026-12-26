# SPDX-License-Identifier: Apache-2.0
"""ONNX converters for gators.imputers transformers.

Importing this module registers all supported converters.

Supported
---------
NumericImputer    : Where(IsNaN, fill_stat, input) for stored strategies;
                    Identity pass-through for batch-computed strategies.
BooleanImputer    : Where(IsNaN, float(bool_stat), input)
GroupByImputer    : LabelEncoder(group_col → group_stat) + Where(IsNaN(col), fill, col)
IterativeImputer  : initial-stats fill + sequential linear regression
                    Exact for max_iter=1; approximated (single pass) for max_iter>1.
StringImputer     : Where(Equal(input, ""), fill_const_str, input)
                    Convention: Polars null strings must be fed as "" (empty string).
KNNImputer        : brute-force nearest-neighbour search over the stored training rows.

``add_indicator=True`` adds one missing-value indicator per imputed column.
"""

from __future__ import annotations

import functools
from decimal import Decimal
from typing import Any

from ..imputers._indicator import indicator_columns
from ..imputers.boolean_imputer import BooleanImputer
from ..imputers.groupby_imputer import GroupByImputer
from ..imputers.iterative_imputer import IterativeImputer
from ..imputers.knn_imputer import _INT_DTYPES, KNNImputer
from ..imputers.numeric_imputer import NumericImputer
from ..imputers.string_imputer import StringImputer
from ._converters import (
    _onnx_type_to_numpy,
    get_input_onnx_type,
    get_output_onnx_type,
    to_onnx_nodes,
)
from ._exceptions import OnnxNotSupportedError
from ._feature_generation_converters import _missing_indicator_nodes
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


def _make_init(name: str, value: float, onnx_type: int) -> onnx.TensorProto:
    return onnx.numpy_helper.from_array(
        np.array([value], dtype=_onnx_type_to_numpy(onnx_type)), name=name
    )


def _with_indicators(converter: Any) -> Any:
    """Append the ``add_indicator=True`` columns to the graph an imputer converter builds."""

    @functools.wraps(converter)
    def wrapper(
        transformer: Any,
        input_names: dict[str, str],
        output_names: dict[str, str],
        errors: str = "raise",
    ) -> tuple[list, list]:
        indicators = indicator_columns(transformer)
        # An input column named like an indicator is still read (IterativeImputer may use it
        # as a feature), but the indicator overwrites it: its pass-through goes nowhere.
        kept = {
            col: f"{name}__overwritten" if col in indicators and col in input_names else name
            for col, name in output_names.items()
        }
        nodes, initializers = converter(transformer, input_names, kept, errors=errors)
        for indicator, col in indicators.items():
            if col in input_names and indicator in output_names:
                onnx_type = get_input_onnx_type(transformer, col)
                nodes += _missing_indicator_nodes(
                    input_names[col], output_names[indicator], onnx_type, TensorProto.FLOAT
                )
        return nodes, initializers

    return wrapper


def _imputer_output_type(transformer: Any, col: str) -> int:
    # Indicators are FLOAT whatever float_datatype is, like the ones of IsNull.
    if col in indicator_columns(transformer):
        return TensorProto.FLOAT
    # Imputing in place keeps the type of the graph, which is floating point for an integer column
    # that may hold nulls.
    if col in transformer._input_dtypes:
        return get_input_onnx_type(transformer, col)
    return get_output_onnx_type.dispatch(object)(transformer, col)


for _imputer in (NumericImputer, GroupByImputer, IterativeImputer, KNNImputer):
    get_output_onnx_type.register(_imputer, _imputer_output_type)


# Strategies that compute fill values from the batch at transform time — not storable as ONNX initializers.
_IMPUTER_UNFIXED_STRATEGIES = frozenset({"forward", "backward", "interpolate"})


# ── NumericImputer ────────────────────────────────────────────────────────────


@to_onnx_nodes.register(NumericImputer)
@_with_indicators
def _numeric_imputer_to_onnx_nodes(
    transformer: NumericImputer,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "raise",
) -> tuple[list, list]:
    """Supported strategies: 'constant', 'median', 'most_frequent', 'mean', 'min', 'max', 'zero', 'one'.

    Unsupported strategies ('forward', 'backward', 'interpolate') depend on batch ordering and cannot be
    frozen into a static ONNX graph.  errors='coerce' emits Identity nodes; errors='raise'
    raises.  Missing values replaced via: Where(IsNaN(input), fill_constant, input).
    """
    nodes: list[onnx.NodeProto] = []
    initializers: list[onnx.TensorProto] = []
    subset = set(transformer._subset or [])

    for col, in_name in input_names.items():
        if col not in subset and col in output_names:
            nodes.append(oh.make_node("Identity", inputs=[in_name], outputs=[output_names[col]]))

    if transformer.strategy in _IMPUTER_UNFIXED_STRATEGIES:
        if errors == "raise":
            raise OnnxNotSupportedError(
                f"NumericImputer strategy='{transformer.strategy}' computes fill values "
                f"from the input batch at transform time and stores nothing during fit(). "
                f"It cannot be frozen into a static ONNX graph. "
                f"Retrain with a strategy that stores statistics ('median', 'constant', "
                f"'most_frequent') or use errors='coerce' to emit Identity pass-through nodes."
            )
        for col in subset:
            if col in input_names and col in output_names:
                nodes.append(
                    oh.make_node("Identity", inputs=[input_names[col]], outputs=[output_names[col]])
                )
        return nodes, initializers

    if transformer.strategy == "zero":
        col_fills = {col: 0.0 for col in subset if col in input_names}
    elif transformer.strategy == "one":
        col_fills = {col: 1.0 for col in subset if col in input_names}
    else:
        # constant / median / most_frequent: use _statistics (authoritative fitted values).
        # Temporal statistics (dates, datetimes) are not numbers: those columns are INT64
        # in ONNX and pass through unchanged below, like integer columns.
        col_fills = {
            col: float(stat)
            for col, stat in transformer._statistics.items()
            if col in input_names and isinstance(stat, (int, float, Decimal))
        }

    fitted_dtypes = transformer.__dict__.get("_onnx_orig_input_dtypes") or transformer._input_dtypes
    for col, fill_val in col_fills.items():
        if col in fitted_dtypes and fitted_dtypes[col].is_integer():
            fill_val = float(round(fill_val))  # transform() keeps integer columns integer
        in_name = input_names[col]
        if transformer.inplace:
            out_name = output_names.get(col, col)
        else:
            actual_out = transformer._column_mapping.get(col, [col])[0]
            if not transformer.drop_columns and col in output_names:
                nodes.append(
                    oh.make_node("Identity", inputs=[in_name], outputs=[output_names[col]])
                )
            out_name = output_names.get(actual_out, actual_out)

        # ONNX IsNaN only accepts float tensor types; integer columns (e.g. Int64) carry no
        # null representation once exported, so imputation on them is a no-op pass-through.
        if get_input_onnx_type(transformer, col) not in (TensorProto.FLOAT, TensorProto.DOUBLE):
            nodes.append(oh.make_node("Identity", inputs=[in_name], outputs=[out_name]))
            continue

        prefix = f"{in_name}__NumericImputer"
        isnan_out = f"{prefix}__isnan"
        fill_init = f"{prefix}__fill"
        initializers.append(_make_init(fill_init, fill_val, get_input_onnx_type(transformer, col)))
        nodes.append(oh.make_node("IsNaN", inputs=[in_name], outputs=[isnan_out]))
        nodes.append(
            oh.make_node("Where", inputs=[isnan_out, fill_init, in_name], outputs=[out_name])
        )

    # Subset columns with no numeric statistic (temporal columns) pass through unchanged
    for col in subset:
        if col in col_fills or col not in input_names:
            continue
        in_name = input_names[col]
        if transformer.inplace or col not in transformer._column_mapping:
            if col in output_names:
                nodes.append(
                    oh.make_node("Identity", inputs=[in_name], outputs=[output_names[col]])
                )
            continue
        actual_out = transformer._column_mapping[col][0]
        if not transformer.drop_columns and col in output_names:
            nodes.append(oh.make_node("Identity", inputs=[in_name], outputs=[output_names[col]]))
        nodes.append(
            oh.make_node(
                "Identity", inputs=[in_name], outputs=[output_names.get(actual_out, actual_out)]
            )
        )

    return nodes, initializers


# ── BooleanImputer ────────────────────────────────────────────────────────────


# Boolean columns use float encoding (False=0.0, True=1.0, null=NaN) so IsNaN works.
@get_input_onnx_type.register(BooleanImputer)
def _boolean_imputer_input_type(transformer: BooleanImputer, col: str) -> int:
    return TensorProto.FLOAT


@get_output_onnx_type.register(BooleanImputer)
def _boolean_imputer_output_type(transformer: BooleanImputer, col: str) -> int:
    # Not using _output_dtypes here: ONNX represents booleans as FLOAT (0.0/1.0/NaN)
    # so IsNaN works, while _output_dtypes declares Boolean (true Polars dtype).
    return TensorProto.FLOAT


@to_onnx_nodes.register(BooleanImputer)
@_with_indicators
def _boolean_imputer_to_onnx_nodes(
    transformer: BooleanImputer,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "raise",
) -> tuple[list, list]:
    """ONNX converter for BooleanImputer.

    Boolean columns are expected as float32 tensors (False=0.0, True=1.0, null=NaN).
    Missing values are replaced via:  Where(IsNaN(input), fill_float, input)
    where fill_float = 1.0 for True and 0.0 for False.
    """
    nodes: list[onnx.NodeProto] = []
    initializers: list[onnx.TensorProto] = []
    subset = set(transformer._subset or [])

    for col, in_name in input_names.items():
        if col not in subset:
            nodes.append(oh.make_node("Identity", inputs=[in_name], outputs=[output_names[col]]))

    for col in transformer._statistics:
        if col not in input_names:  # pragma: no cover
            continue

        fill_val = 1.0 if transformer._statistics[col] else 0.0
        in_name = input_names[col]
        out_name = output_names[col]
        prefix = f"{in_name}__BoolImputer"
        isnan_out = f"{prefix}__isnan"
        fill_init = f"{prefix}__fill"

        initializers.append(_make_init(fill_init, fill_val, get_input_onnx_type(transformer, col)))
        nodes.append(oh.make_node("IsNaN", inputs=[in_name], outputs=[isnan_out]))
        nodes.append(
            oh.make_node("Where", inputs=[isnan_out, fill_init, in_name], outputs=[out_name])
        )

    return nodes, initializers


# ── IterativeImputer ──────────────────────────────────────────────────────────


@to_onnx_nodes.register(IterativeImputer)
@_with_indicators
def _iterative_imputer_to_onnx_nodes(
    transformer: IterativeImputer,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "raise",
) -> tuple[list, list]:
    """ONNX converter for IterativeImputer.

    Implements one pass of MICE (Multivariate Imputation by Chained Equations):

    Phase 1 — initial fill:
        For every feature column:
            filled_col = Where(IsNaN(col), mean_stat, col)

    Phase 2 — sequential linear regression in _imputation_order:
        For each imputable column col (in fit-determined order):
            pred = intercept + sum(coef_k * current[other_k] for k != j)
            col_out = Where(IsNaN(col_original), pred, col_original)
            current[col] is then updated to col_out so later columns
            benefit from the already-imputed values, matching the in-place
            NumPy mutation in Polars transform().

    Accuracy notes:
        - max_iter=1 : exactly matches the Polars transform.
        - max_iter>1 : the exported graph performs only one regression pass
          (equivalent to max_iter=1), which is an approximation.
          With errors='raise', max_iter>1 raises OnnxNotSupportedError.
    """
    if transformer.max_iter > 1:
        if errors == "raise":
            raise OnnxNotSupportedError(
                f"IterativeImputer(max_iter={transformer.max_iter}): the ONNX graph "
                f"can represent only a single regression pass (max_iter=1). "
                f"Use errors='coerce' to export a single-pass approximation, "
                f"or refit with max_iter=1 for an exact export."
            )

    nodes: list[onnx.NodeProto] = []
    initializers: list[onnx.TensorProto] = []

    feature_cols = transformer._feature_cols
    feat_col_idx = transformer._feat_col_idx
    statistics = transformer._statistics
    subset = set(transformer._subset or [])

    # Non-feature columns pass through unchanged
    for col, in_name in input_names.items():
        if col not in feat_col_idx:  # pragma: no cover
            nodes.append(oh.make_node("Identity", inputs=[in_name], outputs=[output_names[col]]))

    # Phase 1: initial fill for all feature columns (mean/median from training)
    # current_name tracks the most recent tensor name for each feature column
    current_name: dict[str, str] = {}
    for col in feature_cols:
        if col not in input_names:  # pragma: no cover
            current_name[col] = col  # fallback; column not in graph
            continue
        in_name = input_names[col]

        # ONNX IsNaN only accepts float tensor types; integer columns (e.g. Int64) carry no
        # null representation once exported, so the initial fill is a no-op pass-through.
        if get_input_onnx_type(transformer, col) not in (TensorProto.FLOAT, TensorProto.DOUBLE):
            current_name[col] = in_name
            continue

        p = f"{in_name}__IterImputer"
        stat_init = f"{p}__stat"
        isnan_out = f"{p}__isnan"
        filled_name = f"{p}__filled"

        initializers.append(
            _make_init(
                stat_init, float(statistics.get(col, 0.0)), get_input_onnx_type(transformer, col)
            )
        )
        nodes.append(oh.make_node("IsNaN", inputs=[in_name], outputs=[isnan_out]))
        nodes.append(
            oh.make_node("Where", inputs=[isnan_out, stat_init, in_name], outputs=[filled_name])
        )
        current_name[col] = filled_name

    # Phase 2: sequential linear regression in imputation order
    for col in transformer._imputation_order or []:
        if col not in input_names or col not in transformer._coefs:  # pragma: no cover
            continue
        j = feat_col_idx[col]
        coefs = transformer._coefs[col]
        # indices of the other feature columns used as predictors
        feat_idx = [k for k in range(len(feature_cols)) if k != j]
        in_name = input_names[col]

        # ONNX IsNaN only accepts float tensor types; integer columns (e.g. Int64) carry no
        # null representation once exported, so regression-based imputation is skipped.
        if get_input_onnx_type(transformer, col) not in (TensorProto.FLOAT, TensorProto.DOUBLE):
            current_name[col] = in_name
            continue

        p = f"{in_name}__IterImputer__reg"
        isnan_reg = f"{p}__isnan"

        # IsNaN on the original input (determines where to apply imputation)
        nodes.append(oh.make_node("IsNaN", inputs=[in_name], outputs=[isnan_reg]))

        if feat_idx and len(coefs) > 1:
            # Build linear prediction: intercept + sum(coef_k * current[other_col])
            intercept_init = f"{p}__intercept"
            initializers.append(
                _make_init(intercept_init, float(coefs[0]), get_input_onnx_type(transformer, col))
            )

            term_names: list[str] = []
            for term_pos, fi in enumerate(feat_idx):
                other_col = feature_cols[fi]
                if other_col not in current_name:  # pragma: no cover
                    continue
                other_name = current_name[other_col]
                target_type = get_input_onnx_type(transformer, col)
                # Predictor columns may be integer-typed (e.g. Int64); Mul requires both
                # operands to share a type, so cast to the regressed column's float type.
                if get_input_onnx_type(transformer, other_col) != target_type:
                    cast_name = f"{p}__predcast{term_pos}"
                    nodes.append(
                        oh.make_node(
                            "Cast", inputs=[other_name], outputs=[cast_name], to=target_type
                        )
                    )
                    other_name = cast_name
                coef_val = float(coefs[term_pos + 1])  # coefs[0] is intercept
                coef_init = f"{p}__coef{term_pos}"
                term_out = f"{p}__term{term_pos}"
                initializers.append(_make_init(coef_init, coef_val, target_type))
                nodes.append(
                    oh.make_node("Mul", inputs=[other_name, coef_init], outputs=[term_out])
                )
                term_names.append(term_out)

            # Sum all terms
            running = term_names[0] if term_names else intercept_init
            for i, term in enumerate(term_names[1:]):
                new_sum = f"{p}__sum{i}"
                nodes.append(oh.make_node("Add", inputs=[running, term], outputs=[new_sum]))
                running = new_sum

            # Add intercept
            pred_name = f"{p}__pred"
            nodes.append(oh.make_node("Add", inputs=[running, intercept_init], outputs=[pred_name]))
        else:
            # Fallback: constant prediction (only intercept stored)
            pred_name = f"{p}__pred"
            intercept_init = f"{p}__intercept"
            initializers.append(
                _make_init(intercept_init, float(coefs[0]), get_input_onnx_type(transformer, col))
            )
            # Need pred to be a tensor of shape [N]; broadcast [1] via Where
            nodes.append(oh.make_node("Identity", inputs=[intercept_init], outputs=[pred_name]))

        # Where(original_isnan, prediction, original_input)
        imputed_name = f"{p}__imputed"
        out_name = output_names.get(col, col)
        nodes.append(
            oh.make_node("Where", inputs=[isnan_reg, pred_name, in_name], outputs=[imputed_name])
        )
        # Update current tensor for this column (later imputations in the same
        # pass will use the already-imputed value, matching Polars' in-place update)
        current_name[col] = imputed_name

    # Phase 3: emit final output nodes for all feature columns
    fitted_dtypes = transformer.__dict__.get("_onnx_orig_input_dtypes") or transformer._input_dtypes
    for col in feature_cols:
        if col not in input_names:  # pragma: no cover
            continue
        out_name = output_names.get(col, col)
        if col in subset:
            # Column was imputed (or initial-filled); use the current tensor
            final_tensor = current_name.get(col, input_names[col])
            if final_tensor != input_names[col] and fitted_dtypes[col].is_integer():
                # transform() keeps integer columns integer
                nodes.append(oh.make_node("Round", inputs=[final_tensor], outputs=[out_name]))
            # Avoid emitting an Identity to itself
            elif final_tensor != out_name:
                nodes.append(oh.make_node("Identity", inputs=[final_tensor], outputs=[out_name]))
        else:
            # Column not in subset: write original value through
            nodes.append(oh.make_node("Identity", inputs=[input_names[col]], outputs=[out_name]))

    return nodes, initializers


# ── StringImputer ─────────────────────────────────────────────────────────────


@get_input_onnx_type.register(StringImputer)
def _string_imputer_input_type(transformer: StringImputer, col: str) -> int:
    return TensorProto.STRING if col in (transformer._subset or []) else TensorProto.FLOAT


@get_output_onnx_type.register(StringImputer)
def _string_imputer_output_type(transformer: StringImputer, col: str) -> int:
    # Imputed columns are strings in ONNX even when the Polars dtype is Categorical or Enum.
    imputed = set(transformer._subset or [])
    imputed.update(name for names in transformer._column_mapping.values() for name in names)
    # Every declared output (``_output_dtypes``) is an imputed column, so the rest are FLOAT.
    return TensorProto.STRING if col in imputed else TensorProto.FLOAT


@to_onnx_nodes.register(StringImputer)
@_with_indicators
def _string_imputer_to_onnx_nodes(
    transformer: StringImputer,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "raise",
) -> tuple[list, list]:
    """Replace empty strings (null sentinel) with the fitted fill value.

    Convention: Polars null strings must be passed as \"\" (empty string) at the
    ONNX boundary.  Implementation:
        mask_i64 = LabelEncoder(input, keys=[\"\"], values=[1], default=0)
        mask     = Cast(mask_i64, to=BOOL)
        output   = Where(mask, fill_const, input)
    """
    nodes: list[onnx.NodeProto] = []
    initializers: list[onnx.TensorProto] = []
    subset = set(transformer._subset or [])

    for col, in_name in input_names.items():
        if col not in subset and col in output_names:
            nodes.append(oh.make_node("Identity", inputs=[in_name], outputs=[output_names[col]]))

    for col, fill_val in transformer._statistics.items():
        if col not in input_names:  # pragma: no cover
            continue
        in_name = input_names[col]
        if transformer.inplace:
            out_name = output_names.get(col, col)
        else:
            actual_out = transformer._column_mapping.get(col, [col])[0]
            if not transformer.drop_columns and col in output_names:
                nodes.append(
                    oh.make_node("Identity", inputs=[in_name], outputs=[output_names[col]])
                )
            out_name = output_names.get(actual_out, actual_out)
        prefix = f"{in_name}__StringImputer"
        fill_init = f"{prefix}__fill"
        mask_i64 = f"{prefix}__mask_i64"
        mask_bool = f"{prefix}__mask_bool"

        # onnx's make_tensor stub types vals as int|float only; STRING tensors accept bytes at runtime.
        initializers.append(oh.make_tensor(fill_init, TensorProto.STRING, [1], [fill_val.encode()]))  # type: ignore[list-item]
        # onnxruntime does not support Equal on string tensors; use LabelEncoder to build the mask
        nodes.append(
            oh.make_node(
                "LabelEncoder",
                domain="ai.onnx.ml",
                inputs=[in_name],
                outputs=[mask_i64],
                keys_strings=[""],
                values_int64s=[1],
                default_int64=0,
            )
        )
        nodes.append(
            oh.make_node("Cast", inputs=[mask_i64], outputs=[mask_bool], to=TensorProto.BOOL)
        )
        nodes.append(
            oh.make_node("Where", inputs=[mask_bool, fill_init, in_name], outputs=[out_name])
        )

    return nodes, initializers


# ── GroupByImputer ────────────────────────────────────────────────────────────


@get_input_onnx_type.register(GroupByImputer)
def _groupby_imputer_input_type(transformer: GroupByImputer, col: str) -> int:
    if col == transformer.group_by_column:
        return TensorProto.STRING
    from ._converters import _POLARS_TO_ONNX

    dtype = getattr(transformer, "_input_dtypes", {}).get(col)
    return _POLARS_TO_ONNX.get(dtype, TensorProto.FLOAT)


@to_onnx_nodes.register(GroupByImputer)
@_with_indicators
def _groupby_imputer_to_onnx_nodes(
    transformer: GroupByImputer,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "raise",
) -> tuple[list, list]:
    """Group-stat lookup via LabelEncoder then Where(IsNaN(col), group_fill, col).

    For each numeric column, a LabelEncoder maps the group_by_column (STRING) to
    the pre-computed group statistic (FLOAT).  Unknown groups map to NaN so that
    null values whose group was not seen during fit remain null after imputation,
    matching the Polars left-join behaviour.
    """
    nodes: list[onnx.NodeProto] = []
    initializers: list[onnx.TensorProto] = []
    subset = set(transformer._subset or [])
    group_col = transformer.group_by_column
    group_in = input_names.get(group_col, group_col)

    for col, in_name in input_names.items():
        if col not in subset and col != group_col and col in output_names:
            nodes.append(oh.make_node("Identity", inputs=[in_name], outputs=[output_names[col]]))

    # group_by_column always passes through unchanged
    if group_col in input_names and group_col in output_names:
        nodes.append(oh.make_node("Identity", inputs=[group_in], outputs=[output_names[group_col]]))

    for col in transformer._subset or []:
        if col not in input_names:  # pragma: no cover
            continue
        in_name = input_names[col]
        stats = transformer._statistics.get(col, {})
        onnx_type = get_input_onnx_type(transformer, col)

        if transformer.inplace:
            out_name = output_names.get(col, col)
        else:
            actual_out = transformer._column_mapping.get(col, [col])[0]
            if not transformer.drop_columns and col in output_names:
                nodes.append(
                    oh.make_node("Identity", inputs=[in_name], outputs=[output_names[col]])
                )
            out_name = output_names.get(actual_out, actual_out)

        # ONNX IsNaN only accepts float tensor types; integer columns (e.g. Int64) carry no
        # null representation once exported, so imputation on them is a no-op pass-through.
        if onnx_type not in (TensorProto.FLOAT, TensorProto.DOUBLE):
            nodes.append(oh.make_node("Identity", inputs=[in_name], outputs=[out_name]))
            continue

        p = f"{in_name}__GroupByImputer"
        fill_f32_name = f"{p}__fill_f32"
        fill_name = f"{p}__fill"
        isnan_name = f"{p}__isnan"

        # LabelEncoder: group string → fill float (always float32); cast to col type if needed
        nodes.append(
            oh.make_node(
                "LabelEncoder",
                domain="ai.onnx.ml",
                inputs=[group_in],
                outputs=[fill_f32_name],
                keys_strings=[str(k) for k in stats],
                values_floats=[float(v) if v is not None else float("nan") for v in stats.values()],
                default_float=float("nan"),
            )
        )
        if onnx_type != TensorProto.FLOAT:
            nodes.append(
                oh.make_node("Cast", inputs=[fill_f32_name], outputs=[fill_name], to=onnx_type)
            )
        else:
            fill_name = fill_f32_name
        nodes.append(oh.make_node("IsNaN", inputs=[in_name], outputs=[isnan_name]))
        nodes.append(
            oh.make_node("Where", inputs=[isnan_name, fill_name, in_name], outputs=[out_name])
        )

    return nodes, initializers


# ── KNNImputer (ROADMAP G1) ───────────────────────────────────────────────────
# Supersedes the "Not supported" note in the module docstring.


@to_onnx_nodes.register(KNNImputer)
@_with_indicators
def _knn_imputer_to_onnx_nodes(
    transformer: KNNImputer,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "raise",
) -> tuple[list, list]:
    """Brute-force nearest-neighbour search against the stored training pool.

    For each row, with the feature columns that are not NaN in that row:

        dist[i, j] = sqrt(sum_f (x[i, f] - pool[j, f])^2 / n_available[i])
        idx        = TopK(dist, k=min(n_neighbors, n_pool), smallest, sorted)
        estimate   = mean(pool[idx, col])                      ('uniform')
                   = sum(w * pool[idx, col]) / sum(w),
                     w = 1 / (dist + 1e-10)                    ('distance')
        col_out    = Where(IsNaN(col), estimate, col)

    Only the rows with a value to fill are searched. A row with no available feature
    (or an empty pool) gets the fitted median. Integer-typed source columns are rounded,
    as in ``transform``. Ties in distance keep the earlier pool row, matching the ordinal
    ranking of ``transform``.

    Accuracy note: ``transform`` groups rows by their missing pattern in the
    subset columns and uses the feature columns that are non-null in the whole
    group; this graph decides per row. The two agree whenever the feature
    columns have no nulls, or every row of a group misses the same features.
    Integer inputs carry no null once exported, so they pass through unchanged.
    """
    nodes: list[onnx.NodeProto] = []
    initializers: list[onnx.TensorProto] = []
    subset = list(transformer._subset or [])
    subset_set = set(subset)

    for col, in_name in input_names.items():
        if col not in subset_set and col in output_names:
            nodes.append(oh.make_node("Identity", inputs=[in_name], outputs=[output_names[col]]))

    float_types = (TensorProto.FLOAT, TensorProto.DOUBLE)
    fill_cols = [
        c for c in subset if c in input_names and get_input_onnx_type(transformer, c) in float_types
    ]
    for col in subset:
        if col in input_names and col not in fill_cols:
            nodes.append(
                oh.make_node(
                    "Identity", inputs=[input_names[col]], outputs=[output_names.get(col, col)]
                )
            )
    if not fill_cols:
        return nodes, initializers

    # Shared tensors are named after the first filled input so that two KNNImputer
    # steps in one pipeline do not collide.
    p = f"{input_names[fill_cols[0]]}__KNNImputer"
    pool = transformer._train_df_
    features = [c for c in transformer._feature_cols_ if c in input_names]
    n_pool = len(pool)
    use_knn = bool(features) and n_pool > 0

    def _const(name: str, value: Any, dtype: Any = np.float64) -> str:
        initializers.append(onnx.numpy_helper.from_array(np.asarray(value, dtype=dtype), name=name))
        return name

    one_axis = _const(f"{p}__axis1", [1], np.int64)
    zero = _const(f"{p}__zero", 0.0)

    if use_knn:
        # The M rows with a NaN in a filled column
        need = ""
        for c in fill_cols:
            mask = f"{input_names[c]}{p}__need"
            nodes.append(oh.make_node("IsNaN", [input_names[c]], [mask]))
            if need:
                nodes.append(oh.make_node("Or", [need, mask], [f"{mask}_any"]))
                mask = f"{mask}_any"
            need = mask
        nodes += [
            oh.make_node("NonZero", [need], [f"{p}__rows2d"]),  # [1, M]
            oh.make_node(
                "Squeeze", [f"{p}__rows2d", _const(f"{p}__axis0", [0], np.int64)], [f"{p}__rows"]
            ),
        ]
        # Feature matrix [M, f] (double), NaN mask, and NaN-zeroed copy
        unsq = []
        for c in features:
            cast = f"{input_names[c]}{p}__f64"
            nodes.append(
                oh.make_node("Gather", [input_names[c], f"{p}__rows"], [f"{cast}__raw"], axis=0)
            )
            nodes.append(oh.make_node("Cast", [f"{cast}__raw"], [cast], to=TensorProto.DOUBLE))
            nodes.append(oh.make_node("Unsqueeze", [cast, one_axis], [f"{cast}__2d"]))
            unsq.append(f"{cast}__2d")
        pool_array = pool.select(features).to_numpy().astype(np.float64)
        pool_feats = _const(f"{p}__pool_features", pool_array)
        axis2 = _const(f"{p}__axis2", [2], np.int64)
        k = min(transformer.n_neighbors, n_pool)
        k_init = _const(f"{p}__k", [k], np.int64)
        one = _const(f"{p}__one", 1.0)
        extra_row = _const(f"{p}__extra_row", [0, 0, 1, 0], np.int64)
        first = _const(f"{p}__first", [0], np.int64)
        last = _const(f"{p}__last", [-1], np.int64)
        nodes += [
            oh.make_node("Concat", unsq, [f"{p}__X"], axis=1),
            oh.make_node("IsNaN", [f"{p}__X"], [f"{p}__nan"]),
            oh.make_node("Where", [f"{p}__nan", zero, f"{p}__X"], [f"{p}__Xz"]),
            oh.make_node("Unsqueeze", [f"{p}__Xz", one_axis], [f"{p}__X3"]),  # [M, 1, f]
            oh.make_node("Sub", [f"{p}__X3", pool_feats], [f"{p}__diff"]),  # [M, n_pool, f]
            oh.make_node("Mul", [f"{p}__diff", f"{p}__diff"], [f"{p}__sq"]),
            oh.make_node("Not", [f"{p}__nan"], [f"{p}__avail"]),
            oh.make_node("Cast", [f"{p}__avail"], [f"{p}__avail_f"], to=TensorProto.DOUBLE),
        ]
        if np.isfinite(pool_array).all():  # a product is far faster than Where here
            nodes += [
                oh.make_node("Unsqueeze", [f"{p}__avail_f", one_axis], [f"{p}__avail3"]),
                oh.make_node("Mul", [f"{p}__sq", f"{p}__avail3"], [f"{p}__sq_masked"]),
            ]
        else:
            nodes += [
                oh.make_node("Unsqueeze", [f"{p}__nan", one_axis], [f"{p}__nan3"]),
                oh.make_node("Where", [f"{p}__nan3", zero, f"{p}__sq"], [f"{p}__sq_masked"]),
            ]
        nodes += [
            oh.make_node("ReduceSum", [f"{p}__sq_masked", axis2], [f"{p}__ssum"], keepdims=0),
            oh.make_node("ReduceSum", [f"{p}__avail_f", one_axis], [f"{p}__n_avail"], keepdims=1),
            oh.make_node("Max", [f"{p}__n_avail", one], [f"{p}__denom"]),
            oh.make_node("Div", [f"{p}__ssum", f"{p}__denom"], [f"{p}__msq"]),
            oh.make_node("Sqrt", [f"{p}__msq"], [f"{p}__dist"]),
            # TopK on zero rows crashes ONNX Runtime 1.23 on x86, so it gets one extra row.
            oh.make_node("Pad", [f"{p}__dist", extra_row], [f"{p}__dist_pad"]),
            oh.make_node(
                "TopK",
                [f"{p}__dist_pad", k_init],
                [f"{p}__nn_dist_pad", f"{p}__nn_idx_pad"],
                axis=1,
                largest=0,
                sorted=1,
            ),
            *(
                oh.make_node("Slice", [f"{p}__{name}_pad", first, last], [f"{p}__{name}"])
                for name in ("nn_dist", "nn_idx")
            ),
            oh.make_node("ReduceSum", [f"{p}__avail_f", one_axis], [f"{p}__n_avail1d"], keepdims=0),
            oh.make_node("Equal", [f"{p}__n_avail1d", zero], [f"{p}__no_feature"]),
        ]
        if transformer.weights == "distance":
            eps = _const(f"{p}__eps", 1e-10)
            nodes += [
                oh.make_node("Add", [f"{p}__nn_dist", eps], [f"{p}__nn_dist_eps"]),
                oh.make_node("Div", [one, f"{p}__nn_dist_eps"], [f"{p}__w"]),
                oh.make_node("ReduceSum", [f"{p}__w", one_axis], [f"{p}__wsum"], keepdims=0),
            ]
        else:
            _const(f"{p}__k_f", float(k))

    for col in fill_cols:
        in_name = input_names[col]
        out_name = output_names.get(col, col)
        c = f"{in_name}__KNNImputer"
        in_type = get_input_onnx_type(transformer, col)
        median = _const(f"{c}__median", float(transformer._global_stats_[col]))
        nodes.append(oh.make_node("Cast", [in_name], [f"{c}__f64"], to=TensorProto.DOUBLE))
        if use_knn:
            pool_col = _const(f"{c}__pool", pool[col].to_numpy().astype(np.float64))
            nodes.append(oh.make_node("Gather", [pool_col, f"{p}__nn_idx"], [f"{c}__nn"]))
            if transformer.weights == "distance":
                nodes += [
                    oh.make_node("Mul", [f"{c}__nn", f"{p}__w"], [f"{c}__wv"]),
                    oh.make_node("ReduceSum", [f"{c}__wv", one_axis], [f"{c}__wvsum"], keepdims=0),
                    oh.make_node("Div", [f"{c}__wvsum", f"{p}__wsum"], [f"{c}__est_raw"]),
                ]
            else:
                # ReduceSum / k rather than ReduceMean: ReduceMean's axes moved from attribute
                # to input at opset 18, and the export may run at opset 17 or 20.
                nodes += [
                    oh.make_node("ReduceSum", [f"{c}__nn", one_axis], [f"{c}__vsum"], keepdims=0),
                    oh.make_node("Div", [f"{c}__vsum", f"{p}__k_f"], [f"{c}__est_raw"]),
                ]
            est = f"{c}__est_raw"
            if transformer._orig_dtypes_.get(col) in _INT_DTYPES:
                nodes.append(oh.make_node("Round", [est], [f"{c}__est_round"]))
                est = f"{c}__est_round"
            nodes.append(
                oh.make_node("Where", [f"{p}__no_feature", median, est], [f"{c}__est_rows"])
            )
            nodes.append(
                oh.make_node(
                    "ScatterElements",
                    [f"{c}__f64", f"{p}__rows", f"{c}__est_rows"],
                    [f"{c}__est"],
                    axis=0,
                )
            )
            fill = f"{c}__est"
        else:
            fill = median
        nodes += [
            oh.make_node("IsNaN", [f"{c}__f64"], [f"{c}__isnan"]),
            oh.make_node("Where", [f"{c}__isnan", fill, f"{c}__f64"], [f"{c}__filled"]),
            oh.make_node("Cast", [f"{c}__filled"], [out_name], to=in_type),
        ]
    return nodes, initializers
