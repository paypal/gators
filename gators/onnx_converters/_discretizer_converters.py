# SPDX-License-Identifier: Apache-2.0
"""ONNX converters for gators.discretizers transformers.

Importing this module registers all supported converters.

Supported (registered on _BaseDiscretizer)
------------------------------------------
CustomDiscretizer, EqualLengthDiscretizer, EqualSizeDiscretizer,
GeometricDiscretizer, QuantileDiscretizer

All share the same fitted attribute: _bins: dict[str, list[float]]
containing the interior break-points per column.

ONNX implementation
-------------------
Bin assignment via counting how many break-points each value exceeds:

    bin_idx = sum( Greater(X, edge_i) for edge_i in _bins[col] )

This yields 0 for values below all edges, increasing to len(edges) for
values above all edges.

as_numerics=True  → float bin indices (0.0, 1.0, …)
as_numerics=False → string bin labels via ai.onnx.ml.LabelEncoder
                    (INT64 index → label string from _labels[col])
"""

from __future__ import annotations

import math

import polars as pl

from ..discretizers._base_discretizer import _BaseDiscretizer
from ._converters import (
    _POLARS_TO_ONNX,
    _onnx_type_to_numpy,
    get_input_onnx_type,
    get_output_onnx_type,
    to_onnx_nodes,
)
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


# Up to this many edges, adding the comparisons one by one is about twice as fast as
# reducing an [E, N] mask on large batches. Above, its node count slows down single rows.
_MAX_EDGES_FOR_ADDS = 10

# ── ONNX nodes ────────────────────────────────────────────────────────────────


@get_output_onnx_type.register(_BaseDiscretizer)
def _discretizer_output_onnx_type(transformer: _BaseDiscretizer, col: str) -> int:
    # Not using _output_dtypes for the numeric case: _output_dtypes declares a fixed
    # Float64, but the ONNX node casts the bin index to match the INPUT column's
    # precision (FLOAT/DOUBLE) to keep the graph's float_datatype consistent.
    subset = set(transformer._subset or [])
    col_map = transformer._column_mapping or {}
    output_cols = {name for names in col_map.values() for name in names}
    # inplace: targeted columns are the subset itself (column_mapping may be empty)
    is_discretized = (transformer.inplace and col in subset) or col in output_cols
    if not getattr(transformer, "as_numerics", True) and is_discretized:
        return TensorProto.STRING
    dtypes = getattr(transformer, "_input_dtypes", {})
    dtype = dtypes.get(col)
    # _POLARS_TO_ONNX has no String entry (discretizers never emit String themselves),
    # so pass-through String columns must be special-cased or they'd silently fall
    # through to the FLOAT default.
    if dtype in (pl.String, pl.Utf8):
        return TensorProto.STRING
    return _POLARS_TO_ONNX.get(dtype, TensorProto.FLOAT)


@to_onnx_nodes.register(_BaseDiscretizer)
def _base_discretizer_to_onnx_nodes(
    transformer: _BaseDiscretizer,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "raise",
) -> tuple[list, list]:
    """Bin assignment: the number of edges below each value.

    Up to ``_MAX_EDGES_FOR_ADDS`` edges, one int32 ``Add`` per edge sums the comparisons.
    Above, bin_idx = ReduceSum(Greater(X[None, :], edges[:, None]), axis=0): the count runs
    in int64 over an [E, N] mask (edges outermost), so the reduction adds whole rows
    instead of striding over a short inner axis.

    as_numerics=True  → float bin indices (0.0, 1.0, 2.0, …)
    as_numerics=False → string bin labels via ai.onnx.ml.LabelEncoder
    """
    as_numerics = getattr(transformer, "as_numerics", True)
    nodes: list[onnx.NodeProto] = []
    initializers: list[onnx.TensorProto] = []

    targeted = set(transformer._bins)

    # Passthrough columns
    for col, in_name in input_names.items():
        if col not in targeted and col in output_names:
            nodes.append(oh.make_node("Identity", inputs=[in_name], outputs=[output_names[col]]))

    for col, edges in transformer._bins.items():
        if col not in input_names:  # pragma: no cover
            continue
        in_name = input_names[col]
        out_col = col if transformer.inplace else transformer._column_mapping.get(col, [col])[0]
        out_name = output_names.get(out_col, out_col)
        # inplace=False, drop_columns=False: original column also passes through
        if not transformer.inplace and not transformer.drop_columns and col in output_names:
            nodes.append(oh.make_node("Identity", inputs=[in_name], outputs=[output_names[col]]))
        p = f"{in_name}__Disc"
        in_type = get_input_onnx_type(transformer, col)
        in_dtype = _onnx_type_to_numpy(in_type)
        if np.issubdtype(in_dtype, np.integer):
            # x > e and x > floor(e) agree on integers; a plain cast would turn -2.5 into -2.
            edges = [math.floor(edge) for edge in edges]
        # String labels are looked up from an int64 bin index; numerics get the input type.
        idx_out = out_name if as_numerics else f"{p}__intidx"

        if not edges:
            zero_init = f"{p}__zero"
            zero_mul = f"{p}__zmul"
            float_out = out_name if as_numerics else f"{p}__floatidx"
            initializers.append(
                onnx.numpy_helper.from_array(np.array([0.0], dtype=in_dtype), name=zero_init)
            )
            nodes.append(oh.make_node("Mul", inputs=[in_name, zero_init], outputs=[zero_mul]))
            nodes.append(oh.make_node("Add", inputs=[zero_mul, zero_init], outputs=[float_out]))
            if not as_numerics:
                nodes.append(
                    oh.make_node(
                        "Cast", inputs=[float_out], outputs=[idx_out], to=TensorProto.INT64
                    )
                )
        elif len(edges) == 1:
            edge_init = f"{p}__e0"
            initializers.append(
                onnx.numpy_helper.from_array(np.array([edges[0]], dtype=in_dtype), name=edge_init)
            )
            nodes.append(oh.make_node("Greater", inputs=[in_name, edge_init], outputs=[f"{p}__gt"]))
            nodes.append(
                oh.make_node(
                    "Cast",
                    inputs=[f"{p}__gt"],
                    outputs=[idx_out],
                    to=in_type if as_numerics else TensorProto.INT64,
                )
            )
        elif len(edges) <= _MAX_EDGES_FOR_ADDS:
            total = ""
            for i, edge in enumerate(edges):
                edge_init, above, one = f"{p}__e{i}", f"{p}__gt{i}", f"{p}__gti{i}"
                initializers.append(
                    onnx.numpy_helper.from_array(np.array([edge], dtype=in_dtype), name=edge_init)
                )
                nodes.append(oh.make_node("Greater", inputs=[in_name, edge_init], outputs=[above]))
                nodes.append(
                    oh.make_node("Cast", inputs=[above], outputs=[one], to=TensorProto.INT32)
                )
                if total:
                    nodes.append(oh.make_node("Add", inputs=[total, one], outputs=[f"{p}__sum{i}"]))
                total = f"{p}__sum{i}" if total else one
            nodes.append(
                oh.make_node(
                    "Cast",
                    inputs=[total],
                    outputs=[idx_out],
                    to=in_type if as_numerics else TensorProto.INT64,
                )
            )
        else:
            # Greater([1,N], [E,1]) -> [E,N] -> Cast(int64) -> ReduceSum(axis=0).
            # Summing 0/1 values is exact, and NaN compares False everywhere -> bin 0.
            edges_init, axes_init = f"{p}__edges", f"{p}__axis0"
            count = f"{p}__count" if as_numerics else idx_out
            initializers.append(
                onnx.numpy_helper.from_array(
                    np.asarray(edges, dtype=in_dtype).reshape(-1, 1), name=edges_init
                )
            )
            initializers.append(
                onnx.numpy_helper.from_array(np.array([0], dtype=np.int64), name=axes_init)
            )
            nodes.extend(
                [
                    oh.make_node("Unsqueeze", inputs=[in_name, axes_init], outputs=[f"{p}__row"]),
                    oh.make_node("Greater", inputs=[f"{p}__row", edges_init], outputs=[f"{p}__gt"]),
                    oh.make_node(
                        "Cast", inputs=[f"{p}__gt"], outputs=[f"{p}__gti"], to=TensorProto.INT64
                    ),
                    oh.make_node(
                        "ReduceSum", inputs=[f"{p}__gti", axes_init], outputs=[count], keepdims=0
                    ),
                ]
            )
            if as_numerics:
                nodes.append(oh.make_node("Cast", inputs=[count], outputs=[out_name], to=in_type))

        if not as_numerics:
            labels = transformer._labels.get(col, [])
            nodes.append(
                oh.make_node(
                    "LabelEncoder",
                    domain="ai.onnx.ml",
                    inputs=[idx_out],
                    outputs=[out_name],
                    keys_int64s=list(range(len(labels))),
                    values_strings=labels,
                    default_string="",
                )
            )

    return nodes, initializers
