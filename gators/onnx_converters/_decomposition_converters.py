# SPDX-License-Identifier: Apache-2.0
"""ONNX converters for gators.decomposition transformers.

Importing this module registers all supported converters.

Supported
---------
PCA, TruncatedSVD : Cast → Unsqueeze → Concat to [N, p] → MatMul(W) → Add(b) → Gather per component

``W`` and ``b`` come from ``_projection()``, the same weights ``transform`` uses
(PCA folds centring and whitening into them). The computation runs in DOUBLE
when any input column is DOUBLE, otherwise in FLOAT.
"""
from __future__ import annotations

import numpy as np
import onnx.numpy_helper

from ..decomposition._base_decomposition import _BaseDecomposition
from ._converters import (
    get_input_onnx_type,
    get_output_columns,
    get_output_onnx_type,
    to_onnx_nodes,
)

try:
    import onnx
    import onnx.helper as oh
    from onnx import TensorProto
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "The 'onnx' package is required for ONNX export. "
        "Install it with: pip install gators[onnx]"
    ) from exc


def _compute_type(transformer: _BaseDecomposition) -> int:
    types = {get_input_onnx_type(transformer, col) for col in transformer._subset or []}
    return TensorProto.DOUBLE if TensorProto.DOUBLE in types else TensorProto.FLOAT


@get_output_columns.register(_BaseDecomposition)
def _decomposition_output_columns(transformer: _BaseDecomposition, input_columns: list[str]) -> list[str]:
    generated = transformer.feature_names_out_
    if transformer.drop_columns:
        dropped = set(transformer._subset or [])
        return [c for c in input_columns if c not in dropped] + generated
    return list(input_columns) + generated


@get_output_onnx_type.register(_BaseDecomposition)
def _decomposition_output_type(transformer: _BaseDecomposition, col: str) -> int:
    if col in transformer.feature_names_out_:
        return _compute_type(transformer)
    return get_input_onnx_type(transformer, col)


@to_onnx_nodes.register(_BaseDecomposition)
def _decomposition_to_onnx_nodes(
    transformer: _BaseDecomposition,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "raise",
) -> tuple[list, list]:
    """Linear projection ``Z = X @ W + b`` as a single MatMul + Add."""
    nodes: list[onnx.NodeProto] = []
    initializers: list[onnx.TensorProto] = []
    subset = list(transformer._subset or [])
    generated = transformer.feature_names_out_

    for col, in_name in input_names.items():
        if col in output_names and col not in generated:
            nodes.append(oh.make_node("Identity", inputs=[in_name], outputs=[output_names[col]]))

    onnx_type = _compute_type(transformer)
    np_type = np.float64 if onnx_type == TensorProto.DOUBLE else np.float32
    p = f"__{transformer.prefix}_decomp"
    ax1 = f"{p}__ax1"
    W_name, b_name = f"{p}__W", f"{p}__b"
    W, b = transformer._projection()
    initializers += [
        onnx.numpy_helper.from_array(np.array([1], dtype=np.int64), name=ax1),
        onnx.numpy_helper.from_array(W.astype(np_type), name=W_name),
        onnx.numpy_helper.from_array(b.astype(np_type).reshape(1, -1), name=b_name),
    ]

    columns_2d = []
    for j, col in enumerate(subset):
        cast, col_2d = f"{p}__x{j}", f"{p}__x{j}_2d"
        nodes += [
            oh.make_node("Cast", inputs=[input_names[col]], outputs=[cast], to=onnx_type),
            oh.make_node("Unsqueeze", inputs=[cast, ax1], outputs=[col_2d]),
        ]
        columns_2d.append(col_2d)
    matrix, product, projected = f"{p}__X", f"{p}__XW", f"{p}__Z"
    nodes += [
        oh.make_node("Concat", inputs=columns_2d, outputs=[matrix], axis=1),
        oh.make_node("MatMul", inputs=[matrix, W_name], outputs=[product]),
        oh.make_node("Add", inputs=[product, b_name], outputs=[projected]),
    ]

    for i, name in enumerate(generated):
        idx, gathered = f"{p}__idx{i}", f"{p}__g{i}"
        initializers.append(onnx.numpy_helper.from_array(np.array([i], dtype=np.int64), name=idx))
        nodes += [
            oh.make_node("Gather", inputs=[projected, idx], outputs=[gathered], axis=1),
            oh.make_node("Squeeze", inputs=[gathered, ax1], outputs=[output_names.get(name, name)]),
        ]
    return nodes, initializers
