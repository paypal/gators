# SPDX-License-Identifier: Apache-2.0
"""ONNX converters for gators.clippers transformers.

Importing this module registers all supported converters.

Supported
---------
All _BaseClipper subclasses (CustomClipper, GaussianClipper, IQRClipper,
MADClipper, QuantileClipper): Clip(X, lower, upper) using fitted _clip_bounds.
"""

from __future__ import annotations

from ..clippers._base_clipper import _as_bound, _BaseClipper
from ._converters import (
    _onnx_type_to_numpy,
    col_out_name,
    get_input_onnx_type,
    is_passed_through,
    to_onnx_nodes,
)

try:
    import numpy as np
    import onnx
    import onnx.helper as oh
    import onnx.numpy_helper
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "The 'onnx' package is required for ONNX export. Install it with: pip install gators[onnx]"
    ) from exc


@to_onnx_nodes.register(_BaseClipper)
def _base_clipper_to_onnx_nodes(
    transformer: _BaseClipper,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "raise",
) -> tuple[list, list]:
    """Clip(X, lower, upper) using fitted _clip_bounds.

    _clip_bounds maps column name to (lower, upper) tuple stored during fit().
    All clippers share this interface: CustomClipper, GaussianClipper,
    IQRClipper, MADClipper, and QuantileClipper.
    """
    nodes: list[onnx.NodeProto] = []
    initializers: list[onnx.TensorProto] = []
    targeted = set(transformer._clip_bounds)

    for col, in_name in input_names.items():
        if is_passed_through(transformer, col, targeted):
            nodes.append(oh.make_node("Identity", inputs=[in_name], outputs=[output_names[col]]))

    fitted_dtypes = transformer.__dict__.get("_onnx_orig_input_dtypes") or transformer._input_dtypes
    for col, bounds in transformer._clip_bounds.items():
        if col not in input_names:  # pragma: no cover
            continue
        in_name = input_names[col]
        out_name = col_out_name(transformer, col, output_names)
        p = f"{in_name}__Clipper"
        np_dtype = _onnx_type_to_numpy(get_input_onnx_type(transformer, col))
        # Clip(input, min, max) — min and max are inputs in opset 11+; "" leaves a side open
        clip_inputs = [in_name]
        for side, bound in zip(("lower", "upper"), map(_as_bound, bounds), strict=True):
            if bound is None:
                clip_inputs.append("")
                continue
            if col in fitted_dtypes and fitted_dtypes[col].is_integer():
                bound = int(bound)  # transform() keeps integer columns integer
            clip_inputs.append(f"{p}__{side}")
            initializers.append(
                onnx.numpy_helper.from_array(
                    np.array([bound], dtype=np_dtype), name=clip_inputs[-1]
                )
            )
        nodes.append(oh.make_node("Clip", inputs=clip_inputs, outputs=[out_name]))

    return nodes, initializers
