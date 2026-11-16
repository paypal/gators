# SPDX-License-Identifier: Apache-2.0
"""ONNX converters for gators.feature_selection transformers.

Importing this module registers all supported converters.

Supported
---------
Every subclass of ``_BaseSelector`` (``CorrelationSelector``,
``FeatureStabilitySelector``, ``InformationValueSelector``,
``MutualInformationSelector``, ``PermutationImportanceSelector``, ``PSIFilter``,
``SelectKBest``, ``SelectPercentile``, ``SelectFromModel``, ``RFE``, ``RFECV``):
a selector only drops the columns in ``columns_to_drop_``, so the converter
changes the column schema and passes every surviving column through an
Identity node. New selectors inherit it by subclassing ``_BaseSelector``.
"""
from __future__ import annotations

from ..feature_selection._base_selector import _BaseSelector
from ._converters import get_output_columns, to_onnx_nodes

try:
    import onnx
    import onnx.helper as oh
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "The 'onnx' package is required for ONNX export. "
        "Install it with: pip install gators[onnx]"
    ) from exc


@get_output_columns.register(_BaseSelector)
def _selector_output_columns(transformer: _BaseSelector, input_columns: list[str]) -> list[str]:
    """Return ``input_columns`` without the columns the selector drops."""
    dropped = set(transformer._columns_to_drop)
    return [c for c in input_columns if c not in dropped]


@to_onnx_nodes.register(_BaseSelector)
def _selector_to_onnx_nodes(
    transformer: _BaseSelector,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "raise",
) -> tuple[list[onnx.NodeProto], list[onnx.TensorProto]]:
    """Pass every surviving column through an Identity node; dropped columns get none."""
    nodes = [
        oh.make_node("Identity", inputs=[in_name], outputs=[output_names[col]])
        for col, in_name in input_names.items()
        if col in output_names
    ]
    return nodes, []
