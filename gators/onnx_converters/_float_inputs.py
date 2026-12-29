"""Run a converter's arithmetic in floating point, whatever the types of its input columns."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from functools import wraps
from typing import Any

import polars as pl

from ._converters import get_input_onnx_type, get_output_onnx_type

try:
    import onnx.helper as oh
    from onnx import TensorProto
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "The 'onnx' package is required for ONNX export. Install it with: pip install gators[onnx]"
    ) from exc


def common_float_type(types: Iterable[int]) -> int:
    """Float type that a computation on columns of these ONNX types runs in.

    Columns that are all FLOAT stay FLOAT. Anything else (integers, booleans, mixed
    precisions) is computed in DOUBLE, matching the ``Float64`` results of the Polars
    transformers.
    """
    return TensorProto.FLOAT if set(types) <= {TensorProto.FLOAT} else TensorProto.DOUBLE


def float_inputs(columns: Callable[[Any], Iterable[str]], per_column: bool = False) -> Callable:
    """Decorate a converter so that it sees ``columns(transformer)`` as float tensors.

    ONNX operators need operands of one type and truncate on integers, so the columns are
    cast to their common float type first (each to its own one with ``per_column``). Columns
    that are passed through keep their original type, and no node is added when the columns
    already have the right type.
    """

    def decorate(converter: Callable) -> Callable:
        @wraps(converter)
        def wrapper(
            transformer: Any,
            input_names: dict[str, str],
            output_names: dict[str, str],
            errors: str = "raise",
        ) -> tuple[list, list]:
            types = {
                col: get_input_onnx_type(transformer, col)
                for col in dict.fromkeys(columns(transformer))
                if col in input_names
            }
            common = common_float_type(types.values())
            targets = {
                col: common_float_type([t]) if per_column else common for col, t in types.items()
            }
            to_cast = {col: t for col, t in targets.items() if t != types[col]}
            if not to_cast:
                return converter(transformer, input_names, output_names, errors=errors)

            # Output names are unique within a graph, so they keep the cast names unique
            # when several steps read the same tensor.
            prefix = next(iter(output_names.values()), "")
            cast_names = {col: f"{prefix}__{col}__as_float" for col in to_cast}
            casts = [
                oh.make_node("Cast", inputs=[input_names[col]], outputs=[cast_names[col]], to=t)
                for col, t in to_cast.items()
            ]
            original_dtypes = transformer._input_dtypes
            transformer._input_dtypes = original_dtypes | {
                col: pl.Float32 if t == TensorProto.FLOAT else pl.Float64
                for col, t in to_cast.items()
            }
            try:
                nodes, initializers = converter(
                    transformer, input_names | cast_names, output_names, errors=errors
                )
            finally:
                transformer._input_dtypes = original_dtypes

            passthroughs = {
                (cast_names[col], output_names[col]): input_names[col]
                for col in to_cast
                if col in output_names and not getattr(transformer, "inplace", False)
            }
            for node in nodes:
                if node.op_type == "Identity":
                    raw = passthroughs.get((node.input[0], node.output[0]))
                    if raw is not None:
                        node.input[0] = raw
            return casts + nodes, initializers

        return wrapper

    return decorate


def register_float_output(cls: type, columns: Callable[[Any], Iterable[str]]) -> None:
    """Report the features ``cls`` generates from ``columns`` in the type they are computed in."""

    def output_onnx_type(transformer: Any, col: str) -> int:
        if col in transformer._input_dtypes:
            return get_input_onnx_type(transformer, col)
        return common_float_type(get_input_onnx_type(transformer, c) for c in columns(transformer))

    get_output_onnx_type.register(cls)(output_onnx_type)


def comparable_inputs(
    transformer: Any,
    columns: list[str],
    input_names: dict[str, str],
    prefix: str,
    nodes: list,
    value: float | None = None,
) -> tuple[list[str], int]:
    """Return tensors of ``columns`` that ONNX can compare, and their common type.

    Columns of one type are compared as they are. Mixed numeric types, and non-float columns
    compared with a ``value`` (NaN for a missing-value check), are cast to a float type first.
    Integers compared with a whole number stay integers, which keeps large ones exact.
    """
    names = [input_names[col] for col in columns]
    types = [get_input_onnx_type(transformer, col) for col in columns]
    whole = types[0] == TensorProto.INT64 and value is not None and float(value).is_integer()
    is_float = types[0] in (TensorProto.FLOAT, TensorProto.DOUBLE)
    if TensorProto.STRING in types or (
        len(set(types)) == 1 and (value is None or is_float or whole)
    ):
        return names, types[0]
    target = common_float_type(types)
    for i, t in enumerate(types):
        if t != target:
            cast_out = f"{prefix}__as_float{i}"
            nodes.append(oh.make_node("Cast", inputs=[names[i]], outputs=[cast_out], to=target))
            names[i] = cast_out
    return names, target
