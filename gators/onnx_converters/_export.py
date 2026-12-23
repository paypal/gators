# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, NamedTuple

import polars as pl

from ..pipeline.pipeline import Pipeline
from ..transformer._base_transformer import _BaseTransformer
from ._converters import (
    _FLOAT_DATATYPE_TO_PL,
    apply_float_dtype,
    get_input_onnx_type,
    get_output_onnx_type,
    to_onnx_nodes,
)
from ._output_columns import _flatten_steps, get_output_columns

# ORT intra-op threads for run_session's private session when the caller leaves the
# count to ORT: more threads only contend with Polars' pool (measured on 10 cores).
_FAST_SESSION_THREADS = 3

try:
    import numpy as np
    import onnx
    import onnx.helper as oh
    import onnx.numpy_helper
    import onnx.shape_inference
    from onnx import TensorProto
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "The 'onnx' package is required for ONNX export. Install it with: pip install gators[onnx]"
    ) from exc

if TYPE_CHECKING:
    import onnxruntime as ort

_OPSET = 17
_OPSET_V20 = 20  # required by StringSplit and StringConcat (opset 20)
_ML_OPSET = 3  # ai.onnx.ml opset for LabelEncoder


def _opsets(nodes: list[onnx.NodeProto]) -> list[onnx.OperatorSetIdProto]:
    """Return the opset list needed for ``nodes`` (adds ai.onnx.ml when required).

    Bumps to opset 20 when StringSplit/StringConcat or ReduceMin/ReduceMax are
    present (ReduceMin/ReduceMax moved axes from attribute to input at opset 18).
    """
    _V20_OPS = {"StringSplit", "StringConcat", "ReduceMin", "ReduceMax"}
    needs_v20 = any(getattr(n, "op_type", "") in _V20_OPS for n in nodes)
    base = [oh.make_opsetid("", _OPSET_V20 if needs_v20 else _OPSET)]
    if any(getattr(n, "domain", "") == "ai.onnx.ml" for n in nodes):
        base.append(oh.make_opsetid("ai.onnx.ml", _ML_OPSET))
    return base


@to_onnx_nodes.register(Pipeline)
def _pipeline_to_onnx_nodes(
    pipeline: Pipeline,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "raise",
) -> tuple[list[onnx.NodeProto], list[onnx.TensorProto]]:
    """Chain the converters of a pipeline used as a step (or exported with ``to_onnx_graph``).

    ``pipeline_to_onnx`` flattens nested pipelines itself so that it can track
    the ONNX type of every column between steps; this converter covers the other
    entry points. Intermediate tensors are named after the step's output names.
    """
    tag = next(iter(output_names.values()), "out")
    columns = list(input_names)
    current = dict(input_names)
    nodes: list[onnx.NodeProto] = []
    initializers: list[onnx.TensorProto] = []
    steps = _flatten_steps(pipeline)
    for idx, (_, step) in enumerate(steps):
        out_cols = get_output_columns(step, columns)
        if idx == len(steps) - 1:
            step_out = {col: output_names.get(col, col) for col in out_cols}
        else:
            step_out = {col: f"{col}__{tag}__nested{idx}" for col in out_cols}
        step_nodes, step_inits = to_onnx_nodes(step, current, step_out, errors=errors)
        nodes += step_nodes
        initializers += step_inits
        current, columns = step_out, out_cols
    return nodes, initializers


def to_onnx_graph(
    transformer: _BaseTransformer,
    errors: str = "raise",
    float_datatype: str = "float64",
) -> onnx.ModelProto:
    """Export a single fitted Gators transformer to a self-contained ONNX ModelProto.

    All columns flow through the graph. Columns not in the transformer's subset
    pass through via Identity nodes. The graph is validated by the ONNX checker
    before being returned.

    Input tensor naming convention : ``{col}__in``
    Output tensor naming convention: ``{col}``  (original column names, inplace semantics)

    Parameters
    ----------
    transformer :
        A fitted Gators transformer instance.
    errors : {'coerce', 'raise'}, default 'coerce'
        How to handle unsupported transformers or strategies.
        'raise'  – raise OnnxNotSupportedError immediately.
        'coerce' – emit Identity pass-through nodes so the graph stays structurally valid.

    Returns
    -------
    onnx.ModelProto
        Validated ONNX model.

    Examples
    --------
    >>> import polars as pl
    >>> import numpy as np
    >>> from gators.imputers import NumericImputer
    >>> from gators.onnx_converters import to_onnx_graph
    >>>
    >>> X = pl.DataFrame({"A": [1.0, None, 3.0], "B": [4.0, 5.0, None]})
    >>> imputer = NumericImputer(strategy="median")
    >>> _ = imputer.fit(X)
    >>> model = to_onnx_graph(imputer)
    """
    transformer.check_is_fitted()
    columns = transformer._input_columns
    output_columns = get_output_columns(transformer, columns)
    input_names = {col: f"{col}__in" for col in columns}
    output_names = {col: col for col in output_columns}

    # Override _input_dtypes so nodes and graph declarations use the specified float precision.
    orig_dtypes = transformer._input_dtypes or {}
    float_pl = _FLOAT_DATATYPE_TO_PL[float_datatype]
    transformer._input_dtypes = {
        col: float_pl if orig_dtypes.get(col) in (pl.Float32, pl.Float64) else orig_dtypes.get(col)
        for col in columns
    }
    try:
        nodes, initializers = to_onnx_nodes(transformer, input_names, output_names, errors=errors)
        graph_inputs = [
            oh.make_tensor_value_info(f"{col}__in", get_input_onnx_type(transformer, col), [None])
            for col in columns
        ]
        # Use UNDEFINED so shape inference (driven by the overridden _input_dtypes) determines
        # output types from the computation graph; remaining UNDEFINED are resolved below.
        graph_outputs = [
            oh.make_tensor_value_info(col, TensorProto.UNDEFINED, [None]) for col in output_columns
        ]
    finally:
        transformer._input_dtypes = orig_dtypes
    graph = oh.make_graph(
        nodes, "GatorsTransformer", graph_inputs, graph_outputs, initializer=initializers
    )
    model = oh.make_model(graph, opset_imports=_opsets(nodes))
    model = onnx.shape_inference.infer_shapes(model)
    # Resolve any UNDEFINED that shape inference could not determine.
    for out in model.graph.output:
        if out.type.tensor_type.elem_type == TensorProto.UNDEFINED:  # pragma: no cover
            out.type.tensor_type.elem_type = apply_float_dtype(TensorProto.FLOAT, float_datatype)
    onnx.checker.check_model(model)
    return model


def pipeline_to_onnx(
    pipeline: Pipeline,
    errors: str = "raise",
    float_datatype: str = "float64",
) -> onnx.ModelProto:
    """Export a fitted Gators Pipeline to a single ONNX ModelProto.

    Each pipeline step contributes its nodes to the same graph, chained via
    intermediate tensor names.  Column additions (IsNull, MathFeatures, …),
    column drops (DropColumns, …), and renames (RenameColumns) are all supported.
    A ``Pipeline`` used as a step is expanded into its own steps.

    Steps with ``inplace=False`` **and** ``drop_columns=True`` are rejected
    (``errors='raise'``) or skipped with Identity pass-throughs
    (``errors='coerce'``) because they would silently break the column ordering.

    Input tensor naming convention : ``{col}__in``
    Output tensor naming convention: ``{col}``

    Parameters
    ----------
    pipeline : fitted gators.Pipeline
    errors : {'raise', 'coerce'}, default 'raise'
        How to handle unsupported steps or strategies.
        ``'raise'`` – raise :class:`OnnxNotSupportedError` immediately.
        ``'coerce'`` – emit Identity pass-through nodes so the graph stays valid.

    Returns
    -------
    onnx.ModelProto
        Validated ONNX model.

    Examples
    --------
    >>> import polars as pl
    >>> from gators.pipeline import Pipeline
    >>> from gators.imputers import NumericImputer
    >>> from gators.scalers import StandardScaler
    >>> from gators.onnx_converters import pipeline_to_onnx
    >>>
    >>> X = pl.DataFrame({"A": [1.0, None, 3.0], "B": [4.0, 5.0, None]})
    >>> pipe = Pipeline(steps=[
    ...     ("imputer", NumericImputer(strategy="median")),
    ...     ("scaler", StandardScaler()),
    ... ])
    >>> _ = pipe.fit(X)
    >>> model = pipeline_to_onnx(pipe)
    """
    pipeline.check_is_fitted()
    columns = pipeline._input_columns
    # A Pipeline nested as a step is expanded in place, so each inner step gets the
    # same per-step type tracking as a top-level step.
    steps = _flatten_steps(pipeline)
    n_steps = len(steps)

    # Apply float_datatype to initial types BEFORE the promotion loop so that BOOL columns
    # stay BOOL (unaffected by apply_float_dtype) and are promoted to FLOAT later, not DOUBLE.
    graph_input_types = {
        col: apply_float_dtype(get_input_onnx_type(pipeline, col), float_datatype)
        for col in columns
    }
    for _, transformer in steps:
        for col in columns:
            step_type = get_input_onnx_type(transformer, col)
            # Only promote to STRING if not already a known concrete type (BOOL, INT64, etc.);
            # later steps may see STRING because an earlier step cast it, not the raw input.
            # Never promote FLOAT/DOUBLE graph inputs to STRING — numeric columns are never
            # native string inputs (a mid-pipeline CastColumns coerces to Identity in ONNX).
            if (
                graph_input_types.get(col)
                not in (
                    TensorProto.STRING,
                    TensorProto.BOOL,
                    TensorProto.INT64,
                    TensorProto.FLOAT,
                    TensorProto.DOUBLE,
                )  # pragma: no cover
                and step_type == TensorProto.STRING
            ):  # pragma: no cover
                graph_input_types[col] = TensorProto.STRING  # pragma: no cover
            # BOOL→INT64: nullable bool→string uses INT64 with -1=null sentinel
            elif graph_input_types.get(col) == TensorProto.BOOL and step_type == TensorProto.INT64:
                graph_input_types[col] = TensorProto.INT64
            # BOOL→FLOAT: BooleanImputer uses float encoding (False=0.0, True=1.0, null=NaN)
            elif graph_input_types.get(col) == TensorProto.BOOL and step_type == TensorProto.FLOAT:
                graph_input_types[col] = TensorProto.FLOAT
            # FLOAT/DOUBLE→INT64: datetime columns need INT64 (e.g. after CastColumns(Datetime))
            elif step_type == TensorProto.INT64 and graph_input_types.get(col) not in (
                TensorProto.STRING,
                TensorProto.BOOL,
                TensorProto.INT64,
            ):
                graph_input_types[col] = TensorProto.INT64

    # current_names tracks the ONNX tensor name for each column; current_columns tracks
    # the evolving column set (changes when a step adds/removes columns, e.g. OHE).
    # current_col_types tracks the actual ONNX dtype flowing through the graph; this can
    # differ from _input_dtypes (e.g. encoder outputs FLOAT even when Polars stores Float64).
    current_columns = list(columns)
    current_names = {col: f"{col}__in" for col in columns}
    current_col_types: dict[str, int] = dict(graph_input_types)
    # Maps ONNX type → a Polars dtype that get_input_onnx_type maps back to the same ONNX type.
    _onnx_to_pl: dict[int, Any] = {
        TensorProto.DOUBLE: pl.Float64,
        TensorProto.FLOAT: pl.Float32,
        TensorProto.STRING: pl.String,
        TensorProto.BOOL: pl.Boolean,
        TensorProto.INT64: pl.Int64,
    }

    all_nodes: list = []
    all_initializers: list = []

    for step_idx, (_, transformer) in enumerate(steps):
        is_last = step_idx == n_steps - 1
        output_cols = get_output_columns(transformer, current_columns)
        if is_last:
            step_output = {col: col for col in output_cols}
        else:
            step_output = {col: f"{col}__step{step_idx}" for col in output_cols}

        # Temporarily override _input_dtypes so converters create initializers that
        # match the *actual ONNX tensor types* flowing through the graph rather than
        # the Polars-stored types (which diverge after encoder steps).
        orig_dtypes = transformer._input_dtypes
        # Store original fitted dtypes so converters (e.g. CastColumns) can check source types.
        transformer.__dict__["_onnx_orig_input_dtypes"] = orig_dtypes
        transformer._input_dtypes = {
            col: _onnx_to_pl.get(current_col_types.get(col, TensorProto.FLOAT), pl.Float32)
            for col in current_columns
        }
        try:
            nodes, initializers = to_onnx_nodes(
                transformer, current_names, step_output, errors=errors
            )
            # Update current_col_types while _input_dtypes reflects the virtual types,
            # so pass-through columns keep their upstream ONNX type correctly.
            new_types: dict[str, int] = {}
            for col in output_cols:
                in_t = get_input_onnx_type(transformer, col)
                out_t = get_output_onnx_type(transformer, col)
                if in_t == TensorProto.STRING or out_t == TensorProto.STRING:
                    new_types[col] = out_t
                elif out_t == TensorProto.UNDEFINED:
                    # New column whose type couldn't be resolved: the computation type
                    # follows the input type, so apply float_datatype.
                    new_types[col] = apply_float_dtype(
                        current_col_types.get(col, TensorProto.FLOAT), float_datatype
                    )
                elif in_t != TensorProto.FLOAT or out_t != TensorProto.FLOAT:
                    new_types[col] = out_t
                else:
                    new_types[col] = current_col_types.get(col, TensorProto.FLOAT)
            current_col_types = new_types
        finally:
            transformer._input_dtypes = orig_dtypes
            transformer.__dict__.pop("_onnx_orig_input_dtypes", None)

        all_nodes.extend(nodes)
        all_initializers.extend(initializers)
        current_names = step_output
        current_columns = output_cols

    graph_inputs = [
        oh.make_tensor_value_info(f"{col}__in", graph_input_types[col], [None]) for col in columns
    ]
    graph_outputs = [
        oh.make_tensor_value_info(col, current_col_types.get(col, TensorProto.FLOAT), [None])
        for col in current_columns
    ]
    graph = oh.make_graph(
        all_nodes, "GatorsPipeline", graph_inputs, graph_outputs, initializer=all_initializers
    )
    model = oh.make_model(graph, opset_imports=_opsets(all_nodes))
    model = onnx.shape_inference.infer_shapes(model)
    onnx.checker.check_model(model)
    return model


def pipeline_to_scoring_onnx(
    pipeline: Pipeline,
    model_onnx: onnx.ModelProto,
    feature_columns: list[str],
    errors: str = "raise",
    float_datatype: str = "float64",
) -> onnx.ModelProto:
    """Chain a Gators preprocessing Pipeline with an ONNX ML model (XGBoost/LightGBM).

    The preprocessing graph outputs one 1D ``float[N]`` tensor per column.
    This function inserts a *reshape bridge* that Unsqueezes each selected column
    to ``float[N, 1]`` and Concatenates them into the ``float[N, n_features]``
    matrix the ML model expects, then stitches everything into a single graph.

    Parameters
    ----------
    pipeline : fitted gators.Pipeline
        Preprocessing pipeline (same one used when training the ML model).
    model_onnx : onnx.ModelProto
        The ML model exported to ONNX (e.g. via ``onnxmltools.convert_xgboost``
        or ``onnxmltools.convert_lightgbm``).
    feature_columns : list[str]
        Ordered list of preprocessing output column names to stack into the
        feature matrix.  Must exactly match the column order seen by the model
        at training time.
    errors : {'coerce', 'raise'}, default 'coerce'
        Forwarded to ``pipeline_to_onnx``.

    Returns
    -------
    onnx.ModelProto
        Single validated ONNX model: preprocessing → reshape bridge → scoring.
        Inputs  : same as the preprocessing pipeline (``{col}__in`` tensors).
        Outputs : same as the ML model (labels / probabilities).

    Examples
    --------
    This example needs a trained LightGBM model and ``onnxmltools``, so it is not run:

    >>> import lightgbm as lgb  # doctest: +SKIP
    >>> from onnxmltools import convert_lightgbm  # doctest: +SKIP
    >>> from onnxmltools.utils import float_array_type  # doctest: +SKIP
    >>> from gators.onnx_converters import pipeline_to_scoring_onnx
    >>>
    >>> lgb_model = lgb.train(params, train_set)  # doctest: +SKIP
    >>> n_features = len(feature_columns)  # doctest: +SKIP
    >>> model_onnx = convert_lightgbm(lgb_model, initial_types=[  # doctest: +SKIP
    ...     ("input", float_array_type([None, n_features]))
    ... ])
    >>> scoring_model = pipeline_to_scoring_onnx(pipe, model_onnx, feature_columns)  # doctest: +SKIP
    """

    # 1. Export preprocessing graph
    preprocessing = pipeline_to_onnx(pipeline, errors=errors, float_datatype=float_datatype)

    # 2. Identify the ML model's first input tensor (the feature matrix)
    ml_input_name = model_onnx.graph.input[0].name

    # 3. Build bridge: Unsqueeze each column [N] → [N,1] then Concat → [N, F]
    #    Axes initializer: int64 scalar [1] selects axis=1
    axes_init = oh.make_tensor("gators__bridge_axes", TensorProto.INT64, [1], [1])
    bridge_nodes: list = []
    unsqueezed: list[str] = []
    for col in feature_columns:
        cast_name = f"gators__{col}__cast"
        uq_name = f"gators__{col}__unsq"
        # Cast each column to the ML model's input element type before stacking
        ml_elem_type = model_onnx.graph.input[0].type.tensor_type.elem_type
        bridge_nodes.append(
            oh.make_node("Cast", inputs=[col], outputs=[cast_name], to=ml_elem_type)
        )
        bridge_nodes.append(
            oh.make_node("Unsqueeze", inputs=[cast_name, "gators__bridge_axes"], outputs=[uq_name])
        )
        unsqueezed.append(uq_name)
    # Concat outputs directly to the name the ML model reads as its input
    bridge_nodes.append(oh.make_node("Concat", inputs=unsqueezed, outputs=[ml_input_name], axis=1))

    # 4. Merge all nodes and initializers into one graph
    all_nodes = list(preprocessing.graph.node) + bridge_nodes + list(model_onnx.graph.node)
    all_inits = (
        list(preprocessing.graph.initializer) + [axes_init] + list(model_onnx.graph.initializer)
    )

    # Carry over intermediate tensor type annotations from the preprocessing graph so
    # ORT shape inference can resolve types without re-deriving them from STRING inputs.
    # preprocessing.graph.output tensors become internal tensors here, so move them to value_info.
    # Filter out UNDEFINED-typed entries that shape inference didn't resolve.
    pre_value_info = [
        vi
        for vi in list(preprocessing.graph.value_info) + list(preprocessing.graph.output)
        if vi.type.tensor_type.elem_type != TensorProto.UNDEFINED
    ]

    graph = oh.make_graph(
        all_nodes,
        "GatorsScoringPipeline",
        list(preprocessing.graph.input),  # inputs: same as preprocessing
        list(model_onnx.graph.output),  # outputs: labels / probabilities from ML model
        initializer=all_inits,
        value_info=pre_value_info,
    )

    # 5. Collect opsets from both models (preprocessing + ML model)
    opset_imports = _opsets(all_nodes)
    existing_domains = {o.domain for o in opset_imports}
    for opset in model_onnx.opset_import:
        if opset.domain not in existing_domains:
            opset_imports.append(oh.make_opsetid(opset.domain, opset.version))

    model = oh.make_model(graph, opset_imports=opset_imports)
    onnx.checker.check_model(model)
    return model


# ── Optimised inference helpers ───────────────────────────────────────────────


def _to_int64(series: pl.Series) -> np.ndarray:
    """Convert a Polars series to int64 numpy array, handling datetime physical types.

    Fills nulls with 0 before casting (matching the fill_null convention already used
    for "tensor(string)"/"tensor(bool)" below) - numpy has no nullable int64
    representation, so a nullable Int64 series would otherwise silently upcast to
    float64 on ``.to_numpy()``, producing an array that mismatches the graph's
    declared int64 input type at inference time.

    Boolean source columns are the exception: CastColumns' bool\u2192string ONNX node
    expects the null-safe sentinel encoding (-1=null, 0=false, 1=true), so a plain
    fill_null(0) would silently turn a null into "false" instead of "".
    """
    return pl.select(_int64_expr(pl.lit(series), series.dtype)).to_series().to_numpy()


_STRING_LIKE = (pl.String, pl.Categorical, pl.Enum)


def _int64_expr(expr: pl.Expr, dtype: Any) -> pl.Expr:
    """Expression body of :func:`_to_int64`."""
    if dtype == pl.Boolean:
        return expr.cast(pl.Int64).fill_null(-1)
    if hasattr(dtype, "time_unit") or dtype == pl.Date:
        return expr.to_physical().fill_null(0).cast(pl.Int64)
    return expr.fill_null(0).cast(pl.Int64)


def _numpy_str(series: pl.Series) -> pl.Series:
    # Non-string columns fed as strings keep numpy's str() spelling (e.g. "True").
    return pl.Series(series.name, series.fill_null("").to_numpy(allow_copy=True).astype(str))


def _feed_expr(col: str, dtype: Any, tensor_type: str) -> pl.Expr:
    """Expression giving the values the session receives for column ``col``.

    Strings stay Polars ``String`` (nulls as ""): ``to_numpy`` then yields an object
    array, which ONNX Runtime ingests as fast as a fixed-width unicode array but
    which is ~3x cheaper to build. Float nulls become NaN, as numpy conversion does.
    """
    expr = pl.col(col)
    if tensor_type == "tensor(string)":
        if dtype.base_type() in _STRING_LIKE:
            return expr.cast(pl.String).fill_null("")
        return expr.map_batches(_numpy_str, return_dtype=pl.String)
    if tensor_type == "tensor(bool)":
        return expr.fill_null(False)
    if tensor_type == "tensor(int64)":
        return _int64_expr(expr, dtype)
    float_dtype = pl.Float64 if tensor_type == "tensor(double)" else pl.Float32
    return expr.cast(float_dtype).fill_null(float("nan"))


# Polars dtype that already holds exactly what ORT receives for a tensor type (when null-free).
_NATIVE_FEED_DTYPE = {
    "tensor(string)": pl.String,
    "tensor(bool)": pl.Boolean,
    "tensor(int64)": pl.Int64,
    "tensor(double)": pl.Float64,
    "tensor(float)": pl.Float32,
}


def _feed_columns(input_meta: dict, df: pl.DataFrame) -> dict[str, pl.Series]:
    """Convert every column of ``df`` the session reads to its feed values.

    Null-free columns already of the fed dtype are used as they are; the others are
    converted together in a single ``select``.
    """
    ready: dict[str, pl.Series] = {}
    exprs: list[pl.Expr] = []
    for series in df.get_columns():
        tensor_type = input_meta.get(f"{series.name}__in")
        if tensor_type is None:
            continue
        if series.dtype == _NATIVE_FEED_DTYPE.get(tensor_type) and not series.null_count():
            ready[series.name] = series
        else:
            exprs.append(_feed_expr(series.name, series.dtype, tensor_type))
    if exprs:
        ready.update((s.name, s) for s in df.select(exprs).get_columns())
    return ready


def _make_feed(input_meta: dict, df: pl.DataFrame) -> dict:
    """Convert each matching Polars column to the numpy type the session expects."""
    return {
        f"{col}__in": series.to_numpy(allow_copy=True)
        for col, series in _feed_columns(input_meta, df).items()
    }


_EMPTY_FEED = {
    "tensor(string)": np.dtype(object),
    "tensor(bool)": np.dtype(np.bool_),
    "tensor(int64)": np.dtype(np.int64),
    "tensor(double)": np.dtype(np.float64),
}


class _Lookup(NamedTuple):
    """A LabelEncoder that ``run_session`` applies in Polars instead of ONNX Runtime."""

    source: str  # tensor the lookup reads (a graph input, or a code tensor ORT returns)
    target: str  # tensor it writes (fed to ORT as a new input, or a graph output)
    keys: list
    values: list
    default: Any
    dtype: Any  # Polars dtype of the values

    def expr(self, base: pl.Expr) -> pl.Expr:
        """The lookup applied to ``base``.

        Dense non-negative int64 keys (bin and category codes) index a small value table
        with ``gather``, several times cheaper than a hash lookup when building strings;
        other keys go through ``replace_strict``.
        """
        if all(isinstance(k, int) and k >= 0 for k in self.keys) and max(self.keys) < max(
            64, 4 * len(self.keys)
        ):
            size = max(self.keys) + 1
            table = [self.default] * (size + 1)
            for key, value in zip(self.keys, self.values, strict=True):
                table[key] = value
            index = pl.when(base.is_between(0, size - 1)).then(base).otherwise(size)
            return pl.lit(pl.Series(table, dtype=self.dtype)).gather(index)
        return base.replace_strict(
            pl.Series(self.keys),
            pl.Series(self.values, dtype=self.dtype),
            default=pl.lit(self.default, dtype=self.dtype),
            return_dtype=self.dtype,
        )


class _Fill(NamedTuple):
    """A ``Where(IsNaN(x), value, x)`` on a float graph input, applied in Polars.

    Float inputs already take one Polars pass to turn nulls into NaN; replacing nulls and
    NaN by ``value`` in that same pass costs nothing more and spares ONNX Runtime two
    nodes per imputed column.
    """

    source: str  # the float graph input the imputation reads
    target: str  # the imputed tensor, fed to ORT as a new input
    value: float
    dtype: Any  # Polars float dtype of the input

    def expr(self, base: pl.Expr) -> pl.Expr:
        """``base`` with nulls and NaN replaced by ``value``."""
        value = pl.lit(self.value, dtype=self.dtype)
        return pl.when(base.is_nan()).then(value).otherwise(base).fill_null(value)


class _SessionPlan:
    """What ``run_session`` needs to know about a session, computed once at creation.

    ``passthrough`` maps each graph output that is only an ``Identity`` chain of a graph
    input to that input's column name. When such an input feeds nothing else, ONNX
    Runtime would copy it in and out unchanged (for strings that means building a
    ``std::string`` per row, the costliest part of a typical run), so ``run_session``
    feeds it an empty tensor, does not fetch those outputs, and builds them in Polars.

    String lookups at the edges of the graph move to Polars too (see
    :func:`_offload_lookups`): ``lookups`` are applied to string inputs before the run
    and ``decoders`` turn int64 codes the run returns into string outputs. They run on
    a private rewritten session, created on first use, so the public session keeps the
    graph's own inputs and outputs.
    """

    def __init__(
        self,
        session: ort.InferenceSession,
        model: onnx.ModelProto | None,
        factory: Callable[[bytes], ort.InferenceSession] | None = None,
    ) -> None:
        self.input_meta = {inp.name: inp.type for inp in session.get_inputs()}
        self.output_names = [out.name for out in session.get_outputs()]
        self.lookups: list[_Lookup | _Fill] = []
        self.decoders: dict[str, _Lookup] = {}
        self.lookups_by_source: dict[str, list[_Lookup | _Fill]] = {}
        self.decoder_exprs: dict[str, pl.Expr] = {}
        self._lookup_exprs: dict[tuple, pl.Expr] = {}
        self.passthrough: dict[str, str] = {}
        self.fed_inputs = set(self.input_meta)
        self._session = session
        self._factory: Callable[[], ort.InferenceSession] | None = None
        if model is not None:
            if factory is not None:
                fast, self.lookups, self.decoders = _offload_lookups(model)
                for lk in self.lookups:
                    col = lk.source.removesuffix("__in")
                    self.lookups_by_source.setdefault(col, []).append(lk)
                self.decoder_exprs = {
                    name: lk.expr(pl.col(name)).alias(name) for name, lk in self.decoders.items()
                }
                if fast is not model:
                    fast_bytes = fast.SerializeToString()
                    self._factory = lambda: factory(fast_bytes)
                    self.fed_inputs = {inp.name for inp in fast.graph.input}
                    model = fast
            self.passthrough = {
                out: in_name.removesuffix("__in")
                for out, in_name in _passthrough_outputs(model.graph).items()
                if in_name.endswith("__in")
                and in_name in self.input_meta
                and out in self.output_names
            }
        # Columns fed to the session as they are (the rest only feed Polars lookups).
        self.feed_cols = {
            name.removesuffix("__in") for name in self.fed_inputs if name in self.input_meta
        } | set(self.passthrough.values())
        skipped_inputs = {f"{col}__in" for col in self.passthrough.values()}
        self.empty_feeds = {
            name: np.empty(0, dtype=_EMPTY_FEED.get(self.input_meta[name], np.float32))
            for name in skipped_inputs
        }

    def lookup_expr(self, lookup: _Lookup | _Fill, dtype: Any, native: bool) -> pl.Expr:
        """``lookup`` applied to its source column of Polars ``dtype``, cached per dtype.

        ``native`` says the column is already null-free and of the fed dtype; otherwise a
        string lookup reads the same converted values the session would have received,
        and a fill reads the column cast to the fed float dtype (it replaces nulls itself).
        """
        key = (lookup.target, dtype, native)
        expr = self._lookup_exprs.get(key)
        if expr is None:
            col = lookup.source.removesuffix("__in")
            if native:
                base = pl.col(col)
            elif isinstance(lookup, _Fill):
                base = pl.col(col).cast(lookup.dtype)
            else:
                base = _feed_expr(col, dtype, "tensor(string)")
            expr = self._lookup_exprs[key] = lookup.expr(base).alias(lookup.target)
        return expr

    def prepare(self, df: pl.DataFrame) -> tuple[dict[str, pl.Series], list[pl.Series]]:
        """Feed values per column and Polars lookup results, from one ``select`` on ``df``.

        Null-free columns already of the fed dtype are used as they are. Conversions and
        lookups run together, so a string column read only by lookups is hashed once and
        never copied.
        """
        ready: dict[str, pl.Series] = {}
        exprs: list[pl.Expr] = []
        for series in df.get_columns():
            name = series.name
            tensor_type = self.input_meta.get(f"{name}__in")
            if tensor_type is None:
                continue
            native = series.dtype == _NATIVE_FEED_DTYPE.get(tensor_type) and not series.null_count()
            if name in self.feed_cols:
                if native:
                    ready[name] = series
                else:
                    exprs.append(_feed_expr(name, series.dtype, tensor_type))
            for lookup in self.lookups_by_source.get(name, ()):
                exprs.append(self.lookup_expr(lookup, series.dtype, native))
        looked_up: list[pl.Series] = []
        if exprs:
            for col in df.select(exprs).get_columns():
                if col.name in ready or col.name in self.feed_cols:
                    ready[col.name] = col
                else:
                    looked_up.append(col)
        return ready, looked_up

    @property
    def session(self) -> ort.InferenceSession:
        """The session ``run_session`` runs: the rewritten one when lookups were offloaded."""
        if self._factory is not None:
            self._session, self._factory = self._factory(), None
        return self._session


_ML_DOMAIN = "ai.onnx.ml"


def _node_attrs(node: onnx.NodeProto) -> dict[str, Any]:
    """Return a node's attributes as Python values, with byte strings decoded."""

    def decode(value: Any) -> Any:
        if isinstance(value, bytes):
            return value.decode("utf-8")
        if isinstance(value, list):
            return [decode(v) for v in value]
        return value

    return {attr.name: decode(oh.get_attribute_value(attr)) for attr in node.attribute}


def _set_repeated(field: Any, items: list) -> None:
    """Replace a protobuf repeated field's items (copied first: they may live in ``field``)."""
    copies = []
    for item in items:
        copy = type(item)()
        copy.CopyFrom(item)
        copies.append(copy)
    del field[:]
    field.extend(copies)


def _collapse_identities(graph: onnx.GraphProto, keep: set[str]) -> None:
    """Remove the main-graph Identity nodes of ``graph`` in place, renaming their tensors.

    An Identity whose output is not a graph output is dropped and its readers read its
    source instead. An Identity writing a graph output from a tensor that only it reads
    is dropped by renaming that tensor at its producer. Tensors in ``keep`` (names read
    by subgraphs) are never renamed. Graph inputs feeding graph outputs keep their
    Identity, so pass-through detection still sees them.
    """
    outputs = {out.name for out in graph.output}
    alias: dict[str, str] = {}

    def resolve(name: str) -> str:
        while name in alias:
            name = alias[name]
        return name

    kept: list[onnx.NodeProto] = []
    for node in graph.node:
        node.input[:] = [resolve(name) for name in node.input]
        if (
            node.op_type == "Identity"
            and node.domain in ("", "ai.onnx")
            and len(node.input) == 1
            and node.output[0] not in outputs
            and node.output[0] not in keep
        ):
            alias[node.output[0]] = node.input[0]
        else:
            kept.append(node)

    readers: dict[str, int] = {}
    producer: dict[str, onnx.NodeProto] = {}
    for node in kept:
        for name in node.input:
            readers[name] = readers.get(name, 0) + 1
        for name in node.output:
            producer[name] = node
    final: list[onnx.NodeProto] = []
    for node in kept:
        src = node.input[0] if node.op_type == "Identity" and len(node.input) == 1 else None
        if (
            src is not None
            and node.domain in ("", "ai.onnx")
            and src in producer
            and readers.get(src) == 1
            and src not in outputs
            and src not in keep
        ):
            prod = producer[src]
            prod.output[:] = [node.output[0] if name == src else name for name in prod.output]
            continue
        final.append(node)
    _set_repeated(graph.node, final)


def _offload_lookups(
    model: onnx.ModelProto,
) -> tuple[onnx.ModelProto, list[_Lookup | _Fill], dict[str, _Lookup]]:
    """Move LabelEncoders and NaN fills at the edges of the graph out of ONNX Runtime.

    Strings are the costliest tensors ORT handles: each one is copied in or out as a
    ``std::string`` / Python ``str`` per row. Polars ``replace_strict`` does the same
    exact-match lookup on its own string columns far faster, so:

    * a string→int64/float LabelEncoder reading a graph input becomes a new graph input
      (its output tensor), filled by ``run_session`` in Polars; the string input is
      dropped once nothing else reads it;
    * an int64→string LabelEncoder writing a graph output is removed and its int64 input
      is returned instead, decoded to strings by ``run_session``;
    * a ``Where(IsNaN(x), c, x)`` on a float graph input ``x`` with a one-element constant
      ``c`` (what the numeric imputers emit) becomes a new graph input, filled by
      ``run_session`` in the Polars pass that already converts nulls; the IsNaN goes too
      once nothing else reads it.

    Returns the rewritten model (``model`` itself when nothing applies), the input
    lookups and fills, and the output decoders keyed by graph output name.
    """
    sub_reads: set[str] = set()
    for node in model.graph.node:
        for attr in node.attribute:
            for sub in [attr.g, *attr.graphs] if attr.HasField("g") else attr.graphs:
                sub_reads |= _subgraph_names(sub)
    collapsed = onnx.ModelProto()
    collapsed.CopyFrom(model)
    graph = collapsed.graph
    _collapse_identities(graph, sub_reads)
    inputs = {inp.name: inp for inp in graph.input}
    outputs = {out.name: out for out in graph.output}
    reads = set(sub_reads)
    for node in graph.node:
        reads.update(node.input)

    lookups: list[_Lookup | _Fill] = []
    decoders: dict[str, _Lookup] = {}
    removed: set[int] = set()
    dtype: Any
    _offload_fills(graph, inputs, outputs, sub_reads, lookups, removed)
    for i, node in enumerate(graph.node):
        if (
            node.op_type != "LabelEncoder"
            or node.domain != _ML_DOMAIN
            or len(node.input) != 1
            or len(node.output) != 1
        ):
            continue
        attrs = _node_attrs(node)
        src, dst = node.input[0], node.output[0]
        keys = attrs.get("keys_strings") or attrs.get("keys_int64s")
        if not keys or len(set(keys)) != len(keys):
            continue
        if (
            src in inputs
            and src.endswith("__in")
            and inputs[src].type.tensor_type.elem_type == TensorProto.STRING
            and src not in sub_reads
            and "keys_strings" in attrs
            and dst not in outputs
        ):
            if "values_int64s" in attrs:
                values, default, dtype = (
                    attrs["values_int64s"],
                    attrs.get("default_int64", -1),
                    pl.Int64,
                )
            elif "values_floats" in attrs:
                values, default, dtype = (
                    attrs["values_floats"],
                    attrs.get("default_float", -0.0),
                    pl.Float32,
                )
            else:
                continue
            if len(values) == len(keys):
                lookups.append(_Lookup(src, dst, keys, values, default, dtype))
                removed.add(i)
        elif (
            dst in outputs
            and dst not in reads
            and src not in inputs
            and "keys_int64s" in attrs
            and len(attrs.get("values_strings", [])) == len(keys)
        ):
            default = attrs.get("default_string", "_Unused")
            decoders[dst] = _Lookup(src, dst, keys, attrs["values_strings"], default, pl.String)
            removed.add(i)
    if not removed:
        return model, [], {}

    fast = collapsed
    g = fast.graph
    kept = [node for i, node in enumerate(graph.node) if i not in removed]
    _set_repeated(g.node, kept)
    still_read = sub_reads | {name for node in kept for name in node.input} | set(outputs)

    new_inputs = [inp for inp in graph.input if inp.name in still_read]
    for lookup in lookups:
        info = onnx.ValueInfoProto()
        info.CopyFrom(inputs[lookup.source])
        info.name = lookup.target
        if isinstance(lookup, _Lookup):
            info.type.tensor_type.elem_type = (
                TensorProto.INT64 if lookup.dtype == pl.Int64 else TensorProto.FLOAT
            )
        new_inputs.append(info)
    _set_repeated(g.input, new_inputs)

    new_outputs: list[onnx.ValueInfoProto] = []
    fetched = set(outputs)
    for out in graph.output:
        if out.name not in decoders:
            new_outputs.append(out)
            continue
        code = decoders[out.name].source
        if code not in fetched:
            fetched.add(code)
            info = onnx.ValueInfoProto()
            info.CopyFrom(out)
            info.name = code
            info.type.tensor_type.elem_type = TensorProto.INT64
            new_outputs.append(info)
    _set_repeated(g.output, new_outputs)

    moved = {lookup.target for lookup in lookups} | set(decoders)
    kept_info = [info for info in graph.value_info if info.name not in moved]
    _set_repeated(g.value_info, kept_info)
    # Constants only the removed nodes read (the fill values) would draw ORT warnings.
    _set_repeated(g.initializer, [init for init in graph.initializer if init.name in still_read])
    return fast, lookups, decoders


def _offload_fills(
    graph: onnx.GraphProto,
    inputs: dict[str, onnx.ValueInfoProto],
    outputs: dict[str, onnx.ValueInfoProto],
    sub_reads: set[str],
    fills: list,
    removed: set[int],
) -> None:
    """Find ``Where(IsNaN(x), c, x)`` on float graph inputs; append ``_Fill`` s to ``fills``.

    The indices of the Where nodes, and of IsNaN nodes nothing else reads, go to ``removed``.
    """
    float_dtypes = {TensorProto.DOUBLE: pl.Float64, TensorProto.FLOAT: pl.Float32}
    constants = {init.name: init for init in graph.initializer}
    isnan_of: dict[str, tuple[int, str]] = {}  # IsNaN output -> (node index, input)
    read_count: dict[str, int] = {}
    for i, node in enumerate(graph.node):
        for name in node.input:
            read_count[name] = read_count.get(name, 0) + 1
        if node.op_type == "IsNaN" and node.domain in ("", "ai.onnx") and len(node.input) == 1:
            isnan_of[node.output[0]] = (i, node.input[0])
    for i, node in enumerate(graph.node):
        if node.op_type != "Where" or node.domain not in ("", "ai.onnx") or len(node.input) != 3:
            continue
        cond, fill, src = node.input
        dst = node.output[0]
        if (
            cond not in isnan_of
            or isnan_of[cond][1] != src
            or src not in inputs
            or not src.endswith("__in")
            or src in sub_reads
            or dst in outputs
            or dst in sub_reads
            or fill not in constants
        ):
            continue
        dtype = float_dtypes.get(inputs[src].type.tensor_type.elem_type)
        value = onnx.numpy_helper.to_array(constants[fill]).reshape(-1)
        if dtype is None or constants[fill].data_type != inputs[src].type.tensor_type.elem_type:
            continue
        if value.size != 1:
            continue
        fills.append(_Fill(src, dst, float(value[0]), dtype))
        removed.add(i)
        if read_count[cond] == 1 and cond not in outputs and cond not in sub_reads:
            removed.add(isnan_of[cond][0])


def _subgraph_names(graph: onnx.GraphProto) -> set[str]:
    """Every tensor name read by a node of ``graph`` or of its nested subgraphs."""
    names: set[str] = set()
    for node in graph.node:
        names.update(node.input)
        for attr in node.attribute:
            for sub in [attr.g, *attr.graphs] if attr.HasField("g") else attr.graphs:
                names |= _subgraph_names(sub)
    return names


def _passthrough_outputs(graph: onnx.GraphProto) -> dict[str, str]:
    """Map each graph output reached from a graph input only through Identity nodes to that input.

    An input qualifies only when nothing but Identity nodes reads it or any tensor of
    its Identity chain (subgraph reads count as other readers), so it can be fed empty.
    """
    graph_outputs = {out.name for out in graph.output}
    identity_src: dict[str, str] = {}
    other_reads: set[str] = set()
    for node in graph.node:
        if node.op_type == "Identity" and node.domain in ("", "ai.onnx") and len(node.input) == 1:
            identity_src[node.output[0]] = node.input[0]
        else:
            other_reads.update(node.input)
            for attr in node.attribute:
                for sub in [attr.g, *attr.graphs] if attr.HasField("g") else attr.graphs:
                    other_reads |= _subgraph_names(sub)

    def root(name: str) -> str:
        seen: set[str] = set()
        while name in identity_src and name not in seen:
            seen.add(name)
            name = identity_src[name]
        return name

    # Group every tensor of an Identity chain under its root, to find roots read elsewhere.
    tainted = {root(name) for name in other_reads}
    input_names = {inp.name for inp in graph.input}
    result: dict[str, str] = {}
    for out in graph_outputs:
        src = root(out)
        if src != out and src in input_names and src not in tainted:
            result[out] = src
    return result


def create_session(
    model: onnx.ModelProto | str | bytes,
    providers: list[str] | None = None,
    intra_op_num_threads: int = 0,
    inter_op_num_threads: int = 1,
    optimized_model_path: str | None = None,
) -> ort.InferenceSession:
    """Create an optimised OnnxRuntime InferenceSession from a Gators ONNX model.

    Applies ``ORT_ENABLE_ALL`` graph optimisations (constant folding, op fusion,
    layout transformations) and optionally saves the pre-optimised graph to disk
    so subsequent loads skip the optimisation pass entirely.

    Parameters
    ----------
    model : onnx.ModelProto | str | bytes
        The ONNX model — a ``ModelProto`` object, a serialised byte string, or a
        file path to a ``.onnx`` file.
    providers : list[str] or None, default None
        Execution provider priority list.  ``None`` delegates to ORT's default
        (``["CPUExecutionProvider"]``).  Pass
        ``["CoreMLExecutionProvider", "CPUExecutionProvider"]`` on macOS or
        ``["CUDAExecutionProvider", "CPUExecutionProvider"]`` on CUDA hosts for
        hardware acceleration.
    intra_op_num_threads : int, default 0
        Thread count within a single operator (0 = use all available cores).  With 0,
        the private session :func:`run_session` uses is capped at
        ``_FAST_SESSION_THREADS`` threads, since it runs next to Polars' own pool and
        its many small element-wise nodes gain nothing from more.
    inter_op_num_threads : int, default 1
        Thread count for executing operators in parallel (1 = sequential, best
        for single-request latency).
    optimized_model_path : str or None, default None
        When set, ORT writes the pre-optimised ONNX graph to this path.  On
        subsequent runs you can load that file directly and skip re-optimisation.
        Saved graphs are capped at ``ORT_ENABLE_EXTENDED`` (skipping the
        hardware-specific NCHWc layout transformer) so the file stays portable
        across machines; in-memory-only sessions (no path given) still get the
        full ``ORT_ENABLE_ALL`` optimisations.

    Returns
    -------
    ort.InferenceSession
        A ready-to-use session with all graph optimisations applied.

    Examples
    --------
    >>> import polars as pl
    >>> from gators.onnx_converters import pipeline_to_onnx, create_session, run_session
    >>> from gators.pipeline import Pipeline
    >>> from gators.scalers import MinmaxScaler
    >>> X = pl.DataFrame({"A": [0.0, 5.0, 10.0]})
    >>> pipe = Pipeline(steps=[("scaler", MinmaxScaler())]).fit(X)
    >>> sess = create_session(pipeline_to_onnx(pipe))
    >>> run_session(sess, X, batch_size=10_000)["A"].to_list()
    [0.0, 0.5, 1.0]

    Pass ``optimized_model_path="pipeline_opt.onnx"`` to also save the optimised graph.
    """
    try:
        import onnxruntime as ort
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "The 'onnxruntime' package is required for inference. "
            "Install it with: pip install onnxruntime"
        ) from exc

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = intra_op_num_threads
    opts.inter_op_num_threads = inter_op_num_threads
    if optimized_model_path:
        # ORT_ENABLE_ALL enables the NCHWc layout transformer, which bakes
        # hardware-specific optimizations into the serialized graph; cap at
        # ORT_ENABLE_EXTENDED so the saved file stays portable across machines.
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
        opts.optimized_model_filepath = optimized_model_path
    else:
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    if isinstance(model, onnx.ModelProto):
        model_bytes = model.SerializeToString()
    elif isinstance(model, str):
        with open(model, "rb") as f:
            model_bytes = f.read()
    else:
        model_bytes = model

    providers = providers or ["CPUExecutionProvider"]
    session = ort.InferenceSession(model_bytes, sess_options=opts, providers=providers)

    def factory(fast_bytes: bytes) -> ort.InferenceSession:
        # The private session run_session uses; never written to optimized_model_path.
        fast_opts = ort.SessionOptions()
        fast_opts.intra_op_num_threads = intra_op_num_threads or _FAST_SESSION_THREADS
        fast_opts.inter_op_num_threads = inter_op_num_threads
        fast_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        return ort.InferenceSession(fast_bytes, sess_options=fast_opts, providers=providers)

    proto = model if isinstance(model, onnx.ModelProto) else onnx.load_from_string(model_bytes)
    session._gators_plan = _SessionPlan(session, proto, factory)
    return session


def run_session(
    session: ort.InferenceSession,
    X: pl.DataFrame,
    batch_size: int = 0,
) -> pl.DataFrame:
    """Run an ORT session on a Polars DataFrame, with optional batching.

    Automatically converts each Polars column to the tensor type declared by the
    session's input metadata, runs inference (in chunks of ``batch_size`` rows
    when requested), and returns a Polars DataFrame matching the session's output
    column names.

    Parameters
    ----------
    session : ort.InferenceSession
        A session created by :func:`create_session` or any ``ort.InferenceSession``.
    X : pl.DataFrame
        Input DataFrame.  Column names must match ``{col}__in`` for each input
        tensor declared by the session (the Gators ONNX naming convention).
    batch_size : int, default 0
        Number of rows per inference call.  ``0`` (or any value ≥ ``len(X)``)
        runs the whole DataFrame in a single call — best when memory allows.
        Use a positive value to cap peak memory usage on very large datasets.

    Returns
    -------
    pl.DataFrame
        DataFrame whose columns correspond to the session's output tensors.

    Examples
    --------
    >>> import polars as pl
    >>> from gators.onnx_converters import pipeline_to_onnx, create_session, run_session
    >>> from gators.pipeline import Pipeline
    >>> from gators.scalers import MinmaxScaler
    >>> X = pl.DataFrame({"A": [0.0, 5.0, 10.0]})
    >>> sess = create_session(pipeline_to_onnx(Pipeline(steps=[("scaler", MinmaxScaler())]).fit(X)))
    >>> result = run_session(sess, X)                  # single pass
    >>> result = run_session(sess, X, batch_size=2)    # batched
    >>> result["A"].to_list()
    [0.0, 0.5, 1.0]
    """
    plan = getattr(session, "_gators_plan", None)
    if not isinstance(plan, _SessionPlan):
        plan = _SessionPlan(session, None)

    feed_cols, looked_up = plan.prepare(X)
    # Pass-through outputs come straight from the converted inputs; ORT gets them empty.
    passthrough = {out: col for out, col in plan.passthrough.items() if col in feed_cols}
    skipped = {f"{col}__in" for col in passthrough.values()}
    run_cols = [
        series.alias(f"{col}__in")
        for col, series in feed_cols.items()
        if f"{col}__in" in plan.fed_inputs and f"{col}__in" not in skipped
    ]
    run_cols += looked_up
    fetched = {
        name: plan.decoders[name].source if name in plan.decoders else name
        for name in plan.output_names
        if name not in passthrough
    }
    fetch = list(dict.fromkeys(fetched.values()))
    empty_feeds = {name: plan.empty_feeds[name] for name in skipped}
    session = plan.session

    def run(cols: list[pl.Series]) -> list:
        if not fetch:
            return []
        feed = {s.name: s.to_numpy(allow_copy=True) for s in cols}
        return session.run(fetch, feed | empty_feeds)

    n = len(X)
    effective_batch = batch_size if 0 < batch_size < n else n
    if effective_batch >= n:
        computed = dict(zip(fetch, run(run_cols), strict=True))
    else:
        parts = [
            run([s.slice(start, effective_batch) for s in run_cols])
            for start in range(0, n, effective_batch)
        ]
        computed = {
            name: np.concatenate([part[i] for part in parts]) for i, name in enumerate(fetch)
        }

    result = pl.DataFrame(
        [
            feed_cols[passthrough[name]].alias(name)
            if name in passthrough
            else pl.Series(name, computed[fetched[name]])
            for name in plan.output_names
        ]
    )
    decoded = [plan.decoder_exprs[name] for name in fetched if name in plan.decoder_exprs]
    return result.with_columns(decoded) if decoded else result
