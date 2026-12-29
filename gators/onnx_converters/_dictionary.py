# SPDX-License-Identifier: Apache-2.0
"""Evaluation of the string parts of a graph on the distinct values of its inputs.

ONNX Runtime copies every string into a ``std::string``, so splitting, comparing or
concatenating a column costs far more than hashing it. The nodes that compute row by row
from string inputs only (a *block*) give the same result for equal strings:
``run_session`` runs them once per distinct value and looks the results up in Polars.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import onnx
import onnx.numpy_helper
import polars as pl
from onnx import TensorProto

if TYPE_CHECKING:
    import onnxruntime as ort

# Below this many rows a block runs on the rows themselves.
_MIN_ROWS = 64
# Largest dictionary (distinct values, or combinations for several columns) kept between runs.
_MAX_CACHED = 10_000
# Rows sampled to tell a column of repeated strings. Values repeated over a long column can
# still be mostly distinct in the sample, so the whole column is counted before giving up.
_SAMPLE = 1_000
# Fed to the blocks a run has no use for. Not an empty array or string: `Startswith` graphs
# exported by gators 1.4 fail on them.
_UNUSED = np.array(["a"], dtype=object)


# ── Which nodes work row by row ───────────────────────────────────────────────


class _Tensor(NamedTuple):
    """What is known of a tensor computed from string inputs and constants only.

    ``kind`` is ``row`` (axis 0 follows the rows), ``const`` (an initializer), ``batch``
    (the same for all rows, such as a width), ``shape`` (the shape of a ``row`` tensor of
    rank ``size``) or ``dims`` (a vector of ``size`` dimensions starting with the number of
    rows). With ``extra``, a constant row follows those of the batch.
    """

    kind: str
    rank: int
    elem: int
    size: int = 0
    value: Any = None
    sources: frozenset[str] = frozenset()
    textual: bool = False  # depends on the text itself, not only on a lookup of it
    extra: bool = False


_ELEMENTWISE = frozenset(
    "Abs Add And Cast Ceil Clip Div Equal Exp Floor Greater GreaterOrEqual Identity IsNaN Less "
    "LessOrEqual Log Max Min Mul Neg Not Or RegexFullMatch Relu Sign Sqrt StringConcat Sub Sum "
    "Where".split()
)
_TO_BOOL = frozenset(
    "And Equal Greater GreaterOrEqual IsNaN Less LessOrEqual Not Or RegexFullMatch".split()
)
_REDUCE = frozenset("ReduceMax ReduceMean ReduceMin ReduceSum".split())


def node_attrs(node: onnx.NodeProto) -> dict[str, Any]:
    """Return a node's attributes as Python values, with byte strings decoded."""

    def decode(value: Any) -> Any:
        if isinstance(value, bytes):
            return value.decode("utf-8")
        if isinstance(value, list):
            return [decode(v) for v in value]
        return value

    return {attr.name: decode(onnx.helper.get_attribute_value(attr)) for attr in node.attribute}


def is_static_lookup(node: onnx.NodeProto) -> bool:
    """Whether ``node`` maps distinct strings to numbers, which Polars does on any column."""
    if (node.op_type, node.domain) != ("LabelEncoder", "ai.onnx.ml"):
        return False
    attrs = node_attrs(node)
    keys = attrs.get("keys_strings")
    values = attrs.get("values_int64s") or attrs.get("values_floats")
    return bool(keys and values and len(values) == len(keys) == len(set(keys)))


def _ints(tensor: _Tensor) -> list[int] | None:
    return None if tensor.value is None else [int(v) for v in tensor.value.reshape(-1)]


def _elementwise(op: str, args: list[_Tensor]) -> int | None:
    """Rank of an elementwise result, or None when broadcasting could mix rows."""
    ranks = {t.rank for t in args if t.kind == "row"}
    if len(ranks) != 1:
        return None
    rank = ranks.pop()
    for t in args:
        if t.kind == "row" or t.rank < rank:
            continue
        if t.kind != "const" or t.rank > rank or t.value.shape[0] != 1:
            return None
    return rank


def _infer(node: onnx.NodeProto, known: dict[str, _Tensor]) -> list[_Tensor] | None:
    """The outputs of ``node``, or None when it is not known to work row by row."""
    args = [known[name] for name in node.input if name]
    aligned = [t for t in args if t.kind in ("row", "shape", "dims")]
    if len({t.extra for t in aligned}) > 1:
        return None
    if [t.kind for t in args] == ["row", "const"] and node.op_type == "Concat":
        first, last = args
        if node_attrs(node)["axis"] == 0 and not first.extra and first.rank == last.rank:
            return (
                [_Tensor("row", first.rank, first.elem, extra=True)]
                if len(last.value) == 1
                else None
            )
    if [t.kind for t in args] == ["row", "const", "const"] and node.op_type == "Slice":
        first, begin, end = args
        if first.extra and (_ints(begin), _ints(end)) == ([0], [-1]):
            return [_Tensor("row", first.rank, first.elem)]
    outs = _infer_aligned(node, known)
    if outs is None or not any(t.extra for t in aligned):
        return outs
    return [t if t.kind == "batch" else t._replace(extra=True) for t in outs]


def _infer_aligned(node: onnx.NodeProto, known: dict[str, _Tensor]) -> list[_Tensor] | None:
    """``_infer`` for a node whose arguments and outputs all have the same rows."""
    args = [known[name] for name in node.input if name]
    op, attrs, first = node.op_type, node_attrs(node), args[0] if args else None
    if first is None:
        return None
    kinds = [t.kind for t in args]
    if op == "Loop":
        return _infer_loop(node, args, attrs["body"], known)
    if op in _ELEMENTWISE and set(kinds) <= {"batch", "const"} and "batch" in kinds:
        elem = attrs["to"] if op == "Cast" else TensorProto.BOOL if op in _TO_BOOL else first.elem
        return [_Tensor("batch", max(t.rank for t in args), elem)]
    if op in _ELEMENTWISE:
        rank = _elementwise(op, args)
        if rank is None:
            return None
        same = args[1].elem if op == "Where" else first.elem
        elem = attrs["to"] if op == "Cast" else TensorProto.BOOL if op in _TO_BOOL else same
        return [_Tensor("row", rank, elem)]
    if op == "LabelEncoder" and kinds == ["row"]:
        coded = (
            TensorProto.STRING
            if "values_strings" in attrs
            else TensorProto.INT64
            if "values_int64s" in attrs
            else TensorProto.FLOAT
            if "values_floats" in attrs
            else None
        )
        return None if coded is None else [_Tensor("row", first.rank, coded)]
    if op == "StringNormalizer" and kinds == ["row"] and first.rank == 1:
        return None if attrs.get("stopwords") else [_Tensor("row", 1, first.elem)]
    if op == "StringSplit" and kinds == ["row"]:
        rank = first.rank
        return [_Tensor("row", rank + 1, first.elem), _Tensor("row", rank, TensorProto.INT64)]
    if op == "TfIdfVectorizer" and kinds == ["row"] and first.rank == 2:
        return [_Tensor("row", 2, TensorProto.FLOAT)]
    if op == "Shape" and kinds == ["row"] and not attrs:
        return [_Tensor("shape", 1, TensorProto.INT64, size=first.rank)]
    if op == "Range" and kinds == ["const", "batch", "const"]:
        return [_Tensor("batch", 1, first.elem)]
    if op == "Expand" and kinds == ["const", "dims"] and first.value.size == 1:
        return [_Tensor("row", args[1].size, first.elem)]
    if op in ("Squeeze", "Unsqueeze", "Reshape") or op in _REDUCE:
        axes = _ints(args[1]) if len(args) == 2 else None
        return _infer_axes(op, first, axes, attrs)
    if op == "TopK" and kinds[0] == "row" and kinds[1] != "row" and first.rank == 2:
        if attrs.get("axis", -1) not in (1, -1):
            return None
        return [_Tensor("row", 2, first.elem), _Tensor("row", 2, TensorProto.INT64)]
    if op == "GatherElements" and kinds == ["row", "row"] and first.rank == 2:
        return [_Tensor("row", 2, first.elem)] if attrs.get("axis") == 1 else None
    if op == "Slice" and first.kind == "shape":
        begin, end = _ints(args[1]), _ints(args[2])
        if len(args) == 3 and begin and end and 0 < begin[0] < end[0]:
            return [_Tensor("batch", 1, first.elem)]
        return None
    if op == "Gather":
        return _infer_gather(first, args[1], attrs.get("axis", 0))
    if op == "Concat":
        return _infer_concat(args, attrs["axis"])
    return None


def _infer_axes(
    op: str, first: _Tensor, axes: list[int] | None, attrs: dict[str, Any]
) -> list[_Tensor] | None:
    """Squeeze, Unsqueeze, Reshape to one axis, and reductions."""
    if op == "Reshape":
        return (
            [first._replace(rank=1)] if (first.kind, first.rank, axes) == ("row", 1, [-1]) else None
        )
    if op == "Squeeze" and first.kind == "batch" and axes in (None, [0]):
        return [first._replace(rank=0)]
    if not axes or first.kind != "row":
        return None
    if op == "Unsqueeze":
        if len(axes) != 1 or not 0 < axes[0] <= first.rank:
            return None
        return [_Tensor("row", first.rank + 1, first.elem)]
    axes = [a + first.rank if a < 0 else a for a in axes]
    if 0 in axes:
        return None
    kept = op != "Squeeze" and attrs.get("keepdims", 1)
    return [_Tensor("row", first.rank - (0 if kept else len(axes)), first.elem)]


def _infer_gather(data: _Tensor, index: _Tensor, axis: int) -> list[_Tensor] | None:
    if data.kind == "shape":
        where = _ints(index)
        if where is None or len(where) != 1:
            return None
        if where[0] == 0:
            return [_Tensor("dims", index.rank, data.elem, size=1)]
        return [_Tensor("batch", index.rank, data.elem)] if where[0] > 0 else None
    if data.kind == "row" and axis > 0 and index.kind in ("const", "batch"):
        return [_Tensor("row", data.rank - 1 + index.rank, data.elem)]
    if data.kind == "const" and axis == 0 and index.kind == "row":
        return [_Tensor("row", index.rank + data.rank - 1, data.elem)]
    return None


def _infer_concat(args: list[_Tensor], axis: int) -> list[_Tensor] | None:
    kinds = {t.kind for t in args}
    first = args[0]
    if axis == 0 and first.kind == "dims" and kinds <= {"dims", "const"}:
        if any(t.kind == "dims" for t in args[1:]) or any(t.rank != 1 for t in args):
            return None
        return [first._replace(size=1 + sum(t.value.size for t in args[1:]))]
    if axis != 1 or any(t.rank != 2 for t in args):
        return None
    if kinds == {"row"}:
        return [_Tensor("row", 2, first.elem)]
    return None


def _infer_loop(
    node: onnx.NodeProto, args: list[_Tensor], body: onnx.GraphProto, known: dict[str, _Tensor]
) -> list[_Tensor] | None:
    """A Loop whose state follows the rows and whose length does not depend on one row."""
    names = [inp.name for inp in body.input]
    states = [known[name] for name in node.input[2:]]
    trips = known.get(node.input[0])
    if trips is None or trips.kind not in ("const", "batch") or not states:
        return None
    if any(t.kind != "row" for t in states) or len(node.output) != len(states):
        return None
    inner = dict(known)
    inner.update({init.name: _constant(init) for init in body.initializer})
    inner[names[0]] = _Tensor("batch", 0, TensorProto.INT64)
    inner[names[1]] = _Tensor("batch", 0, TensorProto.BOOL)
    inner.update(zip(names[2:], states, strict=True))
    for sub in body.node:
        if any(name and name not in inner for name in sub.input):
            return None
        if sub.op_type == "Identity" and inner[sub.input[0]].kind != "row":
            inner[sub.output[0]] = inner[sub.input[0]]
            continue
        outs = _infer(sub, inner)
        if outs is None:
            return None
        inner.update(zip(sub.output, outs, strict=False))
    ends = [inner.get(out.name) for out in body.output]
    if ends[0] is None or ends[0].kind not in ("batch", "const"):
        return None
    for end, state in zip(ends[1:], states, strict=True):
        if end is None or (end.kind, end.rank, end.elem) != ("row", state.rank, state.elem):
            return None
    return [_Tensor("row", t.rank, t.elem) for t in states]


def _constant(init: onnx.TensorProto) -> _Tensor:
    value = onnx.numpy_helper.to_array(init)
    return _Tensor("const", value.ndim, init.data_type, value=value)


def subgraph_reads(node: onnx.NodeProto) -> set[str]:
    """Every tensor name read inside the subgraphs of ``node``."""
    names: set[str] = set()
    for attr in node.attribute:
        for sub in [attr.g, *attr.graphs] if attr.HasField("g") else attr.graphs:
            for inner in sub.node:
                names.update(inner.input)
                names |= subgraph_reads(inner)
    return names


# ── Splitting a graph ─────────────────────────────────────────────────────────


class Block(NamedTuple):
    """Row-aligned tensors computed from the string inputs ``sources`` only."""

    sources: tuple[str, ...]  # graph inputs
    targets: tuple[str, ...]  # tensors the rest of the graph reads, or graph outputs


class BlockGroup(NamedTuple):
    """Blocks computed by one model.

    ONNX Runtime executes every node of a session, so blocks share a model only when the
    lengths of their inputs are independent: each has a single source, not the same one.
    """

    blocks: list[Block]
    model: onnx.ModelProto


def _separable(tensor: _Tensor) -> bool:
    """Whether Polars can hold ``tensor`` and hand it to the rest of the graph."""
    numeric = (TensorProto.INT64, TensorProto.FLOAT, TensorProto.DOUBLE)
    return (tensor.kind, tensor.extra) == ("row", False) and (
        tensor.rank == 1 or tensor.rank == 2 and tensor.elem in numeric
    )


def _analyse(
    graph: onnx.GraphProto, excluded: set[str]
) -> tuple[dict[str, _Tensor], set[int], set[str]]:
    """Known tensors, indices of the textual nodes, and inputs whose text cannot be split off."""
    known = {init.name: _constant(init) for init in graph.initializer}
    raw = set()
    for inp in graph.input:
        kind = inp.type.tensor_type
        if (
            inp.name.endswith("__in")
            and inp.name not in excluded
            and kind.elem_type == TensorProto.STRING
            and len(kind.shape.dim) == 1
        ):
            raw.add(inp.name)
            known[inp.name] = _Tensor(
                "row", 1, TensorProto.STRING, sources=frozenset([inp.name]), textual=True
            )
    textual: set[int] = set()
    refused: set[str] = set()
    for i, node in enumerate(graph.node):
        if node.op_type == "Constant" and node.attribute[0].name == "value":
            known[node.output[0]] = _constant(node.attribute[0].t)
            continue
        reads = {name for name in node.input if name} | subgraph_reads(node)
        args = [known[name] for name in reads if name in known]
        sources = frozenset().union(*(t.sources for t in args))
        if not sources:
            continue
        copy = node.op_type == "Identity" and node.input[0] in raw
        outs = None
        if not copy and all(name in known for name in node.input if name):
            outs = _infer(node, known)
        if outs is None:
            for t in args:
                if t.textual and not _separable(t):
                    refused |= t.sources
            continue
        text = any(t.textual for t in args)
        if node.input[0] in raw and is_static_lookup(node):
            text = False
        if text:
            textual.add(i)
        for name, out in zip(node.output, outs, strict=False):
            known[name] = out._replace(sources=sources, textual=text)
    for out in graph.output:
        result = known.get(out.name)
        if result is None or not result.textual:
            continue
        if (result.kind, result.rank, result.extra) != ("row", 1, False):
            refused |= result.sources
    return known, textual, refused


def split_blocks(
    model: onnx.ModelProto,
) -> tuple[list[BlockGroup], dict[str, tuple[int, int]], set[int]]:
    """Find the blocks of ``model``.

    Returns the blocks with the models computing them, the element type and rank of each
    target, and the indices of the nodes the blocks replace.
    """
    graph = model.graph
    excluded: set[str] = set()
    while True:
        known, textual, refused = _analyse(graph, excluded)
        if not refused:
            break
        excluded |= refused
    wanted = {out.name for out in graph.output}
    for i, node in enumerate(graph.node):
        if i not in textual:
            wanted |= set(node.input) | subgraph_reads(node)
    grouped: dict[frozenset[str], list[str]] = {}
    for i in sorted(textual):
        for name in graph.node[i].output:
            if name in wanted:
                grouped.setdefault(known[name].sources, []).append(name)
    blocks = [Block(tuple(sorted(s)), tuple(t)) for s, t in grouped.items()]
    single = [block for block in blocks if len(block.sources) == 1]
    groups = [
        BlockGroup(group, _block_model(model, group, known))
        for group in [single, *([block] for block in blocks if len(block.sources) > 1)]
        if group
    ]
    targets = {n: (known[n].elem, known[n].rank) for block in blocks for n in block.targets}
    return groups, targets, textual


def _block_model(
    model: onnx.ModelProto, blocks: list[Block], known: dict[str, _Tensor]
) -> onnx.ModelProto:
    """The part of ``model`` computing the targets of ``blocks`` from their sources."""
    targets = [name for block in blocks for name in block.targets]
    kept = live_nodes(model.graph.node, targets)
    reads = {name for node in kept for name in (*node.input, *subgraph_reads(node))}
    # Blocks run on dictionaries of different lengths, so no two dimensions share a name.
    part = onnx.helper.make_graph(
        kept,
        model.graph.name,
        [tensor_info(n, TensorProto.STRING, 1) for block in blocks for n in block.sources],
        [tensor_info(n, known[n].elem, known[n].rank) for n in targets],
        [init for init in model.graph.initializer if init.name in reads],
    )
    return onnx.helper.make_model(
        part,
        opset_imports=model.opset_import,
        ir_version=model.ir_version,
        functions=model.functions,
    )


def tensor_info(name: str, elem: int, rank: int) -> onnx.ValueInfoProto:
    """Value info of a tensor whose dimensions are all unknown."""
    return onnx.helper.make_tensor_value_info(name, elem, [None] * rank)


def live_nodes(nodes: Iterable[onnx.NodeProto], wanted: Iterable[str]) -> list[onnx.NodeProto]:
    """The nodes needed to compute the tensors ``wanted``, in order."""
    needed = set(wanted)
    kept = []
    for node in reversed(list(nodes)):
        if needed.intersection(node.output):
            kept.append(node)
            needed |= set(node.input) | subgraph_reads(node)
    return kept[::-1]


# ── Running the blocks ────────────────────────────────────────────────────────


class _Dictionary(NamedTuple):
    """The targets of a block for each combination of the distinct values of its sources."""

    values: tuple[pl.Series, ...]
    table: pl.DataFrame


class BlockRunner:
    """Runs the blocks of a graph, keeping the dictionaries met so far."""

    def __init__(
        self, groups: list[BlockGroup], factory: Callable[[bytes], ort.InferenceSession]
    ) -> None:
        self.groups = [group.blocks for group in groups]
        self.blocks = [block for group in groups for block in group.blocks]
        self.sources = tuple(dict.fromkeys(n for block in self.blocks for n in block.sources))
        self._models = [group.model.SerializeToString() for group in groups]
        self._factory = factory
        self._sessions: dict[int, ort.InferenceSession] = {}
        self._cache: dict[Block, _Dictionary] = {}

    def _tables(self, requests: dict[Block, tuple[pl.Series, ...]]) -> dict[Block, pl.DataFrame]:
        """The targets of each block on the given source values."""
        tables = {}
        for i, group in enumerate(self.groups):
            asked = [block for block in group if block in requests]
            if not asked:
                continue
            if i not in self._sessions:
                self._sessions[i] = self._factory(self._models[i])
            feeds = {name: _UNUSED for block in group for name in block.sources}
            for block in asked:
                for name, series in zip(block.sources, requests[block], strict=True):
                    feeds[name] = series.to_numpy(allow_copy=True)
            targets = [name for block in asked for name in block.targets]
            found = dict(zip(targets, self._sessions[i].run(targets, feeds), strict=True))
            for block in asked:
                tables[block] = pl.DataFrame([pl.Series(n, found[n]) for n in block.targets])
        return tables

    def run(self, columns: dict[str, pl.Series], batch: int) -> dict[str, pl.Series]:
        """Targets of every block for the null-free string ``columns`` (keyed by graph input).

        Blocks not worth a dictionary run on the rows, at most ``batch`` at a time.
        """
        height = len(next(iter(columns.values())))
        if not height:  # StringNormalizer refuses zero rows
            one = pl.Series(_UNUSED, dtype=pl.String)
            found = self.run(dict.fromkeys(columns, one), 1)
            return {name: series.head(0) for name, series in found.items()}
        coded: dict[Block, tuple[_Dictionary | None, tuple[pl.Series, ...], pl.Series]] = {}
        if height >= _MIN_ROWS:
            codes = {name: self._encode(name, columns[name]) for name in self.sources}
            for block in self.blocks:
                parts = [part for name in block.sources if (part := codes[name]) is not None]
                size = math.prod(len(part[0]) for part in parts)
                if len(parts) < len(block.sources) or size > max(_MAX_CACHED, height // 2):
                    continue
                values = tuple(part[0] for part in parts)
                code = parts[0][1]
                for part in parts[1:]:
                    code = code * len(part[0]) + part[1]
                cached = self._cache.get(block)
                if cached is not None and any(
                    a is not b for a, b in zip(cached.values, values, strict=True)
                ):
                    cached = None
                coded[block] = (cached, values, code)
        result: dict[str, pl.Series] = {}
        fresh = {block: values for block, (cached, values, _) in coded.items() if cached is None}
        tables = {block: cached.table for block, (cached, _, _) in coded.items() if cached}
        tables |= self._tables(
            {block: v if len(v) == 1 else _product(v) for block, v in fresh.items()}
        )
        for block, values in fresh.items():
            if tables[block].height <= _MAX_CACHED:
                self._cache[block] = _Dictionary(values, tables[block])
        for block, (_, _, code) in coded.items():
            result.update((s.name, s) for s in tables[block][code].get_columns())

        direct = [block for block in self.blocks if block not in coded]
        if direct:
            chunks = [
                self._tables(
                    {
                        block: tuple(columns[name].slice(start, batch) for name in block.sources)
                        for block in direct
                    }
                )
                for start in range(0, height, batch)
            ]
            for block in direct:
                table = chunks[0][block]
                if len(chunks) > 1:
                    table = pl.concat([chunk[block] for chunk in chunks], rechunk=True)
                result.update((s.name, s) for s in table.get_columns())
        return result

    def _encode(self, name: str, column: pl.Series) -> tuple[pl.Series, pl.Series] | None:
        """Distinct values of ``column`` and the position of each row's value among them.

        The values are those of the last dictionary when it covers the column. None when
        most values are distinct.
        """
        sample = column.gather_every(max(len(column) // _SAMPLE, 1)).head(_SAMPLE)
        if sample.n_unique() > len(sample) // 2 and column.n_unique() > len(column) // 2:
            return None
        known = next(
            (
                cached.values[block.sources.index(name)]
                for block, cached in list(self._cache.items())
                if name in block.sources
            ),
            None,
        )
        if known is not None:
            code = _positions(column, known)
            if not code.null_count():
                return known, code
        values = column.unique()
        if known is not None and len(known) + len(values) <= _MAX_CACHED:
            values = pl.concat([known, values]).unique()
        if len(values) > len(column) // 2:
            return None
        return values, _positions(column, values)


def _positions(column: pl.Series, values: pl.Series) -> pl.Series:
    index = pl.Series(range(len(values)), dtype=pl.UInt32)
    return column.replace_strict(values, index, default=None, return_dtype=pl.UInt32)


def _product(values: tuple[pl.Series, ...]) -> tuple[pl.Series, ...]:
    """Every combination of ``values``, the last one varying fastest."""
    sizes = [len(v) for v in values]
    grid = np.indices(sizes, dtype=np.uint32).reshape(len(sizes), -1)
    return tuple(v.gather(pl.Series(g)) for v, g in zip(values, grid, strict=True))
