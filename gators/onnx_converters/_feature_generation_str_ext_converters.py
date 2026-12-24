# SPDX-License-Identifier: Apache-2.0
"""ONNX converters for string transformers built on ``onnxruntime-extensions``.

Importing this module registers all of its converters. The standard ONNX op set cannot
measure, slice or tokenise a string, so these converters use the string custom ops of
``onnxruntime-extensions`` (domain ``ai.onnx.contrib``). Exporting needs ``onnx`` only;
the runtime that *loads* the model must register the custom-op library
(``create_session`` does so when the model needs it).

Supported
---------
Length               : StringLength
ExtractSubstring     : StringRegexReplace, removing the prefix then the suffix
Occurrences          : characters removed by StringRegexReplace / substring length
CharacterStatistics  : same count per character class; tokenised characters → Unique
WordStatistics       : StringRegexSplitWithOffsets → ScatterElements per row
NGram                : StringRegexReplace, or a look-ahead StringECMARegexReplace for
                       n-grams that can overlap themselves ("aa", "aba")
RegexExtractFeatures : StringRegexReplace keeping one group, where the pattern matches
StringSimilarity     : characters → integer matrix → Loop over the dynamic programme
PatternDetector      : RegexFullMatch (standard op set, no custom op)

Notes
-----
ONNX string tensors have no null, so a null reaches the graph as ``""`` and an extracted
string that is null in Polars is ``""`` in ONNX. ``Length`` of a null is therefore 0, and
``StringSimilarity`` scores a null as an empty string.

The custom ops use RE2, where ``\\d``, ``\\s`` and ``\\w`` are ASCII-only while Polars'
engine follows Unicode; :func:`_to_re2` rewrites them. ``\\b`` has no Unicode form in RE2,
so it differs next to non-ASCII letters.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

import numpy as np

from ..feature_generation_str.character_statistics import CharacterStatistics
from ..feature_generation_str.extract_substring import ExtractSubstring
from ..feature_generation_str.length import Length
from ..feature_generation_str.ngram import NGram
from ..feature_generation_str.occurrences import Occurrences, _safe_substring_name
from ..feature_generation_str.pattern_detector import PatternDetector
from ..feature_generation_str.regex_extract_features import RegexExtractFeatures
from ..feature_generation_str.string_similarity import StringSimilarity
from ..feature_generation_str.word_statistics import WordStatistics
from ._converters import (
    get_input_onnx_type,
    get_output_onnx_type,
    to_onnx_nodes,
)
from ._exceptions import OnnxNotSupportedError

try:
    import onnx
    import onnx.helper as oh
    import onnx.numpy_helper as onh
    from onnx import TensorProto
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "The 'onnx' package is required for ONNX export. Install it with: pip install gators[onnx]"
    ) from exc

CUSTOM_DOMAIN = "ai.onnx.contrib"
"""Operator domain of the ``onnxruntime-extensions`` custom ops."""

# What Rust's (Unicode) \s and \w match, written for the inside of an RE2 character class.
_SPACE = r"\t\n\v\f\r \x{85}\x{A0}\x{1680}\x{2000}-\x{200A}\x{2028}\x{2029}\x{202F}\x{205F}\x{3000}"
_WORD = r"\p{L}\p{Nl}\p{M}\p{Nd}\p{Pc}\x{200C}\x{200D}\x{24B6}-\x{24E9}"

_RE2_MAX_REPEAT = 1000


class _Graph:
    """Collects nodes and initializers under names that start with ``prefix``."""

    def __init__(self, prefix: str) -> None:
        self.prefix = prefix
        self.nodes: list[onnx.NodeProto] = []
        self.initializers: list[onnx.TensorProto] = []

    def _name(self) -> str:
        return f"{self.prefix}__s{len(self.nodes) + len(self.initializers)}"

    def ints(self, values: Any) -> str:
        """Add an int64 constant."""
        name = self._name()
        self.initializers.append(onh.from_array(np.array(values, dtype=np.int64), name=name))
        return name

    def floats(self, values: Any) -> str:
        """Add a float64 constant."""
        name = self._name()
        self.initializers.append(onh.from_array(np.array(values, dtype=np.float64), name=name))
        return name

    def text(self, value: str) -> str:
        """Add a one-element string constant."""
        name = self._name()
        data: list[Any] = [value.encode()]
        self.initializers.append(oh.make_tensor(name, TensorProto.STRING, [1], data))
        return name

    def multi(self, op: str, inputs: Sequence[str], n_outputs: int, **attrs: Any) -> list[str]:
        """Add a node with several outputs."""
        name = self._name()
        outputs = [f"{name}_{i}" for i in range(n_outputs)]
        self.nodes.append(oh.make_node(op, list(inputs), outputs, **attrs))
        return outputs

    def op(self, op: str, *inputs: str, out: str | None = None, **attrs: Any) -> str:
        """Add a node with one output (named ``out`` when given)."""
        out = out or self._name()
        self.nodes.append(oh.make_node(op, list(inputs), [out], **attrs))
        return out

    def cast(self, x: str, to: int, out: str | None = None) -> str:
        return self.op("Cast", x, out=out, to=to)

    def length(self, x: str) -> str:
        """Characters per string."""
        return self.op("StringLength", x, domain=CUSTOM_DOMAIN)

    def replace(self, x: str, pattern: str, by: str = "") -> str:
        """Replace every match of an RE2 ``pattern``."""
        return self.op(
            "StringRegexReplace", x, self.text(pattern), self.text(by), domain=CUSTOM_DOMAIN
        )

    def removed(self, x: str, length: str, pattern: str) -> str:
        """Number of characters of ``x`` that belong to a match of ``pattern``."""
        return self.op("Sub", length, self.length(self.replace(x, pattern)))

    def ratio(self, num: str, den: str, otherwise: float = 0.0) -> str:
        """``num / den`` as float64, ``otherwise`` where ``den`` is 0."""
        one = self.ints(1)
        safe = self.op("Max", den, one)
        value = self.op(
            "Div", self.cast(num, TensorProto.DOUBLE), self.cast(safe, TensorProto.DOUBLE)
        )
        positive = self.op("Greater", den, self.ints(0))
        return self.op("Where", positive, value, self.floats(otherwise))


class _Tokens:
    """Tokens of a string tensor: their text, row, and count per row."""

    def __init__(self, g: _Graph, x: str, delimiter: str, keep: str) -> None:
        self.g = g
        self.text, _, _, offsets = g.multi(
            "StringRegexSplitWithOffsets",
            [x, g.text(delimiter), g.text(keep)],
            4,
            domain=CUSTOM_DOMAIN,
        )
        zero, one, end = g.ints([0]), g.ints([1]), g.ints([np.iinfo(np.int64).max])
        self.n_rows = g.op("Shape", x)
        self.n_tokens = g.op("Shape", self.text)
        self.starts = g.op("Slice", offsets, zero, self.n_rows)
        stops = g.op("Slice", offsets, one, end)
        self.counts = g.op("Sub", stops, self.starts)
        # A token's row is the number of rows that stop at or before it.
        marks = g.op(
            "ScatterElements",
            g.op("Expand", zero, g.op("Add", self.n_tokens, one)),
            stops,
            g.op("Expand", one, self.n_rows),
            reduction="add",
        )
        self.rows = g.op("Slice", g.op("CumSum", marks, g.ints(0)), zero, self.n_tokens)

    def per_row(self, values: str, reduction: str, rows: str | None = None, start: int = 0) -> str:
        """Reduce one value per token to one value per row (``start`` for empty rows)."""
        g = self.g
        base = g.op("Expand", g.ints([start]), self.n_rows)
        return g.op("ScatterElements", base, rows or self.rows, values, reduction=reduction)

    def ids(self) -> str:
        """An integer per distinct token text."""
        return self.g.multi("Unique", [self.text], 4)[2]

    def n_unique(self) -> str:
        """Number of distinct tokens per row."""
        g = self.g
        size = g.op("Max", self.n_tokens, g.ints([1]))
        key = g.op("Add", g.op("Mul", self.rows, size), self.ids())
        pairs = g.multi("Unique", [key], 1)[0]
        ones = g.op("Expand", g.ints([1]), g.op("Shape", pairs))
        return self.per_row(ones, "add", rows=g.op("Div", pairs, size))


def _characters(g: _Graph, x: str) -> _Tokens:
    return _Tokens(g, x, r"([\s\S])", r"[\s\S]")


# ── column types ──────────────────────────────────────────────────────────────


def _string_sources(transformer: Any) -> set[str]:
    if isinstance(transformer, StringSimilarity):
        return {*transformer.subset_a, *transformer.subset_b}
    return set(transformer._subset or [])


def _input_type(transformer: Any, col: str) -> int:
    if col in _string_sources(transformer):
        return TensorProto.STRING
    return get_input_onnx_type.dispatch(object)(transformer, col)


def _output_type(transformer: Any, col: str) -> int:
    if col in getattr(transformer, "_output_dtypes", {}):
        # Counts and scores are FLOAT whatever float_datatype is, as for Contains.
        is_text = isinstance(transformer, ExtractSubstring | RegexExtractFeatures)
        return TensorProto.STRING if is_text else TensorProto.FLOAT
    return _input_type(transformer, col)


for _cls in (
    CharacterStatistics,
    ExtractSubstring,
    Length,
    NGram,
    Occurrences,
    PatternDetector,
    RegexExtractFeatures,
    StringSimilarity,
    WordStatistics,
):
    get_input_onnx_type.register(_cls, _input_type)
    get_output_onnx_type.register(_cls, _output_type)


def _start(input_names: dict[str, str], output_names: dict[str, str], transformer: Any) -> _Graph:
    """Return a graph that already passes the untouched columns through."""
    g = _Graph(f"__str_{next(iter(output_names.values()), 'out')}")
    generated = {name for names in transformer._column_mapping.values() for name in names}
    for col, tensor in input_names.items():
        if col in output_names and col not in generated:
            g.op("Identity", tensor, out=output_names[col])
    return g


# ── regular expressions ───────────────────────────────────────────────────────


def _to_re2(pattern: str, keep: str | None = None) -> str:
    """Rewrite a Polars (Rust ``regex``) pattern for RE2, or raise if it cannot be.

    ``\\d``, ``\\s`` and ``\\w`` become explicit Unicode classes. Every capture group turns
    into a plain group, except the one named ``keep``, which becomes group 1.
    """

    def unsupported(what: str) -> OnnxNotSupportedError:
        return OnnxNotSupportedError(
            f"The regular expression {pattern!r} uses {what}, which has no equivalent in RE2, "
            "the engine of the ONNX string ops."
        )

    positive = {"d": r"\p{Nd}", "s": _SPACE, "w": _WORD}
    out: list[str] = []
    i, in_class = 0, False
    while i < len(pattern):
        char, rest = pattern[i], pattern[i:]
        if char == "\\" and len(rest) > 1:
            code = rest[1]
            if code in "dsw":
                out.append(positive[code] if in_class else f"[{positive[code]}]")
            elif code == "D":
                out.append(r"\P{Nd}")
            elif code in "SW":
                if in_class:
                    raise unsupported(f"\\{code} inside a character class")
                out.append(f"[^{positive[code.lower()]}]")
            elif code in "uU<>" or rest.startswith((r"\b{", r"\B{")):
                raise unsupported(f"\\{code}{'{...}' if code in 'bB' else ''}")
            else:
                out.append(rest[:2])
            i += 2
        elif in_class:
            if rest.startswith("[:"):
                stop = rest.index(":]") + 2 if ":]" in rest else 2
                out.append(rest[:stop])
                i += stop
                continue
            if char == "[" or rest[:2] in ("&&", "--", "~~"):
                raise unsupported("nested classes or class set operations")
            in_class = char != "]"
            out.append(char)
            i += 1
        elif char == "[":
            in_class = True
            opening = re.match(r"\[\^?\]?", rest).group()  # type: ignore[union-attr]
            # A "]" right after the opening is a literal.
            out.append(opening.replace("]", r"\]"))
            i += len(opening)
        elif char == "(":
            named = re.match(r"\(\?P?<([^>]+)>", rest)
            flags = re.match(r"\(\?([A-Za-z-]+)[:)]", rest)
            if named:
                out.append("(" if named.group(1) == keep else "(?:")
                i += named.end()
            elif flags or rest.startswith("(?:"):
                if flags and set(flags.group(1)) - set("imsU-"):
                    raise unsupported(f"the inline flags {flags.group(1)!r}")
                out.append("(")
                i += 1
            else:
                out.append("(?:")
                i += 1
        else:
            out.append(char)
            i += 1
    return "".join(out)


def _repeat_any(count: int) -> str:
    """RE2 pattern for up to ``count`` characters (one repeat is capped at 1000)."""
    sizes = [min(_RE2_MAX_REPEAT, count - i) for i in range(0, count, _RE2_MAX_REPEAT)]
    return "".join(f".{{0,{size}}}" for size in sizes)


@to_onnx_nodes.register(RegexExtractFeatures)
def _regex_extract_to_onnx_nodes(
    transformer: RegexExtractFeatures,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "raise",
) -> tuple[list, list]:
    """Keep one capture group of the leftmost match, ``""`` where nothing matches."""
    g = _start(input_names, output_names, transformer)
    # RegexFullMatch also validates the pattern when the model is loaded, whereas
    # StringRegexReplace leaves its input unchanged on an invalid pattern.
    anywhere = f"(?s:.*)(?:{_to_re2(transformer.pattern)})(?s:.*)"
    for col, names in transformer._column_mapping.items():
        x = input_names[col]
        found = g.op("RegexFullMatch", x, pattern=anywhere)
        for group, name in zip(transformer._group_names, names, strict=True):
            pattern = f"^(?s:.*?)(?:{_to_re2(transformer.pattern, group)})(?s:.*)$"
            value = g.replace(x, pattern, r"\1")
            g.op("Where", found, value, g.text(""), out=output_names[name])
    return g.nodes, g.initializers


_SPACE_FREE = f"[^{_SPACE}]"
# The patterns of PatternDetector for a full match.
_FULL_PATTERNS = {
    "is_numeric": r"-?\p{Nd}+\.?\p{Nd}*",
    "is_email": r"[a-zA-Z0-9_.+\-]+@[a-zA-Z0-9\-]+\.[a-zA-Z0-9\-.]+",
    "is_url": f"https?://{_SPACE_FREE}+",
    "is_phone": rf"[\p{{Nd}}{_SPACE}\-().+]+",
    "is_alphanumeric": "[a-zA-Z0-9]+",
    "is_alpha": "[a-zA-Z]+",
    "has_http": "(?s).*https?://.*",
    "has_www": r"(?s).*www\..*",
    "has_at": "(?s).*@.*",
}


@to_onnx_nodes.register(PatternDetector)
def _pattern_detector_to_onnx_nodes(
    transformer: PatternDetector,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "raise",
) -> tuple[list, list]:
    """One RegexFullMatch per pattern."""
    g = _start(input_names, output_names, transformer)
    for col, names in transformer._column_mapping.items():
        for name in names:
            pattern = _FULL_PATTERNS[name.removeprefix(f"{col}__")]
            found = g.op("RegexFullMatch", input_names[col], pattern=pattern)
            g.cast(found, TensorProto.FLOAT, out=output_names[name])
    return g.nodes, g.initializers


# ── lengths, slices and counts ────────────────────────────────────────────────


@to_onnx_nodes.register(Length)
def _length_to_onnx_nodes(
    transformer: Length,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "raise",
) -> tuple[list, list]:
    """StringLength counts characters, not bytes."""
    g = _start(input_names, output_names, transformer)
    for col, [name] in transformer._column_mapping.items():
        g.cast(g.length(input_names[col]), TensorProto.FLOAT, out=output_names[name])
    return g.nodes, g.initializers


@to_onnx_nodes.register(ExtractSubstring)
def _extract_substring_to_onnx_nodes(
    transformer: ExtractSubstring,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "raise",
) -> tuple[list, list]:
    """Remove the first ``start`` characters, then everything after the slice."""
    g = _start(input_names, output_names, transformer)
    for col, [name] in transformer._column_mapping.items():
        x = input_names[col]
        if transformer.start:
            x = g.replace(x, f"(?s)^{_repeat_any(transformer.start)}")
        if transformer.end is not None:
            size = max(transformer.end - transformer.start, 0)
            x = g.replace(x, f"(?s)^({_repeat_any(size)}).*$", r"\1")
        g.op("Identity", x, out=output_names[name])
    return g.nodes, g.initializers


@to_onnx_nodes.register(Occurrences)
def _occurrences_to_onnx_nodes(
    transformer: Occurrences,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "raise",
) -> tuple[list, list]:
    """Count = characters removed with the substring / length of the substring."""
    g = _start(input_names, output_names, transformer)
    flags = "" if transformer.case_sensitive else "(?i)"
    for col in transformer._column_mapping:
        x = input_names[col]
        length = g.length(x)
        totals: dict[str, str] = {}
        for substring in transformer.substrings[col]:
            if not substring:
                raise OnnxNotSupportedError(
                    "Occurrences cannot export the count of an empty substring to ONNX."
                )
            removed = g.removed(x, length, flags + re.escape(substring))
            count = g.op("Div", removed, g.ints(len(substring)))
            name = f"{col}__{_safe_substring_name(substring)}"
            totals[name] = g.op("Add", totals[name], count) if name in totals else count
        for name, total in totals.items():
            g.cast(total, TensorProto.FLOAT, out=output_names[name])
    return g.nodes, g.initializers


def _overlaps_itself(text: str) -> bool:
    """Whether two occurrences of ``text`` can share characters (``"aa"``, ``"aba"``)."""
    return any(text.startswith(text[i:]) for i in range(1, len(text)))


@to_onnx_nodes.register(NGram)
def _ngram_to_onnx_nodes(
    transformer: NGram,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "raise",
) -> tuple[list, list]:
    """Count every occurrence of each n-gram, overlapping ones included."""
    g = _start(input_names, output_names, transformer)
    for col, names in transformer._column_mapping.items():
        x = input_names[col]
        length = g.length(x)
        for ngram, name in zip(transformer._top_ngrams[col], names, strict=True):
            if _overlaps_itself(ngram):
                # Remove only the first character of each occurrence. RE2 has no look-ahead.
                first, rest = (
                    re.sub(r"([\\^$.|?*+(){}\[\]/])", r"\\\1", part)
                    for part in (ngram[0], ngram[1:])
                )
                left = g.op(
                    "StringECMARegexReplace",
                    x,
                    g.text(f"{first}(?={rest})"),
                    g.text(""),
                    domain=CUSTOM_DOMAIN,
                )
                count = g.op("Sub", length, g.length(left))
            else:
                removed = g.removed(x, length, re.escape(ngram))
                count = g.op("Div", removed, g.ints(len(ngram)))
            g.cast(count, TensorProto.FLOAT, out=output_names[name])
    return g.nodes, g.initializers


_CHARACTER_CLASSES = {
    "digits": r"\p{Nd}",
    "letters": "[a-zA-Z]",
    "uppercase": "[A-Z]",
    "lowercase": "[a-z]",
    "spaces": f"[{_SPACE}]",
    "special": f"[^a-zA-Z0-9{_SPACE}]",
}


@to_onnx_nodes.register(CharacterStatistics)
def _character_statistics_to_onnx_nodes(
    transformer: CharacterStatistics,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "raise",
) -> tuple[list, list]:
    """Characters removed per class; distinct characters from the tokenised string."""
    g = _start(input_names, output_names, transformer)
    for col, names in transformer._column_mapping.items():
        x = input_names[col]
        length = g.length(x)
        counts: dict[str, str] = {}
        for name in names:
            kind, _, what = name.removeprefix(f"{col}__").partition("_")
            if what == "unique_chars":
                value = _characters(g, x).n_unique()
            else:
                if what not in counts:
                    counts[what] = g.removed(x, length, _CHARACTER_CLASSES[what])
                value = counts[what] if kind == "n" else g.ratio(counts[what], length)
            g.cast(value, TensorProto.FLOAT, out=output_names[name])
    return g.nodes, g.initializers


@to_onnx_nodes.register(WordStatistics)
def _word_statistics_to_onnx_nodes(
    transformer: WordStatistics,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "raise",
) -> tuple[list, list]:
    """Tokenise on whitespace, then reduce the word lengths per row."""
    g = _start(input_names, output_names, transformer)
    for col, names in transformer._column_mapping.items():
        words = _Tokens(g, input_names[col], f"([{_SPACE}]+)", "")
        lengths = g.length(words.text)
        for name in names:
            feature = name.removeprefix(f"{col}__")
            if feature == "n_words":
                value = words.counts
            elif feature == "n_unique_words":
                value = words.n_unique()
            elif feature == "avg_word_length":
                value = g.ratio(words.per_row(lengths, "add"), words.counts)
            elif feature == "max_word_length":
                value = words.per_row(lengths, "max")
            else:
                smallest = words.per_row(lengths, "min", start=np.iinfo(np.int64).max)
                has_words = g.op("Greater", words.counts, g.ints(0))
                value = g.op("Where", has_words, smallest, g.ints(0))
            g.cast(value, TensorProto.FLOAT, out=output_names[name])
    return g.nodes, g.initializers


# ── string similarity ─────────────────────────────────────────────────────────


def _loop(
    g: _Graph,
    trips: str,
    states: list[tuple[str, Any]],
    body: _Graph,
    outs: list[str],
    n_scans: int = 0,
) -> list[str]:
    """Add a Loop whose ``body`` reads ``{body.prefix}_in{k}`` and returns ``outs``.

    Everything the body reads is a loop state, so no tensor of the outer graph is
    referenced by name from the subgraph.
    """
    info = oh.make_tensor_value_info
    p = body.prefix
    keep_going = body.op("Identity", f"{p}_cond")
    inputs = [info(f"{p}_i", TensorProto.INT64, []), info(f"{p}_cond", TensorProto.BOOL, [])]
    inputs += [info(f"{p}_in{k}", dtype, None) for k, (_, dtype) in enumerate(states)]
    dtypes = [dtype for _, dtype in states] + [TensorProto.INT64] * n_scans
    outputs = [info(keep_going, TensorProto.BOOL, [])]
    outputs += [info(name, dtype, None) for name, dtype in zip(outs, dtypes, strict=True)]
    graph = oh.make_graph(body.nodes, p, inputs, outputs, initializer=body.initializers)
    return g.multi("Loop", [trips, "", *[name for name, _ in states]], len(outs), body=graph)


def _levenshtein(g: _Graph, a: str, b: str, len_a: str, len_b: str, width: str) -> str:
    """Normalised Levenshtein similarity of the rows of two character matrices.

    The table is filled by anti-diagonals: cell ``i`` of diagonal ``k`` is the distance
    between the first ``i`` characters of ``a`` and the first ``k - i`` of ``b``. Cells of
    one diagonal do not depend on each other, so each is one vectorised step.
    """
    axis1 = g.ints([1])
    total = g.op("Add", len_a, len_b)
    cells = g.op("Range", g.ints(0), g.op("Add", width, g.ints(1)), g.ints(1))
    shape = g.op("Concat", g.op("Shape", len_a), g.op("Shape", cells), axis=0)
    far = g.op("Expand", g.ints(1 << 40), shape)
    states = [
        (far, TensorProto.INT64),  # diagonal k - 1
        (far, TensorProto.INT64),  # diagonal k - 2
        (g.op("Mul", len_a, g.ints(0)), TensorProto.INT64),  # result
        (a, TensorProto.INT64),
        (b, TensorProto.INT64),
        (g.op("Unsqueeze", len_a, axis1), TensorProto.INT64),
        (total, TensorProto.INT64),
        (cells, TensorProto.INT64),
        (width, TensorProto.INT64),
    ]
    s = _Graph(f"{g._name()}_body")
    k = f"{s.prefix}_i"
    d1, d2, result, a_in, b_in, rows_a, ends, i, w = (f"{s.prefix}_in{n}" for n in range(9))
    zero, one, ax, big = s.ints(0), s.ints(1), s.ints([1]), s.ints(1 << 40)
    pads = s.ints([0, 1, 0, 0])

    def shifted(x: str) -> str:
        """Value of cell ``i - 1`` (far for cell 0)."""
        return s.op("Slice", s.op("Pad", x, pads, big), s.ints([0]), s.ints([-1]), ax)

    j = s.op("Sub", k, i)
    # Characters a[i - 1] and b[j - 1]; clipped indices are masked below.
    last = s.op("Sub", w, one)
    at_a = s.op("Max", s.op("Sub", i, one), zero)
    at_b = s.op("Min", s.op("Max", s.op("Sub", j, one), zero), last)
    same = s.op("Equal", s.op("Gather", a_in, at_a, axis=1), s.op("Gather", b_in, at_b, axis=1))
    replace = s.op("Add", shifted(d2), s.op("Where", same, zero, one))
    step = s.op("Add", s.op("Min", d1, shifted(d1)), one)
    inner = s.op("Min", replace, step)
    on_edge = s.op("Or", s.op("Equal", i, zero), s.op("Equal", j, zero))
    outside = s.op("Or", s.op("Less", j, zero), s.op("Greater", j, w))
    cell = s.op("Where", outside, big, s.op("Where", on_edge, k, inner))
    at_end = s.op("Squeeze", s.op("GatherElements", cell, rows_a, axis=1), ax)
    new_result = s.op("Where", s.op("Equal", k, ends), at_end, result)
    outs = [cell, s.op("Identity", d1), new_result]
    outs += [s.op("Identity", name) for name in (a_in, b_in, rows_a, ends, i, w)]
    trips = g.op(
        "Add", g.op("ReduceMax", g.op("Concat", total, g.ints([0]), axis=0), keepdims=0), g.ints(1)
    )
    distance = _loop(g, trips, states, s, outs)[2]
    return g.op("Sub", g.floats(1.0), g.ratio(distance, g.op("Max", len_a, len_b)))


def _jaro_winkler(g: _Graph, a: str, b: str, len_a: str, len_b: str, width: str) -> str:
    """Jaro-Winkler similarity of the rows of two character matrices.

    Each step matches one character of ``a`` to the first unused equal character of ``b``
    inside the window, for all rows at once.
    """
    zero, one, axis1 = g.ints(0), g.ints(1), g.ints([1])
    positions = g.op("Range", zero, width, one)
    longest = g.op("Max", len_a, len_b)
    window = g.op("Max", g.op("Sub", g.op("Div", longest, g.ints(2)), one), zero)
    states = [
        (g.op("Mul", b, zero), TensorProto.INT64),  # characters of b already matched
        (a, TensorProto.INT64),
        (b, TensorProto.INT64),
        (g.op("Unsqueeze", window, axis1), TensorProto.INT64),
        (positions, TensorProto.INT64),
    ]
    s = _Graph(f"{g._name()}_body")
    i = f"{s.prefix}_i"
    used, a_in, b_in, win, pos = (f"{s.prefix}_in{n}" for n in range(5))
    char = s.op("Gather", a_in, s.op("Unsqueeze", i, s.ints([0])), axis=1)
    near = s.op("LessOrEqual", s.op("Abs", s.op("Sub", pos, i)), win)
    # The padding of both matrices is 0; a real character is at least 1.
    real = s.op("Greater", char, s.ints(0))
    free = s.op("Equal", used, s.ints(0))
    candidate = s.op("And", s.op("Equal", char, b_in), s.op("And", near, s.op("And", real, free)))
    flags = s.cast(candidate, TensorProto.INT64)
    first = s.op("ArgMax", s.cast(flags, TensorProto.INT32), axis=1, keepdims=1)
    taken = s.op("Mul", flags, s.cast(s.op("Equal", pos, first), TensorProto.INT64))
    outs = [s.op("Add", used, taken)]
    outs += [s.op("Identity", name) for name in (a_in, b_in, win, pos)]
    outs.append(s.op("ReduceMax", flags, s.ints([1]), keepdims=0))
    looped = _loop(g, width, states, s, outs, n_scans=1)
    matched_a, matched_b = g.op("Transpose", looped[-1], perm=[1, 0]), looped[0]

    n_matches = g.op("ReduceSum", matched_b, axis1, keepdims=0)

    def compact(chars: str, matched: str) -> str:
        """Move the matched characters of each row to the front."""
        rank = g.op("Sub", g.op("CumSum", matched, one), one)
        index = g.op("Where", g.op("Greater", matched, zero), rank, width)
        empty = g.op("Pad", g.op("Mul", chars, zero), g.ints([0, 0, 0, 1]))
        moved = g.op("ScatterElements", empty, index, chars, axis=1)
        return g.op("Slice", moved, g.ints([0]), g.ints([-1]), axis1)

    moved_a, moved_b = compact(a, matched_a), compact(b, matched_b)
    crossed = g.cast(g.op("Not", g.op("Equal", moved_a, moved_b)), TensorProto.INT64)
    swaps = g.op("Div", g.op("ReduceSum", crossed, axis1, keepdims=0), g.ints(2))
    parts = [
        g.ratio(n_matches, len_a),
        g.ratio(n_matches, len_b),
        g.ratio(g.op("Sub", n_matches, swaps), n_matches),
    ]
    jaro = g.op("Div", g.op("Sum", *parts), g.floats(3.0))
    # Two empty strings are identical.
    jaro = g.op("Where", g.op("Equal", longest, zero), g.floats(1.0), jaro)

    both = g.op("And", g.op("Equal", a, b), g.op("Greater", a, zero))
    unequal = g.op("CumSum", g.cast(g.op("Not", both), TensorProto.INT64), one)
    in_prefix = g.op("And", g.op("Equal", unequal, zero), g.op("Less", positions, g.ints(4)))
    prefix = g.op("ReduceSum", g.cast(in_prefix, TensorProto.INT64), axis1, keepdims=0)
    boost = g.op("Mul", g.cast(prefix, TensorProto.DOUBLE), g.floats(0.1))
    gain = g.op("Mul", boost, g.op("Sub", g.floats(1.0), jaro))
    return g.op("Where", g.op("Greater", jaro, g.floats(0.7)), g.op("Add", jaro, gain), jaro)


@to_onnx_nodes.register(StringSimilarity)
def _string_similarity_to_onnx_nodes(
    transformer: StringSimilarity,
    input_names: dict[str, str],
    output_names: dict[str, str],
    errors: str = "raise",
) -> tuple[list, list]:
    """Turn both columns into padded matrices of character ids, then score the rows."""
    g = _start(input_names, output_names, transformer)
    score = _levenshtein if transformer.method == "levenshtein" else _jaro_winkler
    names = [name for [name] in transformer._column_mapping.values()]
    pairs = zip(transformer.subset_a, transformer.subset_b, strict=True)
    for (col_a, col_b), name in zip(pairs, names, strict=True):
        n_rows = g.op("Shape", input_names[col_a])
        # The rows of a, those of b, and one empty string: StringNormalizer rejects 0 rows.
        both = g.op("Concat", input_names[col_a], input_names[col_b], g.text(""), axis=0)
        if not transformer.case_sensitive:
            both = g.op("StringNormalizer", both, case_change_action="LOWER")
        chars = _characters(g, both)
        zero, one, axis1 = g.ints(0), g.ints(1), g.ints([1])
        # At least one column, so that no reduction runs over an empty axis.
        width = g.op("ReduceMax", g.op("Concat", chars.counts, axis1, axis=0), keepdims=0)
        start = g.op("Gather", chars.starts, chars.rows)
        n_tokens = g.op("Squeeze", chars.n_tokens)
        column = g.op("Sub", g.op("Range", zero, n_tokens, one), start)
        index = g.op(
            "Concat",
            g.op("Unsqueeze", chars.rows, axis1),
            g.op("Unsqueeze", column, axis1),
            axis=1,
        )
        shape = g.op("Concat", chars.n_rows, g.op("Unsqueeze", width, g.ints([0])), axis=0)
        ids = g.op("Add", chars.ids(), one)
        matrix = g.op("ScatterND", g.op("Expand", zero, shape), index, ids)

        origin, end = g.ints([0]), g.op("Mul", n_rows, g.ints([2]))
        a, b = g.op("Slice", matrix, origin, n_rows), g.op("Slice", matrix, n_rows, end)
        len_a = g.op("Slice", chars.counts, origin, n_rows)
        len_b = g.op("Slice", chars.counts, n_rows, end)
        value = score(g, a, b, len_a, len_b, width)
        g.cast(value, TensorProto.FLOAT, out=output_names[name])
    return g.nodes, g.initializers
