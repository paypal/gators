# SPDX-License-Identifier: Apache-2.0
"""ONNX converters of the string transformers that need onnxruntime-extensions.

The tests that run a custom op are skipped where the package is missing (it has no wheel
for Python 3.14); export, PatternDetector and the error paths are tested everywhere.
"""

import random
import sys

import numpy as np
import polars as pl
import pytest

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from gators.encoders import RareCategoryEncoder, WOEEncoder
from gators.feature_generation import RatioFeatures
from gators.feature_generation_str import (
    CharacterStatistics,
    ExtractSubstring,
    Length,
    NGram,
    Occurrences,
    PatternDetector,
    RegexExtractFeatures,
    StringSimilarity,
    WordStatistics,
)
from gators.onnx_converters import (
    OnnxNotSupportedError,
    create_session,
    pipeline_to_onnx,
    run_session,
    to_onnx_graph,
)
from gators.onnx_converters._feature_generation_str_ext_converters import _to_re2
from gators.pipeline import Pipeline

try:
    import onnxruntime_extensions  # noqa: F401

    HAS_EXTENSIONS = True
except ImportError:
    HAS_EXTENSIONS = False

needs_extensions = pytest.mark.skipif(
    not HAS_EXTENSIONS, reason="onnxruntime-extensions is not installed"
)

TEXTS = [
    "hello world",
    "",
    "  Hello  HELLO hello ",
    "aaaa aba ababa",
    "héllo wörld ÉÀ",
    "日本語 テキスト",
    "٣٤ 12.5",
    "a\tb\nc\u00a0d\u2003e",
    "x" * 30,
    "user@mail.com",
    "https://www.a.io/x?y=1",
    "+1 (555) 123-4567",
    "AB-123 CD-45",
    "🙂 a🙂b",
    "\n",
    "12.",
    None,
]


def _frame() -> pl.DataFrame:
    return pl.DataFrame(
        {"t": TEXTS, "u": [*TEXTS[1:], TEXTS[0]], "v": [float(i) for i in range(len(TEXTS))]}
    )


def _check(transformer, X: pl.DataFrame) -> None:
    """Compare ONNX with Polars on all rows, on one row and on no row."""
    expected_frame = transformer.fit(X).transform(X)
    session = create_session(to_onnx_graph(transformer))
    for rows in (X, X[:1], X[1:2], X[:0]):
        expected = transformer.transform(rows)
        actual = run_session(session, rows)
        assert actual.columns == expected_frame.columns
        assert len(actual) == len(rows)
        for col in expected.columns:
            if expected[col].dtype == pl.String:
                assert actual[col].to_list() == expected[col].fill_null("").to_list(), col
            else:
                want = expected[col].fill_null(0.0).to_numpy()
                assert np.allclose(actual[col].to_numpy(), want, atol=1e-6), col


TRANSFORMERS = {
    "length": lambda: Length(subset=["t", "u"]),
    "characters": lambda: CharacterStatistics(subset=["t", "u"]),
    "characters_drop": lambda: CharacterStatistics(subset=["t"], drop_columns=True),
    "words": lambda: WordStatistics(subset=["t", "u"]),
    "words_drop": lambda: WordStatistics(subset=["t"], drop_columns=True),
    "occurrences": lambda: Occurrences(substrings={"t": ["a", "l", "aa", ".", "é", "O W"]}),
    "occurrences_insensitive": lambda: Occurrences(
        substrings={"t": ["HE", "é", "("], "u": ["a"]}, case_sensitive=False, drop_columns=True
    ),
    "regex": lambda: RegexExtractFeatures(
        subset=["t"], pattern=r"(?P<prefix>\w+)-(?P<digits>\d+)", drop_columns=True
    ),
    "regex_optional": lambda: RegexExtractFeatures(
        subset=["t", "u"], pattern=r"(?P<first>\w)(\s)?(?P<space>[\s\d]+)?(?P<rest>[^\s]*)"
    ),
    "regex_lazy": lambda: RegexExtractFeatures(subset=["t"], pattern=r"(?P<a>\S+?)(?P<b>l|\d)"),
}


@needs_extensions
@pytest.mark.parametrize("name", TRANSFORMERS)
def test_matches_polars(name):
    _check(TRANSFORMERS[name](), _frame())


@needs_extensions
@pytest.mark.parametrize(
    ("start", "end"), [(0, 3), (2, 5), (3, None), (0, None), (40, 45), (0, 1500), (1200, 2500)]
)
def test_extract_substring_matches_polars(start, end):
    X = pl.DataFrame({"t": [*TEXTS, "ab\ncdé" * 500]})
    _check(ExtractSubstring(subset=["t"], start=start, end=end), X)


@needs_extensions
@pytest.mark.parametrize("drop_columns", [False, True])
def test_ngram_matches_polars(drop_columns):
    X = pl.DataFrame(
        {"t": ["aaaa", "ababa", "a.a.a", "((((", "", None, "ééé"] * 3, "v": [1.0] * 21}
    )
    ngram = NGram(subset=["t"], n=2, max_features=20, drop_columns=drop_columns)
    _check(ngram, X)
    assert {"aa", "ab"} <= set(ngram._top_ngrams["t"])


@needs_extensions
@pytest.mark.parametrize("method", ["levenshtein", "jaro_winkler"])
@pytest.mark.parametrize("case_sensitive", [False, True])
def test_string_similarity_matches_polars(method, case_sensitive):
    rng = random.Random(0)

    def word() -> str:
        return "".join(rng.choices("abcAé🙂 ", k=rng.randint(0, 14)))

    a = [word() for _ in range(400)]
    b = [word() if rng.random() < 0.3 else x[: rng.randint(0, 14)] + word()[:3] for x in a]
    X = pl.DataFrame({"a": ["", "", "MARTHA", "x", *a], "b": ["", "y", "MARHTA", "", *b]})
    similarity = StringSimilarity(
        subset_a=["a"], subset_b=["b"], method=method, case_sensitive=case_sensitive
    )
    _check(similarity, X)


@needs_extensions
def test_string_similarity_scores_null_as_empty_string():
    X = pl.DataFrame({"a": ["ab", None, None], "b": ["ab", "ab", None]})
    similarity = StringSimilarity(subset_a=["a"], subset_b=["b"], drop_columns=True).fit(X)
    actual = run_session(create_session(to_onnx_graph(similarity)), X)
    assert actual.to_series().to_list() == [1.0, 0.0, 1.0]


@needs_extensions
def test_pipeline_uses_generated_columns_downstream():
    X = _frame()
    pipe = Pipeline(
        steps=[
            ("length", Length(subset=["t"])),
            ("words", WordStatistics(subset=["t"], features=["n_words"])),
            (
                "ratio",
                RatioFeatures(
                    numerator_columns=["t__n_words"],
                    denominator_columns=["t__length"],
                    new_column_names=["density"],
                ),
            ),
        ]
    ).fit(X)
    expected = pipe.transform(X)["density"].to_numpy()[:-1]
    actual = run_session(create_session(pipeline_to_onnx(pipe)), X)["density"].to_numpy()[:-1]
    keep = np.isfinite(expected)
    assert np.allclose(actual[keep], expected[keep], atol=1e-6)


@pytest.mark.parametrize("drop_columns", [False, True])
def test_pattern_detector_matches_polars(drop_columns):
    """PatternDetector needs the standard op set only."""
    transformer = PatternDetector(subset=["t", "u"], drop_columns=drop_columns)
    model = to_onnx_graph(transformer.fit(_frame()))
    assert {opset.domain for opset in model.opset_import} == {""}
    _check(transformer, _frame())


@pytest.mark.parametrize("name", TRANSFORMERS)
def test_export_needs_onnx_only(name):
    model = to_onnx_graph(TRANSFORMERS[name]().fit(_frame()))
    assert "ai.onnx.contrib" in {opset.domain for opset in model.opset_import}


def _substring_encoder():
    X = pl.DataFrame({"cabin": ["C85", "C123", "E46", "B28", "C5", "E10"] * 5})
    y = pl.Series("y", [0, 1, 1, 0, 1, 0] * 5)
    steps = [
        ("deck", ExtractSubstring(subset=["cabin"], start=0, end=1)),
        ("rare", RareCategoryEncoder(min_count=6)),
        ("woe", WOEEncoder()),
    ]
    return Pipeline(steps=steps).fit(X, y), X


def test_custom_op_feeding_an_encoder_exports():
    """onnx's shape inference used to crash the interpreter on this graph."""
    pipe, _ = _substring_encoder()
    model = pipeline_to_onnx(pipe)
    assert {"StringRegexReplace", "LabelEncoder"} <= {n.op_type for n in model.graph.node}


@needs_extensions
def test_custom_op_feeding_an_encoder_matches_polars():
    pipe, X = _substring_encoder()
    actual = run_session(create_session(pipeline_to_onnx(pipe)), X)
    expected = pipe.transform(X)
    for col in expected.columns:
        assert np.allclose(actual[col].to_numpy(), expected[col].to_numpy(), atol=1e-6)


def test_create_session_names_the_missing_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "onnxruntime_extensions", None)
    model = to_onnx_graph(Length(subset=["t"]).fit(_frame()))
    with pytest.raises(ImportError, match=r"gators\[onnx-extensions\]"):
        create_session(model)


def test_empty_substring_is_rejected():
    occurrences = Occurrences(substrings={"t": [""]}).fit(_frame())
    with pytest.raises(OnnxNotSupportedError, match="empty substring"):
        to_onnx_graph(occurrences)


@pytest.mark.parametrize(
    "pattern",
    [
        r"(?P<a>[\W]+)",
        r"(?P<a>[a-z&&[^b]])",
        r"(?x)(?P<a>a b)",
        r"\b{start}(?P<a>a)",
        r"(?P<a>\u0041)",
    ],
)
def test_regex_without_re2_equivalent_is_rejected(pattern):
    regex = RegexExtractFeatures(subset=["t"], pattern=pattern).fit(_frame())
    with pytest.raises(OnnxNotSupportedError, match="RE2"):
        to_onnx_graph(regex)


@pytest.mark.parametrize(
    ("pattern", "keep", "expected"),
    [
        (r"(?P<a>x)(?<b>y)(z)", "b", "(?:x)(y)(?:z)"),
        (r"(?i:a)(?:b)\(", None, r"(?i:a)(?:b)\("),
        (r"[]a]\d[\d]\D[[:alpha:]]", None, r"[\]a][\p{Nd}][\p{Nd}]\P{Nd}[[:alpha:]]"),
    ],
)
def test_to_re2(pattern, keep, expected):
    assert _to_re2(pattern, keep) == expected
