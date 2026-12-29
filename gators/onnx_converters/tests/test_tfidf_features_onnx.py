# SPDX-License-Identifier: Apache-2.0
"""ONNX tests for TfidfFeatures.

Pipeline: StringNormalizer → StringSplit → TfIdfVectorizer(TF) → length-normalise → IDF-weight → Gather.

Note: null documents arrive as '' in ONNX (ORT convention), which produces
0.0 TF-IDF for every token — matching the Polars transformer's behaviour.
"""
from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from gators.feature_generation_str import TfidfFeatures
from gators.onnx_converters import pipeline_to_onnx, to_onnx_graph
from gators.imputers import StringImputer
from gators.pipeline import Pipeline
from .conftest import run_onnx


@pytest.fixture
def X():
    return pl.DataFrame({
        "text": [
            "the cat sat on the mat",
            "the dog sat on the log",
            "the cat and the dog",
        ],
        "val": [1.0, 2.0, 3.0],
    })


def _check(onnx_out, expected, atol=1e-5):
    for col in [c for c in expected.columns if "__tfidf_" in c]:
        np.testing.assert_allclose(
            onnx_out[col].astype(float),
            expected[col].cast(pl.Float64).to_numpy(allow_copy=True),
            atol=atol,
            err_msg=f"Mismatch for {col}",
        )


def test_basic_tfidf(X):
    t = TfidfFeatures(subset=["text"], max_features=5)
    t.fit(X)
    out = run_onnx(to_onnx_graph(t), X)
    _check(out, t.transform(X))


def test_drop_columns(X):
    t = TfidfFeatures(subset=["text"], max_features=3, drop_columns=True)
    t.fit(X)
    out = run_onnx(to_onnx_graph(t), X)
    exp = t.transform(X)
    _check(out, exp)
    assert "text" not in out


def test_no_lowercase(X):
    t = TfidfFeatures(subset=["text"], max_features=3, lowercase=False)
    t.fit(X)
    out = run_onnx(to_onnx_graph(t), X)
    _check(out, t.transform(X))


def test_custom_separator():
    X = pl.DataFrame({"text": ["a|b|c", "a|b", "c|d"], "num": [1.0, 2.0, 3.0]})
    t = TfidfFeatures(subset=["text"], separator="|", max_features=4)
    t.fit(X)
    out = run_onnx(to_onnx_graph(t), X)
    _check(out, t.transform(X))


def test_numeric_passthrough(X):
    t = TfidfFeatures(subset=["text"], max_features=3)
    t.fit(X)
    out = run_onnx(to_onnx_graph(t), X)
    np.testing.assert_allclose(out["val"].astype(float), X["val"].to_numpy(allow_copy=True), atol=1e-5)


def test_multiple_columns():
    X = pl.DataFrame({
        "title": ["cat dog", "dog fish", "cat fish"],
        "body":  ["the quick fox", "the lazy dog", "the quick dog"],
    })
    t = TfidfFeatures(subset=["title", "body"], max_features=3)
    t.fit(X)
    out = run_onnx(to_onnx_graph(t), X)
    _check(out, t.transform(X))


def test_in_pipeline(X):
    """pipeline_to_onnx exercises get_output_onnx_type."""
    pipe = Pipeline(steps=[
        ("imp", StringImputer(strategy="most_frequent", subset=["text"])),
        ("tfidf", TfidfFeatures(subset=["text"], max_features=3)),
    ])
    pipe.fit(X)
    out = run_onnx(pipeline_to_onnx(pipe), X)
    exp = pipe.transform(X)
    _check(out, exp)


def test_pipeline_string_passthrough(X):
    """String passthrough column exercises the dtype-STRING branch in get_input_onnx_type."""
    X_extra = X.with_columns(pl.lit("extra").alias("cat"))
    pipe = Pipeline(steps=[
        ("tfidf", TfidfFeatures(subset=["text"], max_features=3)),
    ])
    pipe.fit(X_extra)
    out = run_onnx(pipeline_to_onnx(pipe), X_extra)
    exp = pipe.transform(X_extra)
    _check(out, exp)


# ── E7 options: n-gram range, stop words, max_df, output mode ─────────────────

E7_DOCS = pl.DataFrame({
    "text": [
        "The cat sat on the mat",
        "the dog  sat on the log",       # double space → empty token in the middle
        "the cat and the dog",
        "a cat and a dog sat on a cat",
        "",
        None,
        "the the the",                    # only stop words with 'english'
    ],
})


def _check_generated(t, X, atol=1e-5):
    out = run_onnx(to_onnx_graph(t), X)
    exp = t.transform(X)
    generated = [c for names in t._column_mapping.values() for c in names]
    assert generated
    for col in generated:
        np.testing.assert_allclose(
            out[col].astype(float), exp[col].to_numpy(allow_copy=True), atol=atol,
            err_msg=f"Mismatch for {col}",
        )


@pytest.mark.parametrize("mode", ["tfidf", "tf", "count", "binary"])
@pytest.mark.parametrize("ngram_range", [(1, 1), (1, 2), (2, 3)])
@pytest.mark.parametrize("stop_words", [None, "english", ["on", "a"]])
def test_e7_options(mode, ngram_range, stop_words):
    t = TfidfFeatures(
        subset=["text"], mode=mode, ngram_range=ngram_range, stop_words=stop_words,
        max_features=50,
    ).fit(E7_DOCS)
    _check_generated(t, E7_DOCS)


def test_e7_max_df():
    t = TfidfFeatures(subset=["text"], max_df=0.5, ngram_range=(1, 2)).fit(E7_DOCS)
    _check_generated(t, E7_DOCS)


def test_e7_ngram_custom_separator():
    X = pl.DataFrame({"text": ["a|b|c", "a||b", "c|d|a|b"]})
    t = TfidfFeatures(subset=["text"], separator="|", ngram_range=(1, 3), mode="count").fit(X)
    _check_generated(t, X)


def test_e7_ngram_all_empty_batch():
    t = TfidfFeatures(subset=["text"], ngram_range=(1, 2), stop_words=["x"]).fit(E7_DOCS)
    X = pl.DataFrame({"text": ["", "", None]})
    _check_generated(t, X)


def test_e7_in_pipeline_drop_columns():
    pipe = Pipeline(steps=[
        ("tfidf", TfidfFeatures(subset=["text"], ngram_range=(1, 2), stop_words="english",
                                mode="count", drop_columns=True)),
    ])
    X = E7_DOCS.with_columns(pl.Series("val", [float(i) for i in range(E7_DOCS.height)]))
    pipe.fit(X)
    out = run_onnx(pipeline_to_onnx(pipe), X)
    exp = pipe.transform(X)
    assert "text" not in out
    for col in exp.columns:
        np.testing.assert_allclose(out[col].astype(float), exp[col].to_numpy(allow_copy=True), atol=1e-5)


def test_colliding_term_names_are_deduplicated():
    # "error" and "error!" both sanitise to "error"; the second gets a "__2" suffix.
    X = pl.DataFrame({"text": ["error here", "error! there", "error again", "error! now"]})
    t = TfidfFeatures(subset=["text"], max_features=2).fit(X)
    assert t._column_mapping["text"] == ["text__tfidf_error", "text__tfidf_error__2"]
    out = run_onnx(to_onnx_graph(t), X)
    _check(out, t.transform(X))


@pytest.mark.parametrize("lowercase", [True, False])
@pytest.mark.parametrize("mode", ["tfidf", "tf", "count", "binary"])
@pytest.mark.parametrize("ngram_range", [(1, 1), (1, 2), (2, 3)])
@pytest.mark.parametrize("stop_words", [None, "english"])
def test_no_rows(lowercase, mode, ngram_range, stop_words):
    t = TfidfFeatures(
        subset=["text"], lowercase=lowercase, mode=mode, ngram_range=ngram_range,
        stop_words=stop_words,
    ).fit(E7_DOCS)
    out = run_onnx(to_onnx_graph(t), E7_DOCS.head(0))
    for col in t._column_mapping["text"]:
        assert out[col].shape == (0,)
