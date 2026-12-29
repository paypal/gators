# SPDX-License-Identifier: Apache-2.0
"""String subgraphs run once per distinct value must match running them on every row."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import onnx
import onnx.helper as oh
import onnx.numpy_helper
import polars as pl
import pytest
from onnx import TensorProto

from gators.data_cleaning import Replace
from gators.encoders import RareCategoryEncoder
from gators.feature_generation import GroupStatisticsFeatures
from gators.feature_generation_str import (
    CombineFeatures,
    Contains,
    Endswith,
    InteractionFeatures,
    Lower,
    Split,
    SplitExtract,
    Startswith,
    TfidfFeatures,
    Upper,
)
from gators.imputers import StringImputer
from gators.onnx_converters import _dictionary, create_session, run_session, to_onnx_graph
from gators.onnx_converters._export import _make_feed


def _text(n: int, distinct: int, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    values = np.array([f"v{i}é_{i % 7}" + " V1" * (i % 4) for i in range(distinct)])
    return pl.DataFrame(
        {
            "a": pl.Series(rng.choice(values, n)).scatter([0, n // 2], None),
            "b": rng.choice(["x", "", "yy"], n),
        }
    )


def _transformers() -> dict[str, object]:
    return {
        "contains": Contains(contains_dict={"a": ["1", "é"], "b": ["y"]}),
        "startswith": Startswith(startswith_dict={"a": ["v1"], "b": ["y"]}),
        "combine": CombineFeatures(column_groups=[["a", "b"]]),
        "impute": StringImputer(strategy="constant", value="none"),
        "rare": RareCategoryEncoder(min_count=0.05),
        "endswith": Endswith(endswith_dict={"a": ["1"], "b": ["y"]}),
        "replace": Replace(to_replace={"b": {"x": "z"}}),
        "lower": Lower(subset=["a", "b"]),
        "split": Split(subset=["a"], by="_", max_splits=2),
        "split_extract": SplitExtract(subset=["a"], by="_", n=1),
        "interaction": InteractionFeatures(subset=["a", "b"]),
        "tfidf": TfidfFeatures(subset=["a"], max_features=8),
        "tfidf_bigrams": TfidfFeatures(subset=["a"], max_features=8, ngram_range=(1, 2)),
    }


def _raw(session, X: pl.DataFrame) -> pl.DataFrame:
    """The original graph, run by ONNX Runtime on every row."""
    outputs = [out.name for out in session.get_outputs()]
    found = session.run(None, _make_feed(session._gators_plan.input_meta, X))
    return pl.DataFrame([pl.Series(name, arr) for name, arr in zip(outputs, found, strict=True)])


@pytest.fixture(params=list(_transformers()))
def session(request):
    transformer = _transformers()[request.param].fit(_text(400, 12))
    return create_session(to_onnx_graph(transformer))


@pytest.mark.parametrize("batch_size", [0, 37])
@pytest.mark.parametrize(("rows", "distinct"), [(1, 1), (20, 5), (500, 12), (500, 5000)])
def test_matches_raw_session(session, rows, distinct, batch_size):
    X = _text(rows, distinct, seed=1)
    assert run_session(session, X, batch_size).equals(_raw(session, X))


def test_new_values_after_a_first_run(session):
    for distinct, seed in [(12, 1), (12, 2), (30, 3), (12, 4), (400, 5)]:
        X = _text(500, distinct, seed)
        assert run_session(session, X).equals(_raw(session, X))


def test_empty_frame(session):
    X = _text(5, 5).head(0)
    result = run_session(session, X)
    assert result.height == 0
    assert result.columns == [out.name for out in session.get_outputs()]


# 3000 values over 20,000 rows are mostly distinct in the sample of 1000 rows.
@pytest.mark.parametrize(("rows", "distinct"), [(500, 12), (20_000, 3_000)])
def test_strings_run_once_per_distinct_value(monkeypatch, rows, distinct):
    X = _text(rows, distinct)
    session = create_session(to_onnx_graph(Contains(contains_dict={"a": ["1"], "b": ["y"]}).fit(X)))
    seen = []
    tables = _dictionary.BlockRunner._tables

    def spy(self, requests):
        seen.extend(len(series[0]) for series in requests.values())
        return tables(self, requests)

    monkeypatch.setattr(_dictionary.BlockRunner, "_tables", spy)
    run_session(session, X)
    assert seen
    assert max(seen) <= distinct + 1  # the values and the empty string nulls become
    seen.clear()
    run_session(session, X)
    assert not seen  # the dictionaries are kept


def test_repeated_lookups_are_merged():
    X = _text(500, 12).with_columns(n=pl.Series(np.arange(500.0)))
    features = GroupStatisticsFeatures(subset=["n"], by=["b"], func=["mean", "zscore", "minmax"])
    session = create_session(to_onnx_graph(features.fit(X)))
    assert sum(map(len, session._gators_plan.lookups_by_source.values())) <= 1
    assert run_session(session, X).equals(_raw(session, X), null_equal=True)


def test_one_repeated_and_one_distinct_column():
    """One block runs on its dictionary while the other runs on the rows."""
    n = 40_000
    X = pl.DataFrame({"a": [f"v{i % 5}" for i in range(n)], "b": [f"x{i}" for i in range(n)]})
    transformer = Contains(contains_dict={"a": ["1"], "b": ["9"]}).fit(X)
    session = create_session(to_onnx_graph(transformer))
    for batch_size in (0, 7_000):
        assert run_session(session, X, batch_size).equals(_raw(session, X))


def test_threads_share_a_session():
    """Threads meeting different values at once each get their own rows' results."""
    session = create_session(to_onnx_graph(Contains(contains_dict={"a": ["1"]}).fit(_text(99, 9))))
    frames = [_text(500, 12 + 9 * i, seed=i) for i in range(24)]
    expected = [_raw(session, X) for X in frames]
    with ThreadPoolExecutor(8) as pool:
        found = list(pool.map(lambda X: run_session(session, X), frames))
    assert all(f.equals(e) for f, e in zip(found, expected, strict=True))


@pytest.mark.parametrize("ngram_range", [(1, 1), (1, 2)])
def test_tfidf_runs_on_distinct_values(ngram_range):
    # The graph appends a row to the batch and drops it at the end.
    t = TfidfFeatures(subset=["a"], max_features=8, ngram_range=ngram_range).fit(_text(400, 12))
    model = to_onnx_graph(t)
    groups, targets, _ = _dictionary.split_blocks(model)
    assert [block.sources for group in groups for block in group.blocks] == [("a__in",)]
    assert set(t._column_mapping["a"]) <= set(targets)


@pytest.mark.parametrize("cls", [Lower, Upper])
def test_case_change_runs_on_distinct_values(cls):
    model = to_onnx_graph(cls(subset=["a"]).fit(_text(400, 12)))
    groups, _, _ = _dictionary.split_blocks(model)
    assert [block.sources for group in groups for block in group.blocks] == [("a__in",)]


def test_appended_row_never_leaves_a_block():
    nodes = [
        oh.make_node("Concat", ["a__in", "blank"], ["padded"], axis=0),
        oh.make_node("Equal", ["padded", "blank"], ["is_blank"]),
        oh.make_node("Cast", ["is_blank"], ["number"], to=TensorProto.INT64),
        oh.make_node("CumSum", ["number", "axis"], ["total"]),  # not row by row
        oh.make_node("Slice", ["total", "first", "last"], ["out"]),
    ]
    graph = oh.make_graph(
        nodes,
        "padded",
        [oh.make_tensor_value_info("a__in", TensorProto.STRING, [None])],
        [oh.make_tensor_value_info("out", TensorProto.INT64, [None])],
        [
            onnx.numpy_helper.from_array(np.array([""], dtype=object), "blank"),
            onnx.numpy_helper.from_array(np.array(0), "axis"),
            onnx.numpy_helper.from_array(np.array([0]), "first"),
            onnx.numpy_helper.from_array(np.array([-1]), "last"),
        ],
    )
    assert _dictionary.split_blocks(oh.make_model(graph))[0] == []
