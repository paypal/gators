# SPDX-License-Identifier: Apache-2.0
"""``run_session`` fast path: Polars offloading must match a raw ``session.run``."""

from __future__ import annotations

import numpy as np
import onnxruntime as ort
import polars as pl
import pytest
from onnx import TensorProto

from gators.clippers import QuantileClipper
from gators.discretizers import EqualLengthDiscretizer, EqualSizeDiscretizer
from gators.encoders import BinaryEncoder, OneHotEncoder
from gators.imputers import NumericImputer
from gators.onnx_converters import create_session, pipeline_to_onnx, run_session
from gators.onnx_converters._export import (
    _FAST_SESSION_THREADS,
    _Fill,
    _Lookup,
    _make_feed,
    _offload,
)
from gators.pipeline import Pipeline
from gators.scalers import StandardScaler

NUM = ["a", "b"]
CAT = ["c", "d"]


def _frame(n: int, seed: int) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=n)
    a[::7] = np.nan
    return pl.DataFrame(
        {
            "a": pl.Series(a).fill_nan(None),
            "b": rng.uniform(0, 10, n),
            "c": pl.Series(rng.choice(["x", "y", "z", "w"], n)).scatter([1, 5], None),
            "d": rng.choice(["p", "q", "r"], n),
        }
    )


def _pipelines() -> dict[str, Pipeline]:
    return {
        "scale": Pipeline(
            steps=[
                ("impute", NumericImputer(strategy="mean", subset=NUM)),
                ("scale", StandardScaler(subset=NUM)),
            ]
        ),
        "discretize_str": Pipeline(
            steps=[
                ("impute", NumericImputer(strategy="mean", subset=NUM)),
                ("clip", QuantileClipper(subset=NUM)),
                ("disc", EqualSizeDiscretizer(num_bins=5, subset=NUM)),
            ]
        ),
        "discretize_num": Pipeline(
            steps=[
                ("impute", NumericImputer(strategy="mean", subset=NUM)),
                ("disc", EqualSizeDiscretizer(num_bins=5, subset=NUM, as_numerics=True)),
            ]
        ),
        "onehot": Pipeline(
            steps=[
                ("impute", NumericImputer(strategy="mean", subset=NUM)),
                ("encode", OneHotEncoder(subset=CAT)),
            ]
        ),
        "binary": Pipeline(steps=[("encode", BinaryEncoder(subset=CAT))]),
    }


def _raw(session, df: pl.DataFrame) -> pl.DataFrame:
    """Reference: the public session run directly on the full feed."""
    plan = session._gators_plan
    out = session.run(None, _make_feed(plan.input_meta, df))
    return pl.DataFrame(
        [pl.Series(o.name, a) for o, a in zip(session.get_outputs(), out, strict=True)]
    )


def _assert_identical(got: pl.DataFrame, ref: pl.DataFrame) -> None:
    assert got.columns == ref.columns
    for col in ref.columns:
        assert got[col].dtype == ref[col].dtype, col
        assert got[col].equals(ref[col]), col


@pytest.fixture(scope="module")
def fitted():
    train = _frame(500, 0)
    return {name: p.fit(train) for name, p in _pipelines().items()}


@pytest.mark.parametrize("name", list(_pipelines()))
@pytest.mark.parametrize("batch_size", [0, 37])
def test_run_session_matches_raw_session(fitted, name, batch_size):
    session = create_session(pipeline_to_onnx(fitted[name]))
    test = _frame(200, 1).with_columns(
        pl.when(pl.int_range(pl.len()) == 3).then(pl.lit("unseen")).otherwise("c").alias("c")
    )
    _assert_identical(run_session(session, test, batch_size=batch_size), _raw(session, test))


def test_run_session_single_row(fitted):
    session = create_session(pipeline_to_onnx(fitted["onehot"]))
    row = _frame(10, 2).slice(2, 1)
    _assert_identical(run_session(session, row), _raw(session, row))


def test_offload_plan_contents(fitted):
    enc = create_session(pipeline_to_onnx(fitted["onehot"]))._gators_plan
    assert {
        name
        for name, found in enc.lookups_by_source.items()
        if any(isinstance(lookup, _Lookup) for lookup in found)
    } == {"c", "d"}
    disc = create_session(pipeline_to_onnx(fitted["discretize_str"]))._gators_plan
    assert set(disc.decoders) == {"a", "b"}
    scale = create_session(pipeline_to_onnx(fitted["scale"]))._gators_plan
    assert {(f.source, f.target) for fs in scale.lookups_by_source.values() for f in fs} == {
        ("a__in", "a__step0"),
        ("b__in", "b__step0"),
    }
    assert all(isinstance(f, _Fill) for fs in scale.lookups_by_source.values() for f in fs)
    assert not scale.decoders


def test_imputer_fill_leaves_graph(fitted):
    """The imputers' IsNaN/Where pairs and their fill constants leave the fast graph."""
    model = pipeline_to_onnx(fitted["scale"])
    offload = _offload(model)
    fast, fills = offload.model, offload.lookups
    ops = {node.op_type for node in fast.graph.node}
    assert "IsNaN" not in ops and "Where" not in ops
    read = {name for node in fast.graph.node for name in node.input}
    assert all(init.name in read for init in fast.graph.initializer)
    assert {f.target for f in fills} <= {i.name for i in fast.graph.input}


@pytest.mark.parametrize("dtype", [pl.Float64, pl.Float32, pl.Int64])
def test_imputer_fill_nulls_and_nan(fitted, dtype):
    """Nulls, NaN and non-float input columns are filled as the graph would fill them."""
    session = create_session(pipeline_to_onnx(fitted["scale"]))
    test = _frame(40, 6)
    if dtype == pl.Int64:
        test = test.with_columns(pl.col("b").round().cast(pl.Int64))
    else:
        b = test["b"].cast(dtype).scatter([0, 3], None).scatter([1], float("nan"))
        test = test.with_columns(pl.col("a").fill_null(float("nan")).cast(dtype), b)
    _assert_identical(run_session(session, test), _raw(session, test))


def test_public_session_io_unchanged(fitted):
    """Offloading uses a private session: the public one keeps the original graph I/O."""
    model = pipeline_to_onnx(fitted["discretize_str"])
    session = create_session(model)
    run_session(session, _frame(10, 3))
    assert [i.name for i in session.get_inputs()] == [i.name for i in model.graph.input]
    assert [o.name for o in session.get_outputs()] == [o.name for o in model.graph.output]
    assert session._gators_plan.session is not session


def test_run_session_plain_inference_session(fitted):
    """A session not made by create_session still runs (no offloading)."""
    model = pipeline_to_onnx(fitted["onehot"])
    plain = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    test = _frame(50, 4)
    ref = _raw(create_session(model), test)
    _assert_identical(run_session(plain, test), ref)


def test_passthrough_string_nulls_become_empty():
    """A string column passed through untouched comes back with nulls as ``""``."""
    df = _frame(20, 5)
    pipe = Pipeline(steps=[("impute", NumericImputer(strategy="mean", subset=NUM))]).fit(df)
    session = create_session(pipeline_to_onnx(pipe))
    got = run_session(session, df)
    if "c" in got.columns:
        assert got["c"].null_count() == 0
        assert got["c"][1] == ""
    _assert_identical(got, _raw(session, df))


def _op_counts(model) -> dict[str, int]:
    counts: dict[str, int] = {}
    for node in model.graph.node:
        counts[node.op_type] = counts.get(node.op_type, 0) + 1
    return counts


def test_onehot_graph_one_code_lookup_per_column(fitted):
    """One string→code LabelEncoder per source column; indicators via Equal, not lookups."""
    ops = _op_counts(pipeline_to_onnx(fitted["onehot"]))
    assert ops["LabelEncoder"] == len(CAT)
    assert ops["Equal"] >= 4


@pytest.mark.parametrize(("num_bins", "reduce_sums"), [(5, 0), (11, 0), (12, len(NUM))])
@pytest.mark.parametrize("as_numerics", [True, False])
def test_discretizer_counts_edges(num_bins, reduce_sums, as_numerics):
    """Few edges are added one by one, many are reduced; both match Polars."""
    df = _frame(500, 6)
    pipe = Pipeline(
        steps=[
            ("impute", NumericImputer(strategy="mean", subset=NUM)),
            (
                "disc",
                EqualLengthDiscretizer(num_bins=num_bins, subset=NUM, as_numerics=as_numerics),
            ),
        ]
    ).fit(df)
    model = pipeline_to_onnx(pipe)
    assert _op_counts(model).get("ReduceSum", 0) == reduce_sums
    session = create_session(model)
    got = run_session(session, df)
    assert got.select(NUM).equals(pipe.transform(df).select(NUM))
    _assert_identical(got, _raw(session, df))


def test_bin_labels_are_decoded_from_the_int32_count(fitted):
    """A bin count is fetched before its int64 cast and decoded without a range check."""
    offload = _offload(pipeline_to_onnx(fitted["discretize_str"]))
    assert {lookup.max_code for lookup in offload.decoders.values()} == {4}
    types = {out.name: out.type.tensor_type.elem_type for out in offload.model.graph.output}
    assert {types[lookup.source] for lookup in offload.decoders.values()} == {TensorProto.INT32}


def test_discretizer_single_edge_skips_reduce_sum():
    df = _frame(100, 6)
    pipe = Pipeline(
        steps=[
            ("impute", NumericImputer(strategy="mean", subset=NUM)),
            ("disc", EqualSizeDiscretizer(num_bins=2, subset=NUM, as_numerics=True)),
        ]
    ).fit(df)
    model = pipeline_to_onnx(pipe)
    assert "ReduceSum" not in _op_counts(model)
    session = create_session(model)
    native = pipe.transform(df)
    got = run_session(session, df)
    for col in NUM:
        np.testing.assert_allclose(got[col].to_numpy(), native[col].cast(pl.Float64).to_numpy())


@pytest.mark.parametrize(
    "keys",
    [[0, 1, 2, 3], [0, 2, 5], [3, 1000]],  # dense, gaps (gather), sparse (replace_strict)
)
def test_int_to_string_lookup_matches_mapping(keys):
    lookup = _Lookup("src", "dst", keys, [f"v{k}" for k in keys], "", pl.String)
    codes = pl.Series("x", [0, 1, 2, 3, 5, -1, 999, 1000, 4000], dtype=pl.Int64)
    got = pl.DataFrame([codes]).select(lookup.expr(pl.col("x")).alias("x"))["x"].to_list()
    mapping = dict(zip(keys, lookup.values, strict=True))
    assert got == [mapping.get(code, "") for code in codes.to_list()]


def test_private_session_thread_count(fitted):
    session = create_session(pipeline_to_onnx(fitted["discretize_str"]))
    plan = session._gators_plan
    assert plan.session is not session
    assert plan.session.get_session_options().intra_op_num_threads == _FAST_SESSION_THREADS
    explicit = create_session(pipeline_to_onnx(fitted["discretize_str"]), intra_op_num_threads=1)
    assert explicit._gators_plan.session.get_session_options().intra_op_num_threads == 1
