# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest

from sklearn.base import clone

from gators.data_cleaning import CastColumns, DropColumns, RenameColumns
from gators.feature_generation import IsNull
from gators.feature_generation_dt import (
    BusinessTimeFeatures,
    CyclicFeatures,
    DiffFeatures,
    DurationToDatetime,
    HolidayFeatures,
    OrdinalFeatures,
    TimeBinFeatures,
)
from gators.imputers import NumericImputer, BooleanImputer
from gators.scalers import StandardScaler
from gators.pipeline import Pipeline
from gators.onnx_converters import pipeline_to_onnx, get_output_columns, check_pipeline_onnx_compatibility, create_session, run_session
from .conftest import assert_onnx_close, run_onnx


@pytest.fixture
def df():
    return pl.DataFrame({
        "A": [1.0, None, 3.0, 4.0],
        "B": [None, 2.0, 3.0, 4.0],
    })


def test_pipeline_imputer_then_scaler(df):
    pipe = Pipeline(steps=[
        ("imputer", NumericImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    pipe.fit(df)
    model = pipeline_to_onnx(pipe)

    onnx_out = run_onnx(model, df)
    expected = pipe.transform(df)

    assert_onnx_close(onnx_out, expected, atol=1e-4)


def test_pipeline_single_step(df):
    """A one-step pipeline behaves identically to to_onnx_graph."""
    from gators.onnx_converters import to_onnx_graph

    imputer = NumericImputer(strategy="median")
    pipe = Pipeline(steps=[("imputer", imputer)])
    pipe.fit(df)

    model_pipe = pipeline_to_onnx(pipe)
    model_single = to_onnx_graph(pipe.steps[0][1])

    out_pipe = run_onnx(model_pipe, df)
    out_single = run_onnx(model_single, df)

    for col in df.columns:
        np.testing.assert_allclose(out_pipe[col], out_single[col], atol=1e-7)


def test_pipeline_no_nulls(df):
    """Pipeline on null-free data must produce the same result as the Polars pipeline."""
    X = pl.DataFrame({"A": [1.0, 2.0, 3.0, 4.0], "B": [5.0, 6.0, 7.0, 8.0]})
    pipe = Pipeline(steps=[
        ("imputer", NumericImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    pipe.fit(X)
    model = pipeline_to_onnx(pipe)

    onnx_out = run_onnx(model, X)
    expected = pipe.transform(X)

    assert_onnx_close(onnx_out, expected, atol=1e-4)


def test_pipeline_inplace_false_drop_columns():
    """inplace=False + drop_columns=True is fully supported: renamed columns flow to next step."""
    X = pl.DataFrame({"cat": ["a", "b", "a", "b"], "num": [1.0, 2.0, 3.0, 4.0]})
    from gators.encoders import OrdinalEncoder
    pipe = Pipeline(steps=[
        ("enc", OrdinalEncoder(subset=["cat"], inplace=False, drop_columns=True)),
        ("imputer", NumericImputer(strategy="mean")),
    ])
    pipe.fit(X)
    model = pipeline_to_onnx(pipe)
    onnx_out = run_onnx(model, X)
    expected = pipe.transform(X)
    assert_onnx_close(onnx_out, expected, atol=1e-4)


def test_pipeline_inplace_false_drop_columns_coerce():
    """inplace=False + drop_columns=True with errors='coerce' must not raise."""
    X = pl.DataFrame({"cat": ["a", "b", "a", "b"], "num": [1.0, 2.0, 3.0, 4.0]})
    from gators.encoders import OrdinalEncoder
    pipe = Pipeline(steps=[
        ("enc", OrdinalEncoder(subset=["cat"], inplace=False, drop_columns=True)),
        ("imputer", NumericImputer(strategy="mean")),
    ])
    pipe.fit(X)
    pipeline_to_onnx(pipe, errors="coerce")


def test_pipeline_ohe_woe_imputer_hhi():
    """Complex pipeline: NumericImputer → WOEEncoder → OneHotEncoder → HHIFeatures."""
    from gators.encoders import OneHotEncoder, WOEEncoder
    from gators.feature_generation import HHIFeatures

    X = pl.DataFrame({
        "cat1": ["A", "B", "A", "C", "B"],   # WOE encoded → inplace float
        "cat2": ["X", "Y", "X", "Y", "X"],   # OHE → binary columns
        "num1": [1.0, None, 3.0, 4.0, 5.0], # imputed
        "num2": [2.0, 3.0, None, 5.0, 6.0], # imputed
    })
    y = pl.Series("y", [1, 0, 1, 1, 0])

    pipe = Pipeline(steps=[
        ("imputer", NumericImputer(strategy="median", subset=["num1", "num2"])),
        ("woe",     WOEEncoder(subset=["cat1"])),
        ("ohe",     OneHotEncoder(subset=["cat2"])),
        ("hhi",     HHIFeatures(column_groups=[["num1", "num2"]])),
    ])
    pipe.fit(X, y=y)
    model = pipeline_to_onnx(pipe)

    onnx_out = run_onnx(model, X)
    expected = pipe.transform(X)

    assert set(onnx_out.keys()) == set(expected.columns)
    assert_onnx_close(onnx_out, expected, atol=1e-4)


def test_pipeline_to_scoring_onnx():
    """pipeline_to_scoring_onnx chains a Gators pipeline with a LightGBM ONNX model."""
    lgb = pytest.importorskip("lightgbm")
    onnxmltools = pytest.importorskip("onnxmltools")
    from onnxmltools.convert.common.data_types import FloatTensorType

    import numpy as np
    from gators.onnx_converters import pipeline_to_scoring_onnx

    X_train = pl.DataFrame({"A": [1.0, None, 3.0, 4.0, 5.0], "B": [5.0, 6.0, None, 8.0, 9.0]})
    y = np.array([1, 0, 1, 0, 1])

    pipe = Pipeline(steps=[
        ("imputer", NumericImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    pipe.fit(X_train)
    feature_columns = ["A", "B"]

    # Fit LightGBM on preprocessed features
    X_feat = pipe.transform(X_train).select(feature_columns).to_numpy().astype(np.float32)
    lgb_model = lgb.LGBMClassifier(n_estimators=3, max_depth=2)
    lgb_model.fit(X_feat, y)

    # Export to ONNX and combine with preprocessing
    model_onnx = onnxmltools.convert_lightgbm(
        lgb_model.booster_,
        initial_types=[("input", FloatTensorType([None, len(feature_columns)]))],
    )
    scoring_model = pipeline_to_scoring_onnx(pipe, model_onnx, feature_columns)

    # Run inference
    import onnxruntime as ort
    X_test = pl.DataFrame({"A": [2.0, 4.0], "B": [7.0, 8.0]})
    sess = ort.InferenceSession(scoring_model.SerializeToString(), providers=["CPUExecutionProvider"])
    feeds = {
        "A__in": X_test["A"].to_numpy(allow_copy=True),
        "B__in": X_test["B"].to_numpy(allow_copy=True),
    }
    label, proba = sess.run(None, feeds)
    assert label.shape == (2,)
    assert len(proba) == 2


# ── check_pipeline_onnx_compatibility ────────────────────────────────────────

def test_check_pipeline_onnx_compatibility(df):
    pipe = Pipeline(steps=[
        ("imputer", NumericImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    pipe.fit(df)
    result = check_pipeline_onnx_compatibility(pipe)
    assert result == {"imputer": True, "scaler": True}


# ── get_output_columns with drop_columns=False ────────────────────────────────

def test_get_output_columns_drop_columns_false():
    """_base_transformer_output_columns returns input + new cols when drop_columns=False."""
    X = pl.DataFrame({"A": [1.0, 2.0, 3.0]})
    t = StandardScaler(inplace=False, drop_columns=False)
    t.fit(X)
    result = get_output_columns(t, list(X.columns))
    assert result == ["A", "A__standard_scale"]


# ── Pipeline with renaming transformer (get_output_onnx_type reverse lookup) ──

def test_pipeline_scaler_inplace_false_drop_false():
    """pipeline_to_onnx triggers get_output_onnx_type reverse-_column_mapping lookup."""
    X = pl.DataFrame({"A": [1.0, None, 3.0, 4.0], "B": [5.0, 6.0, None, 8.0]})
    pipe = Pipeline(steps=[
        ("imputer", NumericImputer(strategy="median", inplace=False, drop_columns=True)),
    ])
    pipe.fit(X)
    model = pipeline_to_onnx(pipe, errors="coerce")
    onnx_out = run_onnx(model, X)
    assert "A__impute_median" in onnx_out


# ── Pipeline with STRING column (graph_input_types STRING promotion) ──────────

def test_pipeline_string_column_type_promotion():
    """pipeline_to_onnx promotes a column to STRING when a step declares STRING input."""
    from gators.imputers import StringImputer
    X = pl.DataFrame({"cat": ["a", None, "b", "a"], "val": [1.0, 2.0, 3.0, 4.0]})
    pipe = Pipeline(steps=[("imputer", StringImputer(strategy="constant", value="MISS"))])
    pipe.fit(X)
    model = pipeline_to_onnx(pipe)
    onnx_out = run_onnx(model, X)
    assert onnx_out["cat"][1] == "MISS"


# ── Pipeline with BOOL→INT64 promotion ───────────────────────────────────────

def test_pipeline_bool_to_string_cast():
    """CastColumns(dtype=String) on a Boolean column promotes graph input to INT64."""
    from gators.data_cleaning import CastColumns
    X = pl.DataFrame({"flag": pl.Series([True, None, False], dtype=pl.Boolean), "val": [1.0, 2.0, 3.0]})
    pipe = Pipeline(steps=[("cast", CastColumns(subset=["flag"], dtype=pl.String))])
    pipe.fit(X)
    model = pipeline_to_onnx(pipe)
    onnx_out = run_onnx(model, X)
    assert onnx_out["flag"][0] == "true"
    assert onnx_out["flag"][1] == ""
    assert onnx_out["flag"][2] == "false"


# ── Pipeline with BooleanImputer (get_output_onnx_type hook) ─────────────────

def test_pipeline_boolean_imputer():
    """pipeline_to_onnx calls get_output_onnx_type(BooleanImputer, col)."""
    X = pl.DataFrame({"flag": [True, None, False, True], "val": [1.0, 2.0, 3.0, 4.0]})
    pipe = Pipeline(steps=[("imputer", BooleanImputer(strategy="most_frequent"))])
    pipe.fit(X)
    model = pipeline_to_onnx(pipe)
    onnx_out = run_onnx(model, X)
    assert not np.isnan(float(onnx_out["flag"][1]))


# ── pipeline_to_scoring_onnx with minimal ONNX model ─────────────────────────

def test_pipeline_to_scoring_onnx_minimal(df):
    """pipeline_to_scoring_onnx with a hand-crafted model covers the extra-opset loop."""
    import onnx
    import onnx.helper as oh
    from onnx import TensorProto
    from gators.onnx_converters import pipeline_to_scoring_onnx

    pipe = Pipeline(steps=[("imputer", NumericImputer(strategy="median"))])
    pipe.fit(df)

    # Minimal identity model with an extra opset domain not present in the preprocessing graph
    ml_graph = oh.make_graph(
        [oh.make_node("Identity", inputs=["X"], outputs=["output"])],
        "MinimalModel",
        [oh.make_tensor_value_info("X", TensorProto.FLOAT, [None, 2])],
        [oh.make_tensor_value_info("output", TensorProto.FLOAT, [None, 2])],
    )
    ml_model = oh.make_model(ml_graph, opset_imports=[
        oh.make_opsetid("", 17),
        oh.make_opsetid("com.test.extra", 1),
    ])
    onnx.checker.check_model(ml_model)

    scoring_model = pipeline_to_scoring_onnx(pipe, ml_model, feature_columns=["A", "B"])
    assert scoring_model is not None
    domains = {o.domain for o in scoring_model.opset_import}
    assert "com.test.extra" in domains


def test_pipeline_int64_type_promotion():
    """FLOAT/DOUBLE → INT64 promotion when a step declares INT64 (export.py line 167)."""
    from gators.data_cleaning import CastColumns
    from gators.feature_generation_dt import BusinessTimeFeatures
    X = pl.DataFrame({"ts_i64": [1705305600_000_000, 1705330800_000_000]})
    pipe = Pipeline(steps=[
        ("cast", CastColumns(subset=["ts_i64"], dtype=pl.Datetime)),
        ("btf",  BusinessTimeFeatures(subset=["ts_i64"], features=["is_business_hour"])),
    ])
    pipe.fit(X)
    out = run_onnx(pipeline_to_onnx(pipe), X)
    assert "ts_i64__is_business_hour" in out


# ── create_session / run_session ──────────────────────────────────────────────

@pytest.fixture
def numeric_pipe_and_model(df):
    pipe = Pipeline(steps=[
        ("imp", NumericImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    pipe.fit(df)
    return pipe, pipeline_to_onnx(pipe)


def test_create_session_returns_inference_session(numeric_pipe_and_model):
    _, model = numeric_pipe_and_model
    sess = create_session(model)
    import onnxruntime as ort
    assert isinstance(sess, ort.InferenceSession)


def test_create_session_ort_enable_all(numeric_pipe_and_model):
    _, model = numeric_pipe_and_model
    import onnxruntime as ort
    sess = create_session(model)
    assert sess.get_session_options().graph_optimization_level == ort.GraphOptimizationLevel.ORT_ENABLE_ALL


def test_create_session_thread_counts(numeric_pipe_and_model):
    _, model = numeric_pipe_and_model
    sess = create_session(model, intra_op_num_threads=2, inter_op_num_threads=1)
    opts = sess.get_session_options()
    assert opts.intra_op_num_threads == 2
    assert opts.inter_op_num_threads == 1


def test_create_session_accepts_bytes(numeric_pipe_and_model):
    _, model = numeric_pipe_and_model
    sess = create_session(model.SerializeToString())
    import onnxruntime as ort
    assert isinstance(sess, ort.InferenceSession)


def test_create_session_saves_optimized_model(tmp_path, numeric_pipe_and_model):
    _, model = numeric_pipe_and_model
    out_path = str(tmp_path / "opt.onnx")
    create_session(model, optimized_model_path=out_path)
    assert (tmp_path / "opt.onnx").exists()


def test_run_session_single_pass(df, numeric_pipe_and_model):
    pipe, model = numeric_pipe_and_model
    sess = create_session(model)
    result = run_session(sess, df)
    expected = pipe.transform(df)
    assert set(result.columns) == set(expected.columns)
    assert_onnx_close(
        {c: result[c].to_numpy(allow_copy=True) for c in result.columns},
        expected,
        atol=1e-4,
    )


def test_run_session_batched_matches_single(df, numeric_pipe_and_model):
    _, model = numeric_pipe_and_model
    sess = create_session(model)
    full   = run_session(sess, df)
    batched = run_session(sess, df, batch_size=2)
    for col in full.columns:
        np.testing.assert_allclose(
            full[col].to_numpy(allow_copy=True),
            batched[col].to_numpy(allow_copy=True),
            atol=1e-6,
            err_msg=f"Mismatch in column '{col}'",
        )


def test_run_session_batch_larger_than_data_uses_single_pass(df, numeric_pipe_and_model):
    _, model = numeric_pipe_and_model
    sess = create_session(model)
    result = run_session(sess, df, batch_size=1_000_000)
    assert len(result) == len(df)


def test_run_session_string_column():
    """run_session handles STRING input columns correctly."""
    from gators.feature_generation_str import Contains
    X = pl.DataFrame({"text": ["hello world", "foo bar", "baz"]})
    t = Contains(contains_dict={"text": ["hello"]})
    t.fit(X)
    from gators.onnx_converters import to_onnx_graph
    sess = create_session(to_onnx_graph(t))
    result = run_session(sess, X)
    assert result["text__contains_hello"].to_list() == [True, False, False]


def test_create_session_from_file_path(tmp_path, numeric_pipe_and_model):
    """create_session with a str file path exercises lines 421-422."""
    _, model = numeric_pipe_and_model
    onnx_path = str(tmp_path / "model.onnx")
    with open(onnx_path, "wb") as f:
        f.write(model.SerializeToString())
    sess = create_session(onnx_path)
    import onnxruntime as ort
    assert isinstance(sess, ort.InferenceSession)


def test_to_int64_plain_int_column():
    """_to_int64 non-datetime branch (line 363): plain Int64 series has no time_unit."""
    from gators.onnx_converters._export import _to_int64
    s = pl.Series([1, 2, 3], dtype=pl.Int64)
    arr = _to_int64(s)
    assert arr.tolist() == [1, 2, 3]


def test_to_int64_boolean_column_null_sentinel():
    """_to_int64 boolean branch: nulls map to -1, matching CastColumns' bool→string
    LabelEncoder sentinel (-1=null, 0=false, 1=true)."""
    from gators.onnx_converters._export import _to_int64
    s = pl.Series([True, False, None], dtype=pl.Boolean)
    arr = _to_int64(s)
    assert arr.tolist() == [1, 0, -1]


def test_make_feed_unknown_type_fallback():
    """_make_feed else-branch: unknown tensor type falls back to float32 cast.
    Extra column 'y' is skipped (covers the `continue` branch for missing keys).
    """
    from gators.onnx_converters._export import _make_feed
    import numpy as np
    meta = {"x__in": "tensor(uint32)"}         # not in _TYPE_MAP → else branch
    df = pl.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0]})  # "y__in" not in meta → continue
    feeds = _make_feed(meta, df)
    assert "x__in" in feeds
    assert "y__in" not in feeds
    assert feeds["x__in"].dtype == np.float32


def test_run_session_datetime_column():
    """_to_int64 datetime branch (lines 482-484) via a Datetime input column."""
    from gators.feature_generation_dt import OrdinalFeatures
    from datetime import datetime
    X = pl.DataFrame({"ts": [datetime(2024, 1, 1), datetime(2024, 6, 15)]})
    t = OrdinalFeatures(subset=["ts"], components=["month"])
    t.fit(X)
    from gators.onnx_converters import to_onnx_graph
    sess = create_session(to_onnx_graph(t))
    result = run_session(sess, X)
    assert result["ts__month"].to_list() == [1, 6]


def test_run_session_unknown_tensor_type_uses_float32_fallback(df, numeric_pipe_and_model):
    """The ``conv else`` fallback (line 491) fires when the session input type is not in _TYPE_MAP.

    Build a float32 identity model so the fallback cast(Float32) is type-compatible,
    then patch one input's advertised type to an unrecognised string.
    """
    import onnx.helper as oh, onnx.numpy_helper, onnx
    from onnx import TensorProto

    # Trivial identity model with float32 input so the fallback cast matches
    g = oh.make_graph(
        [oh.make_node("Identity", ["x__in"], ["x"])],
        "id_f32",
        [oh.make_tensor_value_info("x__in", TensorProto.FLOAT, [None])],
        [oh.make_tensor_value_info("x", TensorProto.FLOAT, [None])],
    )
    m = oh.make_model(g, opset_imports=[oh.make_opsetid("", 17)])
    sess = create_session(m)

    class _FakeInput:
        def __init__(self, inp):
            self.name = inp.name
            self.type = "tensor(uint32)"   # not in _TYPE_MAP → triggers else branch

    original_get_inputs = sess.get_inputs
    sess.get_inputs = lambda: [_FakeInput(inp) for inp in original_get_inputs()]  # type: ignore[method-assign]
    try:
        X_f32 = pl.DataFrame({"x": [1.0, 2.0, 3.0]})
        result = run_session(sess, X_f32)
        assert result is not None
    finally:
        sess.get_inputs = original_get_inputs


@pytest.mark.parametrize("errors", ["raise", "coerce"])
def test_pipeline_ending_in_a_model_is_rejected(df, errors):
    """The steps before the model export; the model itself has its own exporter."""
    from sklearn.linear_model import LinearRegression

    from gators.onnx_converters import OnnxNotSupportedError

    pipe = Pipeline(steps=[
        ("imputer", NumericImputer(strategy="median")),
        ("model", LinearRegression()),
    ])
    pipe.fit(df, pl.Series("y", [1.0, 2.0, 3.0, 4.0]))
    with pytest.raises(OnnxNotSupportedError, match="'model' is a model"):
        pipeline_to_onnx(pipe, errors=errors)

    steps = pipe[:-1]
    assert_onnx_close(run_onnx(pipeline_to_onnx(steps), df), steps.transform(df), atol=1e-4)


def test_nullable_integers_and_booleans():
    X = pl.DataFrame({"i": [1, None, 4], "b": [True, None, False], "c": [7, None, 8]})
    pipe = Pipeline(steps=[
        ("cast", CastColumns(subset=["c"], dtype=pl.String)),
        ("scaler", StandardScaler(subset=["i"])),
    ]).fit(X)
    out = run_session(create_session(pipeline_to_onnx(pipe, nullable=True)), X)
    assert out["i"].is_nan()[1]
    assert out["b"].to_list()[::2] == [1.0, 0.0] and out["b"].is_nan()[1]
    assert out["c"].to_list() == ["7", "", "8"]
    # By default a null integer is fed as 0.
    assert run_session(create_session(pipeline_to_onnx(pipe)), X)["c"].to_list() == ["7", "0", "8"]


@pytest.mark.parametrize("nullable, dtype", [(False, pl.Float64), (True, pl.Int64)])
def test_cast_null_string_to_number(nullable, dtype):
    X = pl.DataFrame({"s": ["1", None, "12"]})
    pipe = Pipeline(steps=[("cast", CastColumns(subset=["s"], dtype=dtype))]).fit(X)
    out = run_session(create_session(pipeline_to_onnx(pipe, nullable=nullable)), X)["s"]
    assert out.to_list()[::2] == [1.0, 12.0] and out.is_nan()[1]


def test_run_session_time_column():
    X = pl.DataFrame({"t": [dt.time(1), None]})
    pipe = Pipeline(steps=[("cast", CastColumns(subset=["t"], dtype=pl.Int64))]).fit(X)
    assert run_session(create_session(pipeline_to_onnx(pipe)), X)["t"].to_list() == [3600 * 10**9, 0]


_NULLABLE_TIMES = pl.DataFrame({
    "a": [dt.datetime(1972, 2, 29, 23, 30), None, dt.datetime(1970, 1, 1), dt.datetime(2024, 7, 4, 9)],
    "b": [dt.datetime(2024, 1, 1), dt.datetime(2024, 3, 2), None, dt.datetime(2023, 12, 25)],
    "d": [dt.date(2024, 12, 25), None, dt.date(1970, 1, 1), None],
    "t": [dt.time(1), None, dt.time(0), dt.time(23, 59)],
    "us": [dt.datetime(2020, 5, 17, 13, 45), None, dt.datetime(1999, 12, 31, 23), None],
    "x": [1.0, 2.0, 3.0, 4.0],
})


@pytest.mark.parametrize("steps", [
    [OrdinalFeatures(subset=["a"], components=["hour", "month", "year"])],
    [CyclicFeatures(subset=["a"], components=["hour", "month"], angles=[0, 90])],
    [BusinessTimeFeatures(subset=["a"])],
    [TimeBinFeatures(subset=["a"])],
    [HolidayFeatures(subset=["a", "d"])],
    [OrdinalFeatures(subset=["d"], components=["day_of_week", "weekend", "month_end"])],
    [CyclicFeatures(subset=["t"], components=["hour", "minute"], angles=[0])],
    [DiffFeatures(column_pairs=[("a", "d"), ("d", "b"), ("d", "d")], reference_dates={"d": "2020-01-01"},
                  units=["d", "h", "m", "s"])],
    [DiffFeatures(column_pairs=[("a", "us"), ("us", "a")], units=["d", "s"])],
    [DiffFeatures(column_pairs=[("a", "b")], reference_dates={"a": "2020-01-01"}, units=["d", "h"])],
    [DurationToDatetime(subset=["x"], reference_date="a", unit="d"), OrdinalFeatures(components=["day_of_month"])],
    [IsNull(subset=["a", "t"]), DropColumns(subset=["b"])],
    [CastColumns(subset=["t", "d"], dtype=pl.Int64), NumericImputer(subset=["t", "d"], strategy="mean")],
    [CastColumns(subset=["t"], dtype=pl.Int64, inplace=False)],
    [RenameColumns(column_mapping={"a": "z"}), OrdinalFeatures(subset=["z"], components=["day_of_month"])],
], ids=lambda steps: "-".join(type(step).__name__ for step in steps))
@pytest.mark.parametrize("time_unit", ["ms", "us", "ns"])
@pytest.mark.parametrize("nullable", [False, True])
def test_dates_and_times(steps, time_unit, nullable):
    X = _NULLABLE_TIMES.with_columns(pl.col("a", "b").dt.cast_time_unit(time_unit))
    if not nullable:
        X = X.with_columns(pl.all().fill_null(strategy="forward"))
    pipe = Pipeline(steps=[(str(i), clone(step)) for i, step in enumerate(steps)]).fit(X)
    out = run_session(create_session(pipeline_to_onnx(pipe, nullable=nullable)), X)
    expected = pipe.transform(X)
    assert set(out.columns) == set(expected.columns)
    for col in expected.columns:
        want = expected[col]
        if want.dtype == pl.String:
            assert out[col].to_list() == want.fill_null("").to_list(), col
            continue
        want = want.to_physical().cast(pl.Float64).fill_null(float("nan"))
        np.testing.assert_allclose(out[col].cast(pl.Float64), want, rtol=1e-6, atol=1e-6, err_msg=col)



@pytest.mark.parametrize("step", [
    OrdinalFeatures(subset=["a"], components=[
        "century", "year", "month", "week", "day_of_week", "day_of_month", "day_of_year", "month_end",
        "leap_year", "hour", "minute", "second"]),
    CyclicFeatures(subset=["a"], components=["hour", "minute", "second", "day_of_week", "day_of_month",
                                             "day_of_year", "week", "month"], angles=[0, 90]),
    BusinessTimeFeatures(subset=["a"]),
    TimeBinFeatures(subset=["a"]),
    HolidayFeatures(subset=["a"]),
    DiffFeatures(column_pairs=[("a", "us"), ("us", "a"), ("a", "d")], reference_dates={"a": "1965-01-01"},
                 units=["d", "h", "m", "s"]),
    DurationToDatetime(subset=["x"], reference_date="a", unit="d"),
], ids=lambda step: type(step).__name__)
@pytest.mark.parametrize("time_unit", ["ms", "us", "ns"])
@pytest.mark.parametrize("nullable", [False, True])
def test_datetimes_before_1970(step, time_unit, nullable):
    a = [dt.datetime(1960, 2, 29, 23, 30, 15, 1), dt.datetime(1969, 12, 31, 23, 59, 59, 999_999),
         dt.datetime(1959, 12, 25, 9), dt.datetime(1960, 1, 1), dt.datetime(1901, 7, 4, 6, 0, 1),
         dt.datetime(1970, 1, 1, 0, 0, 1)]
    X = pl.DataFrame({
        "a": a, "us": a[::-1], "d": [v.date() for v in a], "x": [float(i) for i in range(6)]
    }).with_columns(pl.col("a").dt.cast_time_unit(time_unit))
    # A nullable input is a float64, which holds present-day nanoseconds to within 128 ns only.
    inexact = nullable and time_unit == "ns"
    if time_unit == "ns" and not nullable:
        X = X.with_columns(pl.col("a") - pl.duration(nanoseconds=1, time_unit="ns"))
    pipe = Pipeline(steps=[("step", clone(step))]).fit(X)
    out = run_session(create_session(pipeline_to_onnx(pipe, nullable=nullable)), X)
    for col, want in pipe.transform(X).to_dict().items():
        if want.dtype == pl.String:
            assert out[col].to_list() == want.to_list(), col
        elif want.dtype.is_temporal():
            gap = (out[col].cast(pl.Int64) - want.to_physical()).abs().max()
            assert gap <= (128 if inexact else 0), col
        else:
            np.testing.assert_allclose(
                out[col].cast(pl.Float64), want.cast(pl.Float64), rtol=1e-6, atol=1e-6, err_msg=col
            )