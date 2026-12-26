# SPDX-License-Identifier: Apache-2.0
"""JSON persistence of transformers (``save``/``load`` with a ``.json`` path)."""

import json
import math
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
import polars.selectors as cs
import pytest
from polars.testing import assert_frame_equal
from sklearn.linear_model import LinearRegression

from gators.encoders import OrdinalEncoder, TargetEncoder
from gators.exceptions import SerializationError
from gators.feature_generation import FunctionTransformer
from gators.imputers import KNNImputer, NumericImputer, StringImputer
from gators.pipeline import Pipeline
from gators.scalers import StandardScaler
from gators.transformer import _serialization
from gators.transformer._base_transformer import _BaseTransformer


@pytest.fixture
def X() -> pl.DataFrame:
    return pl.DataFrame({"a": [1.0, None, 3.0, 5.0], "b": ["x", "y", None, "x"]})


Y = pl.Series("y", [0, 1, 0, 1])


class Doubler(_BaseTransformer):
    """A transformer defined outside gators."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X.with_columns(pl.col(pl.Float64) * 2)


@pytest.mark.parametrize(
    "value",
    [
        None,
        True,
        10**30,
        0.1 + 0.2,
        math.inf,
        "é",
        b"\x00\xff",
        (1, (2.5, "a")),
        {"a", "b"},
        frozenset({1}),
        {None: 1, 2.5: "x", True: None, date(2026, 1, 2): [1]},
        {"$float": "not a tag"},
        date(2026, 1, 2),
        time(1, 2, 3),
        timedelta(days=-1, microseconds=5),
        datetime(2026, 1, 2, 3, 4, 5, 6),
        datetime(2026, 1, 2, tzinfo=timezone(timedelta(hours=2))),
        datetime(2026, 10, 25, 1, 30, tzinfo=ZoneInfo("Europe/London"), fold=1),
        Decimal("1.20"),
        np.float32(0.1),
        np.int64(3),
        pl.Float64,
        pl.Datetime("ms", "UTC"),
        pl.Duration("us"),
        pl.Enum(["b", "a"]),
        pl.Decimal(10, 2),
        pl.List(pl.Struct({"x": pl.Int8, "y": pl.List(pl.String)})),
        pl.Array(pl.Int64, (2, 3)),
        pl.Categorical(),
    ],
)
def test_value_round_trip(value):
    text = json.dumps(_serialization._encode(value, "value"), allow_nan=False)
    restored = _serialization._decode(json.loads(text))
    assert restored == value
    assert type(restored) is type(value)


def test_nan_arrays_and_frames_round_trip(X):
    def round_trip(value):
        return _serialization._decode(json.loads(json.dumps(_serialization._encode(value, "v"))))

    assert math.isnan(round_trip(math.nan))
    array = np.array([[1.0, np.nan, np.inf], [-0.0, 2.0, 3.0]], dtype=np.float32)
    np.testing.assert_array_equal(round_trip(array), array)
    assert round_trip(array).dtype == np.float32
    assert_frame_equal(round_trip(X), X)
    assert round_trip(X["b"]).to_list() == X["b"].to_list()
    assert round_trip(X["b"]).name == "b"


@pytest.mark.parametrize(
    "transformer",
    [
        StandardScaler(subset=cs.numeric() - cs.starts_with("z")),
        NumericImputer(strategy="median"),
        OrdinalEncoder(),
        TargetEncoder(),
        KNNImputer(n_neighbors=2),
    ],
    ids=lambda t: type(t).__name__,
)
def test_fitted_transformer_round_trip(transformer, X, tmp_path):
    path = tmp_path / "t.json"
    transformer.fit(X, Y)
    transformer.save(path)
    loaded = _BaseTransformer.load(path)
    assert type(loaded) is type(transformer)
    assert loaded.get_feature_names_out() == transformer.get_feature_names_out()
    assert_frame_equal(loaded.transform(X), transformer.transform(X))


def test_pipeline_round_trip(X, tmp_path):
    pipe = Pipeline(
        steps=[
            ("num", NumericImputer(strategy="mean")),
            ("str", StringImputer(strategy="constant", value="?")),
            ("nested", Pipeline(steps=[("enc", OrdinalEncoder()), ("scale", StandardScaler())])),
        ]
    ).fit(X)
    pipe.save(tmp_path / "pipe.json")
    loaded = Pipeline.load(tmp_path / "pipe.json")
    assert_frame_equal(loaded.transform(X), pipe.transform(X))
    assert_frame_equal(loaded.transform(X.lazy()).collect(), pipe.transform(X))


def test_unfitted_round_trip(X, tmp_path):
    StandardScaler(subset=["a"]).save(tmp_path / "t.json")
    loaded = _BaseTransformer.load(tmp_path / "t.json")
    assert loaded.subset == ["a"]
    assert not loaded._is_fitted
    loaded.fit(X)


def test_format_argument_overrides_the_extension(X, tmp_path):
    scaler = StandardScaler(subset=["a"]).fit(X)
    scaler.save(tmp_path / "t.model", format="json")
    assert json.loads((tmp_path / "t.model").read_text())["format_version"] == 1
    assert_frame_equal(
        _BaseTransformer.load(tmp_path / "t.model", format="json").transform(X),
        scaler.transform(X),
    )
    with pytest.raises(ValueError, match="format must be"):
        scaler.save(tmp_path / "t", format="yaml")


def test_json_path_never_reads_pickle(X, tmp_path):
    StandardScaler(subset=["a"]).fit(X).save(tmp_path / "t.json", format="pickle")
    with pytest.raises(SerializationError, match="not a gators JSON file"):
        _BaseTransformer.load(tmp_path / "t.json")


def test_models_and_functions_are_refused(X, tmp_path):
    path = tmp_path / "t.json"
    path.write_text("previous")
    pipe = Pipeline(steps=[("s", StandardScaler(subset=["a"])), ("m", LinearRegression())])
    with pytest.raises(SerializationError, match=r"pipe\[:-1\]"):
        pipe.save(path)
    with pytest.raises(SerializationError, match="format='pickle'"):
        FunctionTransformer(func=len).save(path)
    mapped = pl.col("a").map_elements(lambda v: v, return_dtype=pl.Float64)
    with pytest.raises(SerializationError, match="wraps a Python function"):
        FunctionTransformer(exprs={"c": mapped}).save(path)
    assert path.read_text() == "previous"


def _edit(path, change):
    document = json.loads(path.read_text())
    change(document)
    path.write_text(json.dumps(document))


def test_loading_refuses_a_python_function_in_an_expression(tmp_path):
    path = tmp_path / "t.json"
    FunctionTransformer(exprs={"c": pl.col("a") + 1}).save(path)
    unsafe = {"AnonymousFunction": {"function": [80, 76]}}
    _edit(path, lambda d: d["transformer"]["params"]["exprs"].update(c={"$expr": unsafe}))
    with pytest.raises(SerializationError, match="wraps a Python function"):
        _BaseTransformer.load(path)


@pytest.mark.parametrize("name", ["os.system", "gators.scalers.pl", "gators.nothing.Scaler"])
def test_loading_builds_only_transformers(name, X, tmp_path):
    path = tmp_path / "t.json"
    StandardScaler(subset=["a"]).fit(X).save(path)
    _edit(path, lambda d: d["transformer"].update({"class": name}))
    with pytest.raises(SerializationError, match="needs the transformer class"):
        _BaseTransformer.load(path)


def test_class_defined_outside_gators(X, tmp_path):
    transformer = Doubler().fit(X)
    transformer.save(tmp_path / "t.json")
    loaded = _BaseTransformer.load(tmp_path / "t.json")
    assert isinstance(loaded, Doubler)
    assert_frame_equal(loaded.transform(X), transformer.transform(X))


def test_version_tolerance(X, tmp_path):
    """A moved module, an unknown state entry and an unreadable selector still load."""
    path = tmp_path / "t.json"
    scaler = StandardScaler(subset=cs.numeric()).fit(X)
    scaler.save(path)

    def change(document):
        content = document["transformer"]
        content["class"] = "gators.scalers.old_module.StandardScaler"
        content["state"]["_removed"] = 1
        content["params"]["subset"] = {"$expr": {"Selector": "FromAnotherVersion"}}

    _edit(path, change)
    loaded = _BaseTransformer.load(path)
    assert loaded.subset == ["a"]
    assert_frame_equal(loaded.transform(X), scaler.transform(X))


def test_newer_format_and_unknown_parameter_are_reported(X, tmp_path):
    path = tmp_path / "t.json"
    StandardScaler(subset=["a"]).fit(X).save(path)
    _edit(path, lambda d: d["transformer"]["params"].update(new_option=1))
    with pytest.raises(SerializationError, match="new_option"):
        _BaseTransformer.load(path)
    _edit(path, lambda d: d.update(format_version=99))
    with pytest.raises(SerializationError, match="upgrade gators"):
        _BaseTransformer.load(path)
