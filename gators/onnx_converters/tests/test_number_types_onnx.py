# SPDX-License-Identifier: Apache-2.0
"""Exported graphs give the values of Polars whatever the number types of the columns."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from gators.clippers import (
    CustomClipper,
    GaussianClipper,
    IQRClipper,
    MADClipper,
    QuantileClipper,
)
from gators.feature_generation import (
    ComparisonFeatures,
    ConditionFeatures,
    GroupStatisticsFeatures,
    PolynomialFeatures,
    RowStatisticsFeatures,
    ScalarMathFeatures,
    WeightedSumFeatures,
)
from gators.imputers import IterativeImputer, KNNImputer
from gators.onnx_converters import create_session, pipeline_to_onnx, run_session, to_onnx_graph
from gators.pipeline import Pipeline
from gators.scalers import (
    ArcSinhScaler,
    ArcSinSquareRootScaler,
    BoxCox,
    Log1pScaler,
    MaxAbsScaler,
    MinmaxScaler,
    Normalizer,
    PowerScaler,
    QuantileTransformer,
    RobustScaler,
    StandardScaler,
    YeoJohnson,
)

from .conftest import run_onnx

VALUES = {"a": [1, 2, 4, 9, 7, 3], "b": [5, 1, 8, 2, 6, 4], "c": [3, 9, 1, 4, 2, 8]}
FRAMES = {
    "int64": pl.DataFrame(VALUES),
    "int32": pl.DataFrame(VALUES, schema=dict.fromkeys("abc", pl.Int32)),
    "float32": pl.DataFrame(VALUES, schema=dict.fromkeys("abc", pl.Float32)),
    "mixed": pl.DataFrame(VALUES, schema={"a": pl.Int64, "b": pl.Float64, "c": pl.Float32}),
}
FRAMES = {name: X.with_columns(g=pl.Series(list("xyxyxy"))) for name, X in FRAMES.items()}


def _condition(op, value):
    return ConditionFeatures(conditions=[{"column": "a", "op": op, "value": value}])


TRANSFORMERS = {
    "standard": lambda: StandardScaler(),
    "standard_new_columns": lambda: StandardScaler(inplace=False, drop_columns=False),
    "minmax": lambda: MinmaxScaler(),
    "maxabs": lambda: MaxAbsScaler(),
    "robust": lambda: RobustScaler(),
    "log1p": lambda: Log1pScaler(),
    "arcsinh": lambda: ArcSinhScaler(),
    "yeojohnson": lambda: YeoJohnson(),
    "scalar_math": lambda: ScalarMathFeatures(
        operations=[
            {"column": "a", "op": "/", "scalar": 4},
            {"column": "a", "op": "*", "scalar": 0.5},
        ]
    ),
    "weighted_sum": lambda: WeightedSumFeatures(
        column_groups=[["a", "b", "c"]], coefficients=[[0.5, 1.5, 0.25]], biases=[0.3]
    ),
    "polynomial": lambda: PolynomialFeatures(subset=["a", "b"], degree=2),
    "row_statistics": lambda: RowStatisticsFeatures(
        column_groups={"k": ["a", "b", "c"]}, func=["mean", "std"]
    ),
    "group_statistics": lambda: GroupStatisticsFeatures(
        subset=["a", "b"], by=["g"], func=["mean", "std"]
    ),
    # Both comparisons start with the same column and operator.
    "comparison": lambda: ComparisonFeatures(
        subset_a=["a", "a"], subset_b=["b", "c"], operators=[">", ">"]
    ),
    "condition_fractional": lambda: _condition("<", 2.5),
    "condition_whole": lambda: _condition(">", 2),
}


def _assert_same(onnx_out, expected, rtol=1e-5):
    for col in expected.columns:
        if expected[col].dtype.is_numeric():
            np.testing.assert_allclose(
                np.asarray(onnx_out[col], dtype=np.float64),
                expected[col].cast(pl.Float64).to_numpy(),
                rtol=rtol,
                atol=1e-5,
                err_msg=col,
            )


@pytest.mark.parametrize("frame", FRAMES)
@pytest.mark.parametrize("name", TRANSFORMERS)
def test_transformer(name, frame):
    X = FRAMES[frame]
    t = TRANSFORMERS[name]().fit(X)
    _assert_same(run_onnx(to_onnx_graph(t), X), t.transform(X))


@pytest.mark.parametrize("float_datatype", ["float32", "float64"])
@pytest.mark.parametrize("frame", FRAMES)
@pytest.mark.parametrize("name", TRANSFORMERS)
def test_pipeline(name, frame, float_datatype):
    X = FRAMES[frame]
    pipe = Pipeline(steps=[("t", TRANSFORMERS[name]())]).fit(X)
    session = create_session(pipeline_to_onnx(pipe, float_datatype=float_datatype))
    _assert_same(run_session(session, X), pipe.transform(X))


def test_computed_columns_feed_later_steps():
    X = FRAMES["mixed"]
    pipe = Pipeline(
        steps=[(n, TRANSFORMERS[n]()) for n in ("scalar_math", "weighted_sum", "standard")]
    ).fit(X)
    _assert_same(run_session(create_session(pipeline_to_onnx(pipe)), X), pipe.transform(X))


def test_original_integer_columns_stay_integers():
    X = FRAMES["int64"]
    pipe = Pipeline(steps=[("t", TRANSFORMERS["weighted_sum"]())]).fit(X)
    out = run_session(create_session(pipeline_to_onnx(pipe)), X)
    assert [out[c].dtype for c in "abc"] == [pl.Int64] * 3


@pytest.mark.parametrize("dtype", [pl.Int64, pl.Float64])
@pytest.mark.parametrize("nullable", [False, True])
@pytest.mark.parametrize(
    "bounds",
    [
        {"lower_bounds": {"a": -2.5}},
        {"upper_bounds": {"a": 2.5}},
        {"lower_bounds": {"a": -2.5}, "upper_bounds": {"a": 2.5}},
    ],
)
def test_clipper(bounds, nullable, dtype):
    X = pl.DataFrame({"a": [-9, -2, 0, 2, 9]}, schema={"a": dtype})
    pipe = Pipeline(steps=[("clip", CustomClipper(**bounds))]).fit(X)
    model = pipeline_to_onnx(pipe, nullable=nullable)
    _assert_same(run_session(create_session(model), X), pipe.transform(X))


@pytest.mark.parametrize(
    "imputer", [lambda: IterativeImputer(max_iter=1), lambda: KNNImputer(n_neighbors=2)]
)
def test_model_imputer_fills_integers(imputer):
    X = pl.DataFrame({"a": [1, None, 4, 9, 7, 3], "b": [5, 1, 8, 2, 6, 4]})
    pipe = Pipeline(steps=[("impute", imputer())]).fit(X)
    model = pipeline_to_onnx(pipe, nullable=True)
    _assert_same(run_session(create_session(model), X), pipe.transform(X))


NEW_COLUMN_CLASSES = {
    ArcSinhScaler: {},
    ArcSinSquareRootScaler: {},
    BoxCox: {},
    Log1pScaler: {},
    MaxAbsScaler: {},
    MinmaxScaler: {},
    Normalizer: {},
    PowerScaler: {},
    QuantileTransformer: {"n_quantiles": 5},
    RobustScaler: {},
    StandardScaler: {},
    YeoJohnson: {},
    CustomClipper: {"lower_bounds": {"a": 0.2}, "upper_bounds": {"a": 0.6}},
    GaussianClipper: {"n_sigmas": 1},
    IQRClipper: {},
    MADClipper: {},
    QuantileClipper: {},
}


@pytest.mark.parametrize("dtype", [pl.Int64, pl.Float32, pl.Float64])
@pytest.mark.parametrize("drop_columns", [False, True])
@pytest.mark.parametrize("cls", NEW_COLUMN_CLASSES, ids=lambda cls: cls.__name__)
def test_results_in_new_columns(cls, drop_columns, dtype):
    if dtype != pl.Int64:
        values = [0.1, 0.2, 0.4, 0.9, 0.7, 0.3]
    elif cls is ArcSinSquareRootScaler:  # needs values in [0, 1]
        values = [0, 1, 1, 0, 1, 0]
    else:
        values = [1, 2, 4, 9, 7, 3]
    X = pl.DataFrame({"a": values, "z": range(6)}, schema={"a": dtype, "z": pl.Int64})
    params = NEW_COLUMN_CLASSES[cls] | {"inplace": False, "drop_columns": drop_columns}
    if cls is not CustomClipper:  # its bounds name the columns
        params["subset"] = ["a"]
    t = cls(**params)
    pipe = Pipeline(steps=[("t", t)]).fit(X)
    expected = pipe.transform(X)
    out = run_session(create_session(pipeline_to_onnx(pipe, float_datatype="float64")), X)
    assert set(out.columns) == set(expected.columns)
    assert out["z"].dtype == pl.Int64
    if not drop_columns and dtype == pl.Int64:
        assert out["a"].dtype == pl.Int64
    _assert_same(out, expected)
