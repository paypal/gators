# SPDX-License-Identifier: Apache-2.0
"""Exported graphs treat missing values as Polars does: nulls are skipped or stay null."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from gators.feature_generation import (
    AsymmetryIndexFeatures,
    ComparisonFeatures,
    ConcentrationIndexFeatures,
    ConditionFeatures,
    DistanceFeatures,
    EntropyFeatures,
    FourierFeatures,
    GeneralizedRatioFeatures,
    HHIFeatures,
    MathFeatures,
    PlanRotationFeatures,
    PolynomialFeatures,
    RatioFeatures,
    RowStatisticsFeatures,
    RuleFeatures,
    ScalarMathFeatures,
    WeightedSumFeatures,
)
from gators.onnx_converters import create_session, pipeline_to_onnx, run_session
from gators.pipeline import Pipeline

# Rows with no, one, two and only missing values.
VALUES = {
    "a": [1, None, 4, 9, None, 3, None, 0],
    "b": [5, 1, None, 2, None, None, None, 0],
    "c": [3, 9, 1, None, 2, None, None, 4],
}
GROUP = ["a", "b", "c"]
OPERATORS = [">", "<", ">=", "<=", "==", "!="]
MATH = ["sum", "mean", "min", "max", "range", "std", "var", "minus", "mul", "abs_diff"]


def _rules(logic, *ops):
    conditions = [
        {"column": "a", "op": ops[0], "value": 2},
        {"column": "b", "op": ops[1], "other_column": "c"},
        {"column": "c", "op": ops[2], "value": 1.5},
    ]
    return RuleFeatures(
        rules=[conditions[:1], conditions[:2], conditions],
        rule_logic=logic,
        new_column_names=["r1", "r2", "r3"],
    )


TRANSFORMERS = {
    "weighted_sum": lambda: WeightedSumFeatures(
        column_groups=[GROUP], coefficients=[[0.5, 1.5, 0.25]], biases=[0.3]
    ),
    "row_statistics": lambda: RowStatisticsFeatures(
        column_groups={"k": GROUP},
        func=["min", "max", "mean", "std", "range", "sum", "count"],
    ),
    "math": lambda: MathFeatures(
        groups=[GROUP, ["a", "b"]], func=[*MATH, "count_null", "count_zero", "count_nonzero"]
    ),
    "math_one_column": lambda: MathFeatures(groups=[["a"]], func=["std", "var", "mean", "sum"]),
    "hhi": lambda: HHIFeatures(column_groups=[GROUP]),
    "entropy": lambda: EntropyFeatures(column_groups=[GROUP]),
    "concentration": lambda: ConcentrationIndexFeatures(
        numerator_columns=["a"], denominator_columns=[["b", "c"]]
    ),
    "generalized_ratio": lambda: GeneralizedRatioFeatures(
        numerator_columns=[["a", "b"], []],
        denominator_columns=[["b", "c"], ["a", "c"]],
        numerator_coefficients=[[1.0, 2.0], []],
        denominator_coefficients=[[0.5, 1.0], [1.0, 1.0]],
        numerator_biases=[0.5, 1.0],
    ),
    "comparison": lambda: ComparisonFeatures(
        subset_a=["a"] * 8, subset_b=["b"] * 8, operators=[*OPERATORS, "is_null", "is_not_null"]
    ),
    "condition_value": lambda: ConditionFeatures(
        conditions=[{"column": "a", "op": op, "value": 3} for op in OPERATORS]
        + [{"column": "a", "op": op} for op in ("is_null", "is_not_null")]
    ),
    "condition_column": lambda: ConditionFeatures(
        conditions=[{"column": "a", "op": op, "other_column": "b"} for op in OPERATORS]
    ),
    "rule_and": lambda: _rules("and", ">", ">", ">"),
    "rule_or": lambda: _rules("or", ">", ">", ">"),
    "rule_and_not_equal": lambda: _rules("and", "!=", "!=", "!="),
    "rule_or_equal": lambda: _rules("or", "==", "==", "=="),
    "scalar_math": lambda: ScalarMathFeatures(
        operations=[
            {"column": "a", "op": op, "scalar": s}
            for op, s in [("+", 2), ("-", 2), ("*", 2), ("/", 2), ("**", 2), ("**", 0), ("%", 2)]
        ]
    ),
    "ratio": lambda: RatioFeatures(numerator_columns=["a"], denominator_columns=["b"]),
    "asymmetry": lambda: AsymmetryIndexFeatures(x_columns=["a"], y_columns=["b"]),
    "polynomial": lambda: PolynomialFeatures(subset=["a", "b"], degree=2),
    "plan_rotation": lambda: PlanRotationFeatures(columns=[["a", "b"]], angles=[30.0]),
    "fourier": lambda: FourierFeatures(subset=["a"], periods=[12.0]),
    **{
        method: lambda method=method: DistanceFeatures(
            lats=["a", "c"], longs=["b", "c"], method=method, drop_columns=False
        )
        for method in ("euclidean", "manhattan", "haversine")
    },
}


def _assert_same(out, expected):
    for col in expected.columns:
        if expected[col].dtype.is_numeric():
            np.testing.assert_allclose(
                out[col].cast(pl.Float64).to_numpy(),
                expected[col].cast(pl.Float64).to_numpy(),
                rtol=1e-5,
                atol=1e-5,
                err_msg=col,
            )


@pytest.mark.parametrize("dtype", [pl.Float64, pl.Float32, pl.Int64])
@pytest.mark.parametrize("name", TRANSFORMERS)
def test_transformer(name, dtype):
    X = pl.DataFrame(VALUES, schema=dict.fromkeys(GROUP, dtype))
    pipe = Pipeline(steps=[("t", TRANSFORMERS[name]())]).fit(X)
    model = pipeline_to_onnx(pipe, float_datatype="float64", nullable=dtype == pl.Int64)
    _assert_same(run_session(create_session(model), X), pipe.transform(X))


def test_division():
    # Floats only: Polars' pl.reduce truncates the ratio of integers, the graph does not.
    X = pl.DataFrame(VALUES, schema=dict.fromkeys(GROUP, pl.Float64)).with_columns(
        pl.col("b", "c").replace(0, 1)
    )
    pipe = Pipeline(steps=[("t", MathFeatures(groups=[GROUP], func=["div"]))]).fit(X)
    model = pipeline_to_onnx(pipe, float_datatype="float64")
    _assert_same(run_session(create_session(model), X), pipe.transform(X))


@pytest.mark.parametrize("name", TRANSFORMERS)
def test_default_export(name):
    X = pl.DataFrame(VALUES, schema=dict.fromkeys(GROUP, pl.Float64))
    pipe = Pipeline(steps=[("t", TRANSFORMERS[name]())]).fit(X)
    _assert_same(run_session(create_session(pipeline_to_onnx(pipe)), X), pipe.transform(X))


@pytest.mark.parametrize(
    "transformer",
    [
        ComparisonFeatures(
            subset_a=["s", "s"], subset_b=["s", "s"], operators=["is_null", "is_not_null"]
        ),
        ConditionFeatures(
            conditions=[{"column": "s", "op": op} for op in ("is_null", "is_not_null")]
        ),
    ],
    ids=["comparison", "condition"],
)
def test_null_checks_on_strings(transformer):
    X = pl.DataFrame({"s": ["x", None, "z"]})
    pipe = Pipeline(steps=[("t", transformer)]).fit(X)
    out = run_session(create_session(pipeline_to_onnx(pipe)), X)
    expected = pipe.transform(X)
    assert expected.width == 3
    _assert_same(out, expected)
