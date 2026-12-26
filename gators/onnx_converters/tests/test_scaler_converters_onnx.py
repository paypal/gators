# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import math
import numpy as np
import polars as pl
import pytest

from gators.scalers import (
    ArcSinSquareRootScaler, ArcSinhScaler, BoxCox, Log1pScaler,
    MinmaxScaler, PowerScaler, RobustScaler, YeoJohnson,
)
from gators.onnx_converters import to_onnx_graph
from .conftest import assert_onnx_close, run_onnx


@pytest.fixture
def df():
    return pl.DataFrame({"A": [1.0, 2.0, 3.0, 4.0], "B": [5.0, 6.0, 7.0, 8.0]})


def _compare(t, df, atol=1e-4, float_datatype="float64"):
    """Fit, export, run ONNX and compare against Polars transform output."""
    t.fit(df)
    model = to_onnx_graph(t, float_datatype=float_datatype)
    onnx_out = run_onnx(model, df)
    expected = t.transform(df)
    assert_onnx_close(onnx_out, expected, atol=atol)


def test_minmax_scaler(df):
    _compare(MinmaxScaler(), df)


def test_robust_scaler(df):
    _compare(RobustScaler(), df)


@pytest.mark.parametrize("base", ["e", "2", "10"])
def test_log1p_scaler(df, base):
    _compare(Log1pScaler(base=base), df)


def test_arcsinh_scaler(df):
    _compare(ArcSinhScaler(), df)


def test_arcsinh_scaler_float32():
    X = pl.DataFrame({"A": pl.Series([1.0, 2.0, 3.0, 4.0], dtype=pl.Float32)})
    _compare(ArcSinhScaler(), X, float_datatype="float32")


def test_arcsin_sqrt_scaler():
    # ArcSin requires values in [0, 1]
    X = pl.DataFrame({"A": [0.1, 0.3, 0.5, 0.9], "B": [0.2, 0.4, 0.6, 0.8]})
    _compare(ArcSinSquareRootScaler(), X)


def test_arcsin_sqrt_scaler_float32():
    X = pl.DataFrame({"A": pl.Series([0.1, 0.3, 0.5, 0.9], dtype=pl.Float32)})
    _compare(ArcSinSquareRootScaler(), X, float_datatype="float32")


def test_power_scaler(df):
    _compare(PowerScaler(power=2.0), df)


def test_boxcox_lambda_nonzero(df):
    _compare(BoxCox(lambdas={"A": 0.5, "B": 2.0}), df)


def test_boxcox_lambda_zero(df):
    _compare(BoxCox(lambdas={"A": 0.0, "B": 0.0}), df)


def test_yeo_johnson_lambda_nonzero(df):
    _compare(YeoJohnson(lambdas={"A": 0.5, "B": 1.5}), df)


def test_yeo_johnson_lambda_zero(df):
    _compare(YeoJohnson(lambdas={"A": 0.0, "B": 0.0}), df)


def test_yeo_johnson_lambda_two():
    # lambda=2 triggers -log(-X+1) for negative branch
    X = pl.DataFrame({"A": [-1.0, -0.5, 0.5, 1.0]})
    _compare(YeoJohnson(lambdas={"A": 2.0}), X)


def test_scaler_passthrough(df):
    """Columns not in subset must pass through unchanged (bit-accurate)."""
    t = MinmaxScaler(subset=["A"])
    t.fit(df)
    model = to_onnx_graph(t)
    onnx_out = run_onnx(model, df)
    np.testing.assert_array_equal(onnx_out["B"], df["B"].to_numpy(allow_copy=True))


# ── Float / Int / Bool pass-through dtypes ───────────────────────────────

def test_scaler_passthrough_float_int_bool():
    """Float32, Float64, Int, and Bool columns not in subset pass through unchanged."""
    n = 3
    X = pl.DataFrame({"A": [1.0, 2.0, 3.0],
        "float32_pass": pl.Series([10.0, 20.0, 30.0, 40.0][:n], dtype=pl.Float32),
        "float64_pass": pl.Series([1.5,  2.5,  3.5,  4.5][:n],  dtype=pl.Float64),
        "int_pass":     pl.Series([100,  200,  300,  400][:n],   dtype=pl.Int64),
        "bool_pass":    pl.Series([True, False, True, False][:n], dtype=pl.Boolean),
    })
    t = MinmaxScaler(subset=['A'])
    t.fit(X)
    model = to_onnx_graph(t)
    onnx_out = run_onnx(model, X)
    np.testing.assert_array_equal(onnx_out["float32_pass"], X["float32_pass"].to_numpy(allow_copy=True))
    np.testing.assert_array_equal(onnx_out["float64_pass"], X["float64_pass"].to_numpy(allow_copy=True))
    np.testing.assert_array_equal(onnx_out["int_pass"].astype(np.int64),  X["int_pass"].to_numpy(allow_copy=True))
    np.testing.assert_array_equal(onnx_out["bool_pass"].astype(bool),     X["bool_pass"].to_numpy(allow_copy=True))


def test_boxcox_estimated_lambdas(df):
    _compare(BoxCox(), df)


def test_yeo_johnson_estimated_lambdas():
    X = pl.DataFrame({"A": [-2.0, -0.5, 0.3, 1.0, 4.0], "B": [0.1, 0.2, 0.4, 1.5, 9.0]})
    _compare(YeoJohnson(), X)


@pytest.mark.parametrize("feature_range", [(-1.0, 1.0), (2.0, 5.0)])
def test_minmax_scaler_feature_range(df, feature_range):
    _compare(MinmaxScaler(feature_range=feature_range), df)


def test_max_abs_scaler():
    from gators.scalers import MaxAbsScaler

    X = pl.DataFrame({"A": [-4.0, 0.0, 2.0], "B": [1.0, 5.0, 10.0], "C": [0.0, 0.0, 0.0]})
    _compare(MaxAbsScaler(), X)
    _compare(MaxAbsScaler(subset=["A"], inplace=False), X)


# ── QuantileTransformer ───────────────────────────────────────────────────────


@pytest.fixture
def quantile_data():
    rng = np.random.default_rng(3)
    fit = pl.DataFrame(
        {"A": rng.lognormal(size=300), "B": rng.integers(0, 6, 300).astype(float), "C": rng.normal(size=300)}
    )
    new = pl.DataFrame(
        {
            "A": np.r_[rng.lognormal(size=40) * 2, [fit["A"].min(), fit["A"].max(), -1.0, 1e6]],
            "B": np.r_[rng.integers(-1, 8, 40).astype(float), [0.0, 5.0, 2.0, 3.0]],
            "C": np.r_[rng.normal(size=40) * 3, [fit["C"].min(), fit["C"].max(), 0.0, -50.0]],
        }
    )
    return fit, new


@pytest.mark.parametrize("output_distribution", ["uniform", "normal"])
@pytest.mark.parametrize("n_quantiles", [2, 10, 1000])
def test_quantile_transformer(quantile_data, output_distribution, n_quantiles):
    from gators.scalers import QuantileTransformer

    fit, new = quantile_data
    t = QuantileTransformer(n_quantiles=n_quantiles, output_distribution=output_distribution).fit(fit)
    onnx_out = run_onnx(to_onnx_graph(t), new)
    assert_onnx_close(onnx_out, t.transform(new), atol=1e-6)


def test_quantile_transformer_float32_and_not_inplace(quantile_data):
    from gators.scalers import QuantileTransformer

    fit, new = quantile_data
    fit32 = fit.cast(pl.Float32)
    t = QuantileTransformer(n_quantiles=50, subset=["A"], inplace=False).fit(fit32)
    onnx_out = run_onnx(to_onnx_graph(t, float_datatype="float32"), new.cast(pl.Float32))
    assert_onnx_close(onnx_out, t.transform(new.cast(pl.Float32)), atol=1e-5)


@pytest.mark.parametrize(
    ("output_distribution", "float_datatype"),
    [("uniform", "float64"), ("uniform", "float32"), ("normal", "float64")],
)
def test_quantile_transformer_repeated_quantiles(output_distribution, float_datatype):
    """On a repeated quantile the result is halfway between its first and last rank."""
    from gators.scalers import QuantileTransformer

    dtype = pl.Float64 if float_datatype == "float64" else pl.Float32
    X = pl.DataFrame({"A": [0.1] * 5 + [1.1] * 9 + [2.2, 3.3, 3.3]}, schema={"A": dtype})
    t = QuantileTransformer(n_quantiles=9, output_distribution=output_distribution).fit(X)
    new = pl.DataFrame({"A": [0.0, 0.1, 0.7, 1.1, 1.2, 3.3, 9.0]}, schema={"A": dtype})
    out = run_onnx(to_onnx_graph(t, float_datatype=float_datatype), new)
    assert_onnx_close(out, t.transform(new), atol=1e-5)


def test_quantile_transformer_nan_stays_nan():
    from gators.scalers import QuantileTransformer

    t = QuantileTransformer(n_quantiles=3).fit(pl.DataFrame({"A": [1.0, 2.0, 4.0]}))
    out = run_onnx(to_onnx_graph(t), pl.DataFrame({"A": [float("nan"), 2.0]}))
    np.testing.assert_allclose(out["A"], [np.nan, 0.5])


def test_quantile_transformer_int_input():
    from gators.scalers import QuantileTransformer

    X = pl.DataFrame({"A": [1, 5, 2, 8, 3, 3, 9]})
    t = QuantileTransformer(n_quantiles=4).fit(X)
    assert_onnx_close(run_onnx(to_onnx_graph(t), X), t.transform(X), atol=1e-9)


def test_quantile_transformer_single_row():
    from gators.scalers import QuantileTransformer

    t = QuantileTransformer().fit(pl.DataFrame({"A": [2.0]}))
    X = pl.DataFrame({"A": [1.0, 2.0, 3.0]})
    assert_onnx_close(run_onnx(to_onnx_graph(t), X), t.transform(X), atol=1e-9)


# ── Normalizer ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("norm", ["l1", "l2", "max"])
def test_normalizer(norm):
    from gators.scalers import Normalizer

    X = pl.DataFrame({"A": [3.0, -1.0, 0.0, 2.0], "B": [4.0, 1.0, 0.0, -7.0], "C": [1.0, 2.0, 3.0, 4.0]})
    _compare(Normalizer(norm=norm, subset=["A", "B"]), X)
    _compare(Normalizer(norm=norm, inplace=False), X)


def test_normalizer_float32_and_int():
    from gators.scalers import Normalizer

    X32 = pl.DataFrame({"A": [3.0, 1.0], "B": [4.0, 2.0]}).cast(pl.Float32)
    _compare(Normalizer(), X32, float_datatype="float32")
    _compare(Normalizer(norm="l1"), pl.DataFrame({"A": [3, 1], "B": [4, 2]}), atol=1e-9)


def test_normalizer_without_numeric_column_passes_through():
    from gators.scalers import Normalizer

    X = pl.DataFrame({"A": ["a", "b"]})
    out = run_onnx(to_onnx_graph(Normalizer().fit(X)), X)
    assert out["A"].tolist() == ["a", "b"]


@pytest.mark.parametrize("inplace", [True, False])
@pytest.mark.parametrize("scaler_name", [
    "StandardScaler", "MinmaxScaler", "MaxAbsScaler", "RobustScaler", "Log1pScaler",
    "ArcSinhScaler", "ArcSinSquareRootScaler", "YeoJohnson", "PowerScaler",
    "QuantileTransformer", "Normalizer",
])
def test_scaler_after_target_encoder(scaler_name, inplace):
    """A scaler on an encoder's FLOAT output keeps FLOAT, even though it declares Float64."""
    import gators.scalers
    from gators.encoders import TargetEncoder
    from gators.onnx_converters import create_session, pipeline_to_onnx, run_session
    from gators.pipeline import Pipeline

    X = pl.DataFrame({"a": [1.0, 2.0, 3.0, 4.0] * 5, "c": ["x", "y", "x", "z"] * 5})
    y = pl.Series("y", [0, 1, 1, 0] * 5)
    kwargs = {"n_quantiles": 10} if scaler_name == "QuantileTransformer" else {}
    scaler = getattr(gators.scalers, scaler_name)(inplace=inplace, **kwargs)
    pipe = Pipeline(steps=[("enc", TargetEncoder(subset=["c"])), ("scale", scaler)]).fit(X, y)
    out = run_session(create_session(pipeline_to_onnx(pipe)), X)
    expected = pipe.transform(X)
    for col in expected.columns:
        assert np.allclose(out[col].cast(pl.Float64).to_numpy(), expected[col].to_numpy(), atol=1e-5, equal_nan=True)
