# SPDX-License-Identifier: Apache-2.0
import numpy as np
import polars as pl
import pytest
from pydantic import ValidationError
from sklearn.preprocessing import QuantileTransformer as SkQuantileTransformer

from gators.scalers import QuantileTransformer


@pytest.fixture
def data():
    rng = np.random.default_rng(1)
    fit = pl.DataFrame(
        {
            "a": rng.lognormal(size=500),
            "b": rng.integers(0, 5, 500),
            "c": rng.normal(size=500),
            "s": ["x"] * 500,
        }
    )
    new = pl.DataFrame(
        {
            "a": rng.lognormal(size=60) * 3,
            "b": rng.integers(-1, 7, 60),
            "c": rng.normal(size=60) * 2,
            "s": ["y"] * 60,
        }
    )
    return fit, new


@pytest.mark.parametrize("output_distribution", ["uniform", "normal"])
@pytest.mark.parametrize("n_quantiles", [10, 100, 1000])
def test_matches_numpy_quantiles_and_sklearn_mapping(data, output_distribution, n_quantiles):
    fit, new = data
    num = ["a", "b", "c"]
    t = QuantileTransformer(n_quantiles=n_quantiles, output_distribution=output_distribution)
    t.fit(fit)
    assert t.subset_ == num
    # scikit-learn 1.10 changed how it computes the quantiles: take them from numpy and
    # use scikit-learn only as the reference for the mapping.
    values = fit.select(num).to_numpy().astype(float)
    references = np.linspace(0, 1, min(n_quantiles, fit.height))
    quantiles = np.maximum.accumulate(np.nanpercentile(values, references * 100, axis=0))
    sk = SkQuantileTransformer(
        n_quantiles=len(references), output_distribution=output_distribution
    ).fit(values)
    sk.n_quantiles_, sk.references_, sk.quantiles_ = len(references), references, quantiles
    out = t.transform(new)
    assert np.allclose(out.select(num).to_numpy(), sk.transform(new.select(num).to_numpy().astype(float)))
    assert np.allclose(np.array(list(t.quantiles_.values())).T, quantiles)
    assert np.allclose(t.references_, references)
    assert out["s"].to_list() == new["s"].to_list()
    assert all(out[c].dtype == pl.Float64 for c in num)
    restored = t.inverse_transform(out)
    expected = sk.inverse_transform(sk.transform(new.select(num).to_numpy().astype(float)))
    assert np.allclose(restored.select(num).to_numpy(), expected)


def test_not_inplace(data):
    fit, new = data
    t = QuantileTransformer(subset=["a"], inplace=False).fit(fit)
    out = t.transform(new)
    assert out.columns == ["b", "c", "s", "a__quantile"]
    assert t.get_feature_names_out() == ["b", "c", "s", "a__quantile"]
    restored = t.inverse_transform(t.transform(fit))
    assert np.allclose(restored["a"].to_numpy(), fit["a"].to_numpy())

    kept = QuantileTransformer(subset=["a"], inplace=False, drop_columns=False).fit_transform(fit)
    assert kept.columns == ["a", "b", "c", "s", "a__quantile"]


def test_nulls_and_nans():
    X = pl.DataFrame({"a": [1.0, None, 3.0, float("nan"), 2.0]})
    out = QuantileTransformer().fit_transform(X)["a"]
    assert out[1] is None
    assert np.isnan(out[3])
    assert out.drop_nulls().drop_nans().to_list() == [0.0, 1.0, 0.5]


def test_all_null_column():
    X = pl.DataFrame({"a": [None, None]}, schema={"a": pl.Float64})
    assert QuantileTransformer().fit_transform(X)["a"].to_list() == [None, None]


def test_out_of_range_values_clip_to_bounds():
    fit = pl.DataFrame({"a": [0.0, 1.0, 2.0]})
    t = QuantileTransformer().fit(fit)
    assert t.transform(pl.DataFrame({"a": [-5.0, 9.0]}))["a"].to_list() == [0.0, 1.0]


def test_params_unchanged_and_clone(data):
    from sklearn.base import clone

    fit, _ = data
    t = QuantileTransformer(n_quantiles=20).fit(fit)
    assert t.subset is None
    assert len(t.references_) == 20
    assert clone(t).get_params() == t.get_params()


def test_invalid_params():
    with pytest.raises(ValidationError):
        QuantileTransformer(n_quantiles=1)
    with pytest.raises(ValidationError):
        QuantileTransformer(output_distribution="lognormal")


def test_no_numeric_column_passes_through():
    X = pl.DataFrame({"A": ["x", "y"]})
    qt = QuantileTransformer().fit(X)
    assert qt.transform(X).equals(X)


def test_inverse_transform_keeps_quantile_columns_when_drop_columns_false():
    X = pl.DataFrame({"A": [1.0, -2.0, 3.0]})
    qt = QuantileTransformer(inplace=False, drop_columns=False).fit(X)
    out = qt.inverse_transform(qt.transform(X).drop("A"))
    assert out.columns == ["A__quantile", "A"]
    np.testing.assert_allclose(out["A"].to_numpy(), [1.0, -2.0, 3.0])


def test_quantiles_equal_nanpercentile_with_nulls_and_nans():
    rng = np.random.default_rng(0)
    a = rng.lognormal(size=503)
    a[::7] = np.nan
    X = pl.DataFrame({"a": a, "b": rng.integers(0, 5, 503)}).with_columns(
        pl.when(pl.int_range(503) % 11 == 0).then(None).otherwise(pl.col("a")).alias("a")
    )
    t = QuantileTransformer(n_quantiles=97).fit(X)
    data = X.select(pl.all().cast(pl.Float64).fill_null(float("nan"))).to_numpy()
    expected = np.maximum.accumulate(np.nanpercentile(data, np.array(t.references_) * 100, axis=0))
    assert np.array_equal(np.array(list(t.quantiles_.values())).T, expected)


def test_all_null_column_quantiles_are_nan():
    X = pl.DataFrame({"a": [None, None, None]}, schema={"a": pl.Float64})
    t = QuantileTransformer(n_quantiles=3).fit(X)
    assert np.isnan(t.quantiles_["a"]).all()
    assert t.transform(X)["a"].to_list() == [None, None, None]
