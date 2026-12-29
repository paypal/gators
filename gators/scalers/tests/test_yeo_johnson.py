# SPDX-License-Identifier: Apache-2.0
import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from gators.scalers import YeoJohnson


def test_transform_default():
    X = pl.DataFrame(
        {
            "A": [1, 2, 3, 4, 5],
            "B": [10, 20, 30, 40, 50],
            "C": ["a", "b", "c", "d", "e"],
        }
    )

    lambdas = {"A": 0, "B": 2}
    scaler = YeoJohnson(lambdas=lambdas, inplace=False).fit(X)
    transformed_X = scaler.transform(X)

    expected_X = X.with_columns(
        [
            pl.when(pl.col("A") >= 0)
            .then(pl.col("A").log1p())
            .otherwise(-((-pl.col("A") + 1) ** 2 - 1) / 2)
            .alias("A__yeojohnson"),
            pl.when(pl.col("B") >= 0)
            .then(((pl.col("B") + 1) ** 2 - 1) / 2)
            .otherwise(-(-pl.col("B")).log1p())
            .alias("B__yeojohnson"),
        ]
    ).drop(["A", "B"])

    assert_frame_equal(transformed_X, expected_X)


def test_transform_subset_columns():
    X = pl.DataFrame(
        {
            "A": [1, 2, 3, 4, 5],
            "B": [10, 20, 30, 40, 50],
            "C": ["a", "b", "c", "d", "e"],
        }
    )

    lambdas = {"A": 0}
    scaler = YeoJohnson(lambdas=lambdas, inplace=False).fit(X)
    transformed_X = scaler.transform(X)

    expected_X = X.with_columns(
        [
            pl.when(pl.col("A") >= 0)
            .then(pl.col("A").log1p())
            .otherwise(-((-pl.col("A") + 1) ** 2 - 1) / 2)
            .alias("A__yeojohnson")
        ]
    ).drop(["A"])

    assert_frame_equal(transformed_X, expected_X)


def test_transform_drop_columns_false():
    X = pl.DataFrame(
        {
            "A": [1, 2, 3, 4, 5],
            "B": [10, 20, 30, 40, 50],
            "C": ["a", "b", "c", "d", "e"],
        }
    )

    lambdas = {"A": 0, "B": 2}
    scaler = YeoJohnson(lambdas=lambdas, drop_columns=False, inplace=False).fit(X)
    transformed_X = scaler.transform(X)

    expected_X = X.with_columns(
        [
            pl.when(pl.col("A") >= 0)
            .then(pl.col("A").log1p())
            .otherwise(-((-pl.col("A") + 1) ** 2 - 1) / 2)
            .alias("A__yeojohnson"),
            pl.when(pl.col("B") >= 0)
            .then(((pl.col("B") + 1) ** 2 - 1) / 2)
            .otherwise(-(-pl.col("B")).log1p())
            .alias("B__yeojohnson"),
        ]
    )

    assert_frame_equal(transformed_X, expected_X)


@pytest.fixture
def sample_data():
    return pl.DataFrame({"A": [-1, 0, 1, 2], "B": [-2, -1, 0, 1]})


def test_transform_lambda_zero(sample_data):
    transformer = YeoJohnson(lambdas={"A": 0}, drop_columns=False, inplace=False)
    transformer.fit(sample_data)
    transformed_X = transformer.transform(sample_data)
    expected_X = sample_data.with_columns(
        [
            pl.when(pl.col("A") >= 0)
            .then(pl.col("A").log1p())
            .otherwise(-((-pl.col("A") + 1) ** 2 - 1) / 2)
            .alias("A__yeojohnson")
        ]
    )
    assert_frame_equal(transformed_X, expected_X)


def test_transform_lambda_two(sample_data):
    transformer = YeoJohnson(lambdas={"A": 2}, drop_columns=False, inplace=False)
    transformer.fit(sample_data)
    transformed_X = transformer.transform(sample_data)
    expected_X = sample_data.with_columns(
        [
            pl.when(pl.col("A") >= 0)
            .then(((pl.col("A") + 1) ** 2 - 1) / 2)
            .otherwise(-(-pl.col("A")).log1p())
            .alias("A__yeojohnson")
        ]
    )
    assert_frame_equal(transformed_X, expected_X)


def test_transform_lambda_non_zero_non_two(sample_data):
    transformer = YeoJohnson(lambdas={"A": 1.5}, drop_columns=False, inplace=False)
    transformer.fit(sample_data)
    transformed_X = transformer.transform(sample_data)
    expected_X = sample_data.with_columns(
        [
            pl.when(pl.col("A") >= 0)
            .then(((pl.col("A") + 1) ** 1.5 - 1) / 1.5)
            .otherwise(-((-pl.col("A") + 1) ** 0.5 - 1) / 0.5)
            .alias("A__yeojohnson")
        ]
    )
    assert_frame_equal(transformed_X, expected_X)


if __name__ == "__main__":
    pytest.main()


def test_yeojohnson_inplace_true_default():
    X = pl.DataFrame({"A": [0, 1, 2], "B": [-1, 0, 1], "C": ["a", "b", "c"]})
    scaler = YeoJohnson(lambdas={"A": 0.5, "B": 1.5}).fit(X)
    result = scaler.transform(X)
    assert "A" in result.columns
    assert "B" in result.columns
    assert "A__yeojohnson" not in result.columns


def test_yeojohnson_inplace_true_lambda_zero():
    X = pl.DataFrame({"A": [-1, 0, 1, 2]})
    scaler = YeoJohnson(lambdas={"A": 0}).fit(X)
    result = scaler.transform(X)
    assert result.columns == ["A"]
    assert "A__yeojohnson" not in result.columns


def test_yeojohnson_inplace_true_lambda_two():
    X = pl.DataFrame({"A": [-2, -1, 0, 1, 2]})
    scaler = YeoJohnson(lambdas={"A": 2}).fit(X)
    result = scaler.transform(X)
    assert result.columns == ["A"]


def test_yeojohnson_inplace_true_inverse_transform():
    X = pl.DataFrame({"A": [0.0, 1.0, 2.0, 5.0]})
    scaler = YeoJohnson(lambdas={"A": 0.5}).fit(X)
    X_t = scaler.transform(X)
    X_r = scaler.inverse_transform(X_t)
    assert (X_r["A"].cast(pl.Float64) - X["A"].cast(pl.Float64)).abs().max() < 1e-5


def test_yeojohnson_inplace_true_inverse_transform_negative():
    X = pl.DataFrame({"A": [-3.0, -1.0, 0.0, 1.0]})
    scaler = YeoJohnson(lambdas={"A": 0.5}).fit(X)
    X_t = scaler.transform(X)
    X_r = scaler.inverse_transform(X_t)
    assert (X_r["A"].cast(pl.Float64) - X["A"].cast(pl.Float64)).abs().max() < 1e-5


def test_yeojohnson_get_params_includes_inplace():
    scaler = YeoJohnson(lambdas={"A": 0.5})
    params = scaler.get_params()
    assert "inplace" in params
    assert params["inplace"] is True


def test_yeojohnson_inplace_true_inverse_transform_missing_column_skipped():
    """Test that missing columns are silently skipped in inplace=True inverse_transform."""
    import polars as pl
    X = pl.DataFrame({"A": [1.0, 2.0], "B": [3.0, 4.0]})
    scaler = YeoJohnson(lambdas={"A": 0.5, "B": 0.5}).fit(X)
    X_partial = pl.DataFrame({"A": [0.5, 1.0]})  # only A, missing B
    result = scaler.inverse_transform(X_partial)
    assert "A" in result.columns
    assert "B" not in result.columns


# ── Automatic lambda estimation (ROADMAP C1) ─────────────────────────────────


@pytest.fixture
def skewed():
    import numpy as np

    rng = np.random.default_rng(0)
    return pl.DataFrame(
        {
            "A": rng.lognormal(size=200) - 1.5,
            "B": -rng.exponential(size=200),
            "C": rng.integers(0, 50, size=200),
        }
    )


def test_estimated_lambdas_match_sklearn(skewed):
    import numpy as np
    from sklearn.preprocessing import PowerTransformer

    scaler = YeoJohnson().fit(skewed)
    assert scaler.lambdas is None
    assert scaler.subset_ == ["A", "B", "C"]
    data = skewed.to_numpy().astype(float)
    ref = PowerTransformer(method="yeo-johnson", standardize=False).fit(data)
    assert np.allclose(list(scaler.lambdas_.values()), ref.lambdas_)
    assert np.allclose(scaler.transform(skewed).to_numpy(), ref.transform(data))


def test_fixed_and_estimated_lambdas(skewed):
    scaler = YeoJohnson(subset=["A", "B"], lambdas={"B": 1.0}).fit(skewed)
    assert scaler.lambdas == {"B": 1.0}
    assert list(scaler.lambdas_) == ["A", "B"]
    assert scaler.lambdas_["B"] == 1.0
    out = scaler.transform(skewed)
    assert_frame_equal(out.select("B", "C"), skewed.select("B", "C"), check_dtypes=False)


def test_estimated_lambdas_clone_and_refit(skewed):
    from sklearn.base import clone

    scaler = YeoJohnson(subset=["A"]).fit(skewed)
    assert clone(scaler).subset == ["A"]
    first = scaler.lambdas_["A"]
    scaler.fit(skewed.with_columns(pl.col("A") * 2))
    assert scaler.lambdas_["A"] != first


def test_estimated_lambdas_inverse_transform(skewed):
    scaler = YeoJohnson(inplace=False).fit(skewed.select("A", "B"))
    restored = scaler.inverse_transform(scaler.transform(skewed.select("A", "B")))
    assert_frame_equal(restored, skewed.select("A", "B"), abs_tol=1e-8)


def test_estimate_constant_column():
    X = pl.DataFrame({"A": [3.0, 3.0, 3.0]})
    scaler = YeoJohnson().fit(X)
    assert scaler.lambdas_ == {"A": 1.0}
    assert_frame_equal(scaler.transform(X), X)


@pytest.mark.parametrize("sign", ["mixed", "negative", "positive"])
def test_estimated_lambdas_match_scipy_for_every_sign(sign):
    from scipy import stats

    rng = np.random.default_rng(3)
    x = {
        "mixed": rng.normal(size=400) * 5,
        "negative": -rng.lognormal(size=400),
        "positive": rng.lognormal(size=400),
    }[sign]
    lmb = YeoJohnson().fit(pl.DataFrame({"A": x})).lambdas_["A"]
    assert abs(lmb - stats.yeojohnson_normmax(x)) < 1e-5
