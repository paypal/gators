# SPDX-License-Identifier: Apache-2.0
import datetime as dt
from decimal import Decimal

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal
from sklearn.base import clone

from gators.automl import FeaturePlanner
from gators.automl._task import infer_task
from gators.pipeline import Pipeline

N = 60
START = dt.datetime(2023, 1, 1)


def _roles(X, y=None, **options):
    planner = FeaturePlanner(**options)
    planner.build(X, y)
    return dict(planner.plan_.select("column", "role").iter_rows())


@pytest.fixture
def y():
    return pl.Series("y", [i % 2 for i in range(N)])


@pytest.mark.parametrize(
    "values, role",
    [
        (pl.Series([float(i) for i in range(N)]), "numeric"),
        (pl.Series(range(N)).cast(pl.Decimal(10, 2)), "numeric"),
        (pl.Series([f"{i}.5" for i in range(N)]), "numeric"),
        (pl.Series([f"0{i % 20:03d}" for i in range(N)]), "categorical"),
        (pl.Series([i % 2 == 0 for i in range(N)]), "boolean"),
        (pl.Series(["a", "b"] * (N // 2)), "categorical"),
        (pl.Series(["a", "b"] * (N // 2), dtype=pl.Categorical), "categorical"),
        (pl.Series(["a", "b"] * (N // 2), dtype=pl.Enum(["a", "b"])), "categorical"),
        (pl.Series([f"c{i % 20}" for i in range(N)]), "categorical"),
        (pl.Series([f"id{i}" for i in range(N)]), "drop"),
        (pl.Series([f"the order number {i} was late" for i in range(N)]), "text"),
        (pl.Series([START + dt.timedelta(days=i) for i in range(N)]), "datetime"),
        (pl.Series([START.date() + dt.timedelta(days=i) for i in range(N)]), "datetime"),
        (pl.Series([str(START.date() + dt.timedelta(days=i)) for i in range(N)]), "datetime"),
        (pl.Series([dt.timedelta(days=i) for i in range(N)]), "elapsed"),
        (pl.Series([dt.time(i % 24) for i in range(N)]), "elapsed"),
        (pl.Series([[1.0, float(i)] for i in range(N)]), "list"),
        (pl.Series([[1.0, float(i)] for i in range(N)], dtype=pl.Array(pl.Float64, 2)), "list"),
        (pl.Series([["a"], ["a", "b"]] * (N // 2)), "labels"),
        (pl.Series([[[1]], [[2]]] * (N // 2)), "drop"),
        (pl.Series([b"a", b"b"] * (N // 2)), "drop"),
        (pl.Series([object() for _ in range(N)], dtype=pl.Object), "drop"),
        (pl.Series([None] * N), "drop"),
        (pl.Series(["x"] * N), "drop"),
        # Missingness is a signal: one value plus nulls is not constant.
        (pl.Series(["x", None] * (N // 2)), "categorical"),
    ],
)
def test_role_and_numeric_output(values, role, y):
    X = pl.DataFrame({"keep": np.arange(N) % 7, "c": values})
    planner = FeaturePlanner()
    out = planner.fit_transform(X, y)
    assert dict(planner.plan_.select("column", "role").iter_rows())["c"] == role
    assert all(dtype.is_numeric() or dtype == pl.Boolean for dtype in out.dtypes)
    generated = [c for c in out.columns if c.startswith("c")]
    assert bool(generated) == (role != "drop")
    assert planner.transform(X).columns == out.columns


def test_infinities_become_null_without_imputation(y):
    X = pl.DataFrame({"a": [None, 1.0, float("inf")] * (N // 3)})
    out = FeaturePlanner(impute=None).fit_transform(X, y)
    assert out["a"].to_list()[:3] == [None, 1.0, None]
    assert out.columns == ["a"]


@pytest.mark.parametrize("impute, expected", [("mean", 7 / 3), ("median", 2.0)])
def test_numeric_nulls_and_infinities_are_imputed(impute, expected, y):
    X = pl.DataFrame({
        "f": [None, 1.0, 2.0, 4.0, float("inf"), float("nan")] * (N // 6),
        # The mean of an integer column must not be truncated.
        "i": [None, 1, 2, 4, None, None] * (N // 6),
    })
    out = FeaturePlanner(impute=impute).fit_transform(X, y)
    for name in ["f", "i"]:
        assert np.allclose(out[name][:6], [expected, 1, 2, 4, expected, expected])
        assert out[f"{name}__is_null"].to_list()[:6] == [1, 0, 0, 0, 1, 1]


@pytest.mark.parametrize("dtype", [pl.String, pl.Categorical, pl.Enum(["a", "b"])])
def test_category_and_boolean_nulls_are_imputed_with_a_constant(dtype, y):
    X = pl.DataFrame({
        "c": pl.Series(["a", None, "b"] * (N // 3), dtype=dtype),
        "b": [True, None, False] * (N // 3),
    })
    out = FeaturePlanner().fit_transform(X, y)
    assert out["c__MISSING"].to_list()[:3] == [0, 1, 0]
    assert out["b"].to_list()[:3] == [True, False, False]
    assert out["b__is_null"].to_list()[:3] == [0, 1, 0]


def test_no_null_is_left_in_any_role(y):
    def holes(values):
        return [None if i % 5 == 0 else v for i, v in enumerate(values)]

    stamps = [START + dt.timedelta(hours=31 * i) for i in range(N)]
    X = pl.DataFrame({
        "when": holes(stamps),
        "day": holes([s.date() for s in stamps]),
        "clock": holes([s.time() for s in stamps]),
        "took": holes([dt.timedelta(minutes=i) for i in range(N)]),
        "vec": holes([[float(j) for j in range(i % 4)] for i in range(N)]),
        "tags": holes([["a"], ["a", "b"]] * (N // 2)),
        "text": holes([f"the order number {i} was late" for i in range(N)]),
        "city": holes([f"c{i % 20}" for i in range(N)]),
    })
    planner = FeaturePlanner()
    train = planner.fit_transform(X, y)
    empty = planner.transform(X.clear(1))
    assert empty.columns == train.columns
    for out in [train, empty]:
        assert sum(out.null_count().row(0)) == 0
    sources = ["when", "day", "clock", "took", "vec__length", "tags__length", "text"]
    assert {f"{c}__is_null" for c in sources} <= set(train.columns)


def test_datetime_features(y):
    stamps = [START + dt.timedelta(hours=31 * i) for i in range(N)]
    X = pl.DataFrame({
        "when": stamps,
        "day": [s.date() for s in stamps],
        "clock": [s.time() for s in stamps],
    })
    out = FeaturePlanner().fit_transform(X, y)
    for name in ["when", "day"]:
        assert {f"{name}__month", f"{name}__month__sin0", f"{name}__month__sin90"} <= set(
            out.columns
        )
        weekday = X[name].dt.weekday() <= 5
        assert (out[f"{name}__is_business_day"] == weekday.cast(pl.Float64)).all()
    assert "when__is_business_hour" in out.columns
    assert "day__is_business_hour" not in out.columns
    assert "clock__hour__sin0" in out.columns
    assert not any("holiday" in c for c in out.columns)

    out = FeaturePlanner(holiday_country="US").fit_transform(X, y)
    # 2023-01-01 is New Year's Day.
    assert out["day__is_holiday"][0] == out["when__is_holiday"][0] == 1


def test_struct_fields_are_planned():
    X = pl.DataFrame({"s": [{"a": i, "b": {"c": "xy"[i % 2]}} for i in range(N)]})
    assert _roles(X) == {"s__a": "numeric", "s__b__c": "categorical"}
    out = FeaturePlanner(roles={"s__a": "drop"}).fit_transform(X)
    assert out.columns == ["s__b__c__x", "s__b__c__y"]


def test_dates_give_gaps_and_mixed_time_zones_do_not_fail():
    a = pl.Series([START + dt.timedelta(hours=7 * i) for i in range(N)])
    # The gap must vary, or it is dropped as a constant.
    b = pl.Series([START + dt.timedelta(hours=5 * i) for i in range(N)])
    X = pl.DataFrame({"a": a, "b": b, "z": a.dt.replace_time_zone("UTC")})
    out = FeaturePlanner().fit_transform(X)
    assert "a_minus_b__hours" in out.columns
    assert not any("minus_z" in c or "z_minus" in c for c in out.columns)
    assert out["a"].dtype == pl.Int64


def test_unparseable_strings_in_new_data_become_null(y):
    X = pl.DataFrame({
        "day": [str(START.date() + dt.timedelta(days=i)) for i in range(N)],
        "price": [f"{i}.5" for i in range(N)],
    })
    new = pl.DataFrame({"day": ["soon"], "price": ["n/a"]})
    out = FeaturePlanner(impute=None).fit(X, y).transform(new)
    assert out["day"].null_count() == out["price"].null_count() == 1
    imputed = FeaturePlanner().fit(X, y).transform(new)
    assert abs(imputed["price"][0] - (N / 2)) < 1e-10
    assert imputed["day"].null_count() == 0


def test_target_encoding_is_out_of_fold_and_follows_the_task():
    y = pl.Series([int(i % 7 < 3) for i in range(N)])
    # c0 is more frequent than the others: equal counts would be dropped as a constant.
    X = pl.DataFrame({"c": [f"c{0 if i < 9 else i % 20}" for i in range(N)]})
    planner = FeaturePlanner()
    train = planner.fit_transform(X, y)
    assert not np.allclose(train["c"], planner.transform(X)["c"])
    assert "c__count_enc" in train.columns
    three = pl.Series([i % 3 for i in range(N)])
    # One encoding per class.
    assert len(FeaturePlanner().fit_transform(X, three).columns) == 4
    # Without a target only the count is available.
    counts = FeaturePlanner().fit_transform(X)
    assert counts.columns == ["c__count_enc"]


def test_roles_override():
    X = pl.DataFrame({"store": [i % 3 for i in range(N)], "row": range(N), "v": [1.5, 2.0] * 30})
    out = FeaturePlanner(roles={"store": "categorical", "row": "drop"}).fit_transform(X)
    assert out.columns == ["v", "store__0", "store__1", "store__2"]


@pytest.mark.parametrize(
    "roles, match",
    [
        ({"nope": "drop"}, "does not have"),
        ({"v": "text"}, "cannot be 'text'"),
        ({"s": "datetime"}, "year-first"),
        ({"v": "drop", "s": "drop"}, "every column"),
    ],
)
def test_invalid_roles(roles, match):
    X = pl.DataFrame({"v": [1.0, 2.0], "s": ["a", "b"]})
    with pytest.raises(ValueError, match=match):
        FeaturePlanner(roles=roles).build(X)


def test_empty_frame_raises():
    with pytest.raises(ValueError, match="no rows"):
        FeaturePlanner().build(pl.DataFrame({"a": []}))


def test_build_returns_an_unfitted_pipeline_and_leaves_x_unchanged(y):
    X = pl.DataFrame({"a": ["x", "y"] * (N // 2), "b": range(N)})
    before = X.clone()
    pipeline = FeaturePlanner().build(X, y)
    assert isinstance(pipeline, Pipeline)
    assert_frame_equal(X, before)
    fitted = clone(pipeline).fit(X, y)
    assert_frame_equal(fitted.transform(X), FeaturePlanner().fit(X, y).transform(X))


def test_lazy_frame_and_params(y):
    X = pl.DataFrame({"a": ["x", "y"] * (N // 2), "b": range(N)})
    planner = clone(FeaturePlanner(max_onehot=5)).fit(X.lazy(), y)
    assert planner.get_params()["max_onehot"] == 5
    assert_frame_equal(planner.transform(X.lazy()).collect(), planner.transform(X))


@pytest.mark.parametrize(
    "y, task",
    [
        (pl.Series([0, 1, 1]), "binary"),
        (pl.Series([0.0, 1.0]), "binary"),
        (pl.Series([True, False]), "binary"),
        (pl.Series(["a", "b", "c"]), "multiclass"),
        (pl.Series([1, 2, 3]), "multiclass"),
        (pl.Series(range(100)), "regression"),
        (pl.Series([0.5, 1.5, 2.0]), "regression"),
    ],
)
def test_infer_task(y, task):
    assert infer_task(y) == task


@pytest.fixture
def paired():
    return pl.DataFrame({
        "u": pl.Series([i % 7 for i in range(N)], dtype=pl.UInt8),
        "d": [Decimal(i % 4) / 2 for i in range(N)],
        "f": [None if i % 11 == 0 else 1e-300 if i % 5 == 0 else float(i) for i in range(N)],
        "c": pl.Series([["x", "y", None][i % 3] for i in range(N)], dtype=pl.Enum(["x", "y"])),
        "k": pl.Series([f"k{i % 13}" for i in range(N)], dtype=pl.Categorical),
    })


def test_pair_features_values(paired, y):
    Z = FeaturePlanner(pair_features=True).fit_transform(paired, y)
    # Row 1: u = 1, d = 0.5. An unsigned difference would wrap around in row 7, where u = 0.
    assert abs(Z["u__d_minus"][1] - 0.5) < 1e-10
    assert abs(Z["u__d_div"][1] - 2.0) < 1e-10
    assert abs(Z["u__d_minus"][7] + 1.5) < 1e-10
    # c repeats every 3 rows and k every 13: rows 0 and 39 hold the same pair.
    assert abs(Z["c__k__count_enc"][0] - 2 / N) < 1e-10


@pytest.mark.parametrize("impute", ["mean", None])
def test_pair_features_are_finite_in_float32(paired, y, impute):
    planner = FeaturePlanner(pair_features=True, impute=impute).fit(paired, y)
    new = paired.head(2).with_columns(
        u=pl.lit(None, pl.UInt8), k=pl.lit("new").cast(pl.Categorical)
    )
    for X in (paired, new):
        Z = planner.transform(X).cast(pl.Float32)
        assert not any(Z.select(pl.all().is_infinite().any()).row(0))
        assert impute is None or not any(Z.null_count().row(0))


def test_pair_features_are_capped_and_keep_the_columns(y):
    X = pl.DataFrame({f"n{i}": [float(j % (i + 2)) for j in range(N)] for i in range(14)})
    names = FeaturePlanner(pair_features=True).fit(X, y).transform(X).columns
    assert sum(name.endswith("_div") for name in names) == 66
    assert not any("n12_" in name for name in names)

    # The name of the pair a, b is taken by a column of X.
    X = pl.DataFrame({c: [f"{i % (3 + j)}x" for i in range(N)] for j, c in enumerate("ab")})
    X = X.with_columns(pl.col("b").alias("a__b"))
    planner = FeaturePlanner(pair_features=True).fit(X, y)
    assert "a__b__count_enc" not in planner.transform(X).columns
    assert "a__b__0x" in planner.transform(X).columns


def test_pair_features_are_off_by_default(paired):
    names = dict(FeaturePlanner().build(paired).steps)
    assert not {"number_pairs", "category_pairs"} & set(names)


def test_pair_names_do_not_clash_with_categories(y):
    X = pl.DataFrame({
        "a": ["b" if i % 7 < 3 else "z" for i in range(N)],
        "b": [f"v{i % 3}" for i in range(N)],
    })
    names = FeaturePlanner(pair_features=True).fit(X, y).transform(X).columns
    assert {"a__b", "a__b__count_enc"} <= set(names)


NUMBERS = [i * 0.37 % 5 for i in range(N)]


@pytest.mark.parametrize(
    "values, name",
    [
        ([1.0, None, 2.0] * (N // 3), "z__is_null"),
        (["a", "b", None] * (N // 3), "z__a"),
        ([["a"], ["a", "b"], None] * (N // 3), "z__a"),
        ([[1.0], [2.0, 5.0], None] * (N // 3), "z__mean"),
        ([START + dt.timedelta(days=9 * i) for i in range(N)], "z__year"),
    ],
)
def test_column_named_like_a_generated_one(values, name, y):
    X = pl.DataFrame({"z": values, name: NUMBERS})
    planner = FeaturePlanner().fit(X, y)
    out = planner.transform(X)
    assert planner.plan_["column"].to_list() == ["z", name]
    assert out[name.replace("__", "_") + "_raw"].to_list() == NUMBERS
    assert name in out.columns


def test_label_named_length(y):
    X = pl.DataFrame({"z": [["length", "b"], ["b"], None] * (N // 3)})
    out = FeaturePlanner().fit(X, y).transform(X)
    assert out["z__length"].sum() == N // 3  # rows with the label
    assert out["z_length"][:2].to_list() == [2, 1]


def test_unrelated_names_are_kept(y):
    X = pl.DataFrame({"z": NUMBERS, "z__log": [v + 1 for v in NUMBERS]})
    assert "z__log" in FeaturePlanner().fit(X, y).transform(X).columns


def test_huge_numbers_fit_in_32_bits(y):
    X = pl.DataFrame({"a": [v * 1e200 for v in NUMBERS], "b": [-v for v in NUMBERS]})
    out = FeaturePlanner(pair_features=True).fit(X, y).transform(X)
    assert out.select(pl.all().cast(pl.Float32).is_finite().all()).row(0) == (True,) * out.width


@pytest.mark.parametrize("fmt", ["%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d %H:%M:%S%.3fZ"])
def test_utc_strings_are_datetimes(fmt):
    start = dt.datetime(2024, 1, 1)
    times = pl.Series([start + dt.timedelta(hours=7 * i) for i in range(200)])
    X = pl.DataFrame({"z": times.dt.strftime(fmt), "naive": times})
    X = X.with_columns(zoned=pl.col("naive").dt.replace_time_zone("UTC"))
    planner = FeaturePlanner().fit(X)
    assert planner.plan_.filter(pl.col("column") == "z")["role"].item() == "datetime"
    assert planner.transform(X).height == 200
    parsed = FeaturePlanner().fit_transform(X.select("z"))
    expected = FeaturePlanner().fit_transform(X.select(z="naive"))
    assert_frame_equal(parsed, expected)


@pytest.mark.parametrize("sep", ["T", " "])
@pytest.mark.parametrize("offsets", [["+02:00"], ["-0530"], ["+02"], ["+01:00", "+02:00", "Z"]])
def test_strings_with_an_offset_are_utc_datetimes(sep, offsets):
    hours = {"+02:00": 2, "-0530": -5.5, "+02": 2, "+01:00": 1, "Z": 0}
    utc = [START + dt.timedelta(hours=7 * i) for i in range(200)]
    used = [offsets[i % len(offsets)] for i in range(200)]
    local = [t + dt.timedelta(hours=hours[o]) for t, o in zip(utc, used, strict=True)]
    text = [t.isoformat(sep) + o for t, o in zip(local, used, strict=True)]
    X = pl.DataFrame({"z": text, "naive": utc})
    expected = FeaturePlanner().fit_transform(X.with_columns(z="naive"))
    planner = FeaturePlanner().fit(X)
    assert planner.plan_["role"].to_list() == ["datetime", "datetime"]
    assert_frame_equal(planner.transform(X), expected)
    assert_frame_equal(planner.transform(X[:1]), expected[:1])
