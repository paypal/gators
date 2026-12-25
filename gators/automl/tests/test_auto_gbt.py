# SPDX-License-Identifier: Apache-2.0
import pickle
import sys
import time

import numpy as np
import polars as pl
import pytest
from sklearn.base import clone, is_classifier, is_regressor
from sklearn.model_selection import GroupKFold, KFold, TimeSeriesSplit, cross_val_score, ShuffleSplit

from gators.automl import AutoGBT, FeaturePlanner
from gators.automl.auto_gbt import _RANGES, _clear_gain, _draw, _validation_score
from gators.pipeline import Pipeline

pytest.importorskip("xgboost")
pytest.importorskip("lightgbm")

N = 240
FAST = {"n_trials": 2, "cv": 3, "max_estimators": 40, "early_stopping_rounds": 5, "n_jobs": 1}


@pytest.fixture(scope="module")
def X():
    rng = np.random.default_rng(0)
    return pl.DataFrame({
        "a": rng.normal(size=N),
        "b": [None if i % 9 == 0 else float(i % 5) for i in range(N)],
        "city": [f"c{i}" for i in rng.integers(0, 15, N)],
        "plan": rng.choice(["free", "pro"], N),
    })


@pytest.fixture(scope="module")
def signal(X):
    return X["a"].to_numpy() + (X["plan"] == "pro").to_numpy()


@pytest.fixture(scope="module")
def labels(signal):
    return pl.Series("y", np.where(signal > 0.5, "yes", "no"))


@pytest.fixture(scope="module", params=["xgboost", "lightgbm"])
def library(request):
    return request.param


@pytest.fixture(scope="module")
def binary(X, labels, library):
    return AutoGBT(model=library, **FAST).fit(X, labels)


def test_binary(X, labels, binary):
    assert (binary.task_, binary.metric_) == ("binary", "logloss")
    assert binary.classes_.tolist() == ["no", "yes"]
    assert set(binary.predict(X)) == {"no", "yes"}
    assert binary.predict_proba(X).shape == (N, 2)
    assert binary.score(X, labels) > 0.85
    assert is_classifier(binary)


def test_fitted_results(X, binary, library):
    assert binary.best_model_ == library
    assert type(binary.best_pipeline_.steps[-1][1]).__module__.startswith(library)
    board = binary.leaderboard_
    assert board.height == 2
    assert board["mean_score"][0] == binary.best_score_
    assert binary.best_params_["n_estimators"] == board["n_estimators"][0]
    model = binary.best_pipeline_.steps[-1][1]
    assert model.get_params()["n_estimators"] == binary.best_params_["n_estimators"]
    importances = binary.feature_importances_
    assert importances["importance"].is_sorted(descending=True)
    assert abs(importances["importance"].sum() - 1.0) < 1e-6
    assert set(importances["feature"]) == set(binary.get_feature_names_out())
    assert binary.plan_["column"].to_list() == X.columns


def test_multiclass(X, signal, library):
    y = pl.Series(np.digitize(signal, [-0.5, 1.0]) * 10 + 5)
    # Without pairs: a pair trial that is only slightly better is listed last.
    auto = AutoGBT(model=library, metric="auc", pair_features=False, **FAST).fit(X, y)
    assert auto.task_ == "multiclass"
    assert auto.classes_.tolist() == [5, 15, 25]
    assert set(auto.predict(X)) <= {5, 15, 25}
    assert auto.predict_proba(X).shape == (N, 3)
    assert auto.leaderboard_["mean_score"].is_sorted(descending=True)


def test_regression(X, signal, library):
    auto = AutoGBT(model=library, metric="mae", **FAST).fit(X, signal)
    assert auto.task_ == "regression"
    assert auto.score(X, signal) > 0.8
    assert not hasattr(auto, "predict_proba")
    assert is_regressor(auto)
    with pytest.raises(AttributeError):
        auto.classes_


def test_boolean_target(X, labels):
    auto = AutoGBT(**FAST).fit(X, labels == "yes")
    assert auto.predict(X).dtype == bool


def test_same_seed_same_result(X, labels, binary):
    again = clone(binary).fit(X, labels)
    assert np.allclose(again.predict_proba(X), binary.predict_proba(X))


def test_noise_category_does_not_leak():
    # Pure noise with many small categories: in-fold target encoding would look predictive.
    rng = np.random.default_rng(1)
    X = pl.DataFrame({"c": [f"c{i}" for i in rng.integers(0, 150, 600)]})
    auto = AutoGBT(**{**FAST, "metric": "auc"}).fit(X, pl.Series(rng.integers(0, 2, 600)))
    assert abs(auto.best_score_ - 0.5) < 0.1


def test_search_space_and_model_params(X, labels):
    auto = AutoGBT(
        **{**FAST, "n_trials": 10},
        model="xgboost",
        search_space={"max_depth": [2, 3], "eta": [0.3]},
        model_params={"max_depth": 4, "gamma": 0.5},
    ).fit(X, labels)
    # max_depth is fixed, so the list space has a single setting left: with and without pairs.
    assert sorted(auto.leaderboard_["pair_features"]) == [False, True]
    params = auto.best_pipeline_.steps[-1][1].get_params()
    assert (params["max_depth"], params["gamma"]) == (4, 0.5)


def test_time_budget_keeps_the_first_trial(X, labels):
    auto = AutoGBT(**{**FAST, "n_trials": 50}, time_budget=1e-6).fit(X, labels)
    assert auto.leaderboard_.height == 1


def test_time_budget_discards_the_running_trial(X, labels, library, monkeypatch):
    # From the second trial on, a trial needs far longer than the budget.
    options = {**FAST, "early_stopping_rounds": 1_000_000}
    original = AutoGBT._run_trial

    def run_trial(self, module, library, number, *args):
        self.max_estimators = 1_000_000 if number else 20
        return original(self, module, library, number, *args)

    monkeypatch.setattr(AutoGBT, "_run_trial", run_trial)
    start = time.perf_counter()
    auto = AutoGBT(model=library, **options, time_budget=1.0).fit(X, labels)
    assert auto.leaderboard_["trial"].to_list() == [0]
    assert time.perf_counter() - start < 20


def test_auto_searches_both_libraries(X, labels):
    auto = AutoGBT(**{**FAST, "n_trials": 9}).fit(X, labels)
    board = auto.leaderboard_
    assert board.height == 9
    models = board.sort("trial")["model"].to_list()
    # The third trial compares the best library with and without pair features.
    assert models[:2] == models[3:5] == ["xgboost", "lightgbm"]
    assert board["model"][0] == auto.best_model_
    assert not {"num_leaves", "max_depth"} <= set(auto.best_params_)


def test_auto_uses_the_installed_library(X, labels, monkeypatch):
    monkeypatch.setitem(sys.modules, "xgboost", None)
    auto = AutoGBT(**FAST).fit(X, labels)
    assert set(auto.leaderboard_["model"]) == {"lightgbm"}


def test_model_params_are_not_searched(X, labels):
    auto = AutoGBT(
        **{**FAST, "n_trials": 8}, model="lightgbm", model_params={"num_leaves": 5}
    ).fit(X, labels)
    assert auto.leaderboard_.height == 8
    assert "num_leaves" not in auto.leaderboard_.columns
    assert auto.best_pipeline_.steps[-1][1].get_params()["num_leaves"] == 5


@pytest.mark.parametrize("name", ["xgboost", "lightgbm"])
def test_draw_stays_in_the_ranges(name):
    rng = np.random.default_rng(0)
    ranges = _RANGES[name]
    best = {k: high for k, (_, high, _) in ranges.items() if k != "reg_alpha"}
    for start in [best, {}] * 50:
        params = _draw(ranges, start, rng)
        assert list(params) == list(ranges)
        assert isinstance(params["max_depth" if name == "xgboost" else "num_leaves"], int)
        for k, (low, high, _) in ranges.items():
            assert low - 1e-10 <= params[k] <= high + 1e-10


def test_validation_score():
    y = np.array([0, 1, 1, 0])
    p = np.array([0.2, 0.9, 0.4, 0.3])
    proba = np.column_stack([1 - p, p])
    expected = -np.mean(np.log([0.8, 0.9, 0.4, 0.7]))
    assert abs(_validation_score("logloss", y, proba, None) - expected) < 1e-6
    assert _validation_score("auc", y, proba, None) == 1.0
    assert abs(_validation_score("error", y, proba, None) - 0.25) < 1e-10
    assert abs(_validation_score("error", y, proba, np.array([1, 1, 5, 1])) - 0.625) < 1e-10
    assert np.isnan(_validation_score("auc", np.zeros(4, dtype=int), proba, None))
    true, predicted = np.array([1.0, 2.0]), np.array([2.0, 5.0])
    assert abs(_validation_score("rmse", true, predicted, None) - 5**0.5) < 1e-10
    assert abs(_validation_score("mape", true, predicted, None) - 1.25) < 1e-10


def test_threads_follow_the_data_size():
    auto = AutoGBT(n_jobs=4)
    for name in ("xgboost", "lightgbm"):
        assert auto._n_threads(name, 1_000) == 1
        assert auto._n_threads(name, 10**9) == 4
        assert auto._n_threads(name, 10**9, n_parallel=3) == 1
    assert auto._n_threads("xgboost", 200_000) > auto._n_threads("lightgbm", 200_000)


def test_parallel_folds_match_sequential_folds(X, labels, binary, library):
    parallel = AutoGBT(model=library, **{**FAST, "n_jobs": 3}).fit(X, labels)
    assert abs(parallel.best_score_ - binary.best_score_) < 1e-10


def test_splitters_and_groups(X, labels, signal):
    AutoGBT(**{**FAST, "cv": TimeSeriesSplit(3)}).fit(X, signal)
    groups = np.arange(N) % 8
    AutoGBT(**{**FAST, "cv": GroupKFold(4)}).fit(X, labels, groups=groups)


def test_sample_weight_changes_the_model(X, labels, binary, library):
    weight = np.where(labels.to_numpy() == "yes", 20.0, 1.0)
    weighted = AutoGBT(model=library, **FAST).fit(X, labels, sample_weight=weight)
    assert weighted.predict_proba(X)[:, 1].mean() > binary.predict_proba(X)[:, 1].mean()


def test_planner_options_are_used_and_not_modified(X, labels):
    planner = FeaturePlanner(roles={"city": "drop"})
    auto = AutoGBT(planner=planner, **FAST).fit(X, labels)
    assert not any("city" in c for c in auto.get_feature_names_out())
    assert planner.task == "auto"


def test_pipeline_pickle_and_cross_validation(X, labels, binary, library):
    assert (pickle.loads(pickle.dumps(binary)).predict(X) == binary.predict(X)).all()
    assert (binary.predict(X.lazy()) == binary.predict(X)).all()
    pipeline = Pipeline(steps=[("auto", AutoGBT(model=library, **FAST))]).fit(X, labels)
    assert (pipeline.predict(X) == binary.predict(X)).all()
    assert len(cross_val_score(AutoGBT(**FAST), X, labels, cv=2)) == 2


def test_rare_class_reduces_folds(X):
    y = pl.Series(["rare"] * 2 + ["a", "b"] * (N // 2 - 1))
    with pytest.warns(UserWarning, match="2 folds instead of 3"):
        AutoGBT(**FAST).fit(X, y)


@pytest.mark.parametrize(
    "y, options, match",
    [
        ([None] + [0, 1] * (N // 2 - 1) + [1], {}, "missing"),
        ([0] * N, {}, "single distinct"),
        ([0, 1], {}, "2 values"),
        (None, {}, "requires y"),
        ([0, 1] * (N // 2), {"metric": "rmse"}, "not available"),
        (["a", "b", "c", "a"] * (N // 4), {"task": "binary"}, "2 classes"),
        (["a", "b"] * (N // 2), {"task": "regression"}, "must be numeric"),
        (["rare"] + ["a"] * (N - 1), {}, "single row"),
        (["a"] * (N // 2) + ["b"] * (N // 2), {"cv": KFold(2)}, "miss a class"),
    ],
)
def test_invalid_targets(X, y, options, match):
    y = None if y is None else pl.Series(y)
    with pytest.raises(ValueError, match=match):
        AutoGBT(**{**FAST, **options}).fit(X, y)


@pytest.mark.parametrize(
    "options, error",
    [
        ({"cv": 1}, ValueError),
        ({"cv": "x"}, TypeError),
        ({"model": "xgboost", "model_params": {"n_estimators": 5}}, ValueError),
        ({"model_params": {"max_depth": 5}}, ValueError),
        ({"model": "catboost"}, ValueError),
        ({"n_trials": 0}, ValueError),
    ],
)
def test_invalid_options(options, error):
    with pytest.raises(error):
        AutoGBT(**options)


def test_missing_library_names_the_extra(X, labels, library, monkeypatch):
    monkeypatch.setitem(sys.modules, library, None)
    with pytest.raises(ImportError, match=rf"{library}.*gators\[automl\]"):
        AutoGBT(model=library, **FAST).fit(X, labels)
    for name in ("xgboost", "lightgbm"):
        monkeypatch.setitem(sys.modules, name, None)
    with pytest.raises(ImportError, match=r"gators\[automl\]"):
        AutoGBT(**FAST).fit(X, labels)


@pytest.fixture(scope="module")
def difference():
    """Points whose class is the sign of a difference, which single splits approximate badly."""
    rng = np.random.default_rng(0)
    X = pl.DataFrame({"p": rng.normal(size=N), "q": rng.normal(size=N)})
    return X, (X["p"] > X["q"]).cast(pl.Int8)


def test_search_keeps_pair_features_that_help(difference, library):
    X, y = difference
    auto = AutoGBT(model=library, **{**FAST, "n_trials": 8}).fit(X, y)
    board = auto.leaderboard_.sort("trial")
    assert board["pair_features"][:3].to_list() == [False, True, True]
    assert board["pair_features"].to_list().count(False) == 1
    assert auto.leaderboard_["pair_features"][0]
    assert auto.feature_importances_["feature"][0] == "p__q_minus"
    assert "MathFeatures" in auto.plan_["transformers"][0]


def test_search_drops_pair_features_that_do_not_help(difference, monkeypatch):
    X, y = difference
    original = AutoGBT._run_trial

    def penalized(self, module, library, number, params, folds, deadline):
        trial = original(self, module, library, number, params, folds, deadline)
        trial["mean_score"] += 10.0 * (folds[0]["X"].shape[1] > 2)
        trial["scores"] = [trial["mean_score"]] * 2
        return trial

    monkeypatch.setattr(AutoGBT, "_run_trial", penalized)
    auto = AutoGBT(**{**FAST, "n_trials": 4}).fit(X, y)
    assert auto.leaderboard_["pair_features"].to_list() == [False, False, False, True]
    assert auto.get_feature_names_out() == ["p", "q"]
    assert "MathFeatures" not in auto.plan_["transformers"][0]


@pytest.mark.parametrize("choice", [True, False])
def test_pair_features_can_be_fixed(X, labels, choice):
    planner = FeaturePlanner(pair_features=not choice)
    auto = AutoGBT(pair_features=choice, planner=planner, **FAST).fit(X, labels)
    assert set(auto.leaderboard_["pair_features"]) == {choice}
    assert ("a__b_div" in auto.get_feature_names_out()) == choice


def test_no_pair_trials_without_columns_to_pair(X, labels):
    auto = AutoGBT(**{**FAST, "n_trials": 4}).fit(X.select("a", "city"), labels)
    assert not auto.leaderboard_["pair_features"].any()


def test_pair_trials_share_the_folds(difference):
    X, y = difference
    splitter = ShuffleSplit(3, test_size=0.3)  # without a seed: other rows at each call
    seen = []
    original = splitter.split
    splitter.split = lambda *args: seen.append(1) or original(*args)
    AutoGBT(**{**FAST, "n_trials": 3, "cv": splitter}).fit(X, y)
    assert len(seen) == 1


def test_uncertain_gain_of_pair_features_is_rejected(difference, monkeypatch):
    X, y = difference
    original = AutoGBT._run_trial

    def uneven(self, module, library, number, params, folds, deadline):
        trial = original(self, module, library, number, params, folds, deadline)
        # Better on average with pairs, but only because of one of the folds.
        trial["scores"] = [0.5, 0.1, 0.5] if folds[0]["X"].shape[1] > 2 else [0.5, 0.5, 0.5]
        trial["mean_score"] = float(np.mean(trial["scores"]))
        return trial

    monkeypatch.setattr(AutoGBT, "_run_trial", uneven)
    auto = AutoGBT(**{**FAST, "n_trials": 5}).fit(X, y)
    assert auto.leaderboard_["pair_features"].to_list() == [False] * 4 + [True]
    assert auto.best_score_ == 0.5
    assert auto.get_feature_names_out() == ["p", "q"]


def test_clear_gain():
    assert _clear_gain([0.5, 0.6, 0.7], [0.6, 0.71, 0.8], higher=True)
    assert not _clear_gain([0.5, 0.6, 0.7], [0.6, 0.71, 0.8], higher=False)
    assert not _clear_gain([0.5, 0.6, 0.7], [0.5, 0.6, 0.7], higher=True)
    assert not _clear_gain([0.5, 0.6], [0.6, float("nan")], higher=True)
    assert _clear_gain([0.5], [0.6], higher=True)


@pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
def test_to_onnx(X, signal, library, task):
    pytest.importorskip("onnxmltools")
    pytest.importorskip("onnxruntime")
    from gators.onnx_converters import create_session, run_session

    X = X.with_columns(pl.col("plan").cast(pl.Categorical), pl.when(pl.col("a") < 1).then("city"))
    y = {
        "binary": np.where(signal > 0.5, "yes", "no"),
        "multiclass": np.digitize(signal, [0, 1]),
        "regression": signal,
    }[task]
    auto = AutoGBT(model=library, task=task, pair_features=True, **FAST).fit(X, y)
    out = run_session(create_session(auto.to_onnx()), X)
    if task == "regression":
        predicted = out["variable"].to_numpy().reshape(-1)
        np.testing.assert_allclose(predicted, auto.predict(X), atol=1e-4)
    else:
        assert (auto.classes_[out["label"].to_numpy()] == auto.predict(X)).all()
        probabilities = out["probabilities"].to_numpy()
        np.testing.assert_allclose(probabilities, auto.predict_proba(X), atol=1e-5)


@pytest.mark.parametrize("impute", ["mean", None])
def test_to_onnx_nulls(library, impute):
    pytest.importorskip("onnxmltools")
    pytest.importorskip("onnxruntime")
    from gators.onnx_converters import create_session, run_session

    rng = np.random.default_rng(0)
    numbers = rng.integers(5, 30, (300, 4))
    X = pl.DataFrame(numbers, schema=["integer", "text", "category", "boolean"]).select(
        pl.when(pl.Series(rng.random(300) > 0.2)).then(column)
        for column in (
            pl.col("integer"),
            pl.col("text").cast(pl.String),
            pl.col("category"),
            pl.col("boolean") > 15,
        )
    )
    y = pl.Series((X.select(pl.all().is_null()).to_numpy() * [1, 2, 4, 8]).sum(axis=1) * 1.0)
    planner = FeaturePlanner(impute=impute, roles={"category": "categorical"})
    auto = AutoGBT(model=library, task="regression", planner=planner, **FAST).fit(X, y)
    predicted = run_session(create_session(auto.to_onnx()), X)["variable"].to_numpy().reshape(-1)
    np.testing.assert_allclose(predicted, auto.predict(X), atol=1e-4)


@pytest.mark.parametrize("nulls_in_fit", [True, False])
@pytest.mark.parametrize("impute", ["mean", None])
def test_to_onnx_null_dates(library, impute, nulls_in_fit):
    pytest.importorskip("onnxmltools")
    pytest.importorskip("onnxruntime")
    from gators.onnx_converters import create_session, run_session

    rng = np.random.default_rng(0)
    seconds = pl.DataFrame(
        rng.integers(0, 3 * 365 * 86_400, (300, 3)), schema=["start", "end", "clock"]
    )
    full = seconds.select(
        pl.from_epoch("start", time_unit="s").dt.cast_time_unit("us"),
        pl.from_epoch("end", time_unit="s").dt.date(),
        (pl.col("clock") % 86_400 * 1_000_000_000).cast(pl.Time),
    )
    X = full.select(pl.when(pl.Series(rng.random(300) > 0.2)).then(c) for c in full.columns)
    missing = X.select(pl.all().is_null()).to_numpy() @ [1.0, 2.0, 4.0]
    y = missing + full["start"].dt.month().to_numpy() + full["clock"].dt.hour().to_numpy() / 4
    planner = FeaturePlanner(impute=impute, holiday_country="US")
    auto = AutoGBT(model=library, task="regression", planner=planner, **FAST)
    auto.fit(X if nulls_in_fit else full, y)
    predicted = run_session(create_session(auto.to_onnx()), X)["variable"].to_numpy().reshape(-1)
    np.testing.assert_allclose(predicted, auto.predict(X), atol=1e-4)


def test_to_onnx_without_onnxmltools(binary, monkeypatch):
    monkeypatch.setitem(sys.modules, "onnxmltools", None)
    with pytest.raises(ImportError, match=r"gators\[onnx\]"):
        binary.to_onnx()
