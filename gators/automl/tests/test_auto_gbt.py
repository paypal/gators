# SPDX-License-Identifier: Apache-2.0
import importlib
import math
import pickle
import sys
import time

import numpy as np
import polars as pl
import pytest
from sklearn.base import clone, is_classifier, is_regressor
from sklearn.model_selection import GroupKFold, KFold, TimeSeriesSplit, cross_val_score, ShuffleSplit

from gators.automl import AutoGBT, FeaturePlanner
from gators.automl.auto_gbt import (
    _RANGES,
    _ALIASES,
    _FIRST_TRIAL,
    _blend,
    _blend_sample,
    _clear_gain,
    _draw,
    _validation_score,
)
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


def test_time_budget_covers_the_refit(X, labels, library):
    # The first model never stops on its own, so it is cut short and keeps its rounds.
    options = {**FAST, "early_stopping_rounds": 1_000_000, "max_estimators": 1_000_000}
    start = time.perf_counter()
    auto = AutoGBT(model=library, pair_features=False, **options, time_budget=2.0)
    auto.fit(X, labels)
    assert time.perf_counter() - start < 6
    first = auto.leaderboard_.filter(pl.col("trial") == 0)
    assert first["learning_rate"].item() == 0.3
    assert 1 < auto.best_params_["n_estimators"] < 1_000_000


def test_auto_searches_both_libraries(X, labels):
    auto = AutoGBT(**{**FAST, "n_trials": 9}).fit(X, labels)
    board = auto.leaderboard_
    assert board.height == 9
    models = board.sort("trial")["model"].to_list()
    # The third trial compares the best library with and without pair features.
    assert models[:2] == models[3:5] == ["xgboost", "lightgbm"]
    assert board["model"][0] == auto.best_model_
    assert not {"num_leaves", "max_depth"} <= set(auto.best_params_)


def test_every_setting_runs_on_all_folds(X, labels, library):
    # One fold is too noisy to drop a setting.
    auto = AutoGBT(model=library, pair_features=False, **{**FAST, "n_trials": 12}).fit(X, labels)
    board = auto.leaderboard_
    assert board["n_folds"].to_list() == [3] * 12
    assert auto.best_score_ == board["mean_score"].min()


def test_patience_follows_the_learning_rate():
    auto = AutoGBT(early_stopping_rounds=50)
    rates = [None, 0.02, 0.1, 0.2, 0.3, 1.0]
    assert [auto._patience({"learning_rate": r}) for r in rates] == [50, 50, 50, 25, 17, 10]
    assert AutoGBT(early_stopping_rounds=5)._patience({"learning_rate": 0.3}) == 5


@pytest.mark.parametrize(
    "model, params, names",
    [
        ("xgboost", {"eta": 0.01, "lambda": 9.0, "alpha": 3.0}, ["learning_rate", "reg_lambda"]),
        ("lightgbm", {"eta": 0.01, "lambda_l2": 9.0}, ["learning_rate", "reg_lambda"]),
    ],
)
def test_aliases_in_model_params_win(X, labels, model, params, names):
    options = {**FAST, "n_trials": 8, "pair_features": False}
    auto = AutoGBT(model=model, model_params=params, **options).fit(X, labels)
    assert not {*names, *params} & set(auto.leaderboard_.columns)
    fitted = auto.best_pipeline_.steps[-1][1].get_params()
    assert [fitted[name] for name in names] == [0.01, 9.0]
    assert auto.get_params()["model_params"] == params


def test_aliases_match_the_library():
    config = getattr(importlib.import_module("lightgbm.basic"), "_ConfigAliases", None)
    if not hasattr(config, "_get_all_param_aliases"):
        pytest.skip("this LightGBM does not list its aliases")
    groups = [{name, *aliases} for name, aliases in config._get_all_param_aliases().items()]
    for alias, name in _ALIASES["lightgbm"].items():
        assert any({alias, name} <= group for group in groups), alias


def test_alias_in_search_space(X, labels):
    options = {**FAST, "pair_features": False, "model": "xgboost"}
    space = {"eta": [0.1, 0.2], "max_depth": [2]}
    auto = AutoGBT(search_space=space, **options).fit(X, labels)
    assert sorted(auto.leaderboard_["eta"]) == [0.1, 0.2]
    assert "learning_rate" not in auto.leaderboard_.columns
    assert auto.best_params_["eta"] == auto.best_pipeline_[-1].learning_rate
    fixed = AutoGBT(search_space=space, model_params={"learning_rate": 0.3}, **options)
    assert not {"eta", "learning_rate"} & set(fixed.fit(X, labels).leaderboard_.columns)


def test_deadline_keeps_the_best_round(library):
    # Labels that are mostly noise, so that the loss soon rises, and no early stopping.
    rng = np.random.default_rng(0)
    values = rng.normal(size=(1000, 10)).astype(np.float32)
    y = (values[:, 0] + 2 * rng.normal(size=1000) > 0).astype(int)
    fold = {
        "X": values[:500],
        "y": y[:500],
        "sample_weight": None,
        "X_valid": values[500:],
        "y_valid": y[500:],
        "weight_valid": None,
    }
    module = importlib.import_module(library)
    auto = AutoGBT(model=library, early_stopping_rounds=1_000_000, n_jobs=1)
    auto._task, auto._metric = "binary", "logloss"

    def best_round(n_estimators, deadline):
        model = auto._make_model(module, library, _FIRST_TRIAL[library], n_estimators)
        return auto._fit_fold(module, library, model, fold, deadline), model

    expected, full = best_round(200, math.inf)
    assert expected < 100
    cut, model = best_round(1_000_000, time.perf_counter() + 1.5)
    assert cut == expected
    np.testing.assert_allclose(
        model.predict_proba(fold["X_valid"]), full.predict_proba(fold["X_valid"])
    )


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


@pytest.mark.parametrize("task", ["binary", "regression"])
def test_groups_stay_in_one_fold(X, labels, signal, task):
    groups = pl.Series([f"g{i % 30}" for i in range(N)])
    y = labels if task == "binary" else pl.Series(signal)
    auto = AutoGBT(**FAST)
    splits = auto._split(X, auto._prepare_target(X, y), groups)
    assert len(splits) == 3
    values = groups.to_numpy()
    for train, valid in splits:
        assert not set(values[train]) & set(values[valid])
    assert sorted(np.concatenate([valid for _, valid in splits])) == list(range(N))
    auto.fit(X, y, groups=groups)


def test_few_groups(X, labels, signal):
    with pytest.warns(UserWarning, match="2 groups; using 2 folds instead of 3"):
        AutoGBT(**FAST).fit(X, signal, groups=np.arange(N) % 2)
    with pytest.raises(ValueError, match="single group"):
        AutoGBT(**FAST).fit(X, labels, groups=np.zeros(N))
    with pytest.raises(ValueError, match="one group per row"):
        AutoGBT(**FAST).fit(X, labels, groups=[1, 2])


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
        ([0.0, 1.5, 2.5] * (N // 3), {"metric": "mape"}, "target is 0"),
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
        ({"model": "xgboost", "model_params": {"eta": 0.1, "learning_rate": 0.2}}, ValueError),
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
    original = AutoGBT._run_fold

    def penalized(self, module, library, params, fold, *args):
        result = original(self, module, library, params, fold, *args)
        result["score"] += 10.0 * (fold["X"].shape[1] > 2)
        return result

    monkeypatch.setattr(AutoGBT, "_run_fold", penalized)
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


def _pair_folds(monkeypatch, X, y, penalty=0.0, **options):
    """Fit two trials, without and with pairs, and return the folds that each one ran."""
    original = AutoGBT._run_fold
    folds = {False: 0, True: 0}

    def counted(self, module, library, params, fold, *args):
        result = original(self, module, library, params, fold, *args)
        pairs = fold["X"].shape[1] > 2
        folds[pairs] += 1
        result["score"] += penalty * pairs
        return result

    monkeypatch.setattr(AutoGBT, "_run_fold", counted)
    auto = AutoGBT(**{**FAST, "model": "xgboost", "n_trials": 2, **options}).fit(X, y)
    return folds, bool(auto.leaderboard_["pair_features"][0])


def test_one_fold_rejects_pair_features(difference, monkeypatch):
    folds, kept = _pair_folds(monkeypatch, *difference, penalty=10.0)
    assert not kept
    assert folds[True] == 1


def test_pair_features_are_confirmed_on_all_folds(difference, monkeypatch):
    folds, kept = _pair_folds(monkeypatch, *difference)
    assert kept
    assert folds[True] == folds[False] > 1


def test_large_fold_accepts_pair_features_under_a_time_budget(monkeypatch):
    rng = np.random.default_rng(0)
    X = pl.DataFrame({"p": rng.normal(size=6_000), "q": rng.normal(size=6_000)})
    y = (X["p"] > X["q"]).cast(pl.Int8)
    confirmed = []
    original = AutoGBT._run_trials

    def spy(self, libraries, trials, indices, *args):
        confirmed.append((len(trials), len(indices)))
        return original(self, libraries, trials, indices, *args)

    monkeypatch.setattr(AutoGBT, "_run_trials", spy)
    _, kept = _pair_folds(monkeypatch, X, y, time_budget=60.0)
    assert kept
    assert confirmed[1] == (1, 1)  # the pair trial on one fold
    assert not any(n_trials == 2 for n_trials, _ in confirmed[:2])


def test_uncertain_gain_of_pair_features_is_rejected(difference, monkeypatch):
    X, y = difference
    original = AutoGBT._run_fold
    first_fold = []

    def uneven(self, module, library, params, fold, *args):
        result = original(self, module, library, params, fold, *args)
        # Better on average with pairs, but only because of one of the folds.
        pairs = fold["X"].shape[1] > 2
        if pairs:
            first_fold.append(id(fold))
        result["score"] = 0.1 if pairs and id(fold) == first_fold[0] else 0.5
        return result

    monkeypatch.setattr(AutoGBT, "_run_fold", uneven)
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


@pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
def test_ensemble(X, signal, task):
    rng = np.random.default_rng(1)
    noisy = signal + rng.normal(size=N)
    y = {
        "binary": np.where(noisy > 0.5, "yes", "no"),
        "multiclass": np.digitize(noisy, [0, 1]),
        "regression": noisy,
    }[task]
    auto = AutoGBT(task=task, ensemble_size=3, pair_features=False, **{**FAST, "n_trials": 20}).fit(X, y)
    board = auto.leaderboard_
    members = board.filter(pl.col("weight") > 0)
    assert 2 <= members.height <= 3
    assert abs(board["weight"].sum() - 1.0) < 1e-10
    assert members["pair_features"].n_unique() == 1
    best = board.row(0, named=True)
    assert best["weight"] > 0
    assert auto.best_score_ == best["mean_score"]
    if task == "regression":
        assert not np.allclose(auto.predict(X), auto.best_pipeline_.predict(X))
    else:
        proba = auto.predict_proba(X)
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-5)
        assert (auto.predict(X) == auto.classes_[proba.argmax(axis=1)]).all()
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(auto)).predict(X), auto.predict(X))

    pytest.importorskip("onnxmltools")
    pytest.importorskip("onnxruntime")
    from gators.onnx_converters import create_session, run_session

    out = run_session(create_session(auto.to_onnx()), X)
    if task == "regression":
        predicted = out["variable"].to_numpy().reshape(-1)
        np.testing.assert_allclose(predicted, auto.predict(X), atol=1e-4)
    else:
        assert (auto.classes_[out["label"].to_numpy()] == auto.predict(X)).all()
        np.testing.assert_allclose(out["probabilities"].to_numpy(), proba, atol=1e-5)


def test_no_ensemble_by_default(X, binary):
    assert binary.leaderboard_["weight"].to_list() == [1.0, 0.0]
    np.testing.assert_array_equal(
        binary.predict_proba(X), binary.best_pipeline_.predict_proba(X)
    )


# Too few trees to fit the signal, so that the trees on the blend clearly have something to add.
UNDERFIT = {**FAST, "max_estimators": 3, "n_trials": 4, "ensemble_size": 2, "pair_features": False}


@pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
def test_stacked(X, signal, library, task):
    y = {
        "binary": np.where(signal > 0.5, "yes", "no"),
        "multiclass": np.digitize(signal, [0, 1]),
        "regression": 100 * signal,
    }[task]
    auto = AutoGBT(model=library, task=task, **UNDERFIT).fit(X, y, sample_weight=np.ones(N))
    assert auto.stacked_
    codes = y if task == "regression" else np.searchsorted(auto.classes_, y)
    predict = auto.predict if task == "regression" else auto.predict_proba
    corrected = _validation_score(auto.metric_, codes, predict(X), None)
    stacker, auto._stacker = auto._stacker, None
    assert corrected < _validation_score(auto.metric_, codes, predict(X), None)
    auto._stacker = stacker
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(auto)).predict(X), auto.predict(X))

    pytest.importorskip("onnxmltools")
    pytest.importorskip("onnxruntime")
    from gators.onnx_converters import create_session, run_session

    out = run_session(create_session(auto.to_onnx()), X)
    if task == "regression":
        predicted = out["variable"].to_numpy().reshape(-1)
        np.testing.assert_allclose(predicted, auto.predict(X), rtol=1e-4, atol=1e-4)
    else:
        proba = auto.predict_proba(X)
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)
        assert (auto.classes_[out["label"].to_numpy()] == auto.predict(X)).all()
        np.testing.assert_allclose(out["probabilities"].to_numpy(), proba, atol=1e-5)


@pytest.mark.parametrize(
    "changes",
    [
        {"ensemble_size": 1},
        {"cv": 2},
        {"model_params": {"scale_pos_weight": 2.0}},
        {"search_space": {"monotone_constraints": [None]}},
    ],
)
def test_not_stacked(X, labels, changes):
    auto = AutoGBT(model="xgboost", **{**UNDERFIT, **changes}).fit(X, labels)
    assert not auto.stacked_


def test_not_stacked_without_clear_gain(X):
    y = np.random.default_rng(3).normal(size=N)
    assert not AutoGBT(model="xgboost", **UNDERFIT).fit(X, y).stacked_


def test_blend_weights():
    folds = [{"y_valid": np.array([1.0, 2.0, 3.0]), "weight_valid": None}]

    def trial(number, errors, pairs=False):
        predicted = (folds[0]["y_valid"] + errors).astype(np.float32)
        score = _validation_score("rmse", folds[0]["y_valid"], predicted, None)
        return {
            "trial": number,
            "pair_features": pairs,
            "mean_score": score,
            "folds": {0: {"predicted": predicted}},
        }

    # The errors of the second trial cancel those of the first one if it counts half as much.
    trials = [
        trial(0, np.array([1.0, -1.0, 1.0])),
        trial(1, np.array([-2.0, 2.0, -2.0])),
        trial(2, np.array([-1.1, 1.1, -1.1]), pairs=True),
    ]
    members = _blend(trials, trials[0], folds, "rmse", False, 3)
    assert [(round(share, 3), t["trial"]) for share, t in members] == [(0.667, 0), (0.333, 1)]
    assert [t["trial"] for _, t in _blend(trials, trials[0], folds, "rmse", False, 1)] == [0]


@pytest.mark.parametrize("metric", ["auc", "aucpr", "logloss"])
def test_blend_sees_a_rare_class(metric):
    # None of the few positives is on an evenly spaced row.
    n = 60_000
    y = np.zeros(n, dtype=int)
    y[[i for i in range(1, n, 2000) if i % 13]] = 1
    folds = {0: {"y_valid": y, "weight_valid": None}}

    def trial(number):
        noise = np.random.default_rng(number).random(n)
        p = np.clip(0.3 * y + 0.6 * noise, 0.001, 0.999)
        predicted = np.column_stack([1 - p, p]).astype(np.float32)
        return {
            "trial": number,
            "pair_features": False,
            "n_folds": 1,
            "mean_score": _validation_score(metric, y, predicted, None),
            "folds": {0: {"predicted": predicted}},
        }

    higher = metric != "logloss"
    trials = [trial(k) for k in range(3)]
    best = (max if higher else min)(trials, key=lambda t: t["mean_score"])
    members = _blend(trials, best, folds, metric, higher, 3)
    assert len(members) > 1
    # The sample ranks the models like all rows do.
    blend = sum(share * t["folds"][0]["predicted"] for share, t in members)
    score = _validation_score(metric, y, blend, None)
    assert score > best["mean_score"] if higher else score < best["mean_score"]


@pytest.mark.parametrize("weight", [None, np.full(60_000, 2.0)])
def test_blend_sample_weights_restore_the_class_shares(weight):
    y = np.zeros(60_000, dtype=int)
    y[:30] = 1
    rows, weights = _blend_sample(y, weight, 2)
    assert len(rows) < 6_000
    assert y[rows].sum() == 30
    assert abs(np.average(y[rows], weights=weights) - y.mean()) < 1e-10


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


@pytest.mark.parametrize(
    "model, name",
    [
        ("lightgbm", "num_iterations"),
        ("lightgbm", "early_stopping_round"),
        ("lightgbm", "metric"),
        ("lightgbm", "num_threads"),
        ("lightgbm", "seed"),
        ("xgboost", "seed"),
        ("xgboost", "nthread"),
    ],
)
@pytest.mark.parametrize("option", ["model_params", "search_space"])
def test_aliases_of_reserved_parameters(model, name, option):
    with pytest.raises(ValueError, match=f"cannot set \\['{name}'\\]"):
        AutoGBT(model=model, **{option: {name: [5]}})


@pytest.mark.parametrize("name", ["pair_features", "model", "mean_score", "weight"])
def test_leaderboard_columns_are_not_parameters(name):
    with pytest.raises(ValueError, match="cannot set"):
        AutoGBT(model="xgboost", search_space={name: [1, 2]})


@pytest.mark.parametrize("seed", [-1, 2**32])
def test_invalid_random_state(seed):
    with pytest.raises(ValueError, match="random_state"):
        AutoGBT(random_state=seed)


def test_array_in_search_space(X, labels, recwarn):
    space = {"max_depth": np.array([2, 3])}
    auto = AutoGBT(model="xgboost", search_space=space, **{**FAST, "n_trials": 9})
    assert auto.set_params(pair_features=False).fit(X, labels).leaderboard_.height == 2
    assert not [w for w in recwarn if "total space" in str(w.message)]


def test_numpy_integer_cv(X, labels, binary, library):
    auto = AutoGBT(model=library, **{**FAST, "cv": np.int64(3)}).fit(X, labels)
    assert auto.best_score_ == binary.best_score_
    with pytest.raises(ValueError, match=">= 2"):
        AutoGBT(cv=np.int64(1))


def test_missing_group(X, labels):
    groups = np.array([None if i % 12 == 0 else f"g{i % 12}" for i in range(N)], dtype=object)
    auto = AutoGBT(model="xgboost", **FAST)
    assert math.isfinite(auto.fit(X, labels, groups=groups).best_score_)


def test_random_state_reaches_the_default_planner(X, labels):
    auto = AutoGBT(model="xgboost", random_state=7, **FAST).fit(X, labels)
    assert dict(auto.best_pipeline_.steps)["target"].random_state == 7


def test_constant_folds():
    X = pl.DataFrame({"a": [1.0, 1.0, 2.0]})
    with pytest.raises(ValueError, match="every feature is constant"):
        AutoGBT(model="xgboost", **{**FAST, "cv": 3}).fit(X, [1.0, 2.0, 3.5])


def test_predict_without_rows(X, labels, signal, binary, library):
    assert binary.predict(X[:0]).shape == (0,)
    assert binary.predict(X[:0]).dtype == binary.classes_.dtype
    assert binary.predict_proba(X[:0].lazy()).shape == (0, 2)
    with pytest.raises(ValueError):
        binary.predict(X[:0].drop("a"))
    assert AutoGBT(model=library, **FAST).fit(X, signal).predict(X[:0]).shape == (0,)


def test_failed_fit_keeps_the_fitted_model(X, labels, signal):
    auto = AutoGBT(model="xgboost", **FAST).fit(X, labels)
    before = auto.predict_proba(X)
    with pytest.raises(ValueError, match="single group"):
        auto.fit(X, signal, groups=np.zeros(N))
    assert auto.task_ == "binary"
    np.testing.assert_array_equal(auto.predict_proba(X), before)


def test_huge_numbers_and_clashing_names_in_onnx(X, labels, library):
    pytest.importorskip("onnxmltools")
    pytest.importorskip("onnxruntime")
    from gators.onnx_converters import create_session, run_session

    X = X.with_columns(pl.col("a") * 1e200, b__is_null=pl.col("a").round(1), plan__pro=pl.col("a"))
    auto = AutoGBT(model=library, pair_features=True, **FAST).fit(X, labels)
    out = run_session(create_session(auto.to_onnx()), X)
    np.testing.assert_allclose(out["probabilities"].to_numpy(), auto.predict_proba(X), atol=1e-5)


def test_to_onnx_with_lists(X, labels):
    pytest.importorskip("onnxmltools")
    pytest.importorskip("onnxruntime")
    from gators.encoders import MultiHotEncoder
    from gators.feature_generation import ListFeatures
    from gators.onnx_converters import OnnxNotSupportedError, create_session, run_session

    tags = [["x"], ["y"], ["x", "y"], []]
    X = X.with_columns(tags=pl.Series([tags[i % 4] for i in range(N)]))
    auto = AutoGBT(model="xgboost", **FAST).fit(X, labels)
    with pytest.raises(OnnxNotSupportedError, match=r"\['tags'\].*MultiHotEncoder"):
        auto.to_onnx()

    # The replacement that the message suggests.
    X = ListFeatures(subset=["tags"]).fit_transform(X)
    X = MultiHotEncoder(subset=["tags"]).fit_transform(X)
    auto = AutoGBT(model="xgboost", **FAST).fit(X, labels)
    out = run_session(create_session(auto.to_onnx()), X)
    np.testing.assert_allclose(out["probabilities"].to_numpy(), auto.predict_proba(X), atol=1e-5)
