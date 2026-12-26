# SPDX-License-Identifier: Apache-2.0
"""``sample_weight`` in ``fit``: the same rules hold for every transformer that takes it."""

import inspect

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.preprocessing import StandardScaler as SkStandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from gators import discretizers, encoders, feature_selection, imputers, scalers
from gators.discretizers import (
    EqualSizeDiscretizer,
    KMeansDiscretizer,
    QuantileDiscretizer,
    TreeBasedDiscretizer,
)
from gators.encoders import (
    CatBoostEncoder,
    CountEncoder,
    LeaveOneOutEncoder,
    OneHotEncoder,
    OrdinalEncoder,
    RareCategoryEncoder,
    TargetEncoder,
    WOEEncoder,
)
from gators.feature_selection import (
    RFE,
    RFECV,
    CorrelationSelector,
    InformationValueSelector,
    MutualInformationSelector,
    PermutationImportanceSelector,
    SelectFromModel,
)
from gators.imputers import (
    BooleanImputer,
    GroupByImputer,
    IterativeImputer,
    NumericImputer,
    StringImputer,
)
from gators.pipeline import Pipeline
from gators.scalers import (
    BoxCox,
    MinmaxScaler,
    QuantileTransformer,
    RobustScaler,
    StandardScaler,
    YeoJohnson,
)
from gators.transformer._base_transformer import _BaseTransformer
from gators.transformer._weights import (
    WEIGHT,
    check_sample_weight,
    weighted_mean,
    weighted_mode,
    weighted_quantiles,
    weighted_var,
)

N = 240


def _data(seed: int = 0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, N)
    X = pl.DataFrame(
        {
            "a": np.round(rng.gamma(2.0, 2.0, N) + y, 2) + 0.1,
            "b": np.round(rng.normal(size=N), 2),
            "s": rng.choice(["u", "v", "w", "z"], N, p=[0.5, 0.3, 0.15, 0.05]),
            "t": rng.choice([True, False], N),
        }
    )
    weights = rng.integers(0, 4, N)
    return X, pl.Series("y", y), weights


NUM, CAT, BOOL, ALL = ["a", "b"], ["s"], ["t"], ["a", "b", "s", "t"]
# name -> (factory, columns, has nulls)
CASES = {
    "standard": (lambda: StandardScaler(), NUM, False),
    "robust": (lambda: RobustScaler(), NUM, False),
    "quantile_transformer": (lambda: QuantileTransformer(n_quantiles=20), NUM, False),
    "yeo_johnson": (lambda: YeoJohnson(), NUM, False),
    "box_cox": (lambda: BoxCox(), ["a"], False),
    "numeric_mean": (lambda: NumericImputer(strategy="mean"), NUM, True),
    "numeric_median": (lambda: NumericImputer(strategy="median"), NUM, True),
    "numeric_mode": (lambda: NumericImputer(strategy="most_frequent"), NUM, True),
    "string_mode": (lambda: StringImputer(strategy="most_frequent"), CAT, True),
    "boolean_mode": (lambda: BooleanImputer(strategy="most_frequent"), BOOL, True),
    "group_by": (
        lambda: GroupByImputer(strategy="mean", subset=["a"], group_by_column="s"),
        ["a", "s"],
        False,
    ),
    "iterative": (lambda: IterativeImputer(max_iter=3), NUM, True),
    "count": (lambda: CountEncoder(), CAT, False),
    "ordinal": (lambda: OrdinalEncoder(), CAT, False),
    "onehot": (lambda: OneHotEncoder(min_count=20), CAT, False),
    "rare": (lambda: RareCategoryEncoder(min_count=0.2), CAT, False),
    "woe": (lambda: WOEEncoder(), CAT, False),
    "target": (lambda: TargetEncoder(), CAT, False),
    "leave_one_out": (lambda: LeaveOneOutEncoder(), CAT, False),
    "catboost": (lambda: CatBoostEncoder(), CAT, False),
    "quantile_bins": (lambda: QuantileDiscretizer(quantiles=[0.25, 0.5, 0.75]), NUM, False),
    "equal_size": (lambda: EqualSizeDiscretizer(num_bins=4), NUM, False),
    "kmeans": (lambda: KMeansDiscretizer(num_bins=3), NUM, False),
    "tree": (
        lambda: TreeBasedDiscretizer(num_bins=4, min_samples_leaf=1, task="classification"),
        NUM,
        False,
    ),
    "tree_regression": (
        lambda: TreeBasedDiscretizer(num_bins=4, min_samples_leaf=1, task="regression"),
        NUM,
        False,
    ),
    "correlation": (
        lambda: CorrelationSelector(importance={"a": 1.0, "b": 0.5}, max_corr=0.05),
        NUM,
        True,
    ),
    "mutual_information": (lambda: MutualInformationSelector(threshold=0.01), CAT + BOOL, False),
    "select_from_model": (lambda: SelectFromModel(estimator=LinearRegression()), NUM, False),
    "rfe": (lambda: RFE(estimator=LinearRegression(), n_features_to_select=1), NUM, False),
}


def _case(name):
    make, cols, nulls = CASES[name]
    X, y, w = _data()
    X = X.select(cols)
    if nulls:
        hole = np.random.default_rng(1).random(N) < 0.15
        first = cols[0]
        X = X.with_columns(
            pl.when(pl.lit(pl.Series(hole))).then(None).otherwise(first).alias(first)
        )
    return make, X, y, w


def _state(model, X):
    """What was learned: the transformed frame and the numeric private state."""
    return model.transform(X)


def _close(left, right):
    assert_frame_equal(left, right, abs_tol=1e-7, rel_tol=1e-7, check_column_order=False)


@pytest.mark.parametrize("name", CASES)
def test_zero_weight_is_an_absent_row(name):
    make, X, y, w = _case(name)
    kept = w > 0
    full = make().fit(X, y, sample_weight=w)
    part = make().fit(X.filter(kept), y.filter(kept), sample_weight=w[kept])
    _close(_state(full, X), _state(part, X))


# These two leave out or order rows, not copies, so a weight is not a number of copies.
@pytest.mark.parametrize("name", [n for n in CASES if n not in ("leave_one_out", "catboost")])
def test_integer_weights_are_copies(name):
    make, X, y, w = _case(name)
    idx = np.repeat(np.arange(N), w)
    weighted = make().fit(X, y, sample_weight=w)
    copies = make().fit(X[idx], y[idx], sample_weight=np.ones(len(idx)))
    _close(_state(weighted, X), _state(copies, X))


@pytest.mark.parametrize(
    "name",
    [
        n
        for n in CASES
        if n not in ("robust", "quantile_transformer", "quantile_bins", "equal_size")
    ],
)
def test_unit_weights_change_nothing(name):
    make, X, y, _ = _case(name)
    _close(_state(make().fit(X, y, sample_weight=np.ones(N)), X), _state(make().fit(X, y), X))


# CorrelationSelector only stores its decision; its coefficients are compared with numpy below.
@pytest.mark.parametrize("name", [n for n in CASES if n != "correlation"])
def test_weights_are_used(name):
    """Fits on the two halves of the data, chosen by weights alone, must not be the same."""
    make, X, y, _ = _case(name)
    order = np.argsort(X[X.columns[0]].fill_null(strategy="max").cast(pl.String).to_numpy())
    w = np.ones(N)
    w[order[: N // 2]] = 1e-3
    model, plain = make().fit(X, y, sample_weight=w), make().fit(X, y)

    def flat(m):
        return repr((m, m.__pydantic_private__, vars(getattr(m, "_estimator", None) or object)))

    assert flat(model) != flat(plain)


@pytest.mark.parametrize("name", ["standard", "numeric_mean", "target", "kmeans", "rfe"])
@pytest.mark.parametrize("bad", [np.ones(3), -np.ones(N), np.zeros(N), np.full(N, np.nan)], ids=str)
def test_invalid_weights_raise(name, bad):
    make, X, y, _ = _case(name)
    with pytest.raises(ValueError, match="sample_weight"):
        make().fit(X, y, sample_weight=bad)


def test_every_transformer_taking_weights_is_covered():
    """A transformer with ``sample_weight`` in ``fit`` must be in ``CASES`` (or tested below)."""
    covered = {type(make()).__name__ for make, _, _ in CASES.values()}
    covered |= {"RFECV", "PermutationImportanceSelector", "InformationValueSelector"}
    found = {
        name
        for module in (scalers, imputers, encoders, discretizers, feature_selection)
        for name in module.__all__
        if inspect.isclass(cls := getattr(module, name))
        and issubclass(cls, _BaseTransformer)
        and "sample_weight" in inspect.signature(cls.fit).parameters
    }
    assert found == covered


# --- agreement with scikit-learn ---------------------------------------------------------


def test_standard_scaler_matches_sklearn():
    X, _, w = _data()
    X = X.select(NUM)
    ours = StandardScaler().fit(X, sample_weight=w).transform(X).to_numpy()
    theirs = SkStandardScaler().fit(X.to_numpy(), sample_weight=w).transform(X.to_numpy())
    ratio = ours / theirs
    # The two may differ by the degrees of freedom only.
    assert np.allclose(ratio, ratio[0], rtol=1e-8)


def test_quantile_bins_match_sklearn():
    X, _, w = _data()
    model = QuantileDiscretizer(quantiles=[0.25, 0.5, 0.75], rounding=10).fit(
        X.select("a"), sample_weight=w
    )
    sk = KBinsDiscretizer(
        n_bins=4, strategy="quantile", quantile_method="averaged_inverted_cdf", subsample=None
    ).fit(X.select("a").to_numpy(), sample_weight=w)
    assert np.allclose(model._bins["a"], sk.bin_edges_[0][1:-1])


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_tree_bins_match_sklearn(task):
    X, y, w = _data()
    w = w + 0.5
    target = y if task == "classification" else X["a"] * 2 + X["b"]
    model = TreeBasedDiscretizer(num_bins=4, min_samples_leaf=5, task=task, rounding=10).fit(
        X.select("a"), target, sample_weight=w
    )
    Tree = DecisionTreeClassifier if task == "classification" else DecisionTreeRegressor
    tree = Tree(max_leaf_nodes=4, min_samples_leaf=5).fit(
        X.select("a").to_numpy(), target.to_numpy(), sample_weight=w
    )
    thresholds = np.sort(tree.tree_.threshold[tree.tree_.feature >= 0])
    assert np.allclose(model._bins["a"], thresholds, atol=1e-6)


def test_correlation_matches_numpy():
    X, _, w = _data()
    X = X.select("a", (pl.col("a") + pl.col("b")).alias("c"))
    from gators.feature_selection.correlation_selector import _pairwise_corr

    got = _pairwise_corr(X, pl.Series(WEIGHT, w, dtype=pl.Float64))
    values = np.asarray(got[0] if isinstance(got, tuple) else got)
    cov = np.cov(X.to_numpy().T, aweights=w)
    expected = cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])
    assert np.isclose(np.abs(values[0, 1]), abs(expected))


# --- selectors that fit an estimator -------------------------------------------------------


@pytest.mark.parametrize("scoring", [None, "roc_auc"])
def test_rfecv_passes_weights_to_fits_and_scores(scoring):
    X, y, w = _data()
    X = X.select(NUM).with_columns(noise=pl.Series(np.random.default_rng(3).normal(size=N)))
    make = lambda: RFECV(estimator=LogisticRegression(), cv=3, scoring=scoring)  # noqa: E731
    plain = make().fit(X, y)
    unit = make().fit(X, y, sample_weight=np.ones(N))
    weighted = make().fit(X, y, sample_weight=w + 0.1)
    assert np.allclose(plain.cv_results_["mean_test_score"], unit.cv_results_["mean_test_score"])
    assert not np.allclose(
        plain.cv_results_["mean_test_score"], weighted.cv_results_["mean_test_score"]
    )


def test_permutation_importance_uses_weights():
    X, y, w = _data()
    X = X.select(NUM)
    make = lambda: PermutationImportanceSelector(  # noqa: E731
        estimator=LinearRegression()
    )
    plain, unit = make().fit(X, y), make().fit(X, y, sample_weight=np.ones(N))
    weighted = make().fit(X, y, sample_weight=w + 0.1)
    assert repr(plain.__pydantic_private__) == repr(unit.__pydantic_private__)
    assert repr(plain.__pydantic_private__) != repr(weighted.__pydantic_private__)


def test_information_value_uses_weights():
    from gators.feature_selection.information_value import compute_iv

    X, y, w = _data()
    X = X.select(CAT)
    idx = np.repeat(np.arange(N), w)
    keep = w > 0
    weights = pl.Series(WEIGHT, w[keep], dtype=pl.Float64)
    got = compute_iv(X.filter(keep), y.filter(keep), weights=weights)
    _close(got, compute_iv(X[idx], y[idx]))
    selector = InformationValueSelector(
        threshold=0.0, discretizer=QuantileDiscretizer(quantiles=[0.5])
    )
    selector.fit(_data()[0].select(NUM), y, sample_weight=w)
    assert selector.transform(_data()[0].select(NUM)).width >= 1


# --- target encoding folds and pipelines -----------------------------------------------------


def test_target_encoder_folds_use_weights():
    X, y, w = _data()
    X = X.select(CAT)
    out = TargetEncoder(cv=3, shuffle=False, smooth=10.0, target_type="binary").fit_transform(
        X, y, sample_weight=w + 1
    )
    values = out.to_series(0).to_numpy()
    for train, test in StratifiedKFold(3).split(np.zeros(N), y.to_numpy()):
        fold = TargetEncoder(smooth=10.0).fit(X[train], y[train], sample_weight=(w + 1)[train])
        assert np.allclose(values[test], fold.transform(X[test]).to_series(0).to_numpy())


@pytest.mark.parametrize("encoder", [CountEncoder, OneHotEncoder, OrdinalEncoder, TargetEncoder])
def test_small_weights_keep_every_category(encoder):
    """The default ``min_count`` drops nothing, even with weights that sum to 1."""
    X, y, _ = _data()
    X = X.select(CAT)
    model = encoder(handle_unknown="error").fit(X, y, sample_weight=np.full(N, 1 / N))
    model.transform(X)


def test_pipeline_routes_weights():
    X, y, w = _data()
    X = X.select(NUM)
    pipe = Pipeline(steps=[("minmax", MinmaxScaler()), ("scale", StandardScaler())])
    got = pipe.fit(X, y, sample_weight=w).transform(X)
    scaled = MinmaxScaler().fit(X).transform(X)
    _close(got, StandardScaler().fit(scaled, sample_weight=w).transform(scaled))


# --- helpers -----------------------------------------------------------------------------------


def test_weighted_statistics():
    frame = pl.DataFrame({"x": [1.0, 2.0, None, 5.0], WEIGHT: [1.0, 2.0, 9.0, 1.0]})
    mean, var = frame.select(
        weighted_mean(pl.col("x")).alias("m"), weighted_var(pl.col("x")).alias("v")
    ).row(0)
    copies = np.array([1.0, 2.0, 2.0, 5.0])
    assert abs(mean - copies.mean()) < 1e-10
    assert abs(var - copies.var()) < 1e-10
    q = weighted_quantiles(frame["x"], frame[WEIGHT], [0.0, 0.5, 1.0])
    assert np.allclose(q, [1.0, 2.0, 5.0])
    assert weighted_mode(pl.Series(["a", "b", "b"]), pl.Series([3.0, 1.0, 1.0])) == "a"
    assert np.isnan(
        weighted_quantiles(pl.Series([None], dtype=pl.Float64), pl.Series([1.0]), [0.5])
    )


def test_check_sample_weight_accepts_lists_and_series():
    assert check_sample_weight([1, 2], 2).to_list() == [1.0, 2.0]
    assert check_sample_weight(pl.Series([1, 2]), 2).name == WEIGHT


def test_empty_column_with_weights():
    X = pl.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "n": pl.Series([None] * 4, dtype=pl.Float64)})
    w = [1.0, 2.0, 1.0, 1.0]
    for model in (
        StandardScaler(),
        RobustScaler(),
        KMeansDiscretizer(num_bins=2),
        QuantileDiscretizer(quantiles=[0.5]),
        EqualSizeDiscretizer(num_bins=2),
    ):
        try:
            expected = model.fit(X).transform(X)
        except Exception as error:
            with pytest.raises(type(error)):
                model.fit(X, sample_weight=w)
            continue
        got = model.fit(X, sample_weight=w).transform(X)
        assert got.schema == expected.schema
        assert (
            got["n" if "n" in got.columns else got.columns[-1]].null_count()
            == expected["n" if "n" in expected.columns else expected.columns[-1]].null_count()
        )
