# SPDX-License-Identifier: Apache-2.0
import numpy as np
import polars as pl
import pytest
from sklearn.base import BaseEstimator, clone, is_classifier, is_regressor
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.model_selection import GridSearchCV, cross_val_score

import gators.pipeline.pipeline as pipeline_module
from gators.clippers import OutlierTrimmer
from gators.data_cleaning import DropMissingRows
from gators.encoders import LeaveOneOutEncoder, OneHotEncoder
from gators.imputers import NumericImputer
from gators.pipeline import ModelHandoff, Pipeline, TransformedTargetRegressor
from gators.scalers import BoxCox, Log1pScaler, StandardScaler


class Recorder(BaseEstimator):
    """Model that records what it is given."""

    def fit(self, X, y=None, sample_weight=None, flag=None):
        self.X_, self.y_, self.w_, self.flag_ = X, y, sample_weight, flag
        return self

    def predict(self, X):
        self.X_predict_ = X
        return np.zeros(X.shape[0])


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    a = rng.normal(size=80)
    X = pl.DataFrame({"a": a, "b": rng.normal(size=80), "c": ["x", "y"] * 40})
    y = pl.Series("y", (a + 0.3 * rng.normal(size=80) > 0).astype(int))
    return X, y


def make_pipe(model=None):
    return Pipeline(
        steps=[
            ("impute", NumericImputer(strategy="mean")),
            ("onehot", OneHotEncoder()),
            ("scale", StandardScaler()),
            ("model", model or LogisticRegression()),
        ]
    )


def test_matches_manual_steps(data):
    X, y = data
    pipe = make_pipe().fit(X, y)
    pre = Pipeline(steps=make_pipe().steps[:-1])
    Xt = pre.fit_transform(X, y).to_numpy()
    model = LogisticRegression().fit(Xt, y.to_numpy())
    np.testing.assert_allclose(pipe.predict_proba(X), model.predict_proba(Xt))
    np.testing.assert_allclose(pipe.decision_function(X), model.decision_function(Xt))
    np.testing.assert_array_equal(pipe.predict(X), model.predict(Xt))
    assert pipe.score(X, y) == model.score(Xt, y.to_numpy())
    assert pipe.classes_.tolist() == [0, 1]
    assert pipe.get_feature_names_out() == pre.get_feature_names_out()


def test_lazy_and_fused_inputs(data, monkeypatch):
    X, y = data
    pipe = make_pipe().fit(X, y)
    expected = pipe.predict_proba(X)
    np.testing.assert_allclose(pipe.predict_proba(X.lazy()), expected)
    monkeypatch.setattr(pipeline_module, "_FUSE_MIN_CELLS", 1)
    np.testing.assert_allclose(pipe.predict_proba(X), expected)


def test_handoff_step_feeds_the_model(data):
    X, y = data
    pipe = Pipeline(
        steps=[("handoff", ModelHandoff(output="codes", dtype="float32")), ("m", Recorder())]
    ).fit(X, y)
    model = pipe[-1]
    assert model.X_.dtype == np.float32
    assert isinstance(model.y_, np.ndarray)
    pipe.predict(X.select("c", "b", "a"))
    np.testing.assert_array_equal(model.X_predict_, model.X_)
    assert pipe.get_feature_names_out() == ["a", "b", "c"]


def test_native_categorical_model(data):
    X, y = data
    model = HistGradientBoostingClassifier(categorical_features=[2])
    pipe = Pipeline(steps=[("handoff", ModelHandoff(output="codes")), ("m", model)]).fit(X, y)
    assert pipe.predict(X).shape == (80,)


def test_category_without_handoff_is_a_clear_error(data):
    X, y = data
    with pytest.raises(TypeError, match="cannot convert"):
        Pipeline(steps=[("m", LogisticRegression())]).fit(X, y)


def test_row_filters_apply_to_training_only():
    X = pl.DataFrame({"a": [1.0, None, 3.0, 4.0]})
    y = pl.Series([1, 2, 3, 4])
    pipe = Pipeline(steps=[("drop", DropMissingRows()), ("m", Recorder())])
    pipe.fit(X, y, sample_weight=[10.0, 20.0, 30.0, 40.0], m__flag="on")
    model = pipe[-1]
    assert model.X_.ravel().tolist() == [1.0, 3.0, 4.0]
    assert model.y_.tolist() == [1, 3, 4]
    assert model.w_.tolist() == [10.0, 30.0, 40.0]
    assert model.flag_ == "on"
    assert pipe.predict(X).shape == (4,)
    nested = Pipeline(
        steps=[("pre", Pipeline(steps=[("d", DropMissingRows())])), ("m", Recorder())]
    )
    assert nested.fit(X, y).predict(X).shape == (4,)


def test_trains_on_leave_one_out_encoding(data):
    X, y = data
    X = X.select("c")
    pipe = Pipeline(steps=[("loo", LeaveOneOutEncoder()), ("m", Recorder())]).fit(X, y)
    expected = LeaveOneOutEncoder().fit_transform(X, y)
    np.testing.assert_allclose(pipe[-1].X_, expected.to_numpy())


def test_methods_follow_the_model(data):
    X, y = data
    assert not hasattr(Pipeline(steps=[("s", StandardScaler())]), "predict")
    regression = Pipeline(steps=[("m", LinearRegression())])
    assert hasattr(regression, "predict") and not hasattr(regression, "predict_proba")
    assert is_regressor(regression) and is_classifier(make_pipe())
    pipe = make_pipe().fit(X, y)
    with pytest.raises(AttributeError, match=r"pipe\[:-1\]"):
        pipe.transform(X)
    assert pipe[:-1].transform(X).width == 4


def test_model_must_be_last():
    with pytest.raises(TypeError, match="only the last step"):
        Pipeline(steps=[("m", LogisticRegression()), ("s", StandardScaler())])


def test_transforming_predictor_still_transforms(data):
    X, _ = data
    X = X.select("a", "b")
    steps = [("s", StandardScaler()), ("k", KMeans(2, n_init=1, random_state=0))]
    pipe = Pipeline(steps=steps).fit(X)
    assert pipe.transform(X).shape == (80, 2)
    assert pipe.predict(X).shape == (80,)


def test_cross_validation_tuning_and_clone(data, tmp_path):
    X, y = data
    pipe = make_pipe()
    assert cross_val_score(pipe, X, y, cv=3).shape == (3,)
    grid = {"model__C": [0.1, 1.0], "impute__strategy": ["mean", "median"]}
    search = GridSearchCV(pipe, grid, cv=3, scoring="roc_auc").fit(X, y)
    assert set(search.best_params_) == set(grid)
    for copy in (pipe.clone(), clone(pipe)):
        assert copy[-1] is not pipe[-1] and copy[-1].C == pipe[-1].C
    fitted = pipe.fit(X, y)
    fitted.save(tmp_path / "pipe.pkl")
    np.testing.assert_array_equal(Pipeline.load(tmp_path / "pipe.pkl").predict(X), pipe.predict(X))


def test_unknown_fit_parameters(data):
    X, y = data
    with pytest.raises(ValueError, match="step__parameter"):
        make_pipe().fit(X, y, nope__flag=1)
    with pytest.raises(ValueError, match="No step"):
        Pipeline(steps=[("t", OutlierTrimmer())]).fit(X.select("a"), sample_weight=[1.0] * 80)


@pytest.mark.parametrize(
    "transformer", [Log1pScaler(), BoxCox(), StandardScaler(), Log1pScaler(inplace=False)]
)
def test_transformed_target(transformer):
    a = np.linspace(0, 2, 50)
    X, y = pl.DataFrame({"a": a}), pl.Series("price", np.expm1(1 + a))
    model = TransformedTargetRegressor(regressor=Ridge(alpha=1e-8), transformer=transformer)
    pipe = Pipeline(steps=[("scale", StandardScaler()), ("m", model)]).fit(X, y)
    forward = clone(transformer).fit(y.to_frame("target")).transform(y.to_frame("target"))
    reference = Ridge(alpha=1e-8).fit(X.to_numpy(), forward[:, 0].to_numpy())
    predicted = (
        clone(transformer)
        .fit(y.to_frame("target"))
        .inverse_transform(pl.DataFrame({forward.columns[0]: reference.predict(X.to_numpy())}))
    )
    np.testing.assert_allclose(pipe.predict(X), predicted[:, 0].to_numpy(), rtol=1e-6)
    assert is_regressor(pipe) and 0.5 < pipe.score(X, y) <= 1


def test_transformed_target_is_tunable_and_wraps_a_pipeline():
    a = np.linspace(0, 2, 60)
    X, y = pl.DataFrame({"a": a}), pl.Series(np.expm1(1 + a))
    inner = Pipeline(steps=[("scale", StandardScaler()), ("ridge", Ridge())])
    model = TransformedTargetRegressor(regressor=inner, transformer=Log1pScaler())
    model.set_params(regressor__ridge__alpha=1e-9)
    assert np.allclose(Pipeline(steps=[("m", model)]).fit(X, y).predict(X), y, rtol=1e-6)
    assert inner[-1].alpha == 1e-9 and not inner._is_fitted
    outer = Pipeline(
        steps=[
            ("m", TransformedTargetRegressor(regressor=Ridge(), transformer=Log1pScaler())),
        ]
    )
    search = GridSearchCV(outer, {"m__regressor__alpha": [1e-9, 1e3]}, cv=3).fit(X, y)
    assert search.best_params_ == {"m__regressor__alpha": 1e-9}


def test_transformed_target_errors():
    from gators.encoders import OrdinalEncoder

    X = pl.DataFrame({"a": [1.0, 2.0]})
    with pytest.raises(TypeError, match="gators transformer"):
        TransformedTargetRegressor(regressor=Ridge(), transformer=np.log)
    with pytest.raises(TypeError, match="'predict'"):
        TransformedTargetRegressor(regressor=OrdinalEncoder(), transformer=Log1pScaler())
    model = TransformedTargetRegressor(
        regressor=Ridge(), transformer=NumericImputer(strategy="mean")
    )
    with pytest.raises((NotImplementedError, ValueError)):
        model.fit(X, pl.Series([1.0, 2.0]))
    model = TransformedTargetRegressor(regressor=Ridge(), transformer=Log1pScaler())
    with pytest.raises(ValueError, match="domain"):
        model.fit(X, pl.Series([-5.0, 2.0]))
