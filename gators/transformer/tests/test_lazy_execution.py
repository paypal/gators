# SPDX-License-Identifier: Apache-2.0
"""Lazy end-to-end execution: ``transform`` on a LazyFrame returns a LazyFrame (A4)."""

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from gators.clippers import CustomClipper, IQRClipper, OutlierTrimmer
from gators.data_cleaning import DropDuplicateRows, DropMissingRows
from gators.decomposition import PCA, TruncatedSVD
from gators.encoders import OneHotEncoder, OrdinalEncoder
from gators.exceptions import SchemaError
from gators.feature_generation import (
    ExpandingWindowFeatures,
    GroupStatisticsFeatures,
    SplineFeatures,
)
from gators.feature_generation_str import InteractionFeatures
from gators.imputers import GroupByImputer, IterativeImputer, KNNImputer, NumericImputer
from gators.pipeline import Pipeline
from gators.scalers import StandardScaler

# A transform on a LazyFrame must read its schema with collect_schema(), not .schema.
pytestmark = pytest.mark.filterwarnings("error::polars.exceptions.PerformanceWarning")


@pytest.fixture
def X() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "num": [1.0, 2.0, None, 4.0, 50.0, 2.0],
            "num2": [3.0, 1.0, 2.0, None, 5.0, 1.0],
            "cat": ["a", "b", "a", None, "c", "b"],
            "cat2": ["x", "y", "x", "y", "x", "y"],
        }
    )


@pytest.fixture
def X_new() -> pl.DataFrame:
    """Inference frame with an unseen category, nulls and an unseen group."""
    return pl.DataFrame(
        {
            "num": [None, 3.0, 100.0, 2.0],
            "num2": [1.0, None, 4.0, 2.0],
            "cat": ["a", "z", None, "b"],
            "cat2": ["x", "x", "w", "y"],
        }
    )


class _CountCollects:
    """Context manager counting ``LazyFrame.collect`` calls."""

    def __enter__(self) -> "_CountCollects":
        self.calls = 0
        self._original = pl.LazyFrame.collect
        counter = self

        def counting(lf: pl.LazyFrame, *args: object, **kwargs: object) -> pl.DataFrame:
            counter.calls += 1
            return counter._original(lf, *args, **kwargs)

        pl.LazyFrame.collect = counting  # type: ignore[method-assign]
        return self

    def __exit__(self, *exc: object) -> None:
        pl.LazyFrame.collect = self._original  # type: ignore[method-assign]


# Transformers whose transform needed an eager-only call before A4.
CASES = [
    pytest.param(
        lambda: CustomClipper(lower_bounds={"num": 1.5}, upper_bounds={"num": 10.0}),
        id="CustomClipper",
    ),
    pytest.param(lambda: OutlierTrimmer(clipper=IQRClipper(subset=["num"])), id="OutlierTrimmer"),
    pytest.param(lambda: DropDuplicateRows(subset=["num2", "cat"]), id="DropDuplicateRows"),
    pytest.param(lambda: DropMissingRows(), id="DropMissingRows"),
    pytest.param(lambda: DropMissingRows(threshold=0.75), id="DropMissingRows-threshold"),
    pytest.param(lambda: OneHotEncoder(subset=["cat"]), id="OneHotEncoder"),
    pytest.param(
        lambda: OneHotEncoder(subset=["cat"], drop="first", dtype="uint8"), id="OneHotEncoder-drop"
    ),
    pytest.param(
        lambda: OneHotEncoder(subset=["cat"], handle_unknown="null", handle_missing="value"),
        id="OneHotEncoder-overrides",
    ),
    pytest.param(lambda: OrdinalEncoder(subset=["cat", "cat2"]), id="OrdinalEncoder"),
    pytest.param(
        lambda: ExpandingWindowFeatures(subset=["num"], func=["mean", "max", "count"]),
        id="ExpandingWindowFeatures",
    ),
    pytest.param(
        lambda: ExpandingWindowFeatures(subset=["num"], func=["sum", "std"], by=["cat2"]),
        id="ExpandingWindowFeatures-by",
    ),
    pytest.param(
        lambda: GroupStatisticsFeatures(
            subset=["num"], by=["cat2"], func=["mean", "zscore", "rank"]
        ),
        id="GroupStatisticsFeatures",
    ),
    pytest.param(lambda: SplineFeatures(subset=["num2"], n_knots=3), id="SplineFeatures"),
    pytest.param(lambda: InteractionFeatures(subset=["cat", "cat2"]), id="InteractionFeatures"),
    pytest.param(
        lambda: GroupByImputer(group_by_column="cat2", strategy="mean"), id="GroupByImputer"
    ),
    pytest.param(lambda: PCA(subset=["num", "num2"], n_components=2), id="PCA"),
    pytest.param(lambda: PCA(subset=["num", "num2"], n_components=1, whiten=True), id="PCA-whiten"),
    pytest.param(lambda: TruncatedSVD(subset=["num", "num2"], n_components=1), id="TruncatedSVD"),
    pytest.param(lambda: KNNImputer(n_neighbors=2), id="KNNImputer"),
    pytest.param(lambda: IterativeImputer(max_iter=3), id="IterativeImputer"),
]


def _fit_frame(make, X: pl.DataFrame) -> pl.DataFrame:
    """Return a training frame the transformer can be fitted on."""
    t = make()
    if isinstance(t, (KNNImputer, IterativeImputer)):
        return X.select("num", "num2")
    if isinstance(t, (PCA, TruncatedSVD, SplineFeatures)):
        return X.select("num", "num2").drop_nulls()
    if isinstance(t, GroupByImputer):
        return X.select("num", "num2", "cat2")
    return X


@pytest.mark.parametrize("make", CASES)
def test_lazy_transform_matches_eager(make, X, X_new):
    """transform(X.lazy()) returns a LazyFrame that collects to transform(X)."""
    X_fit = _fit_frame(make, X)
    t = make().fit(X_fit)
    for frame in (X_fit, X_new.select(X_fit.columns)):
        out = t.transform(frame.lazy())
        assert isinstance(out, pl.LazyFrame)
        assert_frame_equal(out.collect(), t.transform(frame))


@pytest.mark.parametrize(
    "make", [c for c in CASES if c.id not in ("KNNImputer", "IterativeImputer")]
)
def test_lazy_transform_builds_a_plan_without_collecting(make, X):
    """Expression-based transformers only add to the query plan."""
    X_fit = _fit_frame(make, X)
    t = make().fit(X_fit)
    with _CountCollects() as counter:
        t.transform(X_fit.lazy())
    assert counter.calls == 0


@pytest.mark.parametrize(
    "make", [lambda: KNNImputer(n_neighbors=2), lambda: IterativeImputer(max_iter=3)]
)
def test_eager_only_transformers_collect_once(make, X):
    """numpy-based transformers collect the LazyFrame once and return a LazyFrame."""
    X_fit = X.select("num", "num2")
    t = make().fit(X_fit)
    with _CountCollects() as counter:
        out = t.transform(X_fit.lazy())
    assert counter.calls == 1
    assert isinstance(out, pl.LazyFrame)


def test_onehot_handle_unknown_error_checks_lazy_frame(X, X_new):
    """A rejected category raises at transform, after only a small check query."""
    t = OneHotEncoder(subset=["cat"], handle_unknown="error").fit(X)
    with _CountCollects() as counter:
        out = t.transform(X.lazy())
    assert counter.calls == 1
    assert isinstance(out, pl.LazyFrame)
    with pytest.raises(ValueError, match="not seen during fit"):
        t.transform(X_new.lazy())


def test_onehot_categorical_input_lazy(X):
    Xc = X.with_columns(pl.col("cat").cast(pl.Categorical))
    t = OneHotEncoder(subset=["cat"], handle_missing="category").fit(Xc)
    assert_frame_equal(t.transform(Xc.lazy()).collect(), t.transform(Xc))


def test_spline_extrapolation_error_lazy(X):
    t = SplineFeatures(subset=["num2"], n_knots=3, extrapolation="error").fit(X.drop_nulls())
    with pytest.raises(ValueError, match="beyond the limits"):
        t.transform(pl.LazyFrame({"num": [1.0], "num2": [99.0], "cat": ["a"], "cat2": ["x"]}))


def test_schema_validation_on_lazy_frame_reads_no_data(X):
    t = StandardScaler(subset=["num"]).fit(X)
    with _CountCollects() as counter, pytest.raises(SchemaError, match="missing"):
        t.transform(X.drop("num").lazy())
    assert counter.calls == 0
    with pytest.raises(SchemaError, match="different dtype"):
        t.transform(X.with_columns(pl.col("num").cast(pl.String)).lazy())


def test_pipeline_transform_is_one_lazy_query(X, X_new):
    """A fitted Pipeline turns a LazyFrame into one query plan, run on collect."""
    pipe = Pipeline(
        steps=[
            ("impute", NumericImputer(strategy="median")),
            ("onehot", OneHotEncoder(subset=["cat"])),
            ("group", GroupStatisticsFeatures(subset=["num"], by=["cat2"], func=["mean"])),
            ("scale", StandardScaler(subset=["num", "num2"])),
            ("pca", PCA(subset=["num", "num2"], n_components=1)),
        ]
    ).fit(X)
    with _CountCollects() as counter:
        out = pipe.transform(X_new.lazy())
    assert counter.calls == 0
    assert isinstance(out, pl.LazyFrame)
    assert_frame_equal(out.collect(), pipe.transform(X_new))
    assert_frame_equal(out.collect(engine="streaming"), pipe.transform(X_new))
    assert out.collect_schema().names() == pipe.get_feature_names_out()


def test_pipeline_with_eager_only_step_stays_lazy_after_it(X):
    pipe = Pipeline(
        steps=[
            ("knn", KNNImputer(n_neighbors=2, subset=["num", "num2"])),
            ("scale", StandardScaler(subset=["num"])),
        ]
    ).fit(X)
    out = pipe.transform(X.lazy())
    assert isinstance(out, pl.LazyFrame)
    assert_frame_equal(out.collect(), pipe.transform(X))


def test_pipeline_verbose_lazy_does_not_collect(X, capsys):
    pipe = Pipeline(steps=[("scale", StandardScaler(subset=["num"]))], verbose=True).fit(X)
    with _CountCollects() as counter:
        pipe.transform(X.lazy())
    assert counter.calls == 0
    assert "lazy  cols=4" in capsys.readouterr().out


def test_pipeline_fit_transform_lazy_collects_once(X):
    pipe = Pipeline(
        steps=[("impute", NumericImputer(strategy="mean")), ("scale", StandardScaler())]
    )
    with _CountCollects() as counter:
        out = pipe.fit_transform(X.lazy())
    assert counter.calls == 1
    assert isinstance(out, pl.LazyFrame)


def test_transform_x_y_lazy_without_y_stays_lazy(X):
    t = DropMissingRows().fit(X)
    Xt, yt = t.transform_x_y(X.lazy())
    assert isinstance(Xt, pl.LazyFrame)
    assert yt is None
    assert_frame_equal(Xt.collect(), t.transform(X))


def test_transform_x_y_lazy_with_y_realigns(X):
    y = pl.Series("y", range(X.height))
    pipe = Pipeline(
        steps=[("scale", StandardScaler(subset=["num2"])), ("drop", DropMissingRows())]
    ).fit(X, y)
    Xt, yt = pipe.transform_x_y(X.lazy(), y)
    Xe, ye = pipe.transform_x_y(X, y)
    assert_frame_equal(Xt if isinstance(Xt, pl.DataFrame) else Xt.collect(), Xe)
    assert yt.to_list() == ye.to_list() == [0, 1, 4, 5]


def test_align_schema_lazy_stays_lazy(X):
    t = StandardScaler(subset=["num"]).fit(X)
    X_drift = X.with_columns(pl.col("num2").cast(pl.Float32)).select("num2", "cat", "num", "cat2")
    aligned = t.align_schema(X_drift.lazy())
    assert isinstance(aligned, pl.LazyFrame)
    assert_frame_equal(aligned.collect(), X)
