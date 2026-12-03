# SPDX-License-Identifier: Apache-2.0
"""Tests for the y-aware convention: ``transform_x_y`` and row-removing steps in Pipeline."""

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal, assert_series_equal

from gators.data_cleaning import DropDuplicateRows
from gators.encoders import TargetEncoder
from gators.pipeline import Pipeline
from gators.scalers import StandardScaler


@pytest.fixture
def data():
    X = pl.DataFrame(
        {
            "cat": ["a", "a", "a", "b", "b", "b"],
            "num": [1.0, 1.0, 2.0, 3.0, 3.0, 4.0],
        }
    )
    # The duplicated rows (index 1 and 4) carry targets that differ from their first copy,
    # so a misaligned y changes the fitted target means.
    y = pl.Series("y", [0, 1, 0, 1, 0, 1])
    return X, y


def _expected_dedup(X, y):
    mask = X.select(pl.struct(pl.all()).is_first_distinct()).to_series()
    return X.filter(mask), y.filter(mask)


def test_base_transform_x_y_passes_y_through(data):
    X, y = data
    scaler = StandardScaler().fit(X.select("num"))
    Xt, yt = scaler.transform_x_y(X.select("num"), y)
    assert_frame_equal(Xt, scaler.transform(X.select("num")))
    assert yt is y


def test_drop_duplicate_rows_transform_x_y(data):
    X, y = data
    Xt, yt = DropDuplicateRows().fit(X).transform_x_y(X, y)
    X_exp, y_exp = _expected_dedup(X, y)
    assert_frame_equal(Xt, X_exp)
    assert_series_equal(yt, y_exp)


@pytest.mark.parametrize("keep", ["first", "last", "none"])
def test_drop_duplicate_rows_transform_matches_unique(data, keep):
    X, _ = data
    remover = DropDuplicateRows(subset=["cat"], keep=keep).fit(X)
    if keep == "none":
        expected = X.filter(~X.select("cat").is_duplicated())
    else:
        expected = X.unique(subset=["cat"], keep=keep, maintain_order=True)
    assert_frame_equal(remover.transform(X), expected)


def test_transform_x_y_numpy_and_none(data):
    X, y = data
    remover = DropDuplicateRows().fit(X)
    Xt, yt = remover.transform_x_y(X, y.to_numpy())
    assert isinstance(yt, np.ndarray)
    assert yt.tolist() == _expected_dedup(X, y)[1].to_list()
    Xt2, yt2 = remover.transform_x_y(X)
    assert yt2 is None
    assert_frame_equal(Xt, Xt2)


def test_transform_x_y_length_mismatch(data):
    X, y = data
    with pytest.raises(ValueError, match="y has 5 values"):
        DropDuplicateRows().fit(X).transform_x_y(X, y.head(5))


def test_transform_x_y_not_fitted(data):
    X, y = data
    with pytest.raises(Exception, match="not fitted"):
        DropDuplicateRows().transform_x_y(X, y)


def test_pipeline_fit_realigns_y_for_supervised_step(data):
    X, y = data
    pipe = Pipeline(
        steps=[("dedup", DropDuplicateRows()), ("te", TargetEncoder(subset=["cat"]))]
    ).fit(X, y)
    X_exp, y_exp = _expected_dedup(X, y)
    reference = TargetEncoder(subset=["cat"]).fit(X_exp, y_exp)
    assert_frame_equal(pipe.transform(X_exp), reference.transform(X_exp))
    # A fit on the misaligned target would give different encodings.
    misaligned = TargetEncoder(subset=["cat"]).fit(X_exp, y.head(X_exp.height))
    assert not pipe.transform(X_exp).equals(misaligned.transform(X_exp))


def test_pipeline_fit_transform_realigns_y(data):
    X, y = data
    pipe = Pipeline(steps=[("dedup", DropDuplicateRows()), ("te", TargetEncoder(subset=["cat"]))])
    out = pipe.fit_transform(X, y)
    X_exp, y_exp = _expected_dedup(X, y)
    reference = TargetEncoder(subset=["cat"]).fit_transform(X_exp, y_exp)
    assert_frame_equal(out, reference)


def test_pipeline_transform_x_y_end_to_end(data):
    X, y = data
    pipe = Pipeline(
        steps=[("dedup", DropDuplicateRows()), ("te", TargetEncoder(subset=["cat"]))]
    ).fit(X, y)
    Xt, yt = pipe.transform_x_y(X, y)
    X_exp, y_exp = _expected_dedup(X, y)
    assert_frame_equal(Xt, pipe.transform(X))
    assert_series_equal(yt, y_exp)
    assert Xt.height == len(yt) == X_exp.height


def test_pipeline_transform_x_y_lazyframe(data):
    X, y = data
    pipe = Pipeline(steps=[("dedup", DropDuplicateRows())]).fit(X, y)
    Xt, yt = pipe.transform_x_y(X.lazy(), y)
    assert_series_equal(yt, _expected_dedup(X, y)[1])
    assert Xt.height == 4


def test_pipeline_transform_drops_rows_without_y(data):
    """Plain transform keeps the historical DropDuplicateRows behaviour."""
    X, y = data
    pipe = Pipeline(steps=[("dedup", DropDuplicateRows())]).fit(X, y)
    assert_frame_equal(pipe.transform(X), _expected_dedup(X, y)[0])


def test_pipeline_nested_realigns_y(data):
    X, y = data
    inner = Pipeline(steps=[("dedup", DropDuplicateRows())])
    pipe = Pipeline(steps=[("inner", inner), ("te", TargetEncoder(subset=["cat"]))])
    out = pipe.fit_transform(X, y)
    X_exp, y_exp = _expected_dedup(X, y)
    assert_frame_equal(out, TargetEncoder(subset=["cat"]).fit_transform(X_exp, y_exp))
    _, yt = pipe.transform_x_y(X, y)
    assert_series_equal(yt, y_exp)


def test_pipeline_transform_x_y_not_fitted(data):
    X, y = data
    with pytest.raises(Exception, match="not fitted"):
        Pipeline(steps=[("dedup", DropDuplicateRows())]).transform_x_y(X, y)


class _HeadTransformer:
    """Third-party style step that removes rows without implementing transform_x_y."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X.head(2)

    def fit_transform(self, X, y=None):
        return self.transform(X)


@pytest.mark.parametrize("method", ["fit", "fit_transform", "transform_x_y"])
def test_pipeline_rejects_row_removal_without_hook(data, method):
    X, y = data
    pipe = Pipeline(steps=[("head", _HeadTransformer()), ("scale", StandardScaler(subset=["num"]))])
    with pytest.raises(ValueError, match="must implement `transform_x_y"):
        if method == "transform_x_y":
            pipe.fit(X)
            pipe.transform_x_y(X, y)
        else:
            getattr(pipe, method)(X, y)


def test_pipeline_row_removal_without_hook_and_without_y(data):
    X, _ = data
    pipe = Pipeline(steps=[("head", _HeadTransformer()), ("scale", StandardScaler(subset=["num"]))])
    assert pipe.fit_transform(X).height == 2


def test_pipeline_verbose_transform_x_y(data, capsys):
    X, y = data
    pipe = Pipeline(steps=[("dedup", DropDuplicateRows())], verbose=True).fit(X, y)
    capsys.readouterr()
    pipe.transform_x_y(X, y)
    assert "[Pipeline] transform_x_y   1/1 · dedup" in capsys.readouterr().out
