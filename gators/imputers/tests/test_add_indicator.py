# SPDX-License-Identifier: Apache-2.0
"""``add_indicator=True`` on every imputer."""

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from gators.feature_generation import IsNull
from gators.imputers import (
    BooleanImputer,
    GroupByImputer,
    IterativeImputer,
    KNNImputer,
    NumericImputer,
    StringImputer,
)
from gators.pipeline import Pipeline
from gators.scalers import StandardScaler


@pytest.fixture
def X() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "a": [1.0, None, 3.0, float("nan"), 5.0],
            "b": [2.0, 4.0, None, 8.0, 10.0],
            "s": ["x", None, "y", "x", "x"],
            "f": [True, None, False, True, True],
            "g": ["u", "u", "v", "v", "u"],
        }
    )


def _frame(X: pl.DataFrame, index: int) -> pl.DataFrame:
    """Use null for the NaN of ``a``: IterativeImputer does not support NaN in fit."""
    return X.with_columns(pl.col("a").fill_nan(None)) if index == 7 else X


def _imputers(**kwargs):
    return [
        NumericImputer(strategy="mean", subset=["a", "b"], **kwargs),
        NumericImputer(strategy="zero", subset=["a", "b"], **kwargs),
        NumericImputer(strategy="forward", subset=["a", "b"], **kwargs),
        NumericImputer(strategy="interpolate", subset=["a", "b"], **kwargs),
        StringImputer(strategy="most_frequent", subset=["s"], **kwargs),
        BooleanImputer(strategy="most_frequent", subset=["f"], **kwargs),
        GroupByImputer(group_by_column="g", strategy="mean", subset=["a", "b"], **kwargs),
        IterativeImputer(max_iter=1, subset=["a", "b"], **kwargs),
        KNNImputer(n_neighbors=1, subset=["a"], **kwargs),
    ]


EXPECTED = {
    "a": [0.0, 1.0, 0.0, 1.0, 0.0],
    "b": [0.0, 0.0, 1.0, 0.0, 0.0],
    "s": [0.0, 1.0, 0.0, 0.0, 0.0],
    "f": [0.0, 1.0, 0.0, 0.0, 0.0],
}


@pytest.mark.parametrize("index", range(9))
@pytest.mark.parametrize(
    "kwargs", [{}, {"inplace": False}, {"inplace": False, "drop_columns": False}]
)
def test_indicators_follow_the_plain_output(X, index, kwargs):
    X = _frame(X, index)
    plain = _imputers(**kwargs)[index]
    flagged = _imputers(add_indicator=True, **kwargs)[index]
    expected = plain.fit_transform(X)
    result = flagged.fit_transform(X)
    flags = pl.DataFrame({f"{c}__is_null": EXPECTED[c] for c in flagged.subset})
    assert_frame_equal(result, pl.concat([expected, flags], how="horizontal"))
    assert list(flagged.get_feature_names_out()) == result.columns


@pytest.mark.parametrize("index", range(9))
def test_indicator_columns_do_not_depend_on_the_batch(X, index):
    X = _frame(X, index)
    imputer = _imputers(add_indicator=True)[index].fit(X)
    complete = X.head(1)
    result = imputer.transform(complete)
    assert result.columns == imputer.transform(X).columns
    assert result.select(pl.selectors.ends_with("__is_null")).row(0) == (0.0,) * len(imputer.subset)


def test_same_column_as_is_null():
    X = pl.DataFrame({"a": [1, None, 3]})
    imputed = NumericImputer(strategy="zero", add_indicator=True).fit_transform(X)
    assert_frame_equal(imputed.select("a__is_null"), IsNull().fit_transform(X)[["a__is_null"]])


def test_lineage_and_trim(X):
    pipe = Pipeline(
        steps=[
            ("num", NumericImputer(strategy="mean", subset=["a", "b"], add_indicator=True)),
            ("scale", StandardScaler(subset=["a", "b"])),
        ]
    ).fit(X)
    assert pipe.get_initial_features() == X.columns
    # Asking for the imputed column alone must keep the imputer.
    trimmed = pipe.trim_to(["a"])
    assert [name for name, _ in trimmed.steps] == ["num", "scale"]
    assert_frame_equal(trimmed.transform(X).select("a"), pipe.transform(X).select("a"))
    flagged = pipe.trim_to(["b__is_null"])
    assert_frame_equal(
        flagged.transform(X).select("b__is_null"), pipe.transform(X).select("b__is_null")
    )


@pytest.mark.parametrize("index", [0, 1, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("float_datatype", ["float32", "float64"])
def test_onnx(X, index, float_datatype):
    X = _frame(X, index)
    pytest.importorskip("onnxruntime")
    import onnxruntime as ort

    from gators.onnx_converters import pipeline_to_onnx, run_session

    imputer = _imputers(add_indicator=True)[index]
    pipe = Pipeline(steps=[("is_null", IsNull(subset=["b"])), ("impute", imputer)]).fit(X)
    model = pipeline_to_onnx(pipe, float_datatype=float_datatype)
    result = run_session(ort.InferenceSession(model.SerializeToString()), X)
    expected = pipe.transform(X)
    assert result.columns == expected.columns
    for col in expected.columns:
        if col.endswith("__is_null"):
            assert np.allclose(result[col].to_numpy(), expected[col].to_numpy())
