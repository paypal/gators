# SPDX-License-Identifier: Apache-2.0
"""ONNX parity tests for the feature selectors (generic ``_BaseSelector`` converter)."""
from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from gators.discretizers import QuantileDiscretizer
from gators.feature_selection import (
    RFE,
    RFECV,
    CorrelationSelector,
    FeatureStabilitySelector,
    InformationValueSelector,
    MutualInformationSelector,
    PermutationImportanceSelector,
    PSIFilter,
    SelectFromModel,
    SelectKBest,
    SelectPercentile,
)
from gators.feature_selection._base_selector import _BaseSelector
from gators.imputers import NumericImputer
from gators.onnx_converters import (
    check_pipeline_onnx_compatibility,
    get_output_columns,
    pipeline_to_onnx,
    to_onnx_graph,
)
from gators.pipeline import Pipeline

from .conftest import assert_onnx_close, run_onnx


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    n = 200
    y = rng.integers(0, 2, n)
    signal = y + rng.normal(scale=0.3, size=n)
    X = pl.DataFrame(
        {
            "signal": signal,
            "signal_copy": signal + rng.normal(scale=1e-3, size=n),
            "noise": rng.normal(size=n),
            "constant": np.zeros(n),
        }
    )
    return X, pl.Series("y", y)


def _selectors(X: pl.DataFrame) -> dict[str, _BaseSelector]:
    rf = RandomForestClassifier(n_estimators=10, max_depth=3, random_state=0)
    shifted = X.with_columns(pl.col("noise") + 5.0)
    return {
        "correlation": CorrelationSelector(
            importance={"signal": 0.9, "signal_copy": 0.5, "noise": 0.1, "constant": 0.0}
        ),
        "stability": FeatureStabilitySelector(
            estimator=rf, skf=StratifiedKFold(n_splits=3, shuffle=True, random_state=0)
        ),
        "information_value": InformationValueSelector(
            threshold=0.1, discretizer=QuantileDiscretizer(num_bins=4)
        ),
        "mutual_information": MutualInformationSelector(threshold=0.05),
        "permutation": PermutationImportanceSelector(estimator=rf, threshold=0.01),
        "psi": PSIFilter(reference_df=shifted, threshold=0.2),
        "k_best": SelectKBest(k=2),
        "percentile": SelectPercentile(percentile=50, score_func="f_regression"),
        "from_model": SelectFromModel(estimator=LogisticRegression()),
        "rfe": RFE(estimator=LogisticRegression(), n_features_to_select=2),
        "rfecv": RFECV(estimator=LogisticRegression(), cv=3),
    }


SELECTOR_NAMES = [
    "correlation",
    "stability",
    "information_value",
    "mutual_information",
    "permutation",
    "psi",
    "k_best",
    "percentile",
    "from_model",
    "rfe",
    "rfecv",
]


@pytest.mark.parametrize("name", SELECTOR_NAMES)
def test_selector_onnx_parity(data, name):
    X, y = data
    selector = _selectors(X)[name].fit(X, y)
    assert selector.columns_to_drop_, f"{name} should drop at least one column on this data"
    expected = selector.transform(X)

    model = to_onnx_graph(selector)
    out = run_onnx(model, X)

    assert [o.name for o in model.graph.output] == expected.columns
    assert get_output_columns(selector, X.columns) == expected.columns
    assert_onnx_close(out, expected)


def test_psi_filter_is_a_base_selector(data):
    X, _ = data
    selector = PSIFilter(reference_df=X).fit(X)
    assert isinstance(selector, _BaseSelector)
    assert selector.columns_to_drop_ == []
    assert selector.selected_features_ == X.columns


def test_selector_in_pipeline_onnx(data):
    X, y = data
    is_nan = pl.int_range(pl.len()) % 9 == 0
    X_nan = X.with_columns(pl.when(is_nan).then(None).otherwise(pl.col("noise")).alias("noise"))
    pipe = Pipeline(
        steps=[
            ("impute", NumericImputer(strategy="mean")),
            ("select", CorrelationSelector(importance={"signal": 0.9, "signal_copy": 0.5})),
        ]
    ).fit(X_nan, y)
    assert check_pipeline_onnx_compatibility(pipe) == {"impute": True, "select": True}
    expected = pipe.transform(X_nan)
    out = run_onnx(pipeline_to_onnx(pipe), X_nan)
    assert sorted(out) == sorted(expected.columns)
    assert "signal_copy" not in out
    assert_onnx_close(out, expected)
