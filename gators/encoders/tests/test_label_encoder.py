# SPDX-License-Identifier: Apache-2.0
"""Tests for LabelEncoder (target encoding of y)."""

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_series_equal
from sklearn.preprocessing import LabelEncoder as SkLabelEncoder

from gators.data_cleaning import DropDuplicateRows
from gators.encoders import LabelEncoder
from gators.pipeline import Pipeline

LABELS = ["paris", "Tokyo", "paris", "amsterdam", "berlin", "Tokyo", "zürich", "_x"]


@pytest.mark.parametrize(
    "y",
    [
        pl.Series("y", LABELS),
        pl.Series("y", LABELS, dtype=pl.Categorical),
        pl.Series(
            "y", LABELS, dtype=pl.Enum(["zürich", "paris", "_x", "Tokyo", "berlin", "amsterdam"])
        ),
        pl.Series("y", [3, -1, 3, 10, 0, 2]),
        pl.Series("y", [3, 1, 3, 10, 0, 2], dtype=pl.UInt8),
        pl.Series("y", [True, False, True, True]),
        pl.Series("y", [0.5, -2.0, 0.5, 3.25]),
    ],
    ids=["string", "categorical", "enum", "int64", "uint8", "bool", "float"],
)
def test_matches_sklearn(y):
    sk_input = (
        y.cast(pl.String).to_numpy()
        if y.dtype == pl.Categorical or isinstance(y.dtype, pl.Enum)
        else y.to_numpy()
    )
    sk = SkLabelEncoder().fit(sk_input)
    encoder = LabelEncoder().fit(y)
    assert encoder.classes_.to_list() == sk.classes_.tolist()
    assert encoder.classes_.dtype == y.dtype
    codes = encoder.transform(y)
    assert codes.dtype == pl.Int64
    assert codes.name == "y"
    assert codes.to_list() == sk.transform(sk_input).tolist()
    assert_series_equal(encoder.inverse_transform(codes), y)


def test_fit_transform_and_lists():
    encoder = LabelEncoder()
    assert encoder.fit_transform(["b", "a", "b"]).to_list() == [1, 0, 1]
    assert encoder.transform(np.array(["a"])).to_list() == [0]
    assert encoder.inverse_transform([1, 0]).to_list() == ["b", "a"]
    assert encoder.inverse_transform(np.array([1.0])).to_list() == ["b"]


def test_unseen_label_raises():
    encoder = LabelEncoder().fit(pl.Series(["a", "b"]))
    with pytest.raises(ValueError, match=r"previously unseen labels: \['c', 'd'\]"):
        encoder.transform(pl.Series(["d", "a", "c"]))
    with pytest.raises(ValueError, match="unseen"):
        encoder.transform(pl.Series(["a", None]))


def test_unseen_label_value():
    encoder = LabelEncoder(handle_unknown="value", unknown_value=-5).fit(pl.Series(["a", "b"]))
    codes = encoder.transform(pl.Series(["c", "b", None]))
    assert codes.to_list() == [-5, 1, -5]
    assert encoder.inverse_transform(codes).to_list() == [None, "b", None]


def test_unknown_value_cannot_be_valid_code():
    with pytest.raises(ValueError, match="valid code"):
        LabelEncoder(handle_unknown="value", unknown_value=1).fit(pl.Series(["a", "b"]))


def test_inverse_transform_invalid_codes():
    encoder = LabelEncoder().fit(pl.Series(["a", "b"]))
    with pytest.raises(ValueError, match=r"outside 0 to 1: \[-1, 2\]"):
        encoder.inverse_transform(pl.Series([2, 0, -1]))
    with pytest.raises(ValueError, match="outside"):
        encoder.inverse_transform(pl.Series([0, None]))
    with pytest.raises(ValueError, match="whole numbers"):
        encoder.inverse_transform(pl.Series([0.5]))
    with pytest.raises(ValueError, match="integers"):
        encoder.inverse_transform(pl.Series(["a"]))


def test_fit_rejects_missing_and_frames():
    with pytest.raises(ValueError, match="missing"):
        LabelEncoder().fit(pl.Series(["a", None]))
    with pytest.raises(ValueError, match="missing"):
        LabelEncoder().fit(pl.Series([1.0, float("nan")]))
    with pytest.raises(TypeError, match="not a DataFrame"):
        LabelEncoder().fit(pl.DataFrame({"y": ["a"]}))
    with pytest.raises(TypeError, match="labels must be"):
        LabelEncoder().fit(pl.Series([[1], [2]]))


def test_transform_incompatible_dtype():
    encoder = LabelEncoder().fit(pl.Series([1, 2]))
    with pytest.raises(ValueError, match="cannot be compared"):
        encoder.transform(pl.Series(["x"]))


def test_not_fitted():
    with pytest.raises(Exception, match="not fitted"):
        LabelEncoder().transform(pl.Series(["a"]))
    with pytest.raises(Exception, match="not fitted"):
        _ = LabelEncoder().classes_
    with pytest.raises(Exception, match="not fitted"):
        LabelEncoder().inverse_transform(pl.Series([0]))


def test_classes_is_a_copy():
    encoder = LabelEncoder().fit(pl.Series(["a", "b"]))
    classes = encoder.classes_
    classes[0] = "z"
    assert encoder.classes_.to_list() == ["a", "b"]


def test_get_params_and_clone():
    encoder = LabelEncoder(handle_unknown="value", unknown_value=-2)
    assert encoder.get_params() == {"handle_unknown": "value", "unknown_value": -2}
    assert encoder.__sklearn_clone__().unknown_value == -2


def test_rejected_as_pipeline_step():
    with pytest.raises(TypeError, match="transforms the target y"):
        Pipeline(steps=[("le", LabelEncoder())])


def test_encoded_target_is_realigned_by_row_filters():
    X = pl.DataFrame({"a": [1, 1, 2, 3]})
    y = pl.Series("y", ["no", "no", "yes", "no"])
    encoder = LabelEncoder()
    y_enc = encoder.fit_transform(y)
    pipe = Pipeline(steps=[("dedup", DropDuplicateRows())]).fit(X, y_enc)
    _, yt = pipe.transform_x_y(X, y_enc)
    assert encoder.inverse_transform(yt).to_list() == ["no", "yes", "no"]


def test_onnx_not_supported():
    pytest.importorskip("onnx")
    from gators.onnx_converters import OnnxNotSupportedError, to_onnx_nodes

    encoder = LabelEncoder().fit(pl.Series(["a", "b"]))
    with pytest.raises(OnnxNotSupportedError):
        to_onnx_nodes(encoder, {}, {})
