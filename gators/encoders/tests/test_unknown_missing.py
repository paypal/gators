# SPDX-License-Identifier: Apache-2.0
"""handle_unknown / unknown_value / handle_missing / missing_value (ROADMAP B2)."""
import polars as pl
import pytest
from sklearn.base import clone

from gators.encoders import (
    BinaryEncoder,
    CatBoostEncoder,
    CountEncoder,
    LeaveOneOutEncoder,
    OneHotEncoder,
    OrdinalEncoder,
    TargetEncoder,
    WOEEncoder,
)

X_TRAIN = pl.DataFrame({"c": ["a", "a", "b", "b", "a"]})
Y = pl.Series("y", [1, 0, 1, 1, 0])
X_TEST = pl.DataFrame({"c": ["a", "z", None]})


def _fit(enc, X=X_TRAIN):
    return enc.fit(X, Y)


def test_defaults_unchanged():
    out = _fit(OrdinalEncoder()).transform(X_TEST)["c"].to_list()
    assert out == [2.0, 0.0, 0.0]


@pytest.mark.parametrize(
    "encoder_cls", [OrdinalEncoder, CountEncoder, TargetEncoder, WOEEncoder, CatBoostEncoder]
)
def test_unknown_value(encoder_cls):
    enc = _fit(encoder_cls(unknown_value=-1.0, inplace=True))
    out = enc.transform(X_TEST)
    col = out.columns[-1] if encoder_cls is CatBoostEncoder else "c"
    assert out[col].to_list()[1:] == [-1.0, -1.0]


def test_handle_unknown_null():
    enc = _fit(OrdinalEncoder(handle_unknown="null"))
    assert enc.transform(X_TEST)["c"].to_list() == [2.0, None, None]


def test_handle_unknown_error():
    enc = _fit(OrdinalEncoder(handle_unknown="error"))
    with pytest.raises(ValueError, match=r"not seen during fit in columns \['c'\]"):
        enc.transform(X_TEST)
    # A null unseen in fit counts as unknown with handle_missing="category".
    with pytest.raises(ValueError, match="not seen"):
        enc.transform(pl.DataFrame({"c": ["a", None]}))
    assert enc.transform(X_TRAIN)["c"].to_list() == [2.0, 2.0, 1.0, 1.0, 2.0]


def test_handle_unknown_error_null_learned_and_categorical():
    X = pl.DataFrame({"c": ["a", None, "b"]}).with_columns(pl.col("c").cast(pl.Categorical))
    enc = OrdinalEncoder(handle_unknown="error").fit(X)
    assert enc.transform(X)["c"].null_count() == 0
    with pytest.raises(ValueError, match="not seen"):
        enc.transform(pl.DataFrame({"c": ["q"]}).with_columns(pl.col("c").cast(pl.Categorical)))


def test_handle_unknown_error_counts_min_count_dropped_categories():
    enc = OrdinalEncoder(handle_unknown="error", min_count=3).fit(X_TRAIN)
    with pytest.raises(ValueError, match="not seen"):
        enc.transform(pl.DataFrame({"c": ["b"]}))


def test_handle_missing_category_uses_learned_null():
    X = pl.DataFrame({"c": ["a", None, None]})
    enc = CountEncoder().fit(X)
    assert enc.transform(X)["c"].to_list() == [1.0, 2.0, 2.0]


def test_handle_missing_value():
    X = pl.DataFrame({"c": ["a", None, None]})
    enc = CountEncoder(handle_missing="value", missing_value=-2.0).fit(X)
    assert enc.transform(pl.DataFrame({"c": ["a", None, "z"]}))["c"].to_list() == [1.0, -2.0, 0.0]
    # missing_value=None falls back to the unknown encoding
    enc = CountEncoder(handle_missing="value", unknown_value=-1.0).fit(X)
    assert enc.transform(pl.DataFrame({"c": [None, "z"]}))["c"].to_list() == [-1.0, -1.0]


def test_handle_missing_null_and_error():
    enc = _fit(OrdinalEncoder(handle_missing="null"))
    assert enc.transform(X_TEST)["c"].to_list() == [2.0, 0.0, None]
    enc = _fit(OrdinalEncoder(handle_missing="error"))
    with pytest.raises(ValueError, match=r"missing values in columns \['c'\]"):
        enc.transform(X_TEST)
    # handle_unknown stays independent: unseen "z" is still encoded
    assert enc.transform(pl.DataFrame({"c": ["z"]}))["c"].to_list() == [0.0]


def test_woe_default_is_unknown_encoding():
    enc = _fit(WOEEncoder(default=-9.0))
    assert enc.transform(X_TEST)["c"].to_list()[1:] == [-9.0, -9.0]


def test_target_mean_default_kept_for_catboost_and_loo():
    for enc in (_fit(CatBoostEncoder()), _fit(LeaveOneOutEncoder())):
        out = enc.transform(X_TEST)
        assert out[out.columns[-1]].to_list()[1] == pytest.approx(0.6)
    enc = _fit(LeaveOneOutEncoder(handle_unknown="null"))
    out = enc.transform(X_TEST)
    assert out[out.columns[-1]].to_list()[1] is None


def test_binary_encoder_unknown_and_missing():
    enc = BinaryEncoder(unknown_value=-1.0, handle_missing="null").fit(X_TRAIN)
    out = enc.transform(X_TEST)
    assert out.row(1) == (-1.0,)
    assert out.row(2) == (None,)
    with pytest.raises(ValueError, match="not seen"):
        BinaryEncoder(handle_unknown="error").fit(X_TRAIN).transform(X_TEST)


def test_params_survive_clone():
    enc = OrdinalEncoder(handle_unknown="null", missing_value=3.0, handle_missing="value")
    params = clone(enc).get_params()
    assert params["handle_unknown"] == "null"
    assert params["handle_missing"] == "value"
    assert params["missing_value"] == 3.0
    with pytest.raises(ValueError):
        OrdinalEncoder(handle_unknown="ignore")


# ── OneHotEncoder ─────────────────────────────────────────────────────────────


def test_onehot_unknown_value_and_null():
    enc = OneHotEncoder(unknown_value=-1.0).fit(X_TRAIN)
    out = enc.transform(pl.DataFrame({"c": ["a", "z"]}))
    assert out.rows() == [(1.0, 0.0), (-1.0, -1.0)]
    enc = OneHotEncoder(handle_unknown="null").fit(X_TRAIN)
    assert enc.transform(pl.DataFrame({"c": ["b", "z"]})).rows() == [(0.0, 1.0), (None, None)]


def test_onehot_unknown_error():
    enc = OneHotEncoder(handle_unknown="error").fit(X_TRAIN)
    with pytest.raises(ValueError, match="not seen"):
        enc.transform(pl.DataFrame({"c": ["z"]}))
    with pytest.raises(ValueError, match="not seen"):
        enc.transform(pl.DataFrame({"c": [None]}, schema={"c": pl.String}))
    X = pl.DataFrame({"c": ["a", None]})
    assert OneHotEncoder(handle_unknown="error").fit(X).transform(X).columns == [
        "c__a",
        "c__MISSING__",
    ]


def test_onehot_handle_missing_value_null_error():
    X = pl.DataFrame({"c": ["a", None, "b"]})
    enc = OneHotEncoder(handle_missing="value", missing_value=-2.0).fit(X)
    assert enc.column_categories_ == {"c": ["a", "b"]} or enc.column_categories_ == {
        "c": ["b", "a"]
    }
    out = enc.transform(pl.DataFrame({"c": ["a", None, "z"]})).select("c__a", "c__b")
    assert out.rows() == [(1.0, 0.0), (-2.0, -2.0), (0.0, 0.0)]
    enc = OneHotEncoder(handle_missing="null", unknown_value=5.0).fit(X)
    out = enc.transform(pl.DataFrame({"c": ["a", None, "z"]})).select("c__a", "c__b")
    assert out.rows() == [(1.0, 0.0), (None, None), (5.0, 5.0)]
    enc = OneHotEncoder(handle_missing="error").fit(X)
    with pytest.raises(ValueError, match="missing values"):
        enc.transform(X)
