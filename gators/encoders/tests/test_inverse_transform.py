# SPDX-License-Identifier: Apache-2.0
"""inverse_transform of the encoders (A3)."""

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from gators.encoders import (
    BinaryEncoder,
    CatBoostEncoder,
    CountEncoder,
    HashEncoder,
    LeaveOneOutEncoder,
    OneHotEncoder,
    OrdinalEncoder,
    RareCategoryEncoder,
    TargetEncoder,
    WOEEncoder,
)
from gators.exceptions import NotFittedError
from gators.pipeline import Pipeline
from gators.scalers import StandardScaler


@pytest.fixture
def X():
    return pl.DataFrame(
        {
            "A": ["a", "b", "b", None, "c", "c", "c"],
            "B": ["x", "y", "x", "y", "x", "z", "z"],
            "n": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        }
    )


@pytest.fixture
def y():
    return pl.Series([1, 0, 1, 0, 1, 1, 0])


ROUND_TRIP = [
    OrdinalEncoder(),
    OrdinalEncoder(inplace=False),
    OrdinalEncoder(inplace=False, drop_columns=False),
    OrdinalEncoder(dtype="int8"),
    OrdinalEncoder(encoding_method="ordered"),
    OneHotEncoder(),
    OneHotEncoder(drop="first"),
    OneHotEncoder(drop="if_binary", dtype="boolean"),
    OneHotEncoder(drop_columns=False),
    BinaryEncoder(),
    BinaryEncoder(inplace=False, dtype="uint8"),
    BinaryEncoder(drop_columns=False),
    TargetEncoder(subset=["A"]),
    TargetEncoder(subset=["A"], smooth="auto", inplace=False),
    TargetEncoder(subset=["A"], target_type="multiclass", inplace=False, drop_columns=False),
    TargetEncoder(subset=["A"], target_type="multiclass"),
    WOEEncoder(subset=["A"]),
]


@pytest.mark.parametrize("enc", ROUND_TRIP, ids=lambda e: repr(e)[:80])
def test_round_trip(X, y, enc):
    enc.fit(X, y)
    assert_frame_equal(enc.inverse_transform(enc.transform(X)), X)


def test_categorical_and_enum_dtypes_restored(X):
    Xc = X.with_columns(
        pl.col("A").cast(pl.Categorical), pl.col("B").cast(pl.Enum(["x", "y", "z"]))
    )
    for enc in (OrdinalEncoder(), OneHotEncoder(), BinaryEncoder()):
        enc.fit(Xc)
        assert_frame_equal(enc.inverse_transform(enc.transform(Xc)), Xc)


@pytest.mark.parametrize(
    "enc",
    [
        OrdinalEncoder(),
        OrdinalEncoder(handle_unknown="null"),
        OrdinalEncoder(handle_missing="value", missing_value=-1.0),
        OrdinalEncoder(handle_missing="null"),
        OneHotEncoder(),
        OneHotEncoder(handle_unknown="value", unknown_value=-1.0),
        OneHotEncoder(handle_missing="null"),
        BinaryEncoder(handle_unknown="null"),
        BinaryEncoder(unknown_value=-1.0, handle_missing="value"),
    ],
    ids=lambda e: repr(e)[:80],
)
def test_unknown_and_missing_invert_to_null(X, enc):
    enc.fit(X.drop_nulls())
    X_new = pl.DataFrame({"A": ["zzz", None, "a"], "B": ["x", "x", "q"], "n": [1.0, 2.0, 3.0]})
    back = enc.inverse_transform(enc.transform(X_new))
    assert back["A"].to_list() == [None, None, "a"]
    assert back["B"].to_list() == ["x", "x", None]


def test_missing_learned_as_category_inverts_to_null(X):
    enc = OrdinalEncoder().fit(X)
    codes = enc.transform(X)["A"]
    assert codes[3] is not None  # null has its own code
    assert enc.inverse_transform(enc.transform(X))["A"][3] is None


def test_min_count_dropped_categories_invert_to_null(X):
    enc = OrdinalEncoder(min_count=2).fit(X)
    assert enc.inverse_transform(enc.transform(X))["A"].to_list() == [
        None, "b", "b", None, "c", "c", "c"
    ]  # fmt: skip


def test_onehot_rows_not_matching_a_category(X):
    enc = OneHotEncoder(subset=["B"]).fit(X)
    names = enc.get_feature_names_out()
    indicators = [c for c in names if c.startswith("B__")]
    rows = pl.DataFrame(
        {
            "A": ["a", "a", "a"],
            "n": [1.0, 1.0, 1.0],
            **{c: [0.0, 1.0, None] for c in indicators},
        }
    )
    # all zeros, several ones and a null indicator do not identify a category
    assert enc.inverse_transform(rows)["B"].to_list() == [None, None, None]


def test_binary_default_unknown_is_first_category(X):
    """With unknown_value left at 0, an unknown row has the first category's bits."""
    enc = BinaryEncoder(subset=["B"]).fit(X)
    first = next(cat for cat, bit in enc.mapping_["B__binary_enc_0"].items() if bit == 0.0
                 and enc.mapping_["B__binary_enc_1"][cat] == 0.0)  # fmt: skip
    X_new = X.head(1).with_columns(B=pl.lit("unknown"))
    assert enc.inverse_transform(enc.transform(X_new))["B"][0] == first


def test_target_encoder_unknown_prior_inverts_to_null(X, y):
    enc = TargetEncoder(subset=["A"], smooth=1.0).fit(X, y)
    X_new = X.head(2).with_columns(A=pl.Series(["zzz", "a"]))
    assert enc.inverse_transform(enc.transform(X_new))["A"].to_list() == [None, "a"]


def test_non_injective_encoding_raises(X, y):
    enc = CountEncoder().fit(X)  # "a" and null both occur once
    with pytest.raises(ValueError, match="share an encoding"):
        enc.inverse_transform(enc.transform(X))
    injective = pl.DataFrame({"A": ["a", "b", "b", "c", "c", "c"]})
    enc = CountEncoder().fit(injective)
    assert_frame_equal(enc.inverse_transform(enc.transform(injective)), injective)
    # distinct whole-number target means invert under an integer dtype
    y_int = pl.Series([1.0, 2, 2, 4, 3, 3, 3])
    enc = TargetEncoder(subset=["A"], dtype="int64").fit(X, y_int)
    assert enc.inverse_transform(enc.transform(X))["A"].to_list() == X["A"].to_list()
    # a dtype that merges encodings (codes 1, 2, 3 all become True) is not invertible
    enc = OrdinalEncoder(dtype="boolean").fit(X)
    with pytest.raises(ValueError, match="share an encoding"):
        enc.inverse_transform(enc.transform(X))


@pytest.mark.parametrize(
    "enc",
    [CatBoostEncoder(), LeaveOneOutEncoder(), HashEncoder(), RareCategoryEncoder()],
    ids=lambda e: type(e).__name__,
)
def test_unsupported_encoders_raise_not_implemented(X, y, enc):
    enc.fit(X, y)
    with pytest.raises(NotImplementedError, match="inverse_transform"):
        enc.inverse_transform(enc.transform(X))


def test_inverse_requires_fit():
    with pytest.raises(NotFittedError):
        OrdinalEncoder().inverse_transform(pl.DataFrame({"A": [1.0]}))
    with pytest.raises(NotFittedError):
        OneHotEncoder().inverse_transform(pl.DataFrame({"A": [1.0]}))


def test_pipeline_inverse_across_encoder_steps(X):
    pipe = Pipeline(
        steps=[
            ("ord", OrdinalEncoder(subset=["A"])),
            ("ohe", OneHotEncoder(subset=["B"], drop="first")),
            ("std", StandardScaler(subset=["A", "n"])),
        ]
    ).fit(X)
    out = pipe.transform(X)
    assert "B" not in out.columns
    back = pipe.inverse_transform(out)
    assert back["A"].to_list() == X["A"].to_list()
    assert back["B"].to_list() == X["B"].to_list()
    assert np.allclose(back["n"].to_numpy(), X["n"].to_numpy())


def test_pipeline_inverse_names_unsupported_encoder_step(X, y):
    pipe = Pipeline(steps=[("cb", CatBoostEncoder(subset=["A"]))]).fit(X, y)
    with pytest.raises(NotImplementedError, match="'cb'.*CatBoostEncoder"):
        pipe.inverse_transform(pipe.transform(X))
