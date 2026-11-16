# SPDX-License-Identifier: Apache-2.0
"""Output ``dtype`` of encoded and indicator columns (ROADMAP B8)."""
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from gators.encoders import BinaryEncoder, CountEncoder, OneHotEncoder, OrdinalEncoder
from gators.feature_generation import IsNull

X = pl.DataFrame({"c": ["a", "a", "b", None]})


@pytest.mark.parametrize(
    ("dtype", "pl_dtype"),
    [("float32", pl.Float32), ("uint8", pl.UInt8), ("int64", pl.Int64), ("boolean", pl.Boolean)],
)
def test_onehot_dtype(dtype, pl_dtype):
    enc = OneHotEncoder(dtype=dtype).fit(X)
    out = enc.transform(X)
    assert set(out.schema.values()) == {pl_dtype}
    assert enc._output_dtypes == dict.fromkeys(out.columns, pl_dtype)
    expected = OneHotEncoder().fit(X).transform(X).cast(pl_dtype)
    assert_frame_equal(out, expected)


def test_onehot_dtype_with_overrides():
    enc = OneHotEncoder(dtype="int8", unknown_value=-1, handle_missing="null").fit(X)
    out = enc.transform(pl.DataFrame({"c": ["a", "z", None]}))
    assert out.schema["c__a"] == pl.Int8
    assert out.rows() == [(1, 0), (-1, -1), (None, None)]


@pytest.mark.parametrize("inplace", [True, False])
def test_base_encoder_dtype(inplace):
    enc = OrdinalEncoder(dtype="uint8", inplace=inplace).fit(X)
    out = enc.transform(X)
    col = "c" if inplace else "c__ordinal_enc"
    assert out.schema[col] == pl.UInt8
    assert enc._output_dtypes == {col: pl.UInt8}
    assert out[col].to_list() == OrdinalEncoder().fit(X).transform(X)["c"].cast(pl.UInt8).to_list()


def test_count_and_binary_dtype():
    out = CountEncoder(dtype="int32").fit(X).transform(X)
    assert out.schema["c"] == pl.Int32
    out = BinaryEncoder(dtype="boolean").fit(X).transform(X)
    assert set(out.schema.values()) == {pl.Boolean}


def test_default_dtype_is_float64():
    assert OrdinalEncoder().fit(X).transform(X).schema["c"] == pl.Float64
    with pytest.raises(ValueError):
        OrdinalEncoder(dtype="int128")


@pytest.mark.parametrize(("dtype", "pl_dtype"), [("float64", pl.Float64), ("boolean", pl.Boolean), ("uint8", pl.UInt8)])
def test_is_null_dtype(dtype, pl_dtype):
    t = IsNull(subset=["c"], dtype=dtype).fit(X)
    out = t.transform(X)
    assert out.schema["c__is_null"] == pl_dtype
    assert t._output_dtypes == {"c__is_null": pl_dtype}
    assert out["c__is_null"].cast(pl.Int64).to_list() == [0, 0, 0, 1]
