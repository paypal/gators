# SPDX-License-Identifier: Apache-2.0
"""OrdinalEncoder explicit and target-ordered order (ROADMAP B3)."""
import polars as pl
import pytest
from sklearn.base import clone

from gators.encoders import OrdinalEncoder

X = pl.DataFrame(
    {
        "size": ["low", "high", "medium", "low", "high"],
        "color": ["r", "g", "b", "r", "g"],
    }
)
Y = pl.Series("y", [0.0, 1.0, 5.0, 0.0, 1.0])


def test_column_categories_only_encodes_given_columns():
    enc = OrdinalEncoder(column_categories={"size": ["low", "medium", "high"]}).fit(X)
    out = enc.transform(X)
    assert out["size"].to_list() == [1.0, 3.0, 2.0, 1.0, 3.0]
    assert out["color"].to_list() == X["color"].to_list()
    assert enc.subset_ == ["size"]
    assert enc.transform(pl.DataFrame({"size": ["huge"], "color": ["r"]}))["size"].to_list() == [0.0]


def test_column_categories_mixed_with_learned_columns():
    enc = OrdinalEncoder(
        subset=["size", "color"],
        column_categories={"size": ["high", "low"]},
        min_count=2,
    ).fit(X)
    assert enc.mapping_["size"] == {"high": 1.0, "low": 2.0}
    assert enc.mapping_["color"] == {"g": 1.0, "r": 2.0}
    with pytest.raises(ValueError, match="not in subset"):
        OrdinalEncoder(subset=["color"], column_categories={"size": ["low"]}).fit(X)


def test_ordered_by_target_mean():
    enc = OrdinalEncoder(encoding_method="ordered").fit(X, Y)
    assert enc.mapping_["size"] == {"low": 1.0, "high": 2.0, "medium": 3.0}
    assert enc.mapping_["color"] == {"r": 1.0, "g": 2.0, "b": 3.0}
    out = enc.transform(X)
    assert out["size"].to_list() == [1.0, 2.0, 3.0, 1.0, 2.0]


def test_ordered_ties_min_count_and_categorical():
    Xc = X.with_columns(pl.col("color").cast(pl.Categorical))
    y = pl.Series([1, 1, 0, 1, 1])
    enc = OrdinalEncoder(subset=["color"], encoding_method="ordered", min_count=2).fit(Xc, y)
    assert enc.mapping_["color"] == {"g": 1.0, "r": 2.0}
    assert enc.transform(Xc)["color"].to_list() == [2.0, 1.0, 0.0, 2.0, 1.0]


def test_ordered_requires_y_and_params_clone():
    with pytest.raises(ValueError, match="requires a target"):
        OrdinalEncoder(encoding_method="ordered").fit(X)
    # y is not needed when every column has an explicit order
    OrdinalEncoder(encoding_method="ordered", column_categories={"size": ["low"]}).fit(X)
    enc = OrdinalEncoder(encoding_method="ordered", column_categories={"size": ["low"]})
    params = clone(enc).get_params()
    assert params["encoding_method"] == "ordered"
    assert params["column_categories"] == {"size": ["low"]}
    with pytest.raises(ValueError):
        OrdinalEncoder(encoding_method="arbitrary")
