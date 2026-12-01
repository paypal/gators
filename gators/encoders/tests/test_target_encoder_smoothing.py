# SPDX-License-Identifier: Apache-2.0
"""TargetEncoder smoothing, internal cross-fitting and multiclass targets (B4)."""

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from gators.encoders import TargetEncoder
from gators.pipeline import Pipeline

sk_preprocessing = pytest.importorskip("sklearn.preprocessing")
sk_model_selection = pytest.importorskip("sklearn.model_selection")


def _sk_accepts_cv_splitter() -> bool:
    """sklearn < 1.8 TargetEncoder only takes an int ``cv``, not a splitter."""
    try:
        sk_preprocessing.TargetEncoder(cv=sk_model_selection.KFold(2))._validate_params()
    except Exception:
        return False
    return True


needs_cv_splitter = pytest.mark.skipif(
    not _sk_accepts_cv_splitter(), reason="sklearn TargetEncoder does not accept a CV splitter"
)


@pytest.fixture
def X():
    return pl.DataFrame(
        {
            "A": ["a", "a", "b", "b", "a", "c", "b", "a", "c", "b", "a", "b"],
            "B": ["x", "y", "x", "y", "x", "y", "x", "x", "y", "y", "x", "y"],
        }
    )


@pytest.fixture
def y_cont():
    return pl.Series("y", [1.0, 3.0, 2.0, 5.0, 0.5, 4.0, 2.5, 1.5, 3.5, 6.0, 0.0, 4.5])


@pytest.fixture
def y_bin():
    return pl.Series(
        "y", ["no", "yes", "no", "yes", "no", "yes", "yes", "no", "no", "yes", "no", "yes"]
    )


@pytest.fixture
def y_multi():
    return pl.Series("y", ["r", "g", "b", "r", "g", "b", "r", "g", "b", "r", "g", "b"])


def _np(X):
    return X.to_numpy().astype(object)


# ── defaults are unchanged ────────────────────────────────────────────────────


def test_defaults_keep_raw_mean_and_zero_unknown(X, y_cont):
    enc = TargetEncoder(subset=["A"]).fit(X, y_cont)
    assert enc.target_type_ == "continuous"
    assert enc.classes_ is None
    means = X.with_columns(y=y_cont).group_by("A").agg(pl.col("y").mean())
    expected = dict(means.iter_rows())
    out = enc.transform(pl.DataFrame({"A": ["a", "b", "c", "zzz"], "B": ["x"] * 4}))
    assert out["A"].to_list()[:3] == pytest.approx([expected["a"], expected["b"], expected["c"]])
    assert out["A"][3] == 0.0
    # fit_transform without cv equals fit().transform()
    assert_frame_equal(enc.fit_transform(X, y_cont), enc.transform(X))


def test_boolean_target_is_fraction_true(X):
    y = pl.Series([True, False] * 6)
    enc = TargetEncoder(subset=["B"]).fit(X, y)
    assert enc.target_type_ == "continuous"
    out = enc.transform(X)
    frac = X.with_columns(y=y).group_by("B").agg(pl.col("y").mean())
    assert dict(zip(X["B"], out["B"], strict=True)) == pytest.approx(dict(frac.iter_rows()))


# ── smoothing ─────────────────────────────────────────────────────────────────


def test_m_estimate_formula(X, y_cont):
    m = 2.5
    enc = TargetEncoder(subset=["A"], smooth=m).fit(X, y_cont)
    prior = y_cont.mean()
    df = X.with_columns(y=y_cont)
    for cat, s, n in df.group_by("A").agg(pl.col("y").sum(), pl.len()).iter_rows():
        assert abs(enc.mapping_["A"][cat] - (s + m * prior) / (n + m)) < 1e-10
    # unknown categories get the prior when smooth is set
    out = enc.transform(pl.DataFrame({"A": ["zzz"], "B": ["x"]}))
    assert abs(out["A"][0] - prior) < 1e-10
    # ... unless unknown_value is given
    enc2 = TargetEncoder(subset=["A"], smooth=m, unknown_value=-1.0).fit(X, y_cont)
    assert enc2.transform(pl.DataFrame({"A": ["zzz"], "B": ["x"]}))["A"][0] == -1.0


def test_smooth_zero_equals_raw_mean(X, y_cont):
    raw = TargetEncoder().fit(X, y_cont).transform(X)
    zero = TargetEncoder(smooth=0.0).fit(X, y_cont).transform(X)
    assert np.allclose(raw.to_numpy(), zero.to_numpy())


def test_auto_constant_target_gives_prior(X):
    y = pl.Series([2.0] * len(X))
    out = TargetEncoder(smooth="auto").fit(X, y).transform(X)
    assert np.allclose(out.to_numpy(), 2.0)


def test_invalid_params():
    with pytest.raises(ValueError):
        TargetEncoder(smooth=-1.0)
    with pytest.raises(ValueError):
        TargetEncoder(smooth="fast")
    with pytest.raises(ValueError):
        TargetEncoder(cv=1)
    with pytest.raises(ValueError):
        TargetEncoder(target_type="ordinal")


@pytest.mark.parametrize("smooth", ["auto", 0.5, 3.0])
def test_continuous_matches_sklearn(X, y_cont, smooth):
    enc = TargetEncoder(smooth=smooth).fit(X, y_cont)
    sk = sk_preprocessing.TargetEncoder(smooth=smooth, target_type="continuous")
    sk.fit(_np(X), y_cont.to_numpy())
    X_new = pl.DataFrame({"A": ["a", "b", "c", "new"], "B": ["y", "x", "new", "x"]})
    assert np.allclose(enc.transform(X_new).select(["A", "B"]).to_numpy(), sk.transform(_np(X_new)))


@pytest.mark.parametrize("smooth", ["auto", 1.0])
def test_binary_matches_sklearn(X, y_bin, smooth):
    enc = TargetEncoder(smooth=smooth, inplace=False).fit(X, y_bin)
    assert enc.target_type_ == "binary"
    assert enc.classes_ == ["no", "yes"]
    sk = sk_preprocessing.TargetEncoder(smooth=smooth).fit(_np(X), y_bin.to_numpy())
    assert sk.target_type_ == "binary"
    out = enc.transform(X).select(["A__target_enc", "B__target_enc"])
    assert np.allclose(out.to_numpy(), sk.transform(_np(X)))


@pytest.mark.parametrize("smooth", ["auto", 2.0])
def test_multiclass_matches_sklearn(X, y_multi, smooth):
    enc = TargetEncoder(smooth=smooth).fit(X, y_multi)
    assert enc.target_type_ == "multiclass"
    assert enc.classes_ == ["b", "g", "r"]
    sk = sk_preprocessing.TargetEncoder(smooth=smooth).fit(_np(X), y_multi.to_numpy())
    out = enc.transform(X)
    # sklearn orders the output per feature, then per class
    names = [f"{col}__target_enc_{c}" for col in ["A", "B"] for c in ["b", "g", "r"]]
    assert out.columns == names
    assert np.allclose(out.to_numpy(), sk.transform(_np(X)))


# ── internal cross-fitting ────────────────────────────────────────────────────


@needs_cv_splitter
@pytest.mark.parametrize("smooth", ["auto", 1.5])
def test_cross_fit_continuous_matches_sklearn(X, y_cont, smooth):
    enc = TargetEncoder(smooth=smooth, cv=3, random_state=7)
    oof = enc.fit_transform(X, y_cont)
    splitter = sk_model_selection.KFold(n_splits=3, shuffle=True, random_state=7)
    sk = sk_preprocessing.TargetEncoder(smooth=smooth, cv=splitter, target_type="continuous")
    sk_oof = sk.fit_transform(_np(X), y_cont.to_numpy())
    assert np.allclose(oof.select(["A", "B"]).to_numpy(), sk_oof)
    # transform uses the full-data encoding, not the out-of-fold one
    assert np.allclose(enc.transform(X).select(["A", "B"]).to_numpy(), sk.transform(_np(X)))
    assert not np.allclose(oof.to_numpy(), enc.transform(X).to_numpy())


@needs_cv_splitter
def test_cross_fit_binary_and_multiclass_match_sklearn(X, y_bin, y_multi):
    for y in (y_bin, y_multi):
        enc = TargetEncoder(smooth="auto", cv=2, random_state=3, inplace=False)
        oof = enc.fit_transform(X, y)
        splitter = sk_model_selection.StratifiedKFold(n_splits=2, shuffle=True, random_state=3)
        sk = sk_preprocessing.TargetEncoder(smooth="auto", cv=splitter)
        sk_oof = sk.fit_transform(_np(X), y.to_numpy())
        assert np.allclose(oof.to_numpy(), sk_oof)


def test_cross_fit_is_deterministic_and_unshuffled_folds(X, y_cont):
    a = TargetEncoder(cv=3, smooth=1.0).fit_transform(X, y_cont)
    b = TargetEncoder(cv=3, smooth=1.0).fit_transform(X, y_cont)
    assert_frame_equal(a, b)
    # shuffle=False: rows of the first fold are encoded from the other rows only
    enc = TargetEncoder(subset=["A"], cv=2, shuffle=False)
    out = enc.fit_transform(X, y_cont)
    second = X[6:].with_columns(y=y_cont[6:]).group_by("A").agg(pl.col("y").mean())
    means = dict(second.iter_rows())
    assert out["A"][:6].to_list() == pytest.approx([means[c] for c in X["A"][:6]])


def test_cross_fit_unseen_in_fold_uses_fold_prior():
    X = pl.DataFrame({"A": ["a", "a", "a", "b"]})
    y = pl.Series([1.0, 2.0, 3.0, 10.0])
    out = TargetEncoder(cv=2, shuffle=False, smooth=1.0).fit_transform(X, y)
    # "b" (row 3) only exists in the second fold; its training fold is rows 0-1
    assert abs(out["A"][3] - 1.5) < 1e-10
    out_raw = TargetEncoder(cv=2, shuffle=False).fit_transform(X, y)
    assert out_raw["A"][3] == 0.0


def test_cross_fit_in_pipeline(X, y_cont):
    pipe = Pipeline(steps=[("te", TargetEncoder(cv=3, smooth="auto"))])
    oof = pipe.fit_transform(X, y_cont)
    direct = TargetEncoder(cv=3, smooth="auto").fit_transform(X, y_cont)
    assert_frame_equal(oof, direct)


def test_cross_fit_lazyframe_and_categorical(X, y_cont):
    Xc = X.with_columns(pl.col("A").cast(pl.Categorical))
    enc = TargetEncoder(cv=3)
    out = enc.fit_transform(Xc.lazy(), y_cont)
    assert isinstance(out, pl.LazyFrame)
    ref = TargetEncoder(cv=3).fit_transform(X, y_cont)
    assert_frame_equal(out.collect(), ref)


# ── multiclass ────────────────────────────────────────────────────────────────


def test_multiclass_output_and_drop_semantics(X, y_multi):
    enc = TargetEncoder(subset=["A"], drop_columns=False, inplace=False).fit(X, y_multi)
    out = enc.transform(X)
    assert out.columns == ["A", "B", "A__target_enc_b", "A__target_enc_g", "A__target_enc_r"]
    # each row's class encodings sum to 1 (indicator means)
    sums = out.select(pl.sum_horizontal(pl.col("^A__target_enc_.*$")))
    assert np.allclose(sums.to_numpy(), 1.0)
    # inplace=True replaces the column by the class columns
    out_inplace = TargetEncoder(subset=["A"]).fit(X, y_multi).transform(X)
    assert out_inplace.columns == ["B", "A__target_enc_b", "A__target_enc_g", "A__target_enc_r"]
    assert enc.get_feature_names_out() == out.columns


def test_multiclass_unknown_gets_class_prior_when_smoothed(X, y_multi):
    enc = TargetEncoder(subset=["A"], smooth=1.0).fit(X, y_multi)
    out = enc.transform(pl.DataFrame({"A": ["zzz"], "B": ["x"]}))
    assert np.allclose(out.select(pl.col("^A__.*$")).row(0), [1 / 3] * 3)
    raw = (
        TargetEncoder(subset=["A"])
        .fit(X, y_multi)
        .transform(pl.DataFrame({"A": ["zzz"], "B": ["x"]}))
    )
    assert raw.select(pl.col("^A__.*$")).row(0) == (0.0, 0.0, 0.0)


def test_integer_multiclass_needs_explicit_type(X):
    y = pl.Series([0, 1, 2] * 4)
    assert TargetEncoder().fit(X, y).target_type_ == "continuous"
    enc = TargetEncoder(target_type="multiclass").fit(X, y)
    assert enc.classes_ == [0, 1, 2]
    assert "A__target_enc_2" in enc.transform(X).columns


def test_multiclass_handle_unknown_error(X, y_multi):
    enc = TargetEncoder(handle_unknown="error").fit(X, y_multi)
    with pytest.raises(ValueError, match="not seen during fit"):
        enc.transform(pl.DataFrame({"A": ["zzz"], "B": ["x"]}))


def test_target_type_errors(X):
    with pytest.raises(ValueError, match="must be numeric"):
        TargetEncoder(target_type="continuous").fit(X, pl.Series(["a", "b"] * 6))
    with pytest.raises(ValueError, match="exactly 2 classes"):
        TargetEncoder(target_type="binary").fit(X, pl.Series([0, 1, 2] * 4))
    with pytest.raises(ValueError, match="cannot contain nulls"):
        TargetEncoder().fit(X, pl.Series(["a", None] * 6))
    with pytest.raises(ValueError, match="exactly 2 classes"):
        TargetEncoder().fit(X, pl.Series(["a"] * 12))
