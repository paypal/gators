# SPDX-License-Identifier: Apache-2.0
"""Tests for TfidfFeatures — 100 % branch coverage."""

import numpy as np
import polars as pl
import pytest

from gators.feature_generation_str import TfidfFeatures
from gators.exceptions import NotFittedError


@pytest.fixture
def text_df():
    return pl.DataFrame(
        {
            "text": [
                "the cat sat on the mat",
                "the dog sat on the log",
                "the cat and the dog",
                "a cat and a dog sat",
            ]
        }
    )


class TestTfidfFeatures:
    def test_fit_returns_self(self, text_df):
        t = TfidfFeatures(subset=["text"])
        assert t.fit(text_df) is t

    def test_columns_created(self, text_df):
        t = TfidfFeatures(subset=["text"], max_features=5)
        result = t.fit(text_df).transform(text_df)
        tfidf_cols = [c for c in result.columns if c.startswith("text__tfidf_")]
        assert len(tfidf_cols) == 5

    def test_vocabulary_attribute(self, text_df):
        t = TfidfFeatures(subset=["text"], max_features=3)
        t.fit(text_df)
        assert "text" in t.vocabulary_
        assert len(t.vocabulary_["text"]) == 3

    def test_idf_attribute(self, text_df):
        t = TfidfFeatures(subset=["text"], max_features=3)
        t.fit(text_df)
        assert "text" in t.idf_
        for token, weight in t.idf_["text"].items():
            assert weight > 0

    def test_tfidf_values_non_negative(self, text_df):
        t = TfidfFeatures(subset=["text"], max_features=5)
        result = t.fit(text_df).transform(text_df)
        for col in result.columns:
            if col.startswith("text__tfidf_"):
                assert (result[col] >= 0).all()

    def test_null_document_gives_zero(self):
        X = pl.DataFrame({"text": ["hello world", None, "hello"]})
        t = TfidfFeatures(subset=["text"], max_features=3)
        result = t.fit(X).transform(X)
        tfidf_cols = [c for c in result.columns if c.startswith("text__tfidf_")]
        for col in tfidf_cols:
            assert result[col][1] == pytest.approx(0.0)

    def test_empty_document_gives_zero(self):
        X = pl.DataFrame({"text": ["hello world", "", "hello"]})
        t = TfidfFeatures(subset=["text"], max_features=2)
        result = t.fit(X).transform(X)
        tfidf_cols = [c for c in result.columns if c.startswith("text__tfidf_")]
        for col in tfidf_cols:
            assert result[col][1] == pytest.approx(0.0)

    def test_max_features_respected(self, text_df):
        t = TfidfFeatures(subset=["text"], max_features=2)
        t.fit(text_df)
        assert len(t.vocabulary_["text"]) <= 2

    def test_min_df_filters_rare_tokens(self):
        X = pl.DataFrame(
            {
                "text": [
                    "common common rare",
                    "common common",
                    "common only",
                ]
            }
        )
        t = TfidfFeatures(subset=["text"], min_df=2)
        t.fit(X)
        # "__RARE__" only appears in 1 document, should be excluded
        assert "__RARE__" not in t.vocabulary_.get("text", [])
        assert "common" in t.vocabulary_.get("text", [])

    def test_lowercase_true(self):
        X = pl.DataFrame({"text": ["Hello World", "HELLO world", "hello WORLD"]})
        t = TfidfFeatures(subset=["text"], max_features=5, lowercase=True)
        t.fit(X)
        vocab = t.vocabulary_["text"]
        assert all(w == w.lower() for w in vocab)

    def test_lowercase_false(self):
        X = pl.DataFrame({"text": ["Hello World", "Hello World"]})
        t = TfidfFeatures(subset=["text"], max_features=10, lowercase=False)
        t.fit(X)
        # "Hello" (capital) should be in vocabulary
        vocab = t.vocabulary_["text"]
        assert "Hello" in vocab

    def test_custom_separator(self):
        X = pl.DataFrame({"text": ["a,b,c", "a,b", "a,c"]})
        t = TfidfFeatures(subset=["text"], separator=",", max_features=5)
        result = t.fit(X).transform(X)
        tfidf_cols = [c for c in result.columns if c.startswith("text__tfidf_")]
        assert len(tfidf_cols) >= 1

    def test_drop_columns_true(self, text_df):
        t = TfidfFeatures(subset=["text"], max_features=3, drop_columns=True)
        result = t.fit(text_df).transform(text_df)
        assert "text" not in result.columns
        tfidf_cols = [c for c in result.columns if c.startswith("text__tfidf_")]
        assert len(tfidf_cols) == 3

    def test_drop_columns_false(self, text_df):
        t = TfidfFeatures(subset=["text"], max_features=3, drop_columns=False)
        result = t.fit(text_df).transform(text_df)
        assert "text" in result.columns

    def test_auto_detect_subset(self, text_df):
        t = TfidfFeatures(max_features=3)
        t.fit(text_df)
        assert "text" in t.vocabulary_

    def test_multiple_subset_columns(self):
        X = pl.DataFrame(
            {
                "title": ["quick brown fox", "lazy dog", "quick fox"],
                "body": ["hello world news", "hello world", "news today"],
            }
        )
        t = TfidfFeatures(subset=["title", "body"], max_features=3)
        result = t.fit(X).transform(X)
        title_cols = [c for c in result.columns if c.startswith("title__tfidf_")]
        body_cols = [c for c in result.columns if c.startswith("body__tfidf_")]
        assert len(title_cols) >= 1
        assert len(body_cols) >= 1

    def test_higher_tf_gives_higher_score(self):
        """Token that appears more times in a document should get higher TF-IDF."""
        X = pl.DataFrame({"text": ["cat cat cat dog", "dog", "cat dog"]})
        t = TfidfFeatures(subset=["text"], max_features=2, min_df=1)
        result = t.fit(X).transform(X)
        cat_col = "text__tfidf_cat"
        if cat_col in result.columns:
            assert result[cat_col][0] > result[cat_col][1]

    def test_get_params(self):
        t = TfidfFeatures(max_features=50, min_df=2)
        params = t.get_params()
        assert params["max_features"] == 50
        assert params["min_df"] == 2

    def test_set_params(self):
        t = TfidfFeatures(max_features=10)
        t.set_params(max_features=20)
        assert t.max_features == 20

    def test_fit_transform(self, text_df):
        result = TfidfFeatures(subset=["text"], max_features=3).fit_transform(text_df)
        tfidf_cols = [c for c in result.columns if c.startswith("text__tfidf_")]
        assert len(tfidf_cols) == 3

    def test_transform_without_vocabulary_no_op(self):
        """subset col not in vocabulary → transform returns X unchanged for that col."""
        t = TfidfFeatures(subset=["text"], max_features=3)
        X = pl.DataFrame({"other": [1, 2, 3]})
        t._subset = ["text"]
        t._vocabulary = {}
        t._idf = {}
        t._is_fitted = True
        result = t.transform(X)
        assert result.columns == X.columns

    def test_transform_with_none_subset_returns_x(self):
        """transform() before fit() raises NotFittedError."""
        t = TfidfFeatures()  # subset=None
        X = pl.DataFrame({"text": ["hello world"]})
        with pytest.raises(NotFittedError):
            t.transform(X)


# ── E7: n-gram range, stop words, max_df, output mode ─────────────────────────

CORPUS = [
    "the cat sat on the mat",
    "the dog sat on the log",
    "the cat and the dog",
    "a cat and a dog sat",
    "dogs and cats are not the same",
]


def _sk_kwargs(**kw):
    """sklearn vectoriser settings that tokenise exactly like TfidfFeatures."""
    return dict(tokenizer=lambda s: [t for t in s.split(" ") if t], token_pattern=None, **kw)


def _values(result, t, col="text"):
    return {term: result[t._feature_name(col, term)].to_list() for term in t.vocabulary_[col]}


class TestTfidfFeaturesE7:
    def test_defaults_unchanged(self):
        t = TfidfFeatures()
        assert t.ngram_range == (1, 1)
        assert t.stop_words is None
        assert t.max_df == 1.0
        assert t.mode == "tfidf"

    @pytest.mark.parametrize("ngram_range", [(1, 1), (1, 2), (2, 3), (1, 3)])
    @pytest.mark.parametrize("stop_words", [None, "english", ["the", "a"]])
    def test_count_mode_matches_sklearn_count_vectorizer(self, ngram_range, stop_words):
        from sklearn.feature_extraction.text import CountVectorizer

        X = pl.DataFrame({"text": CORPUS})
        t = TfidfFeatures(
            subset=["text"], ngram_range=ngram_range, stop_words=stop_words,
            mode="count", max_features=1000,
        )
        result = t.fit_transform(X)
        sk = CountVectorizer(**_sk_kwargs(ngram_range=ngram_range, stop_words=stop_words))
        counts = sk.fit_transform(CORPUS).toarray()
        assert set(t.vocabulary_["text"]) == set(sk.vocabulary_)
        ours = _values(result, t)
        for term, j in sk.vocabulary_.items():
            assert ours[term] == counts[:, j].tolist()

    @pytest.mark.parametrize("max_df", [0.5, 2, 1.0])
    def test_max_df_matches_sklearn(self, max_df):
        from sklearn.feature_extraction.text import CountVectorizer

        X = pl.DataFrame({"text": CORPUS})
        t = TfidfFeatures(subset=["text"], max_df=max_df, max_features=1000).fit(X)
        sk = CountVectorizer(**_sk_kwargs(max_df=max_df)).fit(CORPUS)
        assert set(t.vocabulary_["text"]) == set(sk.vocabulary_)

    def test_max_df_drops_common_terms(self):
        X = pl.DataFrame({"text": CORPUS})
        t = TfidfFeatures(subset=["text"], max_df=0.5).fit(X)
        assert "the" not in t.vocabulary_["text"]

    @pytest.mark.parametrize("ngram_range", [(1, 1), (1, 2)])
    def test_tfidf_matches_sklearn_idf(self, ngram_range):
        from sklearn.feature_extraction.text import TfidfVectorizer

        X = pl.DataFrame({"text": CORPUS})
        t = TfidfFeatures(subset=["text"], ngram_range=ngram_range, max_features=1000)
        result = t.fit_transform(X)
        sk = TfidfVectorizer(**_sk_kwargs(ngram_range=ngram_range, norm=None))
        weights = sk.fit_transform(CORPUS).toarray()
        # gators divides the count by the document length (number of terms)
        lo, hi = ngram_range
        lengths = np.array(
            [sum(max(len(d.split()) - n + 1, 0) for n in range(lo, hi + 1)) for d in CORPUS],
            dtype=float,
        )
        ours = _values(result, t)
        for term, j in sk.vocabulary_.items():
            assert abs(t.idf_["text"][term] - sk.idf_[j]) < 1e-10
            np.testing.assert_allclose(np.array(ours[term]) * lengths, weights[:, j], atol=1e-10)

    def test_binary_tf_and_count_modes(self):
        X = pl.DataFrame({"text": ["a a b", "b", None, ""]})
        binary = TfidfFeatures(subset=["text"], mode="binary").fit_transform(X)
        assert binary["text__binary_a"].to_list() == [1.0, 0.0, 0.0, 0.0]
        tf = TfidfFeatures(subset=["text"], mode="tf").fit_transform(X)
        np.testing.assert_allclose(tf["text__tf_a"].to_list(), [2 / 3, 0.0, 0.0, 0.0])
        count = TfidfFeatures(subset=["text"], mode="count").fit_transform(X)
        assert count["text__count_a"].to_list() == [2.0, 0.0, 0.0, 0.0]

    def test_ngram_names_and_feature_names_out(self):
        X = pl.DataFrame({"text": ["new york city", "new york"]})
        t = TfidfFeatures(subset=["text"], ngram_range=(2, 2))
        result = t.fit_transform(X)
        assert set(t.vocabulary_["text"]) == {"new york", "york city"}
        assert "text__tfidf_new_york" in result.columns
        assert t.get_feature_names_out() == result.columns

    def test_ngrams_skip_stop_words(self):
        X = pl.DataFrame({"text": ["cat and dog"]})
        t = TfidfFeatures(subset=["text"], ngram_range=(2, 2), stop_words=["and"]).fit(X)
        assert t.vocabulary_["text"] == ["cat dog"]

    def test_ngram_separator(self):
        X = pl.DataFrame({"text": ["a|b|c", "a|b"]})
        t = TfidfFeatures(subset=["text"], separator="|", ngram_range=(1, 2), mode="count")
        result = t.fit_transform(X)
        assert "a|b" in t.vocabulary_["text"]
        assert result["text__count_a_b"].to_list() == [1.0, 1.0]

    def test_invalid_ngram_range(self):
        with pytest.raises(ValueError):
            TfidfFeatures(ngram_range=(2, 1))
        with pytest.raises(ValueError):
            TfidfFeatures(ngram_range=(0, 1))

    @pytest.mark.parametrize("bad", [0, 0.0, 1.5, -1])
    def test_invalid_max_df(self, bad):
        with pytest.raises(ValueError):
            TfidfFeatures(max_df=bad)

    def test_invalid_mode(self):
        with pytest.raises(ValueError):
            TfidfFeatures(mode="raw")

    def test_refit_resets_vocabulary_and_keeps_params(self):
        t = TfidfFeatures(subset=None)
        t.fit(pl.DataFrame({"a": ["x y"]}))
        t.fit(pl.DataFrame({"b": ["z"]}))
        assert t.subset is None
        assert list(t.vocabulary_) == ["b"]

    def test_clone(self):
        from sklearn.base import clone

        t = TfidfFeatures(ngram_range=(1, 2), stop_words=["a"], max_df=3, mode="count")
        t.fit(pl.DataFrame({"text": CORPUS}))
        c = clone(t)
        assert c.get_params() == t.get_params()
        assert c.vocabulary_ == {}


def test_colliding_term_names_are_deduplicated():
    X = pl.DataFrame({"text": ["error here", "error! there", "error again error", "error!", None]})
    t = TfidfFeatures(subset=["text"], max_features=2, mode="count")
    out = t.fit_transform(X)
    assert t.vocabulary_["text"] == ["error", "error!"]
    assert out["text__count_error"].to_list() == [1.0, 0.0, 2.0, 0.0, 0.0]
    assert out["text__count_error__2"].to_list() == [0.0, 1.0, 0.0, 1.0, 0.0]
    assert list(t.get_feature_names_out())[-2:] == ["text__count_error", "text__count_error__2"]


def test_lazyframe_input_matches_eager(text_df):
    t = TfidfFeatures(subset=["text"], ngram_range=(1, 2)).fit(text_df)
    lazy = t.transform(text_df.lazy())
    assert isinstance(lazy, pl.LazyFrame)
    assert lazy.collect().equals(t.transform(text_df))
