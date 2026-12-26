# SPDX-License-Identifier: Apache-2.0
"""TF-IDF feature generator for string columns."""

from __future__ import annotations

import math
import re
from typing import Annotated, Literal

import polars as pl
from pydantic import Field, PositiveInt, PrivateAttr, field_validator

from ..transformer._base_transformer import ColumnSelection, _BaseTransformer, _schema
from ._utils import DOC, TERM, exploded_ngrams, unique_names

_MODE_SUFFIX = {"tfidf": "tfidf", "tf": "tf", "count": "count", "binary": "binary"}


class TfidfFeatures(_BaseTransformer):
    """Compute TF-IDF (or term-count) features for string columns.

    For each column in ``subset`` and each term in the learned vocabulary,
    a new column ``'{col}__{mode}_{term}'`` is appended. With the default
    ``mode='tfidf'`` its values equal:

    .. math::

        \\text{TF-IDF}(t, d) = \\frac{\\text{count}(t, d)}{|d|} \\times
        \\left(\\ln\\frac{1 + N}{1 + \\text{df}(t)} + 1\\right)

    where :math:`|d|` is the number of terms in document *d*, *N* is the
    total number of training documents, and df(t) is the document frequency
    of term *t*.

    Algorithm (fit)
    ---------------
    1. Tokenise each non-null document by splitting on ``separator``.
    2. Optionally lower-case tokens (``lowercase=True``) and drop stop words.
    3. Build the word n-grams of every length in ``ngram_range`` (n-gram
       tokens are joined with ``separator``); these are the *terms*.
    4. Count the document frequency (df) for each unique term.
    5. Discard terms that appear in fewer than ``min_df`` or more than
       ``max_df`` documents.
    6. Select the top ``max_features`` terms by df (ties broken by term).
    7. Store the IDF weight for each selected term.

    Algorithm (transform)
    ---------------------
    For every selected term, count its occurrences in each document. Then,
    depending on ``mode``, output the raw count, a 0/1 presence flag, the count
    divided by the document length (TF) or TF multiplied by the stored IDF.
    Documents that are ``null`` or empty produce ``0.0`` for all terms.

    Parameters
    ----------
    subset : list[str], polars selector or None, default=None
        String columns to vectorise.  When ``None``, all ``String`` columns
        are selected automatically during ``fit``.
    max_features : PositiveInt, default=100
        Maximum number of terms (features) per column.
    separator : str, default=' '
        Token delimiter used to split text into tokens.
    min_df : PositiveInt, default=1
        Minimum number of documents a term must appear in to be retained.
    lowercase : bool, default=True
        Lower-case text before tokenisation.
    ngram_range : tuple[int, int], default=(1, 1)
        Lower and upper bound of the word n-gram lengths to extract, as in
        ``sklearn.feature_extraction.text.TfidfVectorizer``. ``(1, 2)`` uses
        unigrams and bigrams.
    stop_words : 'english', list[str] or None, default=None
        Tokens removed before n-grams are built. ``'english'`` uses
        scikit-learn's built-in English stop-word list. Stop words are matched
        after lower-casing.
    max_df : int or float, default=1.0
        Discard terms with a document frequency above this threshold. A float
        in ``(0, 1]`` is a proportion of the training documents; an int is an
        absolute number of documents.
    mode : {'tfidf', 'tf', 'count', 'binary'}, default='tfidf'
        Output values: ``'tfidf'`` is TF × IDF, ``'tf'`` the length-normalised
        term frequency, ``'count'`` the raw term count (as in
        ``CountVectorizer``) and ``'binary'`` a 0/1 presence flag. The mode
        also sets the column-name infix (``'{col}__count_{term}'``, ...).
    drop_columns : bool, default=False
        Drop the original string columns after appending the features.

    Attributes
    ----------
    vocabulary_ : dict[str, list[str]]
        Mapping of column name to its ordered vocabulary list
        (set after ``fit``).
    idf_ : dict[str, dict[str, float]]
        Mapping of column name to ``{term: idf_weight}``
        (set after ``fit``).

    Examples
    --------
    >>> import polars as pl
    >>> from gators.feature_generation_str import TfidfFeatures

    >>> X = pl.DataFrame({
    ...     "text": [
    ...         "the cat sat on the mat",
    ...         "the dog sat on the log",
    ...         "the cat and the dog",
    ...     ]
    ... })
    >>> transformer = TfidfFeatures(subset=["text"], max_features=5)
    >>> result = transformer.fit_transform(X)
    >>> [c for c in result.columns if c.startswith("text__tfidf_")]
    ['text__tfidf_the', 'text__tfidf_cat', 'text__tfidf_dog', 'text__tfidf_on', 'text__tfidf_sat']

    Unigram and bigram counts without English stop words:

    >>> transformer = TfidfFeatures(
    ...     subset=["text"], ngram_range=(1, 2), stop_words="english", mode="count"
    ... )
    >>> result = transformer.fit_transform(X)
    >>> transformer.vocabulary_["text"][:3]
    ['cat', 'dog', 'sat']
    """

    subset: ColumnSelection | None = None
    max_features: PositiveInt = 100
    separator: str = " "
    min_df: PositiveInt = 1
    lowercase: bool = True
    ngram_range: tuple[PositiveInt, PositiveInt] = (1, 1)
    stop_words: Literal["english"] | list[str] | None = None
    max_df: PositiveInt | Annotated[float, Field(gt=0.0, le=1.0)] = 1.0
    mode: Literal["tfidf", "tf", "count", "binary"] = "tfidf"
    drop_columns: bool = False

    _vocabulary: dict[str, list[str]] = PrivateAttr(default_factory=dict)
    _idf: dict[str, dict[str, float]] = PrivateAttr(default_factory=dict)
    _column_mapping: dict[str, list[str]] = PrivateAttr(default_factory=dict)

    @field_validator("ngram_range")
    @classmethod
    def _check_ngram_range(cls, value: tuple[int, int]) -> tuple[int, int]:
        if value[0] > value[1]:
            raise ValueError(f"ngram_range must satisfy min_n <= max_n, got {value}.")
        return value

    @property
    def vocabulary_(self) -> dict[str, list[str]]:
        """Learned vocabulary per column."""
        return self._vocabulary

    @property
    def idf_(self) -> dict[str, dict[str, float]]:
        """IDF weights per column and term."""
        return self._idf

    def _stop_word_list(self) -> list[str]:
        """Return the stop words to remove, resolving ``'english'``."""
        if self.stop_words is None:
            return []
        if self.stop_words == "english":
            from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

            return sorted(ENGLISH_STOP_WORDS)
        return list(self.stop_words)

    def _feature_name(self, col: str, term: str) -> str:
        """Return the output column name for ``term`` of ``col``."""
        safe = re.sub(r"\W+", "_", term).strip("_")
        return f"{col}__{_MODE_SUFFIX[self.mode]}_{safe}"

    def _keep(self, token: pl.Expr) -> pl.Expr:
        """Return the filter keeping non-empty, non-stop-word tokens."""
        keep = token.str.len_chars() > 0
        stop_words = self._stop_word_list()
        if stop_words:
            keep = keep & ~token.is_in(stop_words)
        return keep

    def _tokens(self, col: str) -> tuple[pl.Expr, pl.Expr]:
        """Return the per-document token list and the filter keeping usable tokens."""
        source = pl.col(col).str.to_lowercase() if self.lowercase else pl.col(col)
        return source.str.split(self.separator), self._keep(pl.col(TERM))

    def _kept_tokens(self, col: str) -> pl.Expr:
        """Return the number of usable tokens in each document (0 for null)."""
        tokens, _ = self._tokens(col)
        kept = tokens.list.eval(pl.element().filter(self._keep(pl.element())))
        return kept.list.len().fill_null(0).cast(pl.Int64)

    def _terms(self, X: pl.DataFrame | pl.LazyFrame, col: str) -> pl.LazyFrame:
        """Return one ``(DOC, TERM)`` row per n-gram occurrence in ``col``."""
        tokens, keep = self._tokens(col)
        sizes = range(self.ngram_range[0], self.ngram_range[1] + 1)
        return exploded_ngrams(X, tokens, sizes, self.separator, keep)

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> TfidfFeatures:
        """Learn the vocabulary and IDF weights from *X*.

        Parameters
        ----------
        X : pl.DataFrame
            Training DataFrame.
        y : pl.Series or None, default=None
            Ignored; present for sklearn compatibility.

        Returns
        -------
        TfidfFeatures
            The fitted transformer instance.
        """
        if self._subset is None:
            self._subset = [
                col for col, dt in zip(X.columns, X.dtypes, strict=False) if dt == pl.String
            ]

        n_docs = (
            X.lazy().select(pl.col(self._subset).count()).collect().row(0) if self._subset else ()
        )
        queries = []
        for col, n in zip(self._subset, n_docs, strict=True):
            max_doc_count = self.max_df if isinstance(self.max_df, int) else self.max_df * n
            queries.append(
                self._terms(X, col)
                .unique()  # unique (doc, term) pairs -> document frequency
                .group_by(TERM)
                .len(name="df")
                .filter((pl.col("df") >= self.min_df) & (pl.col("df") <= max_doc_count))
                .sort(["df", TERM], descending=[True, False])
                .head(self.max_features)
            )
        self._vocabulary, self._idf = {}, {}
        for col, n, frame in zip(self._subset, n_docs, pl.collect_all(queries), strict=True):
            vocabulary = frame[TERM].to_list()
            self._vocabulary[col] = vocabulary
            self._idf[col] = {
                term: math.log((1 + n) / (1 + df)) + 1.0
                for term, df in zip(vocabulary, frame["df"].to_list(), strict=True)
            }

        self._column_mapping = {
            col: unique_names([self._feature_name(col, term) for term in vocab])
            for col, vocab in self._vocabulary.items()
        }
        self._output_dtypes = {
            new: pl.Float64 for names in self._column_mapping.values() for new in names
        }
        return self

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Append the term features to *X*.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame.

        Returns
        -------
        pl.DataFrame
            DataFrame with the feature columns appended.
        """
        if self._subset is None:
            return X  # pragma: no cover

        result = X.lazy().with_row_index(DOC)
        min_n, max_n = self.ngram_range
        exprs, temp = [], []
        for col, vocabulary in self._vocabulary.items():
            if not vocabulary:
                continue
            # The in-vocabulary terms of each document, as one list per row.
            matched = f"__terms_{col}__"
            temp.append(matched)
            terms = (
                self._terms(X, col)
                .filter(pl.col(TERM).is_in(vocabulary))
                .group_by(DOC)
                .agg(pl.col(TERM).alias(matched))
            )
            result = result.join(terms, on=DOC, how="left", maintain_order="left")
            if self.mode in ("tf", "tfidf"):
                # |d| = number of n-grams in the document = sum_n max(T - n + 1, 0),
                # materialised once so the per-term expressions do not recompute it.
                n_kept = self._kept_tokens(col)
                length = f"__length_{col}__"
                temp.append(length)
                result = result.with_columns(
                    pl.sum_horizontal(
                        (n_kept - (n - 1)).clip(lower_bound=0) for n in range(min_n, max_n + 1)
                    )
                    .cast(pl.Float64)
                    .alias(length)
                )
                total = pl.col(length)
            for term, name in zip(vocabulary, self._column_mapping[col], strict=True):
                count = pl.col(matched).list.count_matches(term).fill_null(0).cast(pl.Float64)
                if self.mode == "count":
                    value = count
                elif self.mode == "binary":
                    value = (count > 0).cast(pl.Float64)
                else:
                    weight = self._idf[col][term] if self.mode == "tfidf" else 1.0
                    value = pl.when(total > 0).then(count / total * weight).otherwise(0.0)
                exprs.append(value.alias(name))
        drop = [DOC, *temp]
        if self.drop_columns:
            drop += [c for c in self._subset if c in _schema(X)]
        result = result.with_columns(exprs).drop(drop)
        return result.collect() if isinstance(X, pl.DataFrame) else result
