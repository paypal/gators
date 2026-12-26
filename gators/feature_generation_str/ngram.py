# SPDX-License-Identifier: Apache-2.0
import polars as pl
from pydantic import PrivateAttr, field_validator

from ..transformer._base_transformer import ColumnSelection, _BaseTransformer
from ._utils import TERM, apply_lazily, exploded_ngrams, unique_names


def _safe_ngram_name(ngram: str) -> str:
    """Sanitize an n-gram string into a safe column-name suffix."""
    safe_ngram = (
        ngram.replace(" ", "_")
        .replace(".", "dot")
        .replace(",", "comma")
        .replace("!", "excl")
        .replace("?", "ques")
        .replace("#", "hash")
        .replace("@", "at")
        .replace("-", "_")
        .replace("/", "_")
        .replace("\\", "_")
        .replace("'", "")
        .replace('"', "")
        .replace("(", "")
        .replace(")", "")
        .replace("[", "")
        .replace("]", "")
        .replace("{", "")
        .replace("}", "")
        .replace("|", "")
        .replace("&", "and")
        .replace("+", "plus")
        .replace("=", "eq")
        .replace("<", "lt")
        .replace(">", "gt")
        .replace(":", "")
        .replace(";", "")
    )
    if len(safe_ngram) > 20:
        safe_ngram = safe_ngram[:20]
    return safe_ngram


class NGram(_BaseTransformer):
    """
    Extracts character or word n-grams from string columns.

    Creates count features for the most common n-grams, useful for tree-based
    models to capture local text patterns and sequences.

    Parameters
    ----------
    subset : list[str], polars selector or None, default=None
        List of string columns to extract n-grams from. If None, all string columns
        will be used.
    n : int, default=2
        Size of n-grams to extract (e.g., 2 for bigrams, 3 for trigrams).
    ngram_type : str, default="char"
        Type of n-grams to extract:

        - "char": Character-level n-grams (e.g., "ab", "bc" from "abc")
        - "word": Word-level n-grams (e.g., "hello world" as bigram)
    max_features : int, default=10
        Maximum number of most common n-grams to extract per column.
        Top-k n-grams are selected during fit() based on frequency.
    min_count : int, default=1
        Minimum number of occurrences for an n-gram to be included.
    drop_columns : bool, default=False
        Whether to drop the original string columns after feature extraction.
    ngram_range : tuple[int, int] or None, default=None
        Lower and upper bound of the n-gram sizes to extract. When set, it
        overrides ``n`` and the top ``max_features`` n-grams are chosen across
        all sizes in the range. ``None`` uses the single size ``n``.

    Attributes
    ----------
    top_ngrams_ : dict[str, list[str]]
        Selected n-grams per column (set after ``fit``).

    Examples
    --------
    >>> from gators.feature_generation_str import NGram
    >>> import polars as pl

    >>> X =pl.DataFrame({
    ...     'text': ['hello world', 'hello there', 'world peace', None],
    ...     'desc': ['test data', 'test case', 'data case', '']
    ... })

    **Example 1: Character bigrams**

    >>> transformer = NGram(
    ...     subset=['text'],
    ...     n=2,
    ...     ngram_type='char',
    ...     max_features=5
    ... )
    >>> result = transformer.fit_transform(X)
    >>> print(result.columns)
    ['text', 'desc', 'text__ng_he', 'text__ng_el', 'text__ng_ld', 'text__ng_ll', 'text__ng_lo']

    **Example 2: Word bigrams**

    >>> transformer = NGram(
    ...     subset=['text'],
    ...     n=2,
    ...     ngram_type='word',
    ...     max_features=3
    ... )
    >>> result = transformer.fit_transform(X)
    >>> result.columns[2:]
    ['text__ng_hello_there', 'text__ng_hello_world', 'text__ng_world_peace']

    **Example 3: Character trigrams with min_count**

    Only trigrams appearing at least twice are kept:

    >>> transformer = NGram(
    ...     subset=['desc'],
    ...     n=3,
    ...     ngram_type='char',
    ...     max_features=5,
    ...     min_count=2
    ... )
    >>> result = transformer.fit_transform(X)
    >>> result.columns[2:]
    ['desc__ng__ca', 'desc__ng_ase', 'desc__ng_ata', 'desc__ng_cas', 'desc__ng_dat']

    **Example 4: Multiple columns with drop**

    >>> transformer = NGram(
    ...     subset=['text', 'desc'],
    ...     n=2,
    ...     ngram_type='char',
    ...     max_features=10,
    ...     drop_columns=True
    ... )
    >>> result = transformer.fit_transform(X)

    **Example 5: Word unigrams and bigrams together**

    >>> transformer = NGram(subset=['text'], ngram_type='word', ngram_range=(1, 2))
    >>> result = transformer.fit_transform(X)
    """

    subset: ColumnSelection | None = None
    n: int = 2
    ngram_type: str = "char"
    max_features: int = 10
    min_count: int = 1
    drop_columns: bool = False
    ngram_range: tuple[int, int] | None = None

    # Fitted attributes (not part of initialization)
    _top_ngrams: dict[str, list[str]] = PrivateAttr(default_factory=dict)
    _column_mapping: dict[str, list[str]] = PrivateAttr(default_factory=dict)

    @property
    def top_ngrams_(self) -> dict[str, list[str]]:
        """Selected n-grams per column."""
        return self._top_ngrams

    @field_validator("n")
    def check_n(cls, n):
        if n < 1:
            raise ValueError("n must be at least 1")
        if n > 10:
            raise ValueError("n should not exceed 10 for practical purposes")
        return n

    @field_validator("ngram_range")
    @classmethod
    def check_ngram_range(cls, ngram_range: tuple[int, int] | None) -> tuple[int, int] | None:
        if ngram_range is not None and not 1 <= ngram_range[0] <= ngram_range[1] <= 10:
            raise ValueError("ngram_range must satisfy 1 <= min_n <= max_n <= 10")
        return ngram_range

    @field_validator("ngram_type")
    def check_ngram_type(cls, ngram_type):
        if ngram_type not in ["char", "word"]:
            raise ValueError("ngram_type must be 'char' or 'word'")
        return ngram_type

    @field_validator("max_features")
    def check_max_features(cls, max_features):
        if max_features < 1:
            raise ValueError("max_features must be at least 1")
        return max_features

    @field_validator("min_count")
    def check_min_count(cls, min_count):
        if min_count < 1:
            raise ValueError("min_count must be at least 1")
        return min_count

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> "NGram":
        """Fit the transformer by identifying top-k n-grams for each column.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame.
        y : pl.Series, default=None
            Target variable. Not used, present here for compatibility.

        Returns
        -------
        NGram
            Fitted transformer instance.
        """
        if not self._subset:
            self._subset = [
                col for col, dtype in X.schema.items() if dtype == pl.String or dtype == pl.Utf8
            ]

        sizes = (
            range(self.ngram_range[0], self.ngram_range[1] + 1) if self.ngram_range else [self.n]
        )
        if self.ngram_type == "char":
            separator = ""

            def tokens(col: str) -> pl.Expr:
                return pl.col(col).fill_null("").str.split("")  # every character

        else:
            separator = " "

            def tokens(col: str) -> pl.Expr:
                # Runs of non-whitespace, with the same whitespace set as Python's str.split().
                return pl.col(col).fill_null("").str.extract_all(r"[^\s\x1c-\x1f]+")

        queries = [
            exploded_ngrams(X, tokens(col), sizes, separator)
            .group_by(TERM)
            .len(name="count")
            .filter(pl.col("count") >= self.min_count)
            # count desc, then n-gram asc, for a deterministic top-k
            .sort(["count", TERM], descending=[True, False])
            .head(self.max_features)
            for col in self._subset
        ]
        self._top_ngrams = {
            col: frame[TERM].to_list()
            for col, frame in zip(self._subset, pl.collect_all(queries), strict=True)
        }

        self._column_mapping = {
            col: unique_names([f"{col}__ng_{_safe_ngram_name(ngram)}" for ngram in ngrams])
            for col, ngrams in self._top_ngrams.items()
            if ngrams
        }
        self._output_dtypes = {
            new: pl.Float64 for names in self._column_mapping.values() for new in names
        }
        return self

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Transform the input DataFrame by creating n-gram count features.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame to transform.

        Returns
        -------
        pl.DataFrame
            Transformed DataFrame with n-gram count features.
        """
        if self._subset is None:
            return X  # pragma: no cover

        new_columns = []
        for col, names in self._column_mapping.items():
            ngrams = self._top_ngrams[col]
            # One Aho-Corasick pass finds every (overlapping) occurrence of every n-gram.
            matches = pl.col(col).fill_null("").str.extract_many(ngrams, overlapping=True)
            new_columns += [
                matches.list.count_matches(ngram).cast(pl.Float64).alias(name)
                for ngram, name in zip(ngrams, names, strict=True)
            ]
        drop = self._subset if self.drop_columns else []
        return apply_lazily(X, new_columns, drop)
