# SPDX-License-Identifier: Apache-2.0
"""Shared helpers for the string feature generators."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TypeVar, cast

import polars as pl

FrameT = TypeVar("FrameT", pl.DataFrame, pl.LazyFrame)

DOC = "__doc__"
"""Name of the row-index column in the frames :func:`exploded_ngrams` returns."""

TERM = "__term__"
"""Name of the n-gram column in the frames :func:`exploded_ngrams` returns."""


def apply_lazily(
    X: FrameT,
    exprs: Sequence[pl.Expr],
    drop: Iterable[str] = (),
) -> FrameT:
    """Add ``exprs`` to ``X`` (then drop ``drop``) through the lazy engine.

    Eager ``with_columns`` evaluates each expression on its own, single-threaded per
    expression. The lazy engine shares common sub-expressions (a regex count or a split
    used by several features runs once) and runs each expression over row chunks in
    parallel. The result has the type of ``X``.
    """
    out = X.lazy().with_columns(exprs)
    drop = list(drop)
    if drop:
        out = out.drop(drop)
    return cast(FrameT, out.collect() if isinstance(X, pl.DataFrame) else out)


def unique_names(names: Sequence[str]) -> list[str]:
    """Return ``names`` with repeats made unique by a ``__2``, ``__3``, ... suffix.

    Sanitised feature names can collide (``'error'`` and ``'error!'`` both give
    ``'error'``); the first keeps its name so collision-free outputs are unchanged.
    """
    originals = set(names)
    used: set[str] = set()
    out = []
    for name in names:
        new, k = name, 1
        # A suffixed name must not clash with a name already used or with any original.
        while new in used or (new != name and new in originals):
            k += 1
            new = f"{name}__{k}"
        used.add(new)
        out.append(new)
    return out


def exploded_ngrams(
    X: pl.DataFrame | pl.LazyFrame,
    tokens: pl.Expr,
    sizes: Iterable[int],
    separator: str,
    keep: pl.Expr | None = None,
) -> pl.LazyFrame:
    """Return every n-gram of every document as rows of (``DOC``, ``TERM``).

    ``tokens`` gives each row's list of tokens (characters or words). The tokens are
    exploded once into one long column; the n-grams of size ``n`` are then the
    ``separator``-joined runs of ``n`` consecutive tokens, kept only where the run does
    not cross into the next document. This replaces a per-row Python loop or a
    ``list.eval`` per size with a few vectorised passes. ``keep`` filters the tokens
    (an expression on ``TERM``) before the n-grams are built.
    """
    base = X.lazy().select(tokens.alias(TERM)).with_row_index(DOC).explode(TERM).drop_nulls(TERM)
    if keep is not None:
        base = base.filter(keep)
    frames = []
    for n in sizes:
        if n == 1:
            frames.append(base)
            continue
        gram = pl.concat_str([pl.col(TERM).shift(-k) for k in range(n)], separator=separator)
        frames.append(
            base.select(
                pl.col(DOC),
                pl.when(pl.col(DOC).shift(-(n - 1)) == pl.col(DOC)).then(gram).alias(TERM),
            ).drop_nulls(TERM)
        )
    return pl.concat(frames) if len(frames) > 1 else frames[0]
