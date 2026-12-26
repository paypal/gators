# SPDX-License-Identifier: Apache-2.0
"""Infer the learning task from the target."""

from typing import Literal

import polars as pl

Task = Literal["binary", "multiclass", "regression"]

# Integer targets with at most this many distinct values are read as class labels.
_MAX_INTEGER_CLASSES = 20


def infer_task(y: pl.Series) -> Task:
    """Return the task suggested by the dtype and the distinct values of ``y``.

    Two distinct values are a binary task. Labels (String, Categorical, Enum) and integers
    with at most 20 distinct values are a multiclass task. The rest is regression.
    """
    n_unique = y.drop_nulls().n_unique()
    if n_unique == 2:
        return "binary"
    if not y.dtype.is_numeric():
        return "multiclass"
    if y.dtype.is_integer() and n_unique <= _MAX_INTEGER_CLASSES:
        return "multiclass"
    return "regression"
