# SPDX-License-Identifier: Apache-2.0
from typing import Annotated

import numpy as np
from pydantic import Field

from ._table_encoder import _digit_codes, _TableEncoder


class BaseNEncoder(_TableEncoder):
    """Encode categorical values as their digits in base ``base``.

    The categories of a column are numbered from 0 in order of first appearance and
    each base-``base`` digit of the number (least significant first) becomes a column
    ``{col}__base_n_enc_{i}`` with values ``0 .. base - 1``. A column with ``k``
    categories needs ``ceil(log_base(k))`` columns (at least one), so a larger base
    trades fewer columns for more values per column. ``base=2`` gives the codes of
    :class:`~gators.encoders.binary_encoder.BinaryEncoder`.

    Unlike ``category_encoders.BaseNEncoder``, which numbers categories from 1, the
    first category is encoded as all zeros, which is also the default encoding of
    unknown categories (``unknown_value=None`` means 0). Set ``handle_unknown="null"``
    or a negative ``unknown_value`` to keep them apart.

    Parameters
    ----------
    base : int >= 2, default=2
        Base of the encoding.
    subset : list[str], polars selector or None, default=None
        Columns to encode. If None, all string, categorical and enum columns.
    min_count : int | float, default=1
        Minimum count (>= 1) or frequency (< 1) of a category to get its own code;
        rarer categories are handled as unknown.
    drop_columns : bool, default=True
        Whether to drop the original columns after encoding. The encoded columns are
        always new columns (``inplace`` is ignored).
    handle_unknown, unknown_value, handle_missing, missing_value, dtype
        See :class:`~gators.encoders._base_encoder._BaseEncoder`. A null is a category
        only under ``handle_missing="category"``.

    Examples
    --------
    >>> import polars as pl
    >>> from gators.encoders import BaseNEncoder
    >>> X = pl.DataFrame({"A": ["a", "b", "c", "d", "e"]})
    >>> enc = BaseNEncoder(base=3).fit(X)
    >>> enc.transform(X).rows()
    [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (0.0, 1.0), (1.0, 1.0)]
    >>> enc.inverse_transform(enc.transform(X))["A"].to_list()
    ['a', 'b', 'c', 'd', 'e']
    """

    base: Annotated[int, Field(ge=2)] = 2

    def _codes(self, n_levels: int) -> np.ndarray:
        return _digit_codes(n_levels, self.base)

    def _suffix(self) -> str:
        return "base_n_enc"

    @property
    def n_digits_(self) -> dict[str, int]:
        """Number of digit columns of each encoded column."""
        self.check_is_fitted()
        return {col: len(names) for col, names in self._column_mapping.items()}
