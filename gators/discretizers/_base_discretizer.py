# SPDX-License-Identifier: Apache-2.0
from abc import ABCMeta

import polars as pl
from pydantic import PositiveInt, PrivateAttr

from ..transformer._base_transformer import ColumnSelection, _BaseTransformer

__all__ = ["_BaseDiscretizer", "generate_labels", "deduplicate_bins"]


def generate_labels(bins: dict[str, list[float]], rounding=3) -> dict[str, list[str]]:
    """
    Generate labels for equal-length discretizer bins.

    Parameters
    ----------
    bins : dict[str, list[float]]
        Dictionary where keys are column names and values are lists of bin edges.
    rounding : int, optional
        Number of decimal places to round the bin edges for the labels. Default is 3.

    Returns
    -------
    dict[str, list[str]]
        Dictionary where keys are column names and values are lists of string labels
        for the bins.

    Examples
    --------
    >>> from math import inf
    >>> from gators.discretizers._base_discretizer import generate_labels
    >>> bins = {
    ...     'A': [-inf, 0.5, 1.0, inf],
    ...     'B': [-inf, 10, 20, inf]
    ... }
    >>> generate_labels(bins, rounding=1)
    {'A': ['(-inf,0.5]', '(0.5,1.0]', '(1.0,inf)'], 'B': ['(-inf,10]', '(10,20]', '(20,inf)']}
    """
    labels = {}
    for col, arr in bins.items():
        # Handle empty bins (constant features)
        if len(arr) == 0:
            labels[col] = ["constant"]
            continue

        if arr[0] != float("-inf"):
            arr = [float("-inf")] + arr
        if arr[-1] != float("inf"):
            arr = arr + [float("inf")]

        labels[col] = [
            f"({round(a, rounding)},{round(b, rounding)}]"
            for a, b in zip(arr[:-1], arr[1:], strict=False)
        ]
        if labels[col][-1].endswith("inf]"):
            labels[col][-1] = labels[col][-1].replace("]", ")")
    return labels


def deduplicate_bins(bins: dict[str, list[float]], rounding: int) -> dict[str, list[float]]:
    """Remove consecutive break points that are indistinguishable at the given rounding precision.

    Parameters
    ----------
    bins : dict[str, list[float]]
        Dictionary where keys are column names and values are lists of bin edges.
    rounding : int
        Number of decimal places used to compare bin edges.

    Returns
    -------
    dict[str, list[float]]
        Dictionary with deduplicated bin edges per column.
    """
    result = {}
    for col, breaks in bins.items():
        if len(breaks) <= 1:
            result[col] = breaks
            continue
        cleaned = [breaks[0]]
        for b in breaks[1:]:
            if round(b, rounding) != round(cleaned[-1], rounding):
                cleaned.append(b)
        result[col] = cleaned
    return result


def _bin_values(breaks: list[float], low: float | None, high: float | None) -> list[float | None]:
    """Return the representative value of each bin defined by ``breaks``.

    Parameters
    ----------
    breaks : list[float]
        Inner bin edges, as passed to ``polars.Expr.cut``.
    low, high : float or None
        Minimum and maximum of the column seen by ``fit`` (None if all null).

    Returns
    -------
    list[float or None]
        One value per bin: the midpoint of its edges clipped to ``[low, high]``. A bin
        lying outside that range uses its finite edge, or the midpoint of both edges.
        With no breaks (a constant column) the single bin maps to the fitted midpoint.
    """
    if not breaks:
        return [None if low is None or high is None else (low + high) / 2]
    inf = float("inf")
    edges = [-inf, *breaks, inf]
    values: list[float | None] = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=False):
        c_lo = lo if low is None else max(lo, low)
        c_hi = hi if high is None else min(hi, high)
        if c_lo <= c_hi and -inf < c_lo and c_hi < inf:
            values.append((c_lo + c_hi) / 2)
        elif lo == -inf:
            values.append(hi)
        elif hi == inf:
            values.append(lo)
        else:
            values.append((lo + hi) / 2)
    return values


# Up to this many breaks, a tree of comparisons beats a binary search.
_MAX_BREAKS_FOR_COMPARISONS = 24
# From this many rows, ``transform`` runs on the streaming engine, which processes each
# column in cache-sized chunks on all cores; below it, its start-up cost dominates.
_STREAMING_MIN_ROWS = 200_000


def _comparison_tree(x: pl.Expr, breaks: list[float], lo: int, hi: int) -> pl.Expr:
    """Return the UInt8 index, among bins ``lo`` to ``hi``, of the bin holding ``x``.

    Each level halves the candidate bins with one comparison, so a value meets about
    ``log2(len(breaks) + 1)`` comparisons and every leaf is a literal.
    """
    if lo == hi:
        return pl.lit(lo, dtype=pl.UInt8)
    mid = (lo + hi) // 2
    return (
        pl.when(x > breaks[mid])
        .then(_comparison_tree(x, breaks, mid + 1, hi))
        .otherwise(_comparison_tree(x, breaks, lo, mid))
    )


def _bin_index_expr(
    expr: pl.Expr, breaks: list[float], nans: bool = True, nulls: bool = True
) -> pl.Expr:
    """Return the index of the right-closed bin ``(b[i-1], b[i]]`` holding each value.

    Matches ``polars.Expr.cut(breaks)``: bin 0 is ``(-inf, b[0]]`` and the last bin is
    ``(b[-1], inf)``. Nulls and NaNs map to null. The index is UInt8 up to
    ``_MAX_BREAKS_FOR_COMPARISONS`` breaks, found by a tree of comparisons, and UInt32
    above, found by a binary search. Both are several times faster than ``cut``
    followed by a categorical cast, and they do not build a categorical.

    Parameters
    ----------
    expr : pl.Expr
        Numeric expression to discretize.
    breaks : list[float]
        Sorted inner bin edges.
    nans : bool, default=True
        Whether ``expr`` can hold NaN.
    nulls : bool, default=True
        Whether ``expr`` can hold nulls. Without NaN or nulls, no check is needed.

    Returns
    -------
    pl.Expr
        Bin index expression.
    """
    x = expr.cast(pl.Float64)
    if len(breaks) <= _MAX_BREAKS_FOR_COMPARISONS:
        idx = _comparison_tree(x, breaks, 0, len(breaks))
    else:
        idx = pl.lit(pl.Series(breaks, dtype=pl.Float64)).search_sorted(x, side="left")
    if not nans:
        # A null fails every comparison, so it would reach leaf 0: keep it null.
        # Without breaks the index is a literal: the check gives it one value per row.
        return pl.when(expr.is_not_null()).then(idx) if nulls or not breaks else idx
    # is_not_nan is null for nulls and false for NaNs: both fall through to null.
    return pl.when(x.is_not_nan()).then(idx)


class _BaseDiscretizer(_BaseTransformer, metaclass=ABCMeta):
    """
    Base class for discretizers.

    Parameters
    ----------
    subset : list[str], polars selector or None, default=None
        List of column names to discretize. If None, all numeric columns are used.
    num_bins : PositiveInt, default=5
        Number of bins to divide each numeric column into.
    rounding : PositiveInt, default=3
        Decimal places to round bin edges for labels.
    drop_columns : bool, default=True
        If True, drops original columns after discretizing.

    Examples
    --------
    This base class is abstract. See the concrete discretizers for examples:
    ``CustomDiscretizer``, ``EqualLengthDiscretizer``, ``EqualSizeDiscretizer``,
    ``GeometricDiscretizer``, ``KMeansDiscretizer``, ``QuantileDiscretizer`` and
    ``TreeBasedDiscretizer``.
    """

    subset: ColumnSelection | None = None
    num_bins: PositiveInt = 5
    rounding: PositiveInt = 3
    as_numerics: bool = False
    drop_columns: bool = True
    inplace: bool = True
    _bins: dict[str, list[float]] = PrivateAttr(default_factory=dict)
    _labels: dict[str, list[str]] = PrivateAttr(default_factory=dict)
    _column_mapping: dict[str, list[str]] = PrivateAttr(default_factory=dict)
    # Value each bin maps back to in inverse_transform, per column, in bin order.
    _bin_values: dict[str, list[float | None]] = PrivateAttr(default_factory=dict)

    def _finalize_fit(self, X: pl.DataFrame, ranges: tuple | None = None) -> None:
        """Finish ``fit``: record each bin's representative value and the output dtypes.

        A bin's representative value is the midpoint of its edges after clipping them to
        the column's fitted range, so the open-ended outer bins map to the midpoint
        between their finite edge and the fitted minimum or maximum. ``inverse_transform``
        returns it for that bin. ``ranges`` holds the Float64 minimum of each subset
        column then its maximum, when ``fit`` has computed them already.
        """
        subset = list(self._subset or [])
        if ranges is None and subset:
            ranges = X.select(
                [pl.col(c).cast(pl.Float64).min().alias(f"{i}_min") for i, c in enumerate(subset)]
                + [pl.col(c).cast(pl.Float64).max().alias(f"{i}_max") for i, c in enumerate(subset)]
            ).row(0)
        ranges = ranges or ()
        n = len(subset)
        self._bin_values = {
            col: _bin_values(self._bins.get(col, []), ranges[i], ranges[n + i])
            for i, col in enumerate(subset)
        }
        self._set_output_dtypes()

    def inverse_transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Map each bin back to a representative value of the original column.

        Each bin becomes the midpoint of its edges clipped to the range seen by ``fit``,
        so values are approximate, as with ``sklearn.preprocessing.KBinsDiscretizer``.
        The result is written to the original column name as Float64: in place when
        ``inplace=True``; otherwise the generated column is replaced by the original
        column when ``drop_columns=True``, or simply dropped when the original column
        was kept. Nulls and labels the discretizer does not produce become null.

        Parameters
        ----------
        X : pl.DataFrame
            Output of ``transform``.

        Returns
        -------
        pl.DataFrame
            Frame with the discretized columns mapped back to numeric values.

        Examples
        --------
        >>> import polars as pl
        >>> from gators.discretizers import CustomDiscretizer
        >>> X = pl.DataFrame({"A": [0.0, 4.0, 10.0]})
        >>> disc = CustomDiscretizer(bins={"A": [2.0, 6.0]}).fit(X)
        >>> disc.inverse_transform(disc.transform(X))["A"].to_list()
        [1.0, 4.0, 8.0]
        """
        if not self._subset:
            return X
        if self.inplace:
            sources = {col: col for col in self._subset}
        else:
            sources = {col: new for col, [new] in self._column_mapping.items()}
            if not self.drop_columns:
                return X.drop([new for new in sources.values() if new in X.columns])

        exprs = []
        for col, src in sources.items():
            values = self._bin_values.get(col, [])
            keys: list
            if self.as_numerics:
                keys = [float(i) for i in range(len(values))]
                source = pl.col(src).cast(pl.Float64)
            else:
                keys = list(self._labels[col])
                source = pl.col(src).cast(pl.String)
            exprs.append(
                source.replace_strict(keys, values, default=None, return_dtype=pl.Float64).alias(
                    col
                )
            )
        X = X.with_columns(exprs)
        if not self.inplace:
            X = X.drop([src for src in sources.values() if src in X.columns])
            if set(self._input_columns) <= set(X.columns):
                fitted = set(self._input_columns)
                X = X.select(self._input_columns + [c for c in X.columns if c not in fitted])
        return X

    def _set_output_dtypes(self) -> None:
        """Declare output dtypes for the discretized columns (called at the end of fit()).

        as_numerics=True -> Float64 (bin index); as_numerics=False -> String (bin label).
        """
        out_dtype = pl.Float64 if self.as_numerics else pl.String
        targeted = (
            self._subset
            if self.inplace
            else [name for names in self._column_mapping.values() for name in names]
        )
        assert targeted is not None
        self._output_dtypes = dict.fromkeys(targeted, out_dtype)

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Transform the input DataFrame by extracting specified components.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame to transform.

        Returns
        -------
        pl.DataFrame
            Transformed DataFrame.
        """
        if self._subset is None:
            return X  # pragma: no cover

        if self.inplace:
            names = dict(zip(self._subset, self._subset, strict=True))
        else:
            names = {col: new for col, [new] in self._column_mapping.items()}
        # A DataFrame column knows its null count; a LazyFrame column may hold nulls.
        frame = isinstance(X, pl.DataFrame)
        binned: list[pl.Expr] | list[pl.Series] = [
            self._bin_expr(col, not frame or X[col].null_count() > 0).alias(new)
            for col, new in names.items()
        ]
        if (
            frame
            and X.height >= _STREAMING_MIN_ROWS
            and all(len(self._bins[col]) <= _MAX_BREAKS_FOR_COMPARISONS for col in names)
        ):
            # Only the binned columns go through the streaming engine, so the other
            # columns of X are not copied. A binary search is slow there: skip it.
            binned = X.lazy().select(binned).collect(engine="streaming").get_columns()
        X = X.with_columns(binned)
        if not self.inplace and self.drop_columns:
            return X.drop(self._subset)
        return X

    def _bin_expr(self, col: str, nulls: bool = True) -> pl.Expr:
        """Expression mapping ``col`` to its bin: the Float64 index or the String label.

        ``nulls`` says whether ``col`` can hold nulls.
        """
        # Only a float column can hold NaN: transform checks the fitted dtypes.
        dtype = self._input_dtypes.get(col)
        nans = dtype is None or dtype.is_float()
        idx = _bin_index_expr(pl.col(col), self._bins[col], nans, nulls)
        if self.as_numerics:
            return idx.cast(pl.Float64)
        return pl.lit(pl.Series(self._labels[col], dtype=pl.String)).gather(idx)
