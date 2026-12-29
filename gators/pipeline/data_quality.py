# SPDX-License-Identifier: Apache-2.0
"""Compare the values of a serving frame with those seen in ``fit``."""

import warnings
from typing import Any, ClassVar, Literal

import polars as pl
from pydantic import Field, PrivateAttr

from ..exceptions import DataQualityError, DataQualityWarning
from ..transformer._base_transformer import ColumnSelection, _BaseTransformer

_REPORT_SCHEMA: dict[str, Any] = {
    "column": pl.String,
    "check": pl.String,
    "rate": pl.Float64,
    "limit": pl.Float64,
    "passed": pl.Boolean,
}


def _is_category(dtype: Any) -> bool:
    return dtype in (pl.String, pl.Categorical) or isinstance(dtype, pl.Enum)


def _is_missing(col: str, dtype: Any) -> pl.Expr:
    """Null, or NaN in a float column."""
    missing = pl.col(col).is_null()
    return missing | pl.col(col).is_nan().fill_null(False) if dtype.is_float() else missing


def _as_number(col: str, dtype: Any) -> pl.Expr:
    """Values compared by the range check: dates and times as their physical integer."""
    expr = pl.col(col)
    if dtype.is_temporal():
        return expr.to_physical()
    if dtype.is_decimal():
        return expr.cast(pl.Float64)
    return expr.fill_nan(None) if dtype.is_float() else expr


class DataQualityCheck(_BaseTransformer):
    """Check that a frame looks like the training data; the frame itself is unchanged.

    ``fit`` records a profile of each column: its share of missing values, its range
    (numeric and temporal columns) and its categories (String, Categorical and Enum
    columns). ``transform`` compares the incoming frame with the profile and warns or
    raises when a check fails. Use it as the first step of a pipeline, or call
    ``report`` to get the results as a frame.

    Parameters
    ----------
    on_fail : {'warn', 'raise', 'ignore'}, default='warn'
        What ``transform`` does when a check fails: issue a ``DataQualityWarning``, raise
        a ``DataQualityError``, or nothing (only ``report`` checks the data).
    max_null_increase : float, default=0.05
        Accepted increase of the share of missing values over the one seen in ``fit``.
    min_rows : int, default=100
        The share of missing values is checked only on frames with at least this many
        rows, since it says little on a few rows.
    max_out_of_range : float, default=0.0
        Accepted share of non-missing values outside the fitted range.
    range_margin : float, default=0.0
        Widens the fitted range on both sides by this fraction of its width.
    max_unseen : float, default=0.0
        Accepted share of non-missing values in a category not seen in ``fit``.
    max_categories : int, default=1000
        Columns with more categories than this in ``fit``, such as identifiers or free
        text, are not checked for unseen categories.
    subset : list[str], polars selector or None, default=None
        Columns to check. If None, every column seen in ``fit``.

    Notes
    -----
    NaN counts as missing. Missing columns and changed dtypes raise ``SchemaError``, as in
    every transformer. ``transform`` has to read the data, so a LazyFrame is collected.
    The profile holds the categories of the training data, and so does a saved pipeline.

    Examples
    --------
    >>> import polars as pl
    >>> from gators.pipeline import DataQualityCheck
    >>> X = pl.DataFrame({"age": [20, 35, 60], "city": ["Paris", "Rome", None]})
    >>> check = DataQualityCheck(on_fail="ignore", min_rows=1).fit(X)
    >>> X_new = pl.DataFrame({"age": [30, 200], "city": ["Oslo", "Rome"]})
    >>> check.report(X_new).filter(~pl.col("passed")).select("column", "check", "rate")
    shape: (2, 3)
    ┌────────┬───────────────────┬──────┐
    │ column ┆ check             ┆ rate │
    │ ---    ┆ ---               ┆ ---  │
    │ str    ┆ str               ┆ f64  │
    ╞════════╪═══════════════════╪══════╡
    │ age    ┆ out_of_range      ┆ 0.5  │
    │ city   ┆ unseen_categories ┆ 0.5  │
    └────────┴───────────────────┴──────┘
    """

    _lazy_transform: ClassVar[bool] = False

    on_fail: Literal["warn", "raise", "ignore"] = "warn"
    max_null_increase: float = Field(default=0.05, ge=0, le=1)
    min_rows: int = Field(default=100, ge=1)
    max_out_of_range: float = Field(default=0.0, ge=0, le=1)
    range_margin: float = Field(default=0.0, ge=0)
    max_unseen: float = Field(default=0.0, ge=0, le=1)
    max_categories: int = Field(default=1000, ge=0)
    subset: ColumnSelection | None = None

    # One entry per column: null_rate, min, max, categories (None when not checked).
    _profile: dict[str, dict[str, Any]] = PrivateAttr(default_factory=dict)

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> "DataQualityCheck":
        """Record the profile of ``X``.

        Parameters
        ----------
        X : pl.DataFrame
            Training data.
        y : ignored
            Present for sklearn compatibility.

        Returns
        -------
        DataQualityCheck
            The fitted check.
        """
        if self._subset is None:
            self._subset = list(X.columns)
        dtypes = {c: X.schema[c] for c in self._subset}
        ranged = [c for c, dt in dtypes.items() if dt.is_numeric() or dt.is_temporal()]
        categorical = [c for c, dt in dtypes.items() if _is_category(dt)]
        exprs = [_is_missing(c, dt).mean().alias(f"null_rate:{c}") for c, dt in dtypes.items()]
        for c in ranged:
            values = _as_number(c, dtypes[c])
            exprs += [values.min().alias(f"min:{c}"), values.max().alias(f"max:{c}")]
        exprs += [pl.col(c).drop_nulls().n_unique().alias(f"n:{c}") for c in categorical]
        stats = X.select(exprs).row(0, named=True) if exprs else {}
        listed = [c for c in categorical if stats[f"n:{c}"] <= self.max_categories]
        categories = (
            X.select(
                pl.col(c).drop_nulls().cast(pl.String).unique().sort().implode() for c in listed
            ).row(0, named=True)
            if listed
            else {}
        )
        self._profile = {
            c: {
                "null_rate": stats[f"null_rate:{c}"] or 0.0,
                "min": stats.get(f"min:{c}"),
                "max": stats.get(f"max:{c}"),
                "categories": categories.get(c),
            }
            for c in dtypes
        }
        return self

    def _out_of_range(self, col: str, dtype: Any) -> pl.Expr:
        profile = self._profile[col]
        low, high = profile["min"], profile["max"]
        if self.range_margin:
            margin = self.range_margin * (high - low)
            low, high = low - margin, high + margin
        values = _as_number(col, dtype)
        return (values < low) | (values > high)

    def _unseen(self, col: str) -> pl.Expr:
        return ~pl.col(col).cast(pl.String).is_in(self._profile[col]["categories"])

    def report(self, X: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame:
        """Return the result of every check on ``X``, whatever ``on_fail`` is.

        Parameters
        ----------
        X : pl.DataFrame or pl.LazyFrame
            Frame to compare with the training data.

        Returns
        -------
        pl.DataFrame
            One row per column and check, with the columns ``column``, ``check``
            (``'null_rate'``, ``'out_of_range'`` or ``'unseen_categories'``), ``rate``
            (share found in ``X``), ``limit`` (highest accepted share) and ``passed``.
            Checks that do not apply have no row.

        Raises
        ------
        NotFittedError
            If the check has not been fitted yet.
        SchemaError
            If a fitted column is missing or has another dtype.
        """
        self.check_is_fitted()
        if isinstance(X, pl.LazyFrame):
            X = X.collect()
        self._validate_schema(X)
        checks: list[tuple[str, str, float]] = []
        exprs: list[pl.Expr] = []
        for c, profile in self._profile.items():
            dtype = X.schema[c]
            if X.height >= self.min_rows:
                checks.append(
                    (c, "null_rate", min(1.0, profile["null_rate"] + self.max_null_increase))
                )
                exprs.append(_is_missing(c, dtype).mean())
            if dtype == pl.Null:
                continue
            # The mean skips nulls, so these are shares of the non-missing values.
            if profile["min"] is not None:
                checks.append((c, "out_of_range", self.max_out_of_range))
                exprs.append(self._out_of_range(c, dtype).mean())
            # An all-null training column has no categories: any value is unseen.
            if profile["categories"] is not None:
                checks.append((c, "unseen_categories", self.max_unseen))
                exprs.append(self._unseen(c).mean())
        if not exprs:
            return pl.DataFrame(schema=_REPORT_SCHEMA)
        rates = X.select(e.alias(str(i)) for i, e in enumerate(exprs)).row(0)
        rows = [
            (column, check, rate or 0.0, limit, (rate or 0.0) <= limit + 1e-12)
            for (column, check, limit), rate in zip(checks, rates, strict=True)
        ]
        return pl.DataFrame(rows, schema=_REPORT_SCHEMA, orient="row")

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Check ``X`` and return it unchanged.

        Parameters
        ----------
        X : pl.DataFrame
            Frame to compare with the training data.

        Returns
        -------
        pl.DataFrame
            ``X``.

        Raises
        ------
        DataQualityError
            If a check fails and ``on_fail='raise'``.
        """
        if self.on_fail == "ignore" or X.is_empty():
            return X
        failed = self.report(X).filter(~pl.col("passed"))
        if failed.is_empty():
            return X
        message = "DataQualityCheck: the frame differs from the training data: " + "; ".join(
            self._describe(X, *row)
            for row in failed.select("column", "check", "rate", "limit").rows()
        )
        if self.on_fail == "raise":
            raise DataQualityError(message)
        warnings.warn(message, DataQualityWarning, stacklevel=3)
        return X

    def _describe(self, X: pl.DataFrame, column: str, check: str, rate: float, limit: float) -> str:
        text = f"{column!r} {check} {rate:.2%} (limit {limit:.2%})"
        if check == "null_rate":
            return text
        found = (
            self._out_of_range(column, X.schema[column])
            if check == "out_of_range"
            else self._unseen(column)
        )
        examples = X.lazy().filter(found).select(column).unique(maintain_order=True).head(3)
        return f"{text}, such as {', '.join(map(str, examples.collect()[column]))}"
