# SPDX-License-Identifier: Apache-2.0
from typing import Any, cast

import polars as pl
from pydantic import PrivateAttr, model_validator

from ..transformer._base_transformer import ColumnSelection, _BaseTransformer, _schema


class CastColumns(_BaseTransformer):
    """
    Casts specified columns to a given data type.

    Parameters
    ----------
    subset : list[str], polars selector or None, default=None
        List of column names to cast. If None, all columns will be cast.
    dtype : type
        Target Polars data type (e.g., pl.Float64, pl.String, pl.Int64, pl.Datetime, pl.Date).
    inplace : bool, default=True
        If True, cast values in the original columns.
        If False, create new columns with suffix '__cast_{dtype}'.
    drop_columns : bool, default=True
        If inplace=False, whether to drop the original columns after casting.
        Ignored when inplace=True.
    format : str or None, default=None
        ``strftime`` format used to parse String columns when ``dtype`` is
        ``pl.Datetime`` or ``pl.Date``, e.g. ``"%Y-%m-%dT%H:%M:%S"`` for ISO strings
        or ``"%d/%m/%Y %H:%M"`` for day-first strings. A ``%z`` directive yields
        UTC-zoned values. If None, ``"%Y-%m-%d %H:%M:%S"`` (Datetime) or
        ``"%Y-%m-%d"`` (Date) is used.
    time_zone : str or None, default=None
        IANA time zone (e.g. ``"Europe/Paris"``) to convert Datetime values to, so
        that hour-of-day and calendar features are local. Only for ``dtype=pl.Datetime``.
    source_time_zone : str or None, default=None
        Time zone in which naive (zone-less) values are expressed. Naive values are
        assumed to be UTC when ``time_zone`` is set and this is None. Zoned values
        keep their own zone. Setting it without ``time_zone`` only attaches the zone.
        Only for ``dtype=pl.Datetime``.
    strict : bool, default=True
        Whether a String that does not match ``format`` raises when ``dtype`` is
        ``pl.Datetime`` or ``pl.Date``. If False, it becomes null.

    Examples
    --------
    **Example 1: Cast columns with inplace=False and keep originals**

    >>> import polars as pl
    >>> from gators.data_cleaning import CastColumns
    >>> X = pl.DataFrame({
    ...     "col1": ["10", "20", "30"],
    ...     "col2": ["1.1", "2.2", "3.3"],
    ...     "col3": [True, False, True]
    ... })
    >>> cast_columns = CastColumns(
    ...     subset=["col1", "col2"],
    ...     dtype=pl.Float64,
    ...     inplace=False,
    ...     drop_columns=False
    ... )
    >>> _ = cast_columns.fit(X)
    >>> transformed_X = cast_columns.transform(X)
    >>> print(transformed_X)
    shape: (3, 5)
    ┌──────┬──────┬───────┬────────────────────┬────────────────────┐
    │ col1 ┆ col2 ┆ col3  ┆ col1__cast_float64 ┆ col2__cast_float64 │
    │ ---  ┆ ---  ┆ ---   ┆ ---                ┆ ---                │
    │ str  ┆ str  ┆ bool  ┆ f64                ┆ f64                │
    ╞══════╪══════╪═══════╪════════════════════╪════════════════════╡
    │ 10   ┆ 1.1  ┆ true  ┆ 10.0               ┆ 1.1                │
    │ 20   ┆ 2.2  ┆ false ┆ 20.0               ┆ 2.2                │
    │ 30   ┆ 3.3  ┆ true  ┆ 30.0               ┆ 3.3                │
    └──────┴──────┴───────┴────────────────────┴────────────────────┘

    **Example 2: Cast columns with inplace=False and drop originals**

    >>> cast_columns = CastColumns(
    ...     subset=["col1", "col2"],
    ...     dtype=pl.Float64,
    ...     inplace=False,
    ...     drop_columns=True
    ... )
    >>> _ = cast_columns.fit(X)
    >>> transformed_X = cast_columns.transform(X)
    >>> print(transformed_X)
    shape: (3, 3)
    ┌───────┬────────────────────┬────────────────────┐
    │ col3  ┆ col1__cast_float64 ┆ col2__cast_float64 │
    │ ---   ┆ ---                ┆ ---                │
    │ bool  ┆ f64                ┆ f64                │
    ╞═══════╪════════════════════╪════════════════════╡
    │ true  ┆ 10.0               ┆ 1.1                │
    │ false ┆ 20.0               ┆ 2.2                │
    │ true  ┆ 30.0               ┆ 3.3                │
    └───────┴────────────────────┴────────────────────┘

    **Example 3: Cast columns in place**

    >>> cast_columns = CastColumns(
    ...     subset=["col1", "col2"],
    ...     dtype=pl.Float64,
    ...     inplace=True
    ... )
    >>> _ = cast_columns.fit(X)
    >>> transformed_X = cast_columns.transform(X)
    >>> print(transformed_X)
    shape: (3, 3)
    ┌──────┬──────┬───────┐
    │ col1 ┆ col2 ┆ col3  │
    │ ---  ┆ ---  ┆ ---   │
    │ f64  ┆ f64  ┆ bool  │
    ╞══════╪══════╪═══════╡
    │ 10.0 ┆ 1.1  ┆ true  │
    │ 20.0 ┆ 2.2  ┆ false │
    │ 30.0 ┆ 3.3  ┆ true  │
    └──────┴──────┴───────┘

    **Example 4: Parse ISO strings and convert from UTC to local time**

    >>> X = pl.DataFrame({"ts": ["2024-03-31T00:30:00", "2024-07-01T12:00:00"]})
    >>> cast_columns = CastColumns(
    ...     subset=["ts"],
    ...     dtype=pl.Datetime,
    ...     format="%Y-%m-%dT%H:%M:%S",
    ...     time_zone="Europe/Paris",
    ... )
    >>> print(cast_columns.fit(X).transform(X))
    shape: (2, 1)
    ┌────────────────────────────┐
    │ ts                         │
    │ ---                        │
    │ datetime[μs, Europe/Paris] │
    ╞════════════════════════════╡
    │ 2024-03-31 01:30:00 CET    │
    │ 2024-07-01 14:00:00 CEST   │
    └────────────────────────────┘

    Notes
    -----

    - When casting to Datetime or Date from String, values are parsed with ``format``
      (see above for the default formats)
    - Time-zone conversion keeps the instant and changes the wall-clock time; the
      output column is zoned (``Datetime(time_zone=time_zone)``)
    - If subset=None, all columns in the DataFrame will be cast to the specified dtype
    - When inplace=True, the drop_columns parameter is ignored as original columns are replaced
    """

    subset: ColumnSelection | None = None
    dtype: type
    inplace: bool = True
    drop_columns: bool = True
    format: str | None = None
    time_zone: str | None = None
    source_time_zone: str | None = None
    strict: bool = True
    _column_mapping: dict[str, list[str]] = PrivateAttr(default_factory=dict)

    @model_validator(mode="after")
    def _check_datetime_options(self) -> "CastColumns":
        is_datetime = self.dtype == pl.Datetime
        if self.format is not None and not (is_datetime or self.dtype == pl.Date):
            raise ValueError("`format` is only used when `dtype` is pl.Datetime or pl.Date.")
        if (self.time_zone or self.source_time_zone) and not is_datetime:
            raise ValueError(
                "`time_zone` and `source_time_zone` are only used when `dtype` is pl.Datetime."
            )
        return self

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> "CastColumns":
        """Fit the transformer by identifying columns to cast.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame.
        y : pl.Series, default=None
            Target series (not used, present for sklearn compatibility).

        Returns
        -------
        CastColumns
            The fitted transformer instance.
        """
        if self._subset is None:
            self._subset = X.columns
        else:
            available_columns = X.columns
            self._subset = [col for col in self._subset if col in available_columns]
        if not self.inplace:
            self._column_mapping = {
                col: [f"{col}__cast_{str(self.dtype).lower()}"] for col in self._subset
            }
        return self

    def _cast_expr(self, col: str, src_dtype: Any, strict: bool) -> pl.Expr:
        """Return the cast expression for one column, before any alias."""
        if src_dtype == pl.String and self.dtype in (pl.Datetime, pl.Date):
            default_format = "%Y-%m-%d %H:%M:%S" if self.dtype == pl.Datetime else "%Y-%m-%d"
            expr = pl.col(col).str.strptime(
                self.dtype,  # type: ignore[arg-type]
                self.format or default_format,
                strict=self.strict,
            )
        elif (self.time_zone or self.source_time_zone) and _is_tz_aware(src_dtype):
            # Keep the zone: a plain cast to pl.Datetime would drop it.
            expr = pl.col(col)
        else:
            expr = pl.col(col).cast(self.dtype, strict=strict)  # type: ignore[call-overload]
        if self.time_zone or self.source_time_zone:
            expr = _convert_time_zone(
                expr,
                _output_is_tz_aware(expr, col, src_dtype),
                self.time_zone,
                self.source_time_zone,
            )
        return expr

    def transform(self, X: pl.DataFrame, y: pl.Series | None = None) -> pl.DataFrame:
        """Transform the DataFrame by casting columns to the target type.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame to transform.
        y : pl.Series, default=None
            Target series (not used, present for sklearn compatibility).

        Returns
        -------
        pl.DataFrame
            DataFrame with cast columns.
        """
        # Ensure columns is set (should be set during fit)
        columns = cast(list[str], self._subset)
        schema = _schema(X)

        if self.inplace:
            return X.with_columns(
                [self._cast_expr(col, schema[col], strict=False).alias(col) for col in columns]
            )

        X = X.with_columns(
            [
                self._cast_expr(col, schema[col], strict=True).alias(new)
                for col, [new] in self._column_mapping.items()
            ]
        )
        if self.drop_columns:
            return X.drop(columns)
        return X


def _is_tz_aware(dtype: Any) -> bool:
    """Return True for a Datetime dtype that carries a time zone."""
    return getattr(dtype, "time_zone", None) is not None


def _output_is_tz_aware(expr: pl.Expr, col: str, src_dtype: Any) -> bool:
    """Resolve whether ``expr`` yields a zoned Datetime, from the schema only (no data)."""
    out = pl.LazyFrame(schema={col: src_dtype}).select(expr.alias(col)).collect_schema()[col]
    return _is_tz_aware(out)


def _convert_time_zone(
    expr: pl.Expr, tz_aware: bool, time_zone: str | None, source_time_zone: str | None
) -> pl.Expr:
    """Localise naive values to ``source_time_zone`` (UTC by default), then convert.

    Zoned values keep their own zone as the source. With ``time_zone=None`` the
    values are only localised.
    """
    if not tz_aware:
        expr = expr.dt.replace_time_zone(source_time_zone or "UTC")
    if time_zone:
        expr = expr.dt.convert_time_zone(time_zone)
    return expr
