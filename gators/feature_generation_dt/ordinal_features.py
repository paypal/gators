# SPDX-License-Identifier: Apache-2.0
from collections.abc import Callable

import polars as pl
from pydantic import PrivateAttr, ValidationInfo, field_validator

from ..data_cleaning.cast_columns import _convert_time_zone, _output_is_tz_aware
from ..transformer._base_transformer import ColumnSelection, _BaseTransformer, _schema
from ._utils import _add_columns, _days_in_month

COMPONENT_FUNCTIONS: dict[str, Callable] = {
    "century": lambda x: x.dt.century(),
    "year": lambda x: x.dt.year(),
    "semester": lambda x: pl.when(x.dt.quarter() <= 2).then(1).otherwise(2),
    "quarter": lambda x: x.dt.quarter(),
    "month": lambda x: x.dt.month(),
    "week": lambda x: x.dt.week(),
    "day_of_week": lambda x: x.dt.weekday(),
    "day_of_month": lambda x: x.dt.day(),
    "day_of_year": lambda x: x.dt.ordinal_day(),
    "weekend": lambda x: x.dt.weekday().is_in([6, 7]),  # Saturday=6, Sunday=7
    "leap_year": lambda x: x.dt.is_leap_year(),
    "hour": lambda x: x.dt.hour(),
    "minute": lambda x: x.dt.minute(),
    "second": lambda x: x.dt.second(),
    # Period boundaries (_days_in_month falls back to dt.month_end on old polars)
    "month_start": lambda x: x.dt.day() == 1,
    "month_end": lambda x: x.dt.day() == _days_in_month(x),
    "quarter_start": lambda x: (x.dt.day() == 1) & x.dt.month().is_in([1, 4, 7, 10]),
    "quarter_end": lambda x: (x.dt.day() == _days_in_month(x)) & x.dt.month().is_in([3, 6, 9, 12]),
    "year_start": lambda x: (x.dt.month() == 1) & (x.dt.day() == 1),
    "year_end": lambda x: (x.dt.month() == 12) & (x.dt.day() == 31),
    "days_in_month": _days_in_month,
}


class OrdinalFeatures(_BaseTransformer):
    """
    Generates ordinal features from datetime columns.

    Ordinal features extract standard temporal components (year, month, hour, etc.)
    as integer values from datetime columns.

    Parameters
    ----------
    subset : list[str], polars selector or None, optional
        List of datetime columns to extract features from. If None, all datetime columns
        in the dataframe will be used, by default None.
    components : list[str]
        List of date and time components to extract.
        Valid values: 'century', 'year', 'semester', 'quarter', 'month', 'week',
        'day_of_week', 'day_of_month', 'day_of_year', 'weekend', 'leap_year',
        'hour', 'minute', 'second', and the period boundaries 'month_start',
        'month_end', 'quarter_start', 'quarter_end', 'year_start', 'year_end'
        (1.0 when the date is the first or last day of the period, else 0.0) and
        'days_in_month' (28 to 31).
    drop_columns : bool, optional
        Whether to drop the original datetime columns after feature extraction, by default False.
    format : str or None, default=None
        ``strftime`` format used to parse String columns in ``subset``
        (e.g. ``"%d/%m/%Y %H:%M"``). If None, Polars infers the format.
    time_zone : str or None, default=None
        IANA time zone (e.g. ``"America/New_York"``) to convert Datetime columns to
        before extracting components, so hour-of-day and calendar components are
        local. The converted column replaces the original in the output.
        Date columns are not affected.
    source_time_zone : str or None, default=None
        Time zone in which naive (zone-less) Datetime values are expressed. Naive
        values are assumed to be UTC when ``time_zone`` is set and this is None.
        Zoned columns keep their own zone.

    Examples
    --------
    >>> from gators.feature_generation_dt import OrdinalFeatures
    >>> import polars as pl

    >>> X ={'date': ['2023-01-01', '2023-02-01', '2023-03-01'],
    ...         'datetime': ['2023-01-01T00:00:00', '2023-02-01T12:00:00', '2023-03-01T23:59:59']}
    >>> X = pl.DataFrame(X).with_columns([
    ...     pl.col('date').str.strptime(pl.Date, '%Y-%m-%d'),
    ...     pl.col('datetime').str.strptime(pl.Datetime, '%Y-%m-%dT%H:%M:%S')
    ... ])

    **Example 1: Extract year and month from all datetime columns**

    >>> transformer = OrdinalFeatures(components=['year', 'month'], drop_columns=True)
    >>> _ = transformer.fit(X)
    >>> result = transformer.transform(X)
    >>> result
    shape: (3, 4)
    ┌────────────┬─────────────┬────────────────┬─────────────────┐
    │ date__year ┆ date__month ┆ datetime__year ┆ datetime__month │
    │ ---        ┆ ---         ┆ ---            ┆ ---             │
    │ f64        ┆ f64         ┆ f64            ┆ f64             │
    ╞════════════╪═════════════╪════════════════╪═════════════════╡
    │ 2023.0     ┆ 1.0         ┆ 2023.0         ┆ 1.0             │
    │ 2023.0     ┆ 2.0         ┆ 2023.0         ┆ 2.0             │
    │ 2023.0     ┆ 3.0         ┆ 2023.0         ┆ 3.0             │
    └────────────┴─────────────┴────────────────┴─────────────────┘

    **Example 2: Extract from specific column, keep original**

    >>> transformer = OrdinalFeatures(subset=['date'], components=['month', 'weekend'], drop_columns=False)
    >>> _ = transformer.fit(X)
    >>> result = transformer.transform(X)
    >>> result
    shape: (3, 4)
    ┌────────────┬─────────────────────┬─────────────┬───────────────┐
    │ date       ┆ datetime            ┆ date__month ┆ date__weekend │
    │ ---        ┆ ---                 ┆ ---         ┆ ---           │
    │ date       ┆ datetime[μs]        ┆ f64         ┆ f64           │
    ╞════════════╪═════════════════════╪═════════════╪═══════════════╡
    │ 2023-01-01 ┆ 2023-01-01 00:00:00 ┆ 1.0         ┆ 1.0           │
    │ 2023-02-01 ┆ 2023-02-01 12:00:00 ┆ 2.0         ┆ 0.0           │
    │ 2023-03-01 ┆ 2023-03-01 23:59:59 ┆ 3.0         ┆ 0.0           │
    └────────────┴─────────────────────┴─────────────┴───────────────┘
    """

    subset: ColumnSelection | None = None
    components: list[str]
    drop_columns: bool = False
    format: str | None = None
    time_zone: str | None = None
    source_time_zone: str | None = None
    _dt_units: dict[str, str] = PrivateAttr(default_factory=dict)
    _column_mapping: dict[str, list[str]] = PrivateAttr(default_factory=dict)

    @field_validator("components")
    def check_components(cls, components, info: ValidationInfo):
        for component in components:
            if component not in COMPONENT_FUNCTIONS:
                raise ValueError(
                    f"{component} is not a valid component. "
                    f"Valid components are: {list(COMPONENT_FUNCTIONS.keys())}"
                )
        return components

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> "OrdinalFeatures":
        """Fit the transformer.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame.
        y : pl.Series, default=None
            Target variable. Not used, present here for compatibility.

        Returns
        -------
        OrdinalFeatures
            Fitted transformer instance.
        """
        if not self._subset:
            self._subset = [
                col for col, dtype in X.schema.items() if dtype == pl.Datetime or dtype == pl.Date
            ]

        for col in self._subset:
            dtype = X.schema[col]
            self._dt_units[col] = dtype.time_unit if hasattr(dtype, "time_unit") else "date"

        self._column_mapping = {
            col: [f"{col}__{comp}" for comp in self.components] for col in self._subset
        }
        self._output_dtypes = {
            new: pl.Float64 for names in self._column_mapping.values() for new in names
        }

        return self

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Transform the input DataFrame by extracting ordinal features.

        Parameters
        """
        if self._subset is None:
            return X  # pragma: no cover

        # Parse String columns and convert time zones only if needed
        schema = _schema(X)
        convert_tz = bool(self.time_zone or self.source_time_zone)
        datetime_conversions = []
        sources: dict[str, pl.Expr] = {}
        for col in self._subset:
            dtype = schema[col]
            expr: pl.Expr | None = None
            if dtype == pl.String:
                expr = pl.col(col).str.to_datetime(format=self.format)
            if convert_tz and dtype in (pl.String, pl.Datetime):
                base = expr if expr is not None else pl.col(col)
                expr = _convert_time_zone(
                    base,
                    _output_is_tz_aware(base, col, dtype),
                    self.time_zone,
                    self.source_time_zone,
                )
            if expr is not None:
                datetime_conversions.append(expr.alias(col))
            sources[col] = pl.col(col) if expr is None else expr

        # One lazy query: the parsed column and shared parts (dt.day(), dt.month(), ...)
        # are computed once across all components.
        all_features = [
            COMPONENT_FUNCTIONS[comp](sources[col]).cast(pl.Float64).alias(f"{col}__{comp}")
            for col in self._subset
            for comp in self.components
        ]
        return _add_columns(
            X, datetime_conversions + all_features, self._subset if self.drop_columns else ()
        )
