# SPDX-License-Identifier: Apache-2.0
import polars as pl
from pydantic import PrivateAttr, field_validator

from ..transformer._base_transformer import ColumnSelection, _BaseTransformer
from ._utils import _add_columns

_ALL_FEATURES_ORDER = [
    "is_business_hour",
    "is_business_day",
    "time_of_business_day",
    "hour_of_business_day",
]


class BusinessTimeFeatures(_BaseTransformer):
    """
    Generates business time features from datetime columns.

    Creates binary indicators and classifications for business-relevant time periods
    such as business hours, business days, and time of business day.

    Parameters
    ----------
    subset : list[str], polars selector or None, default=None
        List of datetime columns to extract features from. If None, all datetime columns
        will be used.
    business_hours_start : int, default=9
        Start hour for business hours (24-hour format, 0-23).
    business_hours_end : int, default=17
        End hour for business hours (24-hour format, 0-23).
    weekend_days : list[int], default=[5, 6]
        Days of week considered weekend, from 0=Monday to 6=Sunday. Default is Saturday
        and Sunday.
    features : list[str], default=["is_business_hour", "is_business_day", "time_of_business_day"]
        List of features to generate. Options:

        - "is_business_hour": Boolean for whether time is during business hours
        - "is_business_day": Boolean for whether day is a business day (not weekend)
        - "time_of_business_day": Category (before_hours, during_hours, after_hours)
        - "hour_of_business_day": Hour within business day (0-based from start)
    drop_columns : bool, default=False
        Whether to drop the original datetime columns after feature extraction.

    Examples
    --------
    >>> from gators.feature_generation_dt import BusinessTimeFeatures
    >>> import polars as pl

    >>> X =pl.DataFrame({
    ...     'timestamp': [
    ...         '2024-01-15 08:00:00',  # Monday, before hours
    ...         '2024-01-15 10:30:00',  # Monday, during hours
    ...         '2024-01-15 18:00:00',  # Monday, after hours
    ...         '2024-01-20 10:00:00',  # Saturday, weekend
    ...     ]
    ... }).with_columns(
    ...     pl.col('timestamp').str.strptime(pl.Datetime, '%Y-%m-%d %H:%M:%S')
    ... )

    **Example 1: Default business time features**

    >>> transformer = BusinessTimeFeatures(
    ...     subset=['timestamp'],
    ...     features=['is_business_hour', 'is_business_day']
    ... )
    >>> result = transformer.fit_transform(X)
    >>> print(result)
    shape: (4, 3)
    ┌─────────────────────┬─────────────────────────────┬────────────────────────────┐
    │ timestamp           ┆ timestamp__is_business_hour ┆ timestamp__is_business_day │
    │ ---                 ┆ ---                         ┆ ---                        │
    │ datetime[μs]        ┆ f64                         ┆ f64                        │
    ╞═════════════════════╪═════════════════════════════╪════════════════════════════╡
    │ 2024-01-15 08:00:00 ┆ 0.0                         ┆ 1.0                        │
    │ 2024-01-15 10:30:00 ┆ 1.0                         ┆ 1.0                        │
    │ 2024-01-15 18:00:00 ┆ 0.0                         ┆ 1.0                        │
    │ 2024-01-20 10:00:00 ┆ 1.0                         ┆ 0.0                        │
    └─────────────────────┴─────────────────────────────┴────────────────────────────┘

    **Example 2: Time of business day classification**

    >>> transformer = BusinessTimeFeatures(
    ...     subset=['timestamp'],
    ...     features=['time_of_business_day'],
    ...     business_hours_start=9,
    ...     business_hours_end=17
    ... )
    >>> result = transformer.fit_transform(X)
    >>> print(result)
    shape: (4, 2)
    ┌─────────────────────┬─────────────────────────────────┐
    │ timestamp           ┆ timestamp__time_of_business_da… │
    │ ---                 ┆ ---                             │
    │ datetime[μs]        ┆ str                             │
    ╞═════════════════════╪═════════════════════════════════╡
    │ 2024-01-15 08:00:00 ┆ before_hours                    │
    │ 2024-01-15 10:30:00 ┆ during_hours                    │
    │ 2024-01-15 18:00:00 ┆ after_hours                     │
    │ 2024-01-20 10:00:00 ┆ weekend                         │
    └─────────────────────┴─────────────────────────────────┘

    **Example 3: All features with custom hours**

    >>> transformer = BusinessTimeFeatures(
    ...     subset=['timestamp'],
    ...     features=['is_business_hour', 'is_business_day', 'time_of_business_day', 'hour_of_business_day'],
    ...     business_hours_start=8,
    ...     business_hours_end=18
    ... )
    >>> result = transformer.fit_transform(X)
    """

    subset: ColumnSelection | None = None
    business_hours_start: int = 9
    business_hours_end: int = 17
    weekend_days: list[int] = [5, 6]
    features: list[str] = [
        "is_business_hour",
        "is_business_day",
        "time_of_business_day",
    ]
    drop_columns: bool = False
    # Maps column name → Polars time unit ('us', 'ms', 'ns', 'date')
    _dt_units: dict[str, str] = PrivateAttr(default_factory=dict)
    _column_mapping: dict[str, list[str]] = PrivateAttr(default_factory=dict)

    @field_validator("business_hours_start", "business_hours_end")
    def check_hours(cls, hour):
        if not 0 <= hour <= 23:
            raise ValueError(f"Hour must be between 0 and 23, got {hour}")
        return hour

    @field_validator("weekend_days")
    def check_weekend_days(cls, days):
        for day in days:
            if not 0 <= day <= 6:
                raise ValueError(f"Weekend day must be between 0 and 6, got {day}")
        return days

    @field_validator("features")
    def check_features(cls, features):
        valid_features = [
            "is_business_hour",
            "is_business_day",
            "time_of_business_day",
            "hour_of_business_day",
        ]
        for feature in features:
            if feature not in valid_features:
                raise ValueError(
                    f"Feature '{feature}' is not supported. Supported features: {valid_features}"
                )
        return features

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> "BusinessTimeFeatures":
        """Fit the transformer by identifying datetime columns if not specified.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame.
        y : pl.Series, default=None
            Target variable. Not used, present here for compatibility.

        Returns
        -------
        BusinessTimeFeatures
            Fitted transformer instance.
        """
        if not self._subset:
            self._subset = [
                col for col, dtype in X.schema.items() if dtype == pl.Datetime or dtype == pl.Date
            ]

        for col in self._subset:
            dtype = X.schema[col]
            if hasattr(dtype, "time_unit"):
                self._dt_units[col] = dtype.time_unit  # 'us', 'ms', or 'ns'
            elif dtype == pl.Date:
                self._dt_units[col] = "date"
            else:  # pragma: no cover
                self._dt_units[col] = "us"

        # No renaming option for this transformer: default name is also the final name.
        ordered_features = [f for f in _ALL_FEATURES_ORDER if f in self.features]
        self._column_mapping = {
            col: [f"{col}__{feature}" for feature in ordered_features] for col in self._subset
        }
        self._output_dtypes = {
            new: (pl.String if new.endswith("__time_of_business_day") else pl.Float64)
            for names in self._column_mapping.values()
            for new in names
        }

        return self

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Transform the input DataFrame by creating business time features.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame to transform.

        Returns
        -------
        pl.DataFrame
            Transformed DataFrame with business time features.
        """
        if self._subset is None:
            return X  # pragma: no cover

        new_columns = []

        for col in self._subset:
            hour = pl.col(col).dt.hour()
            # 0=Monday … 6=Sunday, the convention of weekend_days (Polars counts 1…7)
            weekday = pl.col(col).dt.weekday() - 1

            if "is_business_hour" in self.features:
                is_business_hour = (
                    ((hour >= self.business_hours_start) & (hour < self.business_hours_end))
                    .cast(pl.Float64)
                    .alias(f"{col}__is_business_hour")
                )
                new_columns.append(is_business_hour)

            if "is_business_day" in self.features:
                is_business_day = ((~weekday.is_in(self.weekend_days)).cast(pl.Float64)).alias(
                    f"{col}__is_business_day"
                )
                new_columns.append(is_business_day)

            if "time_of_business_day" in self.features:
                time_of_day = (
                    pl.when(weekday.is_in(self.weekend_days))
                    .then(pl.lit("weekend"))
                    .when(hour < self.business_hours_start)
                    .then(pl.lit("before_hours"))
                    .when(hour < self.business_hours_end)
                    .then(pl.lit("during_hours"))
                    .otherwise(pl.lit("after_hours"))
                ).alias(f"{col}__time_of_business_day")
                new_columns.append(time_of_day)

            if "hour_of_business_day" in self.features:
                hour_of_biz_day = (
                    pl.when((hour >= self.business_hours_start) & (hour < self.business_hours_end))
                    .then(hour - self.business_hours_start)
                    .otherwise(None)
                    .cast(pl.Float64)
                ).alias(f"{col}__hour_of_business_day")
                new_columns.append(hour_of_biz_day)

        return _add_columns(X, new_columns, self._subset if self.drop_columns else ())
