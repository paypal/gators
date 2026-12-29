# SPDX-License-Identifier: Apache-2.0
from datetime import datetime

import holidays
import polars as pl
from pydantic import PrivateAttr, field_validator

from ..transformer._base_transformer import ColumnSelection, _BaseTransformer
from ._utils import _collect_like

_ALL_FEATURES_ORDER = [
    "is_holiday",
    "nearest_holiday_distance",
    "days_to_holiday",
    "days_from_holiday",
]


class HolidayFeatures(_BaseTransformer):
    """
    Generates holiday-related features from datetime columns.

    Detects holidays and calculates distance to nearest holidays, which is useful
    for retail, finance, and other domains where holidays affect patterns.
    Uses the `holidays` library for accurate, year-specific holiday dates.

    Parameters
    ----------
    subset : list[str], polars selector or None, default=None
        List of datetime columns to extract features from. If None, all datetime columns
        will be used.
    country : str, default="US"
        Country code for holidays (e.g., "US", "UK", "CA", "DE", "FR", "JP").
        Supports any country code from the holidays library.
        See https://pypi.org/project/holidays/ for full list of supported countries.
    years : list[int]] | default=None
        Years to include holidays for. If None, will automatically detect years from data.
    features : list[str], default=["is_holiday", "days_to_holiday", "days_from_holiday"]
        Features to generate. Options:

        - "is_holiday": Boolean for whether date is a holiday
        - "days_to_holiday": Days until next holiday (negative if past)
        - "days_from_holiday": Days since last holiday (negative if future)
        - "nearest_holiday_distance": Absolute days to nearest holiday
    lookahead_years : int, default=1
        Number of additional years beyond the last training year for which
        holidays are pre-computed.  Ensures the fitted transformer remains
        correct when applied to data collected after the training period.
    drop_columns : bool, default=False
        Whether to drop the original datetime columns after feature extraction.

    Examples
    --------
    >>> from gators.feature_generation_dt import HolidayFeatures
    >>> import polars as pl

    >>> X =pl.DataFrame({
    ...     'date': [
    ...         '2024-01-01',  # New Year's Day
    ...         '2024-01-15',  # Around MLK Day
    ...         '2024-07-03',  # Day before Independence Day
    ...         '2024-07-04',  # Independence Day
    ...         '2024-07-05',  # Day after Independence Day
    ...     ]
    ... }).with_columns(
    ...     pl.col('date').str.strptime(pl.Datetime, '%Y-%m-%d')
    ... )

    **Example 1: Is holiday detection**

    >>> transformer = HolidayFeatures(
    ...     subset=['date'],
    ...     features=['is_holiday']
    ... )
    >>> result = transformer.fit_transform(X)
    >>> print(result)
    shape: (5, 2)
    ┌─────────────────────┬──────────────────┐
    │ date                ┆ date__is_holiday │
    │ ---                 ┆ ---              │
    │ datetime[μs]        ┆ f64              │
    ╞═════════════════════╪══════════════════╡
    │ 2024-01-01 00:00:00 ┆ 1.0              │
    │ 2024-01-15 00:00:00 ┆ 1.0              │
    │ 2024-07-03 00:00:00 ┆ 0.0              │
    │ 2024-07-04 00:00:00 ┆ 1.0              │
    │ 2024-07-05 00:00:00 ┆ 0.0              │
    └─────────────────────┴──────────────────┘

    **Example 2: Distance to holidays**

    >>> transformer = HolidayFeatures(
    ...     subset=['date'],
    ...     features=['nearest_holiday_distance']
    ... )
    >>> result = transformer.fit_transform(X)

    **Example 3: UK holidays**

    >>> transformer = HolidayFeatures(
    ...     subset=['date'],
    ...     country='UK',
    ...     features=['is_holiday']
    ... )
    >>> result = transformer.fit_transform(X)
    """

    subset: ColumnSelection | None = None
    country: str = "US"
    years: list[int] | None = None
    features: list[str] = ["is_holiday", "days_to_holiday", "days_from_holiday"]
    lookahead_years: int = 1
    drop_columns: bool = False
    _holidays: dict = PrivateAttr(default_factory=dict)
    _years: list[int] = PrivateAttr(default_factory=list)
    _column_mapping: dict[str, list[str]] = PrivateAttr(default_factory=dict)

    @field_validator("features")
    def check_features(cls, features):
        valid_features = [
            "is_holiday",
            "days_to_holiday",
            "days_from_holiday",
            "nearest_holiday_distance",
        ]
        for feature in features:
            if feature not in valid_features:
                raise ValueError(
                    f"Feature '{feature}' is not supported. Supported features: {valid_features}"
                )
        return features

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> "HolidayFeatures":
        """Fit the transformer by identifying datetime columns and building holiday list.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame.
        y : pl.Series, default=None
            Target variable. Not used, present here for compatibility.

        Returns
        -------
        HolidayFeatures
            Fitted transformer instance.
        """
        if not self._subset:
            self._subset = [
                col for col, dtype in X.schema.items() if dtype == pl.Datetime or dtype == pl.Date
            ]

        # Determine years to use
        if self.years:
            self._years = self.years
        else:
            # Only the first and last year are needed: min and max in one pass
            bounds = (
                X.select(
                    pl.min_horizontal(pl.col(c).dt.year().min() for c in self._subset).alias("lo"),
                    pl.max_horizontal(pl.col(c).dt.year().max() for c in self._subset).alias("hi"),
                ).row(0)
                if self._subset
                else (None, None)
            )
            self._years = sorted({year for year in bounds if year is not None})

        # Build holiday dictionary using holidays library
        try:
            max_year = max(self._years) if self._years else datetime.now().year
            min_year = min(self._years) if self._years else max_year
            extended_years = list(range(min_year, max_year + 1 + self.lookahead_years))
            country_holidays = holidays.country_holidays(self.country, years=extended_years)
            self._holidays = dict(country_holidays.items())
        except (AttributeError, KeyError, NotImplementedError, Exception) as e:
            raise ValueError(
                f"Country code '{self.country}' is not supported by the holidays library. "
                f"Please check https://pypi.org/project/holidays/ for supported countries."
            ) from e

        ordered_features = [f for f in _ALL_FEATURES_ORDER if f in self.features]
        self._column_mapping = {
            col: [f"{col}__{feature}" for feature in ordered_features] for col in self._subset
        }
        self._output_dtypes = {
            new: pl.Float64 for names in self._column_mapping.values() for new in names
        }

        return self

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Transform the input DataFrame by creating holiday features.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame to transform.

        Returns
        -------
        pl.DataFrame
            Transformed DataFrame with holiday features.
        """
        if self._subset is None:
            return X  # pragma: no cover

        # Holidays as sorted day numbers (days since 1970-01-01). Each date is placed
        # among them with a binary search, so the cost is O(n log H) rather than one
        # expression per holiday.
        holiday_dates = pl.Series(sorted(self._holidays), dtype=pl.Date)
        holiday_days = holiday_dates.to_physical()
        null_day = pl.Series([None], dtype=holiday_days.dtype)
        # Padded with a null so an index past either end gathers "no holiday"
        next_days = pl.lit(pl.concat([holiday_days, null_day]))
        prev_days = pl.lit(pl.concat([null_day, holiday_days]))
        distance_features = {"nearest_holiday_distance", "days_to_holiday", "days_from_holiday"}
        want_distance = bool(self._holidays) and bool(distance_features & set(self.features))

        new_columns = []
        distances = []  # computed once per column, read by every distance feature
        for col in self._subset:
            date_col = pl.col(col).dt.date()

            if "is_holiday" in self.features:
                new_columns.append(
                    date_col.is_in(holiday_dates.implode())
                    .cast(pl.Float64)
                    .alias(f"{col}__is_holiday")
                )

            if not want_distance:
                continue
            day = date_col.to_physical()
            to_name, from_name = f"__gators_{col}_days_to__", f"__gators_{col}_days_from__"
            distances += [
                # Days to the next holiday on or after the date, null when there is none
                (next_days.gather(pl.lit(holiday_days).search_sorted(day, side="left")) - day)
                .cast(pl.Float64)
                .alias(to_name),
                # Days since the last holiday on or before the date, null when there is none
                (day - prev_days.gather(pl.lit(holiday_days).search_sorted(day, side="right")))
                .cast(pl.Float64)
                .alias(from_name),
            ]
            days_to, days_from = pl.col(to_name), pl.col(from_name)

            if "nearest_holiday_distance" in self.features:
                new_columns.append(
                    pl.min_horizontal(days_to, days_from).alias(f"{col}__nearest_holiday_distance")
                )
            if "days_to_holiday" in self.features:
                new_columns.append(days_to.fill_null(-1).alias(f"{col}__days_to_holiday"))
            if "days_from_holiday" in self.features:
                new_columns.append(days_from.fill_null(-1).alias(f"{col}__days_from_holiday"))

        drop = list(self._subset) if self.drop_columns else []
        lf = X.lazy()
        if distances:
            lf = lf.with_columns(distances)
            drop += [d.meta.output_name() for d in distances]
        lf = lf.with_columns(new_columns)
        if drop:
            lf = lf.drop(drop)
        return _collect_like(X, lf)
