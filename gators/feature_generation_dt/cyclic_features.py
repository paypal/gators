# SPDX-License-Identifier: Apache-2.0
from collections.abc import Callable
from math import pi
from typing import Any

import polars as pl
from pydantic import PrivateAttr, ValidationInfo, field_validator

from ..transformer._base_transformer import ColumnSelection, _BaseTransformer, _schema

COMPONENT_FUNCTIONS: dict[str, Callable[[Any], Any]] = {
    "semester": lambda x: pl.when(x.dt.quarter() <= 2).then(1).otherwise(2),
    "quarter": lambda x: x.dt.quarter(),
    "month": lambda x: x.dt.month(),
    "week": lambda x: x.dt.week(),
    "day_of_week": lambda x: x.dt.weekday(),
    "day_of_month": lambda x: x.dt.day(),
    "day_of_year": lambda x: x.dt.ordinal_day(),
    "hour": lambda x: x.dt.hour(),
    "minute": lambda x: x.dt.minute(),
    "second": lambda x: x.dt.second(),
}

TWO_PI = 2 * pi

CYCLIC_FACTORS: dict[str, float] = {
    "month": TWO_PI / 12.0,
    "quarter": TWO_PI / 4.0,
    "semester": TWO_PI / 2.0,
    "week": TWO_PI / 52.0,
    "day_of_week": TWO_PI / 7.0,
    "day_of_year": TWO_PI / 366.0,
    "hour": TWO_PI / 24.0,
    "minute": TWO_PI / 60.0,
    "second": TWO_PI / 60.0,
}


class CyclicFeatures(_BaseTransformer):
    """
    Generates cyclic features from datetime columns using sine transformations with multiple phase angles.

    Cyclic features are useful for representing periodic temporal patterns (e.g., month, hour)
    where the start and end of the cycle should be close in feature space.

    Parameters
    ----------
    subset : list[str], polars selector or None, optional
        List of datetime columns to extract features from. If None, all datetime columns
        in the dataframe will be used, by default None.
    components : list[str]
        List of date and time components to extract cyclic features from.
        Valid values: 'semester', 'quarter', 'month', 'week', 'day_of_week',
        'day_of_month', 'day_of_year', 'hour', 'minute', 'second'.
    angles : list[float]
        List of phase shift angles in degrees. For each component, a sine feature will be
        generated for each angle. For example, [0, 45, 90, 135, 180] will create five features
        with 0°, 45°, 90°, 135°, and 180° phase shifts.
    drop_columns : bool, optional
        Whether to drop the original datetime columns after feature extraction, by default False.

    Examples
    --------
    >>> from gators.feature_generation_dt import CyclicFeatures
    >>> import polars as pl

    >>> X ={'date': ['2023-01-01', '2023-02-01', '2023-03-01'],
    ...         'datetime': ['2023-01-01T00:00:00', '2023-02-01T12:00:00', '2023-03-01T23:59:59']}
    >>> X = pl.DataFrame(X).with_columns([
    ...     pl.col('date').str.strptime(pl.Date, '%Y-%m-%d'),
    ...     pl.col('datetime').str.strptime(pl.Datetime, '%Y-%m-%dT%H:%M:%S')
    ... ])

    # Example: Generate cyclic features for month with multiple angles
    >>> transformer = CyclicFeatures(subset=['date'], components=['month'], angles=[0, 45, 90, 135, 180], drop_columns=False)
    >>> _ = transformer.fit(X)
    >>> result = transformer.transform(X)
    >>> result.with_columns(pl.col(pl.Float64).round(6))
    shape: (3, 7)
    ┌────────────┬──────────────┬──────────────┬─────────────┬─────────────┬─────────────┬─────────────┐
    │ date       ┆ datetime     ┆ date__month_ ┆ date__month ┆ date__month ┆ date__month ┆ date__month │
    │ ---        ┆ ---          ┆ _sin0        ┆ __sin45     ┆ __sin90     ┆ __sin135    ┆ __sin180    │
    │ date       ┆ datetime[μs] ┆ ---          ┆ ---         ┆ ---         ┆ ---         ┆ ---         │
    │            ┆              ┆ f64          ┆ f64         ┆ f64         ┆ f64         ┆ f64         │
    ╞════════════╪══════════════╪══════════════╪═════════════╪═════════════╪═════════════╪═════════════╡
    │ 2023-01-01 ┆ 2023-01-01   ┆ 0.5          ┆ 0.965926    ┆ 0.866025    ┆ 0.258819    ┆ -0.5        │
    │            ┆ 00:00:00     ┆              ┆             ┆             ┆             ┆             │
    │ 2023-02-01 ┆ 2023-02-01   ┆ 0.866025     ┆ 0.965926    ┆ 0.5         ┆ -0.258819   ┆ -0.866025   │
    │            ┆ 12:00:00     ┆              ┆             ┆             ┆             ┆             │
    │ 2023-03-01 ┆ 2023-03-01   ┆ 1.0          ┆ 0.707107    ┆ 0.0         ┆ -0.707107   ┆ -1.0        │
    │            ┆ 23:59:59     ┆              ┆             ┆             ┆             ┆             │
    └────────────┴──────────────┴──────────────┴─────────────┴─────────────┴─────────────┴─────────────┘
    """

    subset: ColumnSelection | None = None
    components: list[str]
    angles: list[float]
    drop_columns: bool = False
    _dt_units: dict[str, str] = PrivateAttr(default_factory=dict)
    _column_mapping: dict[str, list[str]] = PrivateAttr(default_factory=dict)

    @field_validator("components")
    def check_components(cls, components, info: ValidationInfo):
        valid_components = list(CYCLIC_FACTORS.keys()) + ["day_of_month"]
        for component in components:
            if component not in valid_components:
                raise ValueError(
                    f"{component} is not a valid cyclic component. "
                    f"Valid components are: {valid_components}"
                )
        return components

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> "CyclicFeatures":
        """Fit the transformer.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame.
        y : pl.Series, default=None
            Target variable. Not used, present here for compatibility.

        Returns
        -------
        CyclicFeatures
            Fitted transformer instance.
        """
        if not self._subset:
            self._subset = [
                col for col, dtype in X.schema.items() if dtype == pl.Datetime or dtype == pl.Date
            ]

        for col in self._subset:
            dtype = X.schema[col]
            self._dt_units[col] = dtype.time_unit if hasattr(dtype, 'time_unit') else 'date'

        cyclic_comps = [comp for comp in self.components if comp in CYCLIC_FACTORS]
        output_comps = cyclic_comps + (["day_of_month"] if "day_of_month" in self.components else [])
        angle_ints = [
            int(angle) if angle == int(angle) else round(angle, 2) for angle in self.angles
        ]
        self._column_mapping = {
            col: [f"{col}__{comp}__sin{ai}" for comp in output_comps for ai in angle_ints]
            for col in self._subset
        }
        self._output_dtypes = {
            new: pl.Float64 for names in self._column_mapping.values() for new in names
        }

        return self

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Transform the input DataFrame by extracting cyclic features.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame to transform.

        Returns
        -------
        pl.DataFrame
            Transformed DataFrame with cyclic features (sine and cosine).
        """
        if self._subset is None:
            return X  # pragma: no cover

        # Parse string columns only; Date and Datetime columns are used as they are
        datetime_conversions = []
        schema = _schema(X)
        for col in self._subset:
            if schema[col] == pl.String:
                datetime_conversions.append(pl.col(col).str.to_datetime().alias(col))

        if datetime_conversions:
            X = X.with_columns(datetime_conversions)

        # Extract base components (ordinal values)
        all_features = [
            COMPONENT_FUNCTIONS[comp](pl.col(col)).alias(f"{col}__{comp}")
            for col in self._subset
            for comp in self.components
        ]

        # Add days_in_month for day_of_month cyclic features
        if "day_of_month" in self.components:
            all_features.extend(
                [
                    pl.col(col).dt.month_end().dt.day().alias(f"{col}__days_in_month")
                    for col in self._subset
                ]
            )

        X = X.with_columns(all_features)

        # Pre-filter cyclic components to avoid repeated checks
        cyclic_comps = [comp for comp in self.components if comp in CYCLIC_FACTORS]

        # Convert angles to radians
        angles_rad = [angle * pi / 180 for angle in self.angles]

        # Build complete cyclic features list in one go
        cyclic_features = []

        # Sin features for standard cyclic components with phase shifts
        for col in self._subset:
            for comp in cyclic_comps:
                for angle_deg, angle_rad in zip(self.angles, angles_rad, strict=False):
                    angle_int = (
                        int(angle_deg) if angle_deg == int(angle_deg) else round(angle_deg, 2)
                    )
                    cyclic_features.append(
                        (CYCLIC_FACTORS[comp] * pl.col(f"{col}__{comp}") + angle_rad)
                        .sin()
                        .alias(f"{col}__{comp}__sin{angle_int}")
                    )

        # Special handling for day_of_month
        if "day_of_month" in self.components:
            comp = "day_of_month"
            factor = 2 * pi

            for col in self._subset:
                for angle_deg, angle_rad in zip(self.angles, angles_rad, strict=False):
                    angle_int = (
                        int(angle_deg) if angle_deg == int(angle_deg) else round(angle_deg, 2)
                    )
                    cyclic_features.append(
                        (
                            factor * pl.col(f"{col}__{comp}") / pl.col(f"{col}__days_in_month")
                            + angle_rad
                        )
                        .sin()
                        .alias(f"{col}__{comp}__sin{angle_int}")
                    )

        X = X.with_columns(cyclic_features)

        # Drop base ordinal columns
        columns_to_drop = [f"{col}__{comp}" for col in self._subset for comp in self.components]

        # Drop temporary days_in_month columns
        if "day_of_month" in self.components:
            columns_to_drop.extend([f"{col}__days_in_month" for col in self._subset])

        X = X.drop(columns_to_drop)

        return X.drop(self._subset) if (self.drop_columns and self._subset is not None) else X
