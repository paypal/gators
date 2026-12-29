# SPDX-License-Identifier: Apache-2.0
import polars as pl
from pydantic import Field

from ..transformer._base_transformer import ColumnSelection
from ._base_clipper import _BaseClipper


class IQRClipper(_BaseClipper):
    """
    Clip numeric values based on Interquartile Range (IQR).

    This transformer caps values that fall outside the range
    [Q1 - n_iqrs*IQR, Q3 + n_iqrs*IQR], where Q1 and Q3 are the first and
    third quartiles, and IQR = Q3 - Q1. This is a robust method commonly
    used for outlier detection (n_iqrs=1.5 is the standard for box plots).

    Parameters
    ----------
    n_iqrs : float, default=1.5
        Number of IQRs beyond Q1/Q3 to use for clipping bounds.
        Must be a positive number. Common values:
        - 1.5: Standard box plot outlier threshold
        - 3.0: Extreme outlier threshold
    subset : list[str], polars selector or None, default=None
        List of numeric columns to clip. If None, all numeric columns are selected.
    inplace : bool, default=True
        If True, clip values in the original columns.
        If False, create new columns with suffix '__clip_iqr'.
    drop_columns : bool, default=True
        If inplace=False, whether to drop the original columns after clipping.
        Ignored when inplace=True.

    Examples
    --------
    >>> import polars as pl
    >>> from gators.clippers import IQRClipper

    >>> # Sample DataFrame with outliers
    >>> X = pl.DataFrame({
    ...     'A': [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 100.0],
    ...     'B': [-100.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0],
    ... })

    >>> # Clip using 1.5 IQRs (default, standard box plot threshold)
    >>> clipper = IQRClipper(inplace=False)
    >>> clipper.fit(X)
    IQRClipper(drop_columns=True, subset=None, inplace=False, n_iqrs=1.5)
    >>> transformed_X = clipper.transform(X)
    >>> print(transformed_X)
    shape: (12, 2)
    ┌─────────────┬─────────────┐
    │ A__clip_iqr ┆ B__clip_iqr │
    │ ---         ┆ ---         │
    │ f64         ┆ f64         │
    ╞═════════════╪═════════════╡
    │ 10.0        ┆ 4.5         │
    │ 11.0        ┆ 10.0        │
    │ 12.0        ┆ 11.0        │
    │ 13.0        ┆ 12.0        │
    │ 14.0        ┆ 13.0        │
    │ …           ┆ …           │
    │ 17.0        ┆ 16.0        │
    │ 18.0        ┆ 17.0        │
    │ 19.0        ┆ 18.0        │
    │ 20.0        ┆ 19.0        │
    │ 25.5        ┆ 20.0        │
    └─────────────┴─────────────┘

    >>> # More conservative clipping with 3 IQRs
    >>> clipper_3iqr = IQRClipper(n_iqrs=3.0, inplace=False)
    >>> clipper_3iqr.fit(X)
    IQRClipper(drop_columns=True, subset=None, inplace=False, n_iqrs=3.0)
    >>> transformed_X_3iqr = clipper_3iqr.transform(X)
    >>> print(transformed_X_3iqr)
    shape: (12, 2)
    ┌─────────────┬─────────────┐
    │ A__clip_iqr ┆ B__clip_iqr │
    │ ---         ┆ ---         │
    │ f64         ┆ f64         │
    ╞═════════════╪═════════════╡
    │ 10.0        ┆ -3.0        │
    │ 11.0        ┆ 10.0        │
    │ 12.0        ┆ 11.0        │
    │ 13.0        ┆ 12.0        │
    │ 14.0        ┆ 13.0        │
    │ …           ┆ …           │
    │ 17.0        ┆ 16.0        │
    │ 18.0        ┆ 17.0        │
    │ 19.0        ┆ 18.0        │
    │ 20.0        ┆ 19.0        │
    │ 33.0        ┆ 20.0        │
    └─────────────┴─────────────┘
    """

    n_iqrs: float = Field(default=1.5, gt=0.0)
    subset: ColumnSelection | None = None

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> "IQRClipper":
        """Fit the transformer by computing IQR-based clipping bounds.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame with numeric columns.
        y : pl.Series, default=None
            Target series (not used, present for sklearn compatibility).

        Returns
        -------
        IQRClipper
            The fitted transformer instance.
        """
        if not self._subset:
            self._subset = [
                col
                for col, dtype in zip(X.columns, X.dtypes, strict=False)
                if dtype not in [pl.String, pl.Boolean]
            ]

        if not self.inplace:
            self._column_mapping = {col: [f"{col}__clip_iqr"] for col in self._subset}
            self._output_dtypes = {
                new: X.schema[old] for old, news in self._column_mapping.items() for new in news
            }

        if not self._subset:  # no numeric column to clip
            self._clip_bounds = {}
            return self

        # Compute Q1 and Q3 for all columns in a single operation
        exprs = []
        for col in self._subset:
            exprs.append(pl.col(col).drop_nulls().quantile(0.25).alias(f"{col}_q1"))
            exprs.append(pl.col(col).drop_nulls().quantile(0.75).alias(f"{col}_q3"))

        stats = X.select(exprs).to_dicts()[0]

        # Calculate IQR and clipping bounds for each column
        for col in self._subset:
            q1 = stats[f"{col}_q1"]
            q3 = stats[f"{col}_q3"]
            iqr = q3 - q1

            # Clipping bounds: [Q1 - n_iqrs*IQR, Q3 + n_iqrs*IQR]
            lower_bound = q1 - self.n_iqrs * iqr
            upper_bound = q3 + self.n_iqrs * iqr
            self._clip_bounds[col] = (lower_bound, upper_bound)

        return self
