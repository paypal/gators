# SPDX-License-Identifier: Apache-2.0
import polars as pl
from pydantic import Field

from ..transformer._base_transformer import ColumnSelection
from ._base_clipper import _BaseClipper


class GaussianClipper(_BaseClipper):
    """
    Clip numeric values to mean ± n standard deviations.

    This transformer caps values that are smaller than mean - n*std or larger
    than mean + n*std, where n is the number of standard deviations (n_sigmas).
    Values outside this range are clipped to the boundary values.

    Parameters
    ----------
    n_sigmas : int, default=3
        Number of standard deviations to use for clipping bounds.
        Must be a positive integer.
    subset : list[str], polars selector or None, default=None
        List of numeric columns to clip. If None, all numeric columns are selected.
    inplace : bool, default=True
        If True, clip values in the original columns.
        If False, create new columns with suffix '__clip_gaussian'.
    drop_columns : bool, default=True
        If inplace=False, whether to drop the original columns after clipping.
        Ignored when inplace=True.

    Examples
    --------
    >>> import polars as pl
    >>> from gators.clippers import GaussianClipper

    >>> # Sample DataFrame with outliers
    >>> X = pl.DataFrame({
    ...     'A': [1.0, 2.0, 3.0, 4.0, 100.0],  # 100.0 is an outlier
    ...     'B': [-50.0, 5.0, 6.0, 7.0, 8.0],  # -50.0 is an outlier
    ...     'C': [10.0, 20.0, 30.0, 40.0, 50.0]
    ... })

    >>> # Clip using 3 standard deviations (default)
    >>> clipper = GaussianClipper(inplace=False)
    >>> clipper.fit(X)
    GaussianClipper(drop_columns=True, subset=None, inplace=False, n_sigmas=3)
    >>> transformed_X = clipper.transform(X)
    >>> print(transformed_X)
    shape: (5, 3)
    ┌──────────────────┬──────────────────┬──────────────────┐
    │ A__clip_gaussian ┆ B__clip_gaussian ┆ C__clip_gaussian │
    │ ---              ┆ ---              ┆ ---              │
    │ f64              ┆ f64              ┆ f64              │
    ╞══════════════════╪══════════════════╪══════════════════╡
    │ 1.0              ┆ -50.0            ┆ 10.0             │
    │ 2.0              ┆ 5.0              ┆ 20.0             │
    │ 3.0              ┆ 6.0              ┆ 30.0             │
    │ 4.0              ┆ 7.0              ┆ 40.0             │
    │ 100.0            ┆ 8.0              ┆ 50.0             │
    └──────────────────┴──────────────────┴──────────────────┘

    With 5 rows, no value can lie more than 1.79 sample standard deviations from the mean,
    so the default of 3 leaves this frame unchanged. One standard deviation clips the outliers:

    >>> clipper_2sigma = GaussianClipper(n_sigmas=1, inplace=False)
    >>> clipper_2sigma.fit(X)
    GaussianClipper(drop_columns=True, subset=None, inplace=False, n_sigmas=1)
    >>> transformed_X_2sigma = clipper_2sigma.transform(X)
    >>> print(transformed_X_2sigma)
    shape: (5, 3)
    ┌──────────────────┬──────────────────┬──────────────────┐
    │ A__clip_gaussian ┆ B__clip_gaussian ┆ C__clip_gaussian │
    │ ---              ┆ ---              ┆ ---              │
    │ f64              ┆ f64              ┆ f64              │
    ╞══════════════════╪══════════════════╪══════════════════╡
    │ 1.0              ┆ -30.092291       ┆ 14.188612        │
    │ 2.0              ┆ 5.0              ┆ 20.0             │
    │ 3.0              ┆ 6.0              ┆ 30.0             │
    │ 4.0              ┆ 7.0              ┆ 40.0             │
    │ 65.617657        ┆ 8.0              ┆ 45.811388        │
    └──────────────────┴──────────────────┴──────────────────┘

    >>> # Clip with drop_columns=False to keep original columns
    >>> clipper_no_drop = GaussianClipper(n_sigmas=1, drop_columns=False, inplace=False)
    >>> clipper_no_drop.fit(X)
    GaussianClipper(drop_columns=False, subset=None, inplace=False, n_sigmas=1)
    >>> transformed_X_no_drop = clipper_no_drop.transform(X)
    >>> print(transformed_X_no_drop)
    shape: (5, 6)
    ┌───────┬───────┬──────┬──────────────────┬──────────────────┬──────────────────┐
    │ A     ┆ B     ┆ C    ┆ A__clip_gaussian ┆ B__clip_gaussian ┆ C__clip_gaussian │
    │ ---   ┆ ---   ┆ ---  ┆ ---              ┆ ---              ┆ ---              │
    │ f64   ┆ f64   ┆ f64  ┆ f64              ┆ f64              ┆ f64              │
    ╞═══════╪═══════╪══════╪══════════════════╪══════════════════╪══════════════════╡
    │ 1.0   ┆ -50.0 ┆ 10.0 ┆ 1.0              ┆ -30.092291       ┆ 14.188612        │
    │ 2.0   ┆ 5.0   ┆ 20.0 ┆ 2.0              ┆ 5.0              ┆ 20.0             │
    │ 3.0   ┆ 6.0   ┆ 30.0 ┆ 3.0              ┆ 6.0              ┆ 30.0             │
    │ 4.0   ┆ 7.0   ┆ 40.0 ┆ 4.0              ┆ 7.0              ┆ 40.0             │
    │ 100.0 ┆ 8.0   ┆ 50.0 ┆ 65.617657        ┆ 8.0              ┆ 45.811388        │
    └───────┴───────┴──────┴──────────────────┴──────────────────┴──────────────────┘

    >>> # Clip only a subset of columns
    >>> clipper_subset = GaussianClipper(n_sigmas=1, subset=['A'], inplace=False)
    >>> clipper_subset.fit(X)
    GaussianClipper(drop_columns=True, subset=['A'], inplace=False, n_sigmas=1)
    >>> transformed_X_subset = clipper_subset.transform(X)
    >>> print(transformed_X_subset)
    shape: (5, 3)
    ┌───────┬──────┬──────────────────┐
    │ B     ┆ C    ┆ A__clip_gaussian │
    │ ---   ┆ ---  ┆ ---              │
    │ f64   ┆ f64  ┆ f64              │
    ╞═══════╪══════╪══════════════════╡
    │ -50.0 ┆ 10.0 ┆ 1.0              │
    │ 5.0   ┆ 20.0 ┆ 2.0              │
    │ 6.0   ┆ 30.0 ┆ 3.0              │
    │ 7.0   ┆ 40.0 ┆ 4.0              │
    │ 8.0   ┆ 50.0 ┆ 65.617657        │
    └───────┴──────┴──────────────────┘

    >>> # Clip inplace (modifies original columns)
    >>> clipper_inplace = GaussianClipper(n_sigmas=1, inplace=True)
    >>> clipper_inplace.fit(X)
    GaussianClipper(drop_columns=True, subset=None, inplace=True, n_sigmas=1)
    >>> transformed_X_inplace = clipper_inplace.transform(X)
    >>> print(transformed_X_inplace)
    shape: (5, 3)
    ┌───────────┬────────────┬───────────┐
    │ A         ┆ B          ┆ C         │
    │ ---       ┆ ---        ┆ ---       │
    │ f64       ┆ f64        ┆ f64       │
    ╞═══════════╪════════════╪═══════════╡
    │ 1.0       ┆ -30.092291 ┆ 14.188612 │
    │ 2.0       ┆ 5.0        ┆ 20.0      │
    │ 3.0       ┆ 6.0        ┆ 30.0      │
    │ 4.0       ┆ 7.0        ┆ 40.0      │
    │ 65.617657 ┆ 8.0        ┆ 45.811388 │
    └───────────┴────────────┴───────────┘
    """

    n_sigmas: int = Field(default=3, ge=1)
    subset: ColumnSelection | None = None

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> "GaussianClipper":
        """Fit the transformer by computing clipping bounds for each column.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame with numeric columns.
        y : pl.Series, default=None
            Target series (not used, present for sklearn compatibility).

        Returns
        -------
        GaussianClipper
            The fitted transformer instance.
        """
        if not self._subset:
            self._subset = [
                col
                for col, dtype in zip(X.columns, X.dtypes, strict=False)
                if dtype not in [pl.String, pl.Boolean]
            ]

        if not self.inplace:
            self._column_mapping = {col: [f"{col}__clip_gaussian"] for col in self._subset}
            self._output_dtypes = {
                new: X.schema[old] for old, news in self._column_mapping.items() for new in news
            }

        if not self._subset:  # no numeric column to clip
            self._clip_bounds = {}
            return self

        # Compute mean and std for each column in a single pass
        stats = X.select(
            [pl.col(c).mean().alias(f"{c}_mean") for c in self._subset]
            + [pl.col(c).std().alias(f"{c}_std") for c in self._subset]
        ).row(0)

        # Extract means and stds
        n_cols = len(self._subset)
        means = stats[:n_cols]
        stds = stats[n_cols:]

        # Compute clipping bounds: [mean - n*std, mean + n*std]
        self._clip_bounds = {
            col: (mean - self.n_sigmas * std, mean + self.n_sigmas * std)
            for col, mean, std in zip(self._subset, means, stds, strict=False)
        }

        return self
