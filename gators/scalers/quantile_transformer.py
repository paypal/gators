# SPDX-License-Identifier: Apache-2.0
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal

import numpy as np
import polars as pl
from pydantic import Field, PrivateAttr

from ..transformer._base_transformer import ColumnSelection, _BaseTransformer
from ..transformer._weights import weighted_quantiles, weighted_rows

# Same constant as sklearn: values this close to the fitted bounds map to the bounds,
# and the normal output is clipped to norm.ppf(BOUNDS_THRESHOLD) and its mirror.
BOUNDS_THRESHOLD = 1e-7


def _transform_column(
    values: np.ndarray,
    quantiles: np.ndarray,
    references: np.ndarray,
    output_distribution: str,
    inverse: bool,
) -> np.ndarray:
    """Map one column through its fitted quantiles (port of sklearn's ``_transform_col``)."""
    from scipy import stats  # scipy ships with scikit-learn, a core dependency

    x = values.astype(np.float64, copy=True)
    normal = output_distribution == "normal"
    if inverse:
        lower_x, upper_x, lower_y, upper_y = 0.0, 1.0, quantiles[0], quantiles[-1]
        if normal:
            x = stats.norm.cdf(x)
    else:
        lower_x, upper_x, lower_y, upper_y = quantiles[0], quantiles[-1], 0.0, 1.0
    with np.errstate(invalid="ignore"):
        if normal:
            lower_idx = x - BOUNDS_THRESHOLD < lower_x
            upper_idx = x + BOUNDS_THRESHOLD > upper_x
        else:
            lower_idx = x == lower_x
            upper_idx = x == upper_x
    finite = ~np.isnan(x)
    if inverse:
        x[finite] = np.interp(x[finite], references, quantiles)
    else:
        # Average the ascending and descending interpolations so that repeated
        # quantiles (repeated values in the data) map to the middle of their range.
        x[finite] = 0.5 * (
            np.interp(x[finite], quantiles, references)
            - np.interp(-x[finite], -quantiles[::-1], -references[::-1])
        )
    x[upper_idx] = upper_y
    x[lower_idx] = lower_y
    if normal and not inverse:
        with np.errstate(invalid="ignore", divide="ignore"):
            x = stats.norm.ppf(x)
        eps = BOUNDS_THRESHOLD - np.spacing(1)
        x = np.clip(x, stats.norm.ppf(eps), stats.norm.ppf(1 - eps))
    return x


def _column_quantiles(X: pl.DataFrame, columns: list[str], references: np.ndarray) -> np.ndarray:
    """Quantiles of each column at ``references``, ignoring nulls and NaNs.

    Gives exactly ``np.nanpercentile(data, references * 100, axis=0)`` (linear method),
    but sorts the columns once, in parallel, in Polars instead of partitioning per
    quantile. The result is made monotonic (numpy issue 14685).
    """
    data = X.select(
        [pl.col(c).cast(pl.Float64).fill_nan(None).sort(nulls_last=True) for c in columns]
    )
    counts = data.select(pl.all().count()).row(0)
    sorted_values = data.to_numpy()
    # nanpercentile divides the percentages by 100 again: match its rounding.
    virtual = (references * 100) / 100
    quantiles = np.full((len(references), len(columns)), np.nan)
    for j, m in enumerate(counts):
        if not m:
            continue  # all-null column: NaN quantiles
        values = sorted_values[:m, j]
        index = virtual * (m - 1)
        lower = np.floor(index).astype(np.intp)
        upper = np.minimum(lower + 1, m - 1)
        weight = index - lower
        a, b = values[lower], values[upper]
        diff = b - a
        # numpy's _lerp: interpolate from the nearer end for accuracy.
        quantiles[:, j] = np.where(weight >= 0.5, b - diff * (1 - weight), a + diff * weight)
    return np.maximum.accumulate(quantiles)


class QuantileTransformer(_BaseTransformer):
    """
    Maps numeric features to a uniform or normal distribution using their quantiles.

    ``fit`` stores ``n_quantiles`` evenly spaced quantiles of each column. ``transform``
    maps each value to its position among those quantiles by linear interpolation,
    which gives values in [0, 1] (``output_distribution="uniform"``), then optionally
    applies the inverse normal CDF (``output_distribution="normal"``). The mapping is
    monotonic, robust to outliers and spreads out the most frequent values. Values
    outside the fitted range map to the bounds.

    The quantiles are those of ``np.nanpercentile`` (linear interpolation), computed
    from all rows. This matches ``sklearn.preprocessing.QuantileTransformer`` without
    subsampling up to scikit-learn 1.9; later versions compute the quantiles with
    another method and don't cap their number at the number of rows.

    Parameters
    ----------
    n_quantiles : int, default=1000
        Number of quantiles to compute. Capped at the number of rows seen in ``fit``.
    output_distribution : {"uniform", "normal"}, default="uniform"
        Marginal distribution of the transformed data.
    subset : list[str], polars selector or None, default=None
        Columns to transform. If None, all numeric columns are selected.
    inplace : bool, default=True
        If True, transform values in the original columns (keep original column names).
        If False, create new columns with suffix ``__quantile``.
    drop_columns : bool, default=True
        If ``inplace=False``, whether to drop the original columns after transformation.
        Ignored when ``inplace=True``.

    Examples
    --------
    >>> import polars as pl
    >>> from gators.scalers import QuantileTransformer
    >>> X = pl.DataFrame({"A": [1.0, 2.0, 3.0, 100.0, 5.0]})
    >>> transformer = QuantileTransformer(n_quantiles=5).fit(X)
    >>> transformer.transform(X)["A"].to_list()
    [0.0, 0.25, 0.5, 1.0, 0.75]

    Map to a standard normal distribution instead:

    >>> QuantileTransformer(n_quantiles=5, output_distribution="normal").fit_transform(X)["A"].round(3).to_list()
    [-5.199, -0.674, 0.0, 5.199, 0.674]

    Notes
    -----
    Nulls stay null and NaNs stay NaN. The transformed columns are Float64.
    """

    n_quantiles: int = Field(default=1000, ge=2)
    output_distribution: Literal["uniform", "normal"] = "uniform"
    subset: ColumnSelection | None = None
    inplace: bool = True
    drop_columns: bool = True
    _quantiles: dict[str, list[float]] = PrivateAttr(default_factory=dict)
    _references: list[float] = PrivateAttr(default_factory=list)
    _column_mapping: dict[str, list[str]] = PrivateAttr(default_factory=dict)

    def fit(
        self, X: pl.DataFrame, y: pl.Series | None = None, sample_weight: Any = None
    ) -> "QuantileTransformer":
        """Fit the transformer by computing the quantiles of each column.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame to fit.
        y : pl.Series, default=None
            Target series (not used, present for sklearn compatibility).
        sample_weight : array-like of float, default=None
            One non-negative weight per row; a row of weight 0 is ignored. If None, every
            row counts equally.

        Returns
        -------
        QuantileTransformer
            The fitted transformer instance.
        """
        weights = None
        if sample_weight is not None:
            X, y, weights = weighted_rows(X, y, sample_weight)
        if not self._subset:
            self._subset = [col for col, dtype in X.schema.items() if dtype.is_numeric()]
        self._column_mapping = {}
        if not self.inplace:
            self._column_mapping = {col: [f"{col}__quantile"] for col in self._subset}
        self._output_dtypes = {
            self._column_mapping.get(col, [col])[0]: pl.Float64 for col in self._subset
        }
        n_quantiles = max(1, min(self.n_quantiles, X.height))
        references = np.linspace(0, 1, n_quantiles, endpoint=True)
        self._references = references.tolist()
        if not self._subset:
            self._quantiles = {}
            return self
        if weights is None:
            quantiles = _column_quantiles(X, self._subset, references)
        else:
            quantiles = np.column_stack(
                [weighted_quantiles(X[col], weights, references) for col in self._subset]
            )
        self._quantiles = {
            col: quantiles[:, i].tolist() for i, col in enumerate(self._subset)
        }
        return self

    @property
    def quantiles_(self) -> dict[str, list[float]]:
        """Quantiles of each column computed by ``fit``, matching ``references_``.

        Raises
        ------
        NotFittedError
            If the transformer has not been fitted yet.
        """
        self.check_is_fitted()
        return {col: list(q) for col, q in self._quantiles.items()}

    @property
    def references_(self) -> list[float]:
        """Evenly spaced probabilities in [0, 1] at which the quantiles were computed.

        Raises
        ------
        NotFittedError
            If the transformer has not been fitted yet.
        """
        self.check_is_fitted()
        return list(self._references)

    def _map_exprs(
        self, X: pl.DataFrame, pairs: list[tuple[str, str, str]], inverse: bool
    ) -> list[pl.Expr]:
        """Map ``(fitted column, source column, output name)`` triples through the quantiles.

        The columns are mapped in parallel threads (``np.interp`` and scipy's normal
        CDF/PPF release the GIL); nulls stay null.
        """
        if not pairs:
            return []
        references = np.asarray(self._references)
        data = X.select(
            [pl.col(src).cast(pl.Float64).fill_null(float("nan")) for _, src, _ in pairs]
        ).to_numpy()

        def _run(j: int) -> np.ndarray:
            col = pairs[j][0]
            return _transform_column(
                data[:, j],
                np.asarray(self._quantiles[col]),
                references,
                self.output_distribution,
                inverse=inverse,
            )

        workers = min(len(pairs), os.cpu_count() or 1)
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                mapped = list(pool.map(_run, range(len(pairs))))
        else:
            mapped = [_run(0)]
        return [
            pl.when(pl.col(src).is_null())
            .then(None)
            .otherwise(pl.lit(pl.Series(name, values, dtype=pl.Float64)))
            .alias(name)
            for (_, src, name), values in zip(pairs, mapped, strict=True)
        ]

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Transform the input DataFrame by mapping each column through its quantiles.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame to transform.

        Returns
        -------
        pl.DataFrame
            Transformed DataFrame.
        """
        assert self._subset is not None
        if self.inplace:
            return X.with_columns(
                self._map_exprs(X, [(c, c, c) for c in self._subset], inverse=False)
            )
        X = X.with_columns(
            self._map_exprs(
                X, [(c, c, new) for c, [new] in self._column_mapping.items()], inverse=False
            )
        )
        if self.drop_columns:
            return X.drop(self._subset)
        return X

    def inverse_transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Map transformed values back to the original scale through the quantiles.

        Parameters
        ----------
        X : pl.DataFrame
            DataFrame with transformed columns (output of ``transform``).

        Returns
        -------
        pl.DataFrame
            DataFrame with columns restored to their original scale. Values that were
            outside the fitted range come back clipped to that range.
        """
        assert self._subset is not None
        if self.inplace:
            return X.with_columns(
                self._map_exprs(
                    X, [(c, c, c) for c in self._subset if c in X.columns], inverse=True
                )
            )
        reverse_map = {v: k for k, values in self._column_mapping.items() for v in values}
        X = X.with_columns(
            self._map_exprs(
                X,
                [(orig, new, orig) for new, orig in reverse_map.items() if new in X.columns],
                inverse=True,
            )
        )
        if self.drop_columns:
            return X.drop([c for c in reverse_map if c in X.columns])
        return X
