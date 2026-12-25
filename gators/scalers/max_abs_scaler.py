# SPDX-License-Identifier: Apache-2.0
import polars as pl
from pydantic import PrivateAttr

from ..transformer._base_transformer import ColumnSelection, _BaseTransformer


class MaxAbsScaler(_BaseTransformer):
    """
    Scales numeric features by their maximum absolute value.

    Each feature is divided by the largest absolute value observed during fitting,
    so the result lies in [-1, 1]. The data is not shifted, which keeps zeros at
    zero (sparsity is preserved). A column whose values are all zero or null is
    left unchanged. Equivalent to ``sklearn.preprocessing.MaxAbsScaler``.

    Parameters
    ----------
    subset : list[str], polars selector or None, default=None
        Columns to scale. If None, all numeric columns are selected.
    inplace : bool, default=True
        If True, scale values in the original columns (keep original column names).
        If False, create new columns with suffix ``__maxabs_scale``.
    drop_columns : bool, default=True
        If ``inplace=False``, whether to drop the original columns after scaling.
        Ignored when ``inplace=True``.

    Examples
    --------
    >>> import polars as pl
    >>> from gators.scalers import MaxAbsScaler
    >>> X = pl.DataFrame({"A": [-4.0, 0.0, 2.0], "B": [1.0, 5.0, 10.0]})
    >>> scaler = MaxAbsScaler().fit(X)
    >>> print(scaler.transform(X))
    shape: (3, 2)
    ┌──────┬─────┐
    │ A    ┆ B   │
    │ ---  ┆ --- │
    │ f64  ┆ f64 │
    ╞══════╪═════╡
    │ -1.0 ┆ 0.1 │
    │ 0.0  ┆ 0.5 │
    │ 0.5  ┆ 1.0 │
    └──────┴─────┘
    """

    subset: ColumnSelection | None = None
    inplace: bool = True
    drop_columns: bool = True
    _scale: dict[str, float] = PrivateAttr(default_factory=dict)
    _column_mapping: dict[str, list[str]] = PrivateAttr(default_factory=dict)

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> "MaxAbsScaler":
        """Fit the transformer by computing the maximum absolute value of each column.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame to fit.
        y : pl.Series, default=None
            Target series (not used, present for sklearn compatibility).

        Returns
        -------
        MaxAbsScaler
            The fitted transformer instance.
        """
        if not self._subset:
            self._subset = [col for col, dtype in X.schema.items() if dtype.is_numeric()]
        self._column_mapping = {}
        if not self.inplace:
            self._column_mapping = {col: [f"{col}__maxabs_scale"] for col in self._subset}
            self._output_dtypes = {
                new: X.schema[old] for old, news in self._column_mapping.items() for new in news
            }
        stats = (
            X.select([pl.col(c).abs().max() for c in self._subset]).row(0) if self._subset else ()
        )
        self._scale = {
            col: 1.0 / float(max_abs) if max_abs else 1.0
            for col, max_abs in zip(self._subset, stats, strict=True)
        }
        return self

    @property
    def max_abs_(self) -> dict[str, float]:
        """Maximum absolute value of each column seen in ``fit`` (1.0 for all-zero columns).

        Raises
        ------
        NotFittedError
            If the transformer has not been fitted yet.
        """
        self.check_is_fitted()
        return {col: 1.0 / scale for col, scale in self._scale.items()}

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Transform the input DataFrame by dividing each column by its maximum absolute value.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame to transform.

        Returns
        -------
        pl.DataFrame
            Transformed DataFrame with scaled columns.
        """
        assert self._subset is not None
        if self.inplace:
            return X.with_columns([(pl.col(c) * self._scale[c]).alias(c) for c in self._subset])
        X = X.with_columns(
            [(pl.col(c) * self._scale[c]).alias(new) for c, [new] in self._column_mapping.items()]
        )
        if self.drop_columns:
            return X.drop(self._subset)
        return X

    def inverse_transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Reverse the max-abs scaling.

        Parameters
        ----------
        X : pl.DataFrame
            DataFrame with scaled columns (output of ``transform``).

        Returns
        -------
        pl.DataFrame
            DataFrame with columns restored to their original scale.
        """
        assert self._subset is not None
        if self.inplace:
            return X.with_columns(
                [(pl.col(c) / self._scale[c]).alias(c) for c in self._subset if c in X.columns]
            )
        reverse_map = {v: k for k, values in self._column_mapping.items() for v in values}
        X = X.with_columns(
            [
                (pl.col(new) / self._scale[orig]).alias(orig)
                for new, orig in reverse_map.items()
                if new in X.columns
            ]
        )
        if self.drop_columns:
            return X.drop([c for c in reverse_map if c in X.columns])
        return X
