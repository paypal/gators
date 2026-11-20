# SPDX-License-Identifier: Apache-2.0
from typing import Any, Literal

import polars as pl
from pydantic import Field, PrivateAttr
from sklearn.base import clone

from ..data_cleaning.drop_missing_rows import _missing
from ..transformer._base_transformer import (
    _BaseTransformer,
    _keep_all_rows,
    _RowFilterMixin,
    _schema,
)
from ._base_clipper import _BaseClipper
from .iqr_clipper import IQRClipper


class OutlierTrimmer(_RowFilterMixin, _BaseTransformer):
    """
    Remove rows with values outside the bounds fitted by a clipper.

    The clippers cap values at fitted bounds; ``OutlierTrimmer`` drops the rows instead.
    It fits a copy of ``clipper`` and uses the bounds it computed, so every clipping
    method (Gaussian, IQR, MAD, quantile or custom bounds) is available for trimming.
    The equivalent of ``feature_engine.outliers.OutlierTrimmer``.

    Parameters
    ----------
    clipper : CustomClipper, GaussianClipper, IQRClipper, MADClipper or QuantileClipper, \
default=IQRClipper()
        Clipper whose bounds define outliers. Its ``subset`` selects the checked columns
        and its other parameters set the bounds; its ``inplace`` and ``drop_columns`` are
        not used. It is cloned before fitting, so the instance passed is left unfitted.
    tail : {'both', 'left', 'right'}, default='both'
        Drop rows below the lower bound and above the upper bound ('both'), only below
        the lower bound ('left') or only above the upper bound ('right').

    Notes
    -----
    A row is dropped if any checked column is out of bounds. Missing values (null, or
    NaN in float columns) are not outliers: those rows are kept. Use
    ``transform_x_y(X, y)`` to get the kept rows of ``y`` as well; ``gators.Pipeline``
    does this in ``fit``, ``fit_transform`` and ``transform_x_y``. ``transform(X)``
    removes rows at inference too. There is no ONNX converter: removing rows cannot be
    expressed row by row.

    Examples
    --------
    >>> import polars as pl
    >>> from gators.clippers import IQRClipper, OutlierTrimmer
    >>> X = pl.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 100.0], "b": [5, 6, 7, 8, 9]})
    >>> y = pl.Series("y", [0, 1, 0, 1, 1])
    >>> trimmer = OutlierTrimmer(clipper=IQRClipper(subset=["a"], n_iqrs=1.5)).fit(X, y)
    >>> trimmer.bounds_
    {'a': (-1.0, 7.0)}
    >>> Xt, yt = trimmer.transform_x_y(X, y)
    >>> Xt["a"].to_list(), yt.to_list()
    ([1.0, 2.0, 3.0, 4.0], [0, 1, 0, 1])
    """

    clipper: _BaseClipper = Field(default_factory=IQRClipper)
    tail: Literal["both", "left", "right"] = "both"
    _clipper: _BaseClipper | None = PrivateAttr(default=None)

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> "OutlierTrimmer":
        """Fit a copy of ``clipper`` and keep its bounds.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame.
        y : pl.Series, default=None
            Target variable, passed to the clipper.

        Returns
        -------
        OutlierTrimmer
            Fitted transformer instance.
        """
        self._clipper = clone(self.clipper).fit(X, y)
        self._subset = list(self._clipper._clip_bounds)
        return self

    @property
    def bounds_(self) -> dict[str, tuple[float | None, float | None]]:
        """Fitted ``(lower, upper)`` bound per checked column (None: unbounded).

        Raises
        ------
        NotFittedError
            If the transformer has not been fitted yet.
        """
        self.check_is_fitted()
        assert self._clipper is not None
        return dict(self._clipper._clip_bounds)

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Remove the rows with a value outside the fitted bounds.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame.

        Returns
        -------
        pl.DataFrame
            The kept rows.
        """
        return X.filter(self._keep_expr(_schema(X)))

    def _keep_expr(self, schema: Any) -> pl.Expr:
        """Return an expression that is True for the rows ``transform`` keeps."""
        assert self._clipper is not None
        conditions = []
        for col, (lower, upper) in self._clipper._clip_bounds.items():
            inside = pl.lit(True)
            if lower is not None and self.tail != "right":
                inside = inside & (pl.col(col) >= lower)
            if upper is not None and self.tail != "left":
                inside = inside & (pl.col(col) <= upper)
            conditions.append(_missing(col, schema[col]) | inside.fill_null(True))
        if not conditions:
            return _keep_all_rows()
        return pl.all_horizontal(conditions)
