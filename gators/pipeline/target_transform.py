# SPDX-License-Identifier: Apache-2.0
"""Regression on a transformed target, with predictions mapped back."""

from typing import Any

import numpy as np
import polars as pl
from pydantic import PrivateAttr
from sklearn.base import clone
from sklearn.metrics import r2_score
from sklearn.utils import get_tags

from ..transformer._base_transformer import _BaseTransformer


class TransformedTargetRegressor(_BaseTransformer):
    """Fit a regressor on a transformed target and map its predictions back.

    Use it as the last step of a ``Pipeline``, or on its own around a ``Pipeline`` that
    ends with a regressor.

    Parameters
    ----------
    regressor : estimator
        Regressor with ``fit`` and ``predict``. It is cloned in ``fit``; the fitted copy is
        ``regressor_``.
    transformer : transformer
        Gators transformer, or ``Pipeline`` of them, with an ``inverse_transform``, such as
        ``Log1pScaler``, ``BoxCox``, ``YeoJohnson`` or ``StandardScaler``. It is cloned in ``fit``
        and applied to the target, seen as a frame with the single column ``'target'``.

    Notes
    -----
    Predictions are mapped back value by value. The inverse of a mean is not the mean of
    the inverse, so with a squared-error regressor and a log target the predictions
    estimate the median of a log-normal target, below its mean.

    Examples
    --------
    >>> import numpy as np
    >>> import polars as pl
    >>> from gators.pipeline import Pipeline, TransformedTargetRegressor
    >>> from gators.scalers import Log1pScaler, StandardScaler
    >>> from sklearn.linear_model import LinearRegression
    >>> X = pl.DataFrame({"a": [0.0, 1.0, 2.0, 3.0]})
    >>> y = pl.Series("y", np.expm1([1.0, 2.0, 3.0, 4.0]))
    >>> model = TransformedTargetRegressor(regressor=LinearRegression(), transformer=Log1pScaler())
    >>> pipe = Pipeline(steps=[("scale", StandardScaler()), ("model", model)]).fit(X, y)
    >>> bool(np.allclose(pipe.predict(X), y))
    True
    """

    regressor: Any
    transformer: Any
    _regressor: Any = PrivateAttr(default=None)
    _transformer: Any = PrivateAttr(default=None)
    _target_column: str = PrivateAttr(default="target")

    def model_post_init(self, __context: Any) -> None:
        """Check the regressor and the transformer."""
        super().model_post_init(__context)
        if not hasattr(self.regressor, "fit") or not hasattr(self.regressor, "predict"):
            raise TypeError(
                f"regressor must have 'fit' and 'predict'; {type(self.regressor).__name__} "
                "does not."
            )
        if not isinstance(self.transformer, _BaseTransformer) or not hasattr(
            self.transformer, "transform"
        ):
            raise TypeError(
                "transformer must be a gators transformer or Pipeline; got "
                f"{type(self.transformer).__name__}."
            )

    def _forward(self, y: Any) -> np.ndarray:
        """Fit the transformer on the target and return the transformed target."""
        frame = pl.DataFrame({"target": pl.Series("target", y).cast(pl.Float64)})
        self._transformer = clone(self.transformer)
        out = self._transformer.fit(frame).transform(frame)
        if out.width != 1 or out.height != frame.height:
            raise ValueError(
                f"The target transformer {type(self.transformer).__name__} returned a frame of "
                f"shape {out.shape} for a target of {frame.height} values. It must return one "
                "column and keep every row (use inplace=True or drop_columns=True)."
            )
        # Fail in fit rather than in predict when the inverse is missing
        self._transformer.inverse_transform(out.head(1))
        values = out.to_series().to_numpy()
        if not np.isfinite(values).all():
            raise ValueError(
                f"The target transformer {type(self.transformer).__name__} produced null, NaN "
                "or infinite values; the target is outside its domain or has missing values."
            )
        self._target_column = out.columns[0]
        return values

    def fit(self, X: Any, y: Any = None, **fit_params: Any) -> "TransformedTargetRegressor":
        """Fit the transformer on ``y``, then the regressor on the transformed target.

        Parameters
        ----------
        X : pl.DataFrame or numpy.ndarray
            Features, passed unchanged to the regressor.
        y : pl.Series or array-like
            Numeric target.
        **fit_params : Any
            Extra arguments for the regressor's ``fit``, such as ``sample_weight``.

        Returns
        -------
        TransformedTargetRegressor
            The fitted instance.
        """
        if y is None:
            raise ValueError("TransformedTargetRegressor.fit requires y.")
        target = self._forward(y)
        self._regressor = clone(self.regressor)
        self._regressor.fit(X, target, **fit_params)
        return self

    @property
    def regressor_(self) -> Any:
        """Fitted regressor, which predicts the transformed target."""
        self.check_is_fitted()
        return self._regressor

    @property
    def transformer_(self) -> Any:
        """Transformer fitted on the target."""
        self.check_is_fitted()
        return self._transformer

    def predict(self, X: Any, **params: Any) -> np.ndarray:
        """Predict on the original scale of the target.

        Parameters
        ----------
        X : pl.DataFrame or numpy.ndarray
            Features.
        **params : Any
            Extra arguments for the regressor's ``predict``.

        Returns
        -------
        numpy.ndarray
            Predictions mapped back through ``inverse_transform``.
        """
        self.check_is_fitted()
        predicted = np.asarray(self._regressor.predict(X, **params), dtype=float).ravel()
        frame = pl.DataFrame({self._target_column: predicted})
        return self._transformer.inverse_transform(frame).to_series().to_numpy()

    def score(self, X: Any, y: Any, sample_weight: Any = None) -> float:
        """Return R² on the original scale of the target.

        Parameters
        ----------
        X : pl.DataFrame or numpy.ndarray
            Features.
        y : pl.Series or array-like
            True target.
        sample_weight : array-like or None, default=None
            One weight per row.

        Returns
        -------
        float
            Coefficient of determination of the predictions.
        """
        return float(r2_score(np.asarray(y), self.predict(X), sample_weight=sample_weight))

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Return the parameters, with those of the regressor and transformer if ``deep``.

        Parameters
        ----------
        deep : bool, default=True
            Include ``regressor__*`` and ``transformer__*``.

        Returns
        -------
        dict
            Parameter names mapped to their values.
        """
        params = super().get_params(deep=False)
        if deep:
            for part in ("regressor", "transformer"):
                nested = getattr(self, part).get_params(deep=True)
                params.update({f"{part}__{key}": value for key, value in nested.items()})
        return params

    def set_params(self, **params: Any) -> "TransformedTargetRegressor":
        """Set parameters, including ``regressor__*`` and ``transformer__*``.

        Parameters
        ----------
        **params : Any
            Parameters to set.

        Returns
        -------
        TransformedTargetRegressor
            The instance.
        """
        nested: dict[str, dict[str, Any]] = {}
        own = {}
        for key, value in params.items():
            part, separator, name = key.partition("__")
            if separator and part in ("regressor", "transformer"):
                nested.setdefault(part, {})[name] = value
            else:
                own[key] = value
        super().set_params(**own)
        for part, values in nested.items():
            getattr(self, part).set_params(**values)
        return self

    def __sklearn_tags__(self) -> Any:
        """Return the tags of the regressor."""
        tags = super().__sklearn_tags__()
        inner = get_tags(self.regressor)
        tags.estimator_type = "regressor"
        tags.regressor_tags = inner.regressor_tags
        tags.target_tags = inner.target_tags
        return tags
