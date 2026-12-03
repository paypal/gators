# SPDX-License-Identifier: Apache-2.0
from typing import Any, ClassVar, Literal

import polars as pl
from pydantic import PrivateAttr

from ..transformer._base_transformer import _BaseTransformer

_LABEL_DTYPES = "String, Categorical, Enum, integer, float or Boolean"


def _as_series(y: Any, owner: str) -> pl.Series:
    """Return ``y`` as a ``pl.Series``, rejecting frames."""
    if isinstance(y, (pl.DataFrame, pl.LazyFrame)):
        raise TypeError(
            f"{owner} encodes the target y, a pl.Series of class labels, not a DataFrame. "
            "Use it outside Pipeline: `y_encoded = LabelEncoder().fit_transform(y)`."
        )
    return y if isinstance(y, pl.Series) else pl.Series("y", y)


class LabelEncoder(_BaseTransformer):
    """
    Encode target class labels as integers ``0`` to ``n_classes - 1``.

    The equivalent of ``sklearn.preprocessing.LabelEncoder`` for a ``pl.Series``: classes
    are sorted as ``numpy.unique`` sorts them (strings lexicographically, also for
    Categorical and Enum labels; numbers by value; ``False`` before ``True``), so the
    codes match sklearn's. ``inverse_transform`` maps predicted codes back to labels.

    Parameters
    ----------
    handle_unknown : {'error', 'value'}, default='error'
        What ``transform`` does with a label not seen in ``fit`` (or a null): raise
        ``ValueError`` ('error'), or encode it as ``unknown_value`` ('value'). With
        'value', ``inverse_transform`` maps ``unknown_value`` back to null.
    unknown_value : int, default=-1
        Code for unseen labels when ``handle_unknown='value'``. Must not be a valid code
        (``0`` to ``n_classes - 1``).

    Notes
    -----
    ``LabelEncoder`` works on ``y`` only, so it is not a ``Pipeline`` step: the pipeline
    transforms ``X``, inference has no ``y`` to encode, and ``inverse_transform`` is
    applied to model predictions, which never pass through the ``X`` pipeline. This is
    also why sklearn keeps its ``LabelEncoder`` out of pipelines. Encode ``y`` once,
    before fitting the pipeline; row-removing steps then realign the encoded target
    like any other (see ``Pipeline.transform_x_y``). ``Pipeline`` rejects it as a step.

    It has no ONNX converter: it is not part of the ``X`` graph.

    Examples
    --------
    >>> import polars as pl
    >>> from gators.encoders import LabelEncoder
    >>> y = pl.Series("y", ["paris", "tokyo", "paris", "amsterdam"])
    >>> encoder = LabelEncoder().fit(y)
    >>> encoder.classes_.to_list()
    ['amsterdam', 'paris', 'tokyo']
    >>> encoder.transform(y).to_list()
    [1, 2, 1, 0]
    >>> encoder.inverse_transform(pl.Series([2, 0])).to_list()
    ['tokyo', 'amsterdam']

    Unseen labels can be mapped to a sentinel code instead of raising:

    >>> encoder = LabelEncoder(handle_unknown="value").fit(y)
    >>> encoder.transform(pl.Series("y", ["rome", "paris"])).to_list()
    [-1, 1]
    """

    # Marks transformers of ``y``; ``Pipeline`` rejects them as steps.
    _transforms_target: ClassVar[bool] = True

    handle_unknown: Literal["error", "value"] = "error"
    unknown_value: int = -1
    _classes: pl.Series | None = PrivateAttr(default=None)

    def fit(self, y: Any) -> "LabelEncoder":
        """Learn the sorted class labels of ``y``.

        Parameters
        ----------
        y : pl.Series or array-like
            Target class labels: String, Categorical, Enum, integer, float or Boolean,
            without nulls.

        Returns
        -------
        LabelEncoder
            Fitted encoder.

        Raises
        ------
        TypeError
            If ``y`` is a DataFrame or has an unsupported dtype.
        ValueError
            If ``y`` contains nulls or NaN, or ``unknown_value`` is a valid code.
        """
        y = _as_series(y, type(self).__name__)
        dtype = y.dtype
        if not (
            dtype in (pl.String, pl.Categorical, pl.Boolean)
            or isinstance(dtype, pl.Enum)
            or dtype.is_numeric()
        ):
            raise TypeError(f"LabelEncoder: labels must be {_LABEL_DTYPES}, got {dtype}.")
        if y.null_count() or (dtype.is_float() and y.is_nan().any()):
            raise ValueError("LabelEncoder: y contains missing values (null or NaN).")
        keys = self._keys(y).unique().sort()
        if self.handle_unknown == "value" and 0 <= self.unknown_value < len(keys):
            raise ValueError(
                f"LabelEncoder: unknown_value={self.unknown_value} is a valid code "
                f"(0 to {len(keys) - 1}); use a negative value such as -1."
            )
        self._classes = keys.cast(dtype).rename(y.name)
        return self

    @property
    def classes_(self) -> pl.Series:
        """Sorted class labels; the label of code ``i`` is ``classes_[i]``.

        Raises
        ------
        NotFittedError
            If the encoder has not been fitted yet.
        """
        self.check_is_fitted()
        assert self._classes is not None
        return self._classes.clone()

    @staticmethod
    def _keys(y: pl.Series) -> pl.Series:
        """Return the values compared and sorted: Categorical and Enum as strings."""
        if y.dtype == pl.Categorical or isinstance(y.dtype, pl.Enum):
            return y.cast(pl.String)
        return y

    def transform(self, y: Any) -> pl.Series:
        """Encode labels as integer codes.

        Parameters
        ----------
        y : pl.Series or array-like
            Labels to encode.

        Returns
        -------
        pl.Series
            Int64 codes, with the name of ``y``.

        Raises
        ------
        ValueError
            If ``y`` contains labels not seen in ``fit`` (or nulls) and
            ``handle_unknown='error'``, or its values cannot be compared with the
            fitted labels.
        """
        y = _as_series(y, type(self).__name__)
        assert self._classes is not None
        classes = self._keys(self._classes)
        try:
            values = self._keys(y).cast(classes.dtype, strict=True)
        except (pl.exceptions.InvalidOperationError, pl.exceptions.ComputeError) as exc:
            raise ValueError(
                f"LabelEncoder: y of dtype {y.dtype} cannot be compared with the labels "
                f"seen in fit ({self._classes.dtype})."
            ) from exc
        codes = values.replace_strict(
            classes, list(range(len(classes))), default=None, return_dtype=pl.Int64
        )
        unknown = codes.is_null()
        if unknown.any():
            if self.handle_unknown == "error":
                unseen = values.filter(unknown).unique().sort(nulls_last=True).head(10)
                raise ValueError(
                    f"LabelEncoder: y contains previously unseen labels: {unseen.to_list()}"
                )
            codes = codes.fill_null(self.unknown_value)
        return codes.rename(y.name)

    def fit_transform(self, y: Any) -> pl.Series:  # type: ignore[override]
        """Fit the encoder, then encode ``y``.

        Parameters
        ----------
        y : pl.Series or array-like
            Target class labels.

        Returns
        -------
        pl.Series
            Int64 codes.
        """
        return self.fit(y).transform(y)

    def inverse_transform(self, y: Any) -> pl.Series:  # type: ignore[override]
        """Map integer codes, such as model predictions, back to the class labels.

        Parameters
        ----------
        y : pl.Series or array-like
            Integer codes.

        Returns
        -------
        pl.Series
            Labels, with the fitted dtype and the name of ``y``. With
            ``handle_unknown='value'``, ``unknown_value`` codes map to null.

        Raises
        ------
        ValueError
            If a code is not an integer from ``0`` to ``n_classes - 1`` (or
            ``unknown_value``, with ``handle_unknown='value'``).
        """
        codes = _as_series(y, type(self).__name__)
        assert self._classes is not None
        n_classes = len(self._classes)
        name = codes.name
        if codes.dtype.is_float():
            # Float predictions are accepted when they hold whole numbers (NaN is invalid).
            if (codes.fill_nan(0.5) % 1 != 0).any():
                raise ValueError("LabelEncoder: codes must be whole numbers.")
        elif not (codes.dtype.is_integer() or codes.dtype == pl.Null):
            raise ValueError(f"LabelEncoder: codes must be integers, got {codes.dtype}.")
        codes = codes.cast(pl.Int64)
        if self.handle_unknown == "value":
            codes = codes.set(codes == self.unknown_value, None)
        invalid = codes.is_not_null() & ((codes < 0) | (codes >= n_classes))
        if codes.null_count() and self.handle_unknown == "error":
            invalid = invalid | codes.is_null()
        if invalid.any():
            bad = codes.filter(invalid).unique().sort(nulls_last=True).head(10).to_list()
            raise ValueError(f"LabelEncoder: y contains codes outside 0 to {n_classes - 1}: {bad}")
        return self._classes.gather(codes).rename(name)
