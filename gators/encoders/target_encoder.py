# SPDX-License-Identifier: Apache-2.0
from typing import Annotated, Any, Literal

import numpy as np
import polars as pl
from pydantic import Field, NonNegativeFloat, PrivateAttr

from ..transformer._weights import (
    WEIGHT,
    check_sample_weight,
    weight_sum,
    weighted_mean,
    weighted_var,
)
from ._base_encoder import COUNT, InverseTables, _BaseEncoder, _count_threshold, _per_column

TargetType = Literal["auto", "continuous", "binary", "multiclass"]


class TargetEncoder(_BaseEncoder):
    """
    Target-based encoded categorical values.

    Parameters
    ----------
    subset : list[str], default=None
        List of categorical columns to encode. If None, all string, categorical, and enum
        columns are selected. Boolean columns are not auto-detected - cast them to String
        first if you want them encoded.
    min_count : int | float, default=1
        Minimum count threshold for encoding categories. If >= 1, treated as absolute count; if < 1, treated as frequency.
    inplace : bool, default=True
        If True, replace original columns with encoded values.
        If False, create new columns with suffix '__target_enc'.
    drop_columns : bool, default=True
        If inplace=False, whether to drop the original columns after encoding.
        Ignored when inplace=True.
    smooth : "auto", float >= 0 or None, default=None
        Shrinkage of each category mean towards the target mean (the prior).
        ``None`` encodes the raw category mean. A float ``m`` is the m-estimate
        ``(sum + m * prior) / (count + m)``, as ``smooth=m`` in
        ``sklearn.preprocessing.TargetEncoder`` and ``category_encoders.MEstimateEncoder``.
        ``"auto"`` is sklearn's empirical-Bayes shrinkage
        ``lambda * mean + (1 - lambda) * prior`` with
        ``lambda = var(y) * count / (var(y) * count + var(y | category))``
        (population variances). When ``smooth`` is set, unknown categories (and
        categories dropped by ``min_count``) are encoded as the prior instead of ``0.0``
        unless ``unknown_value`` is given.
    cv : int >= 2 or None, default=None
        Number of folds of the internal cross-fitting. ``None`` disables it. With an
        int, ``fit_transform`` returns out-of-fold encodings of the training rows (each
        fold encoded with statistics learned on the other folds, as sklearn does), while
        ``transform`` always uses the encoding learned on all of ``fit``'s data. Folds
        come from ``KFold``, or ``StratifiedKFold`` for binary and multiclass targets.
    shuffle : bool, default=True
        Whether the cross-fitting folds are shuffled. Ignored when ``cv=None``.
    random_state : int or None, default=0
        Seed of the fold shuffling, so the out-of-fold encodings are reproducible.
        ``None`` draws new folds on each call. Ignored when ``cv=None`` or
        ``shuffle=False``.
    target_type : {"auto", "continuous", "binary", "multiclass"}, default="auto"
        How ``y`` is encoded. ``"continuous"`` averages ``y``; ``"binary"`` averages the
        indicator of the larger of the two sorted classes; ``"multiclass"`` learns one
        encoding per class (the indicator mean of each class) and outputs one column per
        class, named ``{col}__target_enc_{class}``, replacing the original column (it
        is dropped when ``inplace=True`` or ``drop_columns=True``). ``"auto"`` treats
        numeric and boolean targets as continuous (which equals ``"binary"`` for 0/1
        and boolean targets), and string, categorical and enum targets as binary when
        they have two classes and multiclass otherwise. Unlike sklearn, ``"auto"`` does
        not treat integer labels as classes: pass ``"multiclass"`` for an integer-coded
        multiclass target.

    Examples
    --------
    Basic usage:

    >>> from gators.encoders import TargetEncoder
    >>> import polars as pl
    >>> X = pl.DataFrame({
    ...     "A": ["foo", "bar", "foo", "bar", "baz"],
    ...     "B": [True, False, True, True, False],
    ... })
    >>> target = pl.Series("target", [1, 0, 1, 1, 0])
    >>> encoder = TargetEncoder(inplace=False, drop_columns=True)
    >>> encoder.fit(X, target)
    TargetEncoder(...)
    >>> transformed_X = encoder.transform(X)
    >>> print(transformed_X)
    shape: (5, 2)
    ┌───────┬───────────────┐
    │ B     ┆ A__target_enc │
    │ ---   ┆ ---           │
    │ bool  ┆ f64           │
    ╞═══════╪═══════════════╡
    │ true  ┆ 1.0           │
    │ false ┆ 0.5           │
    │ true  ┆ 1.0           │
    │ true  ┆ 0.5           │
    │ false ┆ 0.0           │
    └───────┴───────────────┘

    Drop columns:

    >>> encoder = TargetEncoder(drop_columns=False, inplace=False)
    >>> encoder.fit(X, target)
    TargetEncoder(...)
    >>> transformed_X = encoder.transform(X)
    >>> print(transformed_X)
    shape: (5, 3)
    ┌─────┬───────┬───────────────┐
    │ A   ┆ B     ┆ A__target_enc │
    │ --- ┆ ---   ┆ ---           │
    │ str ┆ bool  ┆ f64           │
    ╞═════╪═══════╪═══════════════╡
    │ foo ┆ true  ┆ 1.0           │
    │ bar ┆ false ┆ 0.5           │
    │ foo ┆ true  ┆ 1.0           │
    │ bar ┆ true  ┆ 0.5           │
    │ baz ┆ false ┆ 0.0           │
    └─────┴───────┴───────────────┘

    Subset of columns:

    >>> encoder = TargetEncoder(subset=["A"], inplace=False, drop_columns=True)
    >>> encoder.fit(X, target)
    TargetEncoder(...)
    >>> transformed_X = encoder.transform(X)
    >>> print(transformed_X)
    shape: (5, 2)
    ┌───────┬───────────────┐
    │ B     ┆ A__target_enc │
    │ ---   ┆ ---           │
    │ bool  ┆ f64           │
    ╞═══════╪═══════════════╡
    │ true  ┆ 1.0           │
    │ false ┆ 0.5           │
    │ true  ┆ 1.0           │
    │ true  ┆ 0.5           │
    │ false ┆ 0.0           │
    └───────┴───────────────┘

    """

    smooth: Literal["auto"] | NonNegativeFloat | None = None
    cv: Annotated[int, Field(ge=2)] | None = None
    shuffle: bool = True
    random_state: int | None = 0
    target_type: TargetType = "auto"

    _priors: dict[str, float] = PrivateAttr(default_factory=dict)
    _target_type: str = PrivateAttr(default="continuous")
    _classes: list[Any] = PrivateAttr(default_factory=list)

    @property
    def target_type_(self) -> str:
        """Target type used by ``fit``: "continuous", "binary" or "multiclass"."""
        self.check_is_fitted()
        return self._target_type

    @property
    def classes_(self) -> list[Any] | None:
        """Sorted classes of a binary or multiclass target, ``None`` for a continuous one."""
        self.check_is_fitted()
        return None if self._target_type == "continuous" else list(self._classes)

    @property
    def _multiclass(self) -> bool:
        return self._target_type == "multiclass"

    def _encode_target(self, y: pl.Series) -> tuple[str, list[Any], list[pl.Series]]:
        """Return the target type, the classes and the float target vector(s) to average."""
        numeric = y.dtype.is_numeric() or y.dtype == pl.Boolean
        target_type = self.target_type
        if target_type == "auto":
            if numeric:
                target_type = "continuous"
            else:
                target_type = "binary" if y.drop_nulls().n_unique() <= 2 else "multiclass"
        if target_type == "continuous":
            if not numeric:
                raise ValueError(
                    f"TargetEncoder: a continuous target must be numeric, got {y.dtype}. "
                    "Use target_type='binary' or 'multiclass' for class labels."
                )
            return "continuous", [], [y.cast(pl.Float64)]
        if y.null_count():
            raise ValueError(f"TargetEncoder: a {target_type} target cannot contain nulls.")
        labels = y.cast(pl.String) if y.dtype.base_type() in (pl.Categorical, pl.Enum) else y
        classes = labels.unique().sort().to_list()
        if target_type == "binary" and len(classes) != 2:
            raise ValueError(
                f"TargetEncoder: a binary target needs exactly 2 classes, got {len(classes)}."
            )
        if target_type == "multiclass" and len(classes) < 2:
            raise ValueError("TargetEncoder: a multiclass target needs at least 2 classes.")
        kept = classes[1:] if target_type == "binary" else classes
        return target_type, classes, [(labels == c).cast(pl.Float64) for c in kept]

    def _output_names(self, col: str) -> list[str]:
        """Return the names of the columns encoding ``col``."""
        if self._multiclass:
            return [f"{col}__target_enc_{c}" for c in self._classes]
        return [f"{col}__target_enc"]

    def _categorical_frame(self, X: pl.DataFrame) -> pl.DataFrame:
        """Return the encoded columns of ``X``, with Enum/Categorical cast to String."""
        assert self._subset is not None
        return X.select(
            [
                pl.col(c).cast(pl.String)
                if X.schema[c].base_type() in (pl.Categorical, pl.Enum)
                else pl.col(c)
                for c in self._subset
            ]
        )

    def _learn(
        self, X: pl.DataFrame, targets: list[pl.Series], weights: pl.Series | None = None
    ) -> tuple[dict[str, dict[Any, float]], dict[str, float]]:
        """Learn the encodings of the columns of ``X`` (already cast to String).

        Returns the mapping and the prior of every encoding, keyed like ``mapping_``:
        by source column, or by output column for a multiclass target.
        """
        names = [f"__target_{i}__" for i in range(len(targets))]
        frame = X.with_columns([t.alias(n) for t, n in zip(targets, names, strict=True)])
        n_rows: float = len(X)
        if weights is None:
            means = [pl.col(n).mean() for n in names]
            spreads = [pl.col(n).var(ddof=0) for n in names]
            weight = pl.col(names[0]).count()
        else:
            frame = frame.with_columns(weights).filter(pl.col(WEIGHT) > 0)
            n_rows = float(weights.sum())
            means = [weighted_mean(pl.col(n)) for n in names]
            spreads = [weighted_var(pl.col(n)) for n in names]
            weight = weight_sum(pl.col(names[0]))
        stats_row = frame.select(
            [mean.alias(f"p{i}") for i, mean in enumerate(means)]
            + [spread.alias(f"v{i}") for i, spread in enumerate(spreads)]
        ).row(0)
        priors = [0.0 if p is None else float(p) for p in stats_row[: len(names)]]
        variances = [0.0 if v is None else float(v) for v in stats_row[len(names) :]]

        aggs = [weight.alias(COUNT)]
        for i in range(len(names)):
            aggs.append(means[i].alias(f"__mean_{i}__"))
            if self.smooth == "auto":
                aggs.append(spreads[i].alias(f"__var_{i}__"))
        threshold = _count_threshold(self.min_count, n_rows)
        count = pl.col(COUNT).cast(pl.Float64)
        encodings = []
        for i, (prior, variance) in enumerate(zip(priors, variances, strict=True)):
            mean = pl.col(f"__mean_{i}__")
            if self.smooth is None:
                enc = mean
            elif self.smooth == "auto":
                denom = variance * count + pl.col(f"__var_{i}__")
                lam = variance * count / denom
                enc = pl.when(denom > 0).then(lam * mean + (1 - lam) * prior).otherwise(prior)
            else:
                m = float(self.smooth)
                enc = (mean * count + m * prior) / (count + m)
            encodings.append(enc.alias(f"__enc_{i}__"))
        groups = _per_column(
            frame,
            X.columns,
            lambda lf, col: (
                lf.group_by(col)
                .agg(aggs)
                .filter(pl.col(COUNT) >= threshold)
                .select(pl.col(col), *encodings)
            ),
        )

        mapping: dict[str, dict[Any, float]] = {}
        prior_of: dict[str, float] = {}
        for col, group in zip(X.columns, groups, strict=True):
            # A column whose categories ``min_count`` all dropped keeps an empty
            # mapping, so every value is encoded as an unknown category.
            values = group[col].to_list()
            keys = self._output_names(col) if self._multiclass else [col]
            for i, key in enumerate(keys):
                mapping[key] = dict(zip(values, group[f"__enc_{i}__"].to_list(), strict=True))
                prior_of[key] = priors[i]
        return mapping, prior_of

    def fit(
        self, X: pl.DataFrame, y: pl.Series | None = None, sample_weight: Any = None
    ) -> "TargetEncoder":
        """Fit the transformer by computing the target encoding of each category.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame with categorical columns.
        y : pl.Series
            Target series: continuous, binary or multiclass (see ``target_type``).
        sample_weight : array-like of float, default=None
            One non-negative weight per row; a row of weight 0 is ignored. If None, every
            row counts equally. A ``min_count`` above 1
            is then compared with the total weight of a category.

        Returns
        -------
        TargetEncoder
            The fitted transformer instance.
        """
        # Validate that y is provided
        if y is None:
            raise ValueError(
                "TargetEncoder requires a target variable 'y' for fitting. "
                "Please provide y when calling fit() or fit_transform(), e.g., "
                "encoder.fit(X, y=y_train) or pipeline.fit_transform(X, y=y_train)"
            )

        weights = None
        if sample_weight is not None:
            weights = check_sample_weight(sample_weight, len(X))
        if not self._subset:
            self._subset = [
                col
                for col, dtype in zip(X.columns, X.dtypes, strict=False)
                if dtype.base_type() in self._CAT_DTYPES
            ]
        self._target_type, self._classes, targets = self._encode_target(y)
        self.mapping_, self._priors = self._learn(self._categorical_frame(X), targets, weights)
        self._column_mapping = {col: self._output_names(col) for col in self._subset}
        targeted = (
            self._column_mapping.keys()
            if self.inplace and not self._multiclass
            else [name for names in self._column_mapping.values() for name in names]
        )
        self._declare_output_dtypes(targeted)
        return self

    def _known_categories(self) -> dict[str, dict[Any, float]]:
        """Return the learned mapping of every source column (for validation)."""
        if not self._multiclass:
            return self.mapping_
        return {
            col: self.mapping_[names[0]]
            for col, names in self._column_mapping.items()
            if names[0] in self.mapping_
        }

    def _inverse_tables(self) -> InverseTables:
        """Return the encoded columns and encodings of each category (per class if multiclass)."""
        if not self._multiclass:
            return super()._inverse_tables()
        keep_null = self.handle_missing == "category"
        return {
            col: (
                names,
                {
                    cat: tuple(self.mapping_[name][cat] for name in names)
                    for cat in self.mapping_[names[0]]
                    if cat is not None or keep_null
                },
            )
            for col, names in self._column_mapping.items()
            if names[0] in self.mapping_
        }

    def _prior(self, key: str, priors: dict[str, float]) -> float | None:
        """Return the encoding of unknown categories for ``key`` when ``smooth`` is set."""
        return priors.get(key) if self.smooth is not None else None

    def _output_exprs(
        self, mapping: dict[str, dict[Any, float]], priors: dict[str, float]
    ) -> list[pl.Expr]:
        """Return the expressions encoding the subset with ``mapping``."""
        exprs = []
        for col in self._subset or []:
            for name in self._column_mapping.get(col, []):
                key = name if self._multiclass else col
                out = col if self.inplace and not self._multiclass else name
                exprs.append(
                    self._encode_expr(col, mapping[key], self._prior(key, priors)).alias(out)
                )
        return exprs

    def _assemble(self, X: pl.DataFrame, columns: list[Any]) -> pl.DataFrame:
        """Add the encoded ``columns`` to ``X`` and drop the originals as configured."""
        X = X.with_columns(columns)
        if self._multiclass:
            drop = self.inplace or self.drop_columns
        else:
            drop = not self.inplace and self.drop_columns
        if drop and self._subset:
            X = X.drop(self._subset)
        return X

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Encode the categorical columns with the encoding learned on all of ``fit``'s data.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame to transform.

        Returns
        -------
        pl.DataFrame
            Transformed DataFrame.

        Raises
        ------
        ValueError
            If ``handle_unknown="error"`` and ``X`` has unknown categories, or
            ``handle_missing="error"`` and ``X`` has nulls in an encoded column.
        """
        self._validate(X, self._known_categories())
        return self._assemble(X, self._output_exprs(self.mapping_, self._priors))

    def fit_transform(
        self,
        X: pl.DataFrame | pl.LazyFrame,
        y: pl.Series | None = None,
        sample_weight: Any = None,
        **fit_params: Any,
    ) -> pl.DataFrame:
        """Fit, then encode ``X``; out of fold when ``cv`` is set.

        With ``cv=None`` this is ``fit(X, y).transform(X)``. With ``cv=k`` the rows of
        each of the ``k`` folds are encoded with the statistics (category means, prior
        and, for ``smooth="auto"``, variances) learned on the other folds; categories
        absent from those folds are handled as unknown. The fitted encoder used by
        ``transform`` is still learned on all rows.

        Parameters
        ----------
        X : pl.DataFrame or pl.LazyFrame
            Training data.
        y : pl.Series
            Target series.
        sample_weight : array-like, default=None
            Weight of each row, used for ``fit`` and for the statistics of every fold.

        Returns
        -------
        pl.DataFrame
            Encoded training data.

        Examples
        --------
        >>> import polars as pl
        >>> from gators.encoders import TargetEncoder
        >>> X = pl.DataFrame({"A": ["a", "a", "b", "b", "a", "b"]})
        >>> y = pl.Series([1.0, 0.0, 1.0, 1.0, 1.0, 0.0])
        >>> enc = TargetEncoder(cv=2, shuffle=False)
        >>> enc.fit_transform(X, y)["A"].round(3).to_list()
        [1.0, 1.0, 0.5, 1.0, 0.5, 1.0]
        >>> enc.transform(X)["A"].round(3).to_list()
        [0.667, 0.667, 0.667, 0.667, 0.667, 0.667]
        """
        if isinstance(X, pl.LazyFrame):  # pragma: no cover - the base wrapper collects first
            X = X.collect()
        self.fit(X, y, sample_weight=sample_weight, **fit_params)
        if self.cv is None:
            return self.transform(X)
        from sklearn.model_selection import KFold, StratifiedKFold

        self._validate(X, self._known_categories())
        assert y is not None
        _, _, targets = self._encode_target(y)
        splitter_cls = KFold if self._target_type == "continuous" else StratifiedKFold
        splitter = splitter_cls(
            n_splits=self.cv,
            shuffle=self.shuffle,
            random_state=self.random_state if self.shuffle else None,
        )
        X_cat = self._categorical_frame(X)
        weights = None if sample_weight is None else check_sample_weight(sample_weight, len(X))
        parts = []
        for train, test in splitter.split(np.zeros((len(X), 1)), y.to_numpy()):
            mapping, priors = self._learn(
                X_cat[train],
                [t[train] for t in targets],
                None if weights is None else weights[train],
            )
            parts.append(
                X[test]
                .select(self._output_exprs(mapping, priors))
                .with_columns(pl.Series("__row__", test))
            )
        oof = pl.concat(parts).sort("__row__").drop("__row__")
        return self._assemble(X, oof.get_columns())
