# SPDX-License-Identifier: Apache-2.0
import numpy as np
import polars as pl
from pydantic import PositiveInt, field_validator

from ._base_discretizer import _BaseDiscretizer, deduplicate_bins, generate_labels


class TreeBasedDiscretizer(_BaseDiscretizer):
    """
    Supervised discretizer using decision tree splits for optimal bin boundaries.

    Finds bin boundaries that maximize information gain or reduce variance by
    using decision tree split points. This is particularly effective for tree-based
    models as bins align with natural decision boundaries in the data.

    Parameters
    ----------
    subset : list[str], default=None
        List of numeric column names to discretize. If None, all numeric columns are selected.
    num_bins : PositiveInt, default=5
        Maximum number of bins to create. Actual number may be less if tree finds fewer optimal splits.
    rounding : PositiveInt, default=3
        Decimal places to round bin edges for labels.
    inplace : bool, default=True
        If True, replace original columns with discretized values.
        If False, create new columns with suffix '__dic_tree'.
    drop_columns : bool, default=True
        If inplace=False, whether to drop the original columns after discretizing.
        Ignored when inplace=True.
    as_numerics : bool, default=False
        If True, create numeric labels (0, 1, 2, ...) instead of interval strings.
    task : str, default='classification'
        Type of supervised learning task: 'classification' or 'regression'.
        Determines which tree algorithm to use (LGBMClassifier vs LGBMRegressor).
    min_samples_leaf : int, default=10
        Minimum number of samples required in each leaf node (min_data_in_leaf in LightGBM).
        Controls the granularity of binning (higher = fewer, coarser bins).
    random_state : int, default=None
        Random state for reproducibility of tree splits.

    Examples
    --------
    **Example 1: Classification task**

    >>> from gators.discretizers import TreeBasedDiscretizer
    >>> import polars as pl
    >>> X = pl.DataFrame({
    ...     'age': [25, 30, 35, 40, 45, 50, 55, 60, 65, 70],
    ...     'income': [30000, 35000, 40000, 50000, 55000, 60000, 70000, 75000, 80000, 90000],
    ...     'target': [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    ... })
    >>> discretizer = TreeBasedDiscretizer(
    ...     subset=['age', 'income'],
    ...     num_bins=3,
    ...     task='classification',
    ...     drop_columns=True,
    ...     inplace=False
    ... )
    >>> _ = discretizer.fit(X.drop('target'), X['target'])
    >>> transformed = discretizer.transform(X.drop('target'))
    >>> print(transformed)
    shape: (10, 2)
    ┌───────────────┬──────────────────┐
    │ age__dic_tree ┆ income__dic_tree │
    │ ---           ┆ ---              │
    │ str           ┆ str              │
    ╞═══════════════╪══════════════════╡
    │ (-inf,47.5]   ┆ (-inf,60000.0]   │
    │ (-inf,47.5]   ┆ (-inf,60000.0]   │
    │ (-inf,47.5]   ┆ (-inf,60000.0]   │
    │ (-inf,47.5]   ┆ (-inf,60000.0]   │
    │ (-inf,47.5]   ┆ (-inf,60000.0]   │
    │ (47.5,inf)    ┆ (-inf,60000.0]   │
    │ (47.5,inf)    ┆ (60000.0,inf)    │
    │ (47.5,inf)    ┆ (60000.0,inf)    │
    │ (47.5,inf)    ┆ (60000.0,inf)    │
    │ (47.5,inf)    ┆ (60000.0,inf)    │
    └───────────────┴──────────────────┘

    **Example 2: Regression task**

    >>> X_reg = pl.DataFrame({
    ...     'feature1': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
    ...     'target': [10, 15, 18, 25, 30, 35, 42, 50]
    ... })
    >>> discretizer_reg = TreeBasedDiscretizer(
    ...     subset=['feature1'],
    ...     num_bins=4,
    ...     task='regression'
    ... )
    >>> _ = discretizer_reg.fit(X_reg.drop('target'), X_reg['target'])
    >>> transformed = discretizer_reg.transform(X_reg.drop('target'))
    """

    task: str = "classification"
    min_samples_leaf: PositiveInt = 10
    random_state: int | None = None

    @field_validator("task")
    def check_task(cls, task):
        if task not in ["classification", "regression"]:
            raise ValueError("task must be 'classification' or 'regression'")
        return task

    @field_validator("min_samples_leaf")
    def check_min_samples_leaf(cls, min_samples_leaf):
        if min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be at least 1")
        return min_samples_leaf

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> "TreeBasedDiscretizer":
        """Fit the discretizer by learning optimal splits from decision tree.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame with numeric columns.
        y : pl.Series
            Target values (binary for classification, continuous for regression).
            Required for TreeBasedDiscretizer.

        Returns
        -------
        TreeBasedDiscretizer
            The fitted discretizer instance.

        Raises
        ------
        ValueError
            If y is None.
        """
        if y is None:
            raise ValueError(
                "TreeBasedDiscretizer requires a target variable 'y' for fitting. "
                "Please provide y when calling fit() or fit_transform(), e.g., "
                "discretizer.fit(X, y=y_train) or pipeline.fit_transform(X, y=y_train)"
            )

        try:
            from lightgbm import LGBMClassifier, LGBMRegressor
        except ImportError as exc:
            raise ImportError(
                "lightgbm is required for TreeBasedDiscretizer. "
                "Install it with: pip install 'gators[tree]'"
            ) from exc

        if not self._subset:
            self._subset = [
                col
                for col, dtype in X.schema.items()
                if dtype in [pl.Float32, pl.Float64, pl.Int32, pl.Int64, pl.UInt32, pl.UInt64]
            ]

        # Learn bins for each column using decision tree splits
        self._bins = {}
        for col in self._subset:
            # Create LightGBM model based on task type
            if self.task == "classification":
                tree = LGBMClassifier(
                    max_depth=int(np.log2(self.num_bins)) + 1,
                    min_data_in_leaf=self.min_samples_leaf,
                    n_estimators=1,
                    random_state=self.random_state,
                    verbose=-1,
                )
            else:
                tree = LGBMRegressor(
                    max_depth=int(np.log2(self.num_bins)) + 1,
                    min_data_in_leaf=self.min_samples_leaf,
                    n_estimators=1,
                    random_state=self.random_state,
                    verbose=-1,
                )

            # Fit decision tree on single feature
            X_col = X.select(pl.col(col)).to_numpy()
            tree.fit(X_col, y.to_numpy() if hasattr(y, "to_numpy") else y)

            # Extract split thresholds from LightGBM tree structure
            thresholds: list = []
            for tree_info in tree.booster_.dump_model()["tree_info"]:
                stack = [tree_info["tree_structure"]]
                while stack:
                    node = stack.pop()
                    if "split_index" in node:
                        thresholds.append(float(node["threshold"]))
                        stack.append(node["left_child"])
                        stack.append(node["right_child"])

            # Sort and deduplicate thresholds to create bin boundaries
            if thresholds:
                thresholds = sorted(set(thresholds))
                self._bins[col] = thresholds
            else:
                # No splits found - fallback to midpoint between min/max
                min_result = X[col].cast(pl.Float64).min()
                max_result = X[col].cast(pl.Float64).max()
                if min_result is not None and max_result is not None:
                    # mypy: Polars min/max can return various types, cast to float
                    min_val = float(min_result)  # type: ignore[arg-type]
                    max_val = float(max_result)  # type: ignore[arg-type]
                    if min_val != max_val:
                        self._bins[col] = [(min_val + max_val) / 2]
                    else:
                        self._bins[col] = []
                else:
                    self._bins[col] = []

        self._bins = deduplicate_bins(self._bins, self.rounding)
        # Generate labels with proper rounding
        self._labels = generate_labels(self._bins, self.rounding)

        # Convert to numeric labels if requested
        if self.as_numerics:
            self._labels = {
                col: [str(v) for v in range(len(vals))] for col, vals in self._labels.items()
            }

        # Set column mapping for non-inplace mode
        if not self.inplace:
            self._column_mapping = {col: [f"{col}__dic_tree"] for col in self._subset}

        self._finalize_fit(X)
        return self
