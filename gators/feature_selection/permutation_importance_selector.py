# SPDX-License-Identifier: Apache-2.0
from typing import Annotated, Any

import numpy as np
import polars as pl
from joblib import Parallel, delayed
from pydantic import Field, PrivateAttr

from ..transformer._weights import weighted_rows
from ._base_selector import _BaseSelector


def _permuted_scores(
    estimator: Any,
    X: np.ndarray,
    y: np.ndarray,
    col_idx: int,
    perms: list[np.ndarray],
    params: dict[str, Any],
) -> list[float]:
    """Score ``estimator`` once per permutation of column ``col_idx`` of ``X``.

    Works on one private copy of ``X``, shuffling only the one column, instead
    of copying the whole matrix for every permutation.
    """
    X_permuted = X.copy()
    column = X[:, col_idx]
    scores = []
    for perm in perms:
        X_permuted[:, col_idx] = column[perm]
        scores.append(float(estimator.score(X_permuted, y, **params)))
    return scores


class PermutationImportanceSelector(_BaseSelector):
    """Drop columns whose permutation importance falls below a threshold.

    Fits ``estimator`` on the training data, then measures how much the
    model score degrades when each feature is randomly shuffled
    (permuted).  Features whose mean importance across ``n_repeats``
    permutations is below ``threshold`` are dropped.

    .. note::
        Sklearn estimators require NumPy arrays.  The ``fit`` method calls
        ``.to_numpy()`` internally — this is unavoidable and correct.

    Parameters
    ----------
    estimator : estimator object
        A fitted or unfitted sklearn-compatible estimator.  Must implement
        ``fit`` and ``score``.
    n_repeats : int, default=5
        Number of times to permute each feature.
    threshold : float, default=0.0
        Minimum mean importance drop required to keep a feature.  Features
        with mean permutation importance strictly below this value are
        dropped.  A value of ``0.0`` keeps all features that contribute
        at least marginally.
    n_jobs : int or None, default=None
        Number of threads scoring the permuted columns in parallel (``-1``
        uses every core).  The permutations are drawn before scoring, so the
        importances do not depend on ``n_jobs``.

    Attributes
    ----------
    selected_features_ : list[str]
        Column names that survive the importance threshold.
    columns_to_drop_ : list[str]
        Column names dropped due to low permutation importance.
    importances_ : dict[str, float]
        Mean permutation importance for each input feature.

    Examples
    --------
    >>> import polars as pl
    >>> from sklearn.ensemble import RandomForestClassifier
    >>> from gators.feature_selection import PermutationImportanceSelector

    >>> X = pl.DataFrame({
    ...     "informative": [i % 2 for i in range(100)],
    ...     "noise":       [0] * 100,
    ... })
    >>> y = pl.Series("target", [i % 2 for i in range(100)])
    >>> estimator = RandomForestClassifier(n_estimators=10, random_state=0)
    >>> selector = PermutationImportanceSelector(
    ...     estimator=estimator, n_repeats=5, threshold=0.0
    ... )
    >>> _ = selector.fit(X, y)
    >>> X_transformed = selector.transform(X)
    """

    estimator: object
    n_repeats: Annotated[int, Field(ge=1)] = 5
    threshold: float = 0.0
    n_jobs: int | None = None

    _importances: dict[str, float] = PrivateAttr(default_factory=dict)

    @property
    def importances_(self) -> dict[str, float]:
        return self._importances

    def fit(
        self, X: pl.DataFrame, y: pl.Series | None = None, sample_weight: Any = None
    ) -> "PermutationImportanceSelector":
        """Fit estimator and compute permutation importances.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame.
        y : pl.Series
            Target series.
        sample_weight : array-like of float, default=None
            One non-negative weight per row; a row of weight 0 is ignored. If None, every
            row counts equally.

        Returns
        -------
        PermutationImportanceSelector
            The fitted transformer instance.
        """
        if y is None:
            raise ValueError("y must be provided for PermutationImportanceSelector.fit()")

        weights = None
        if sample_weight is not None:
            X, y, weights = weighted_rows(X, y, sample_weight)
        params = {} if weights is None else {"sample_weight": weights.to_numpy()}
        X_array = X.to_numpy()
        y_array = y.to_numpy()

        self.estimator.fit(X_array, y_array, **params)  # type: ignore[attr-defined]
        baseline_score = self.estimator.score(X_array, y_array, **params)  # type: ignore[attr-defined]

        # Draw every permutation up front, in the same order as a sequential loop,
        # so the result does not depend on n_jobs.
        rng = np.random.default_rng(0)
        perms = [
            [rng.permutation(X_array.shape[0]) for _ in range(self.n_repeats)]
            for _ in range(X_array.shape[1])
        ]
        scores = Parallel(n_jobs=self.n_jobs, prefer="threads")(
            delayed(_permuted_scores)(
                self.estimator, X_array, y_array, col_idx, perms[col_idx], params
            )
            for col_idx in range(X_array.shape[1])
        )
        mean_importances = baseline_score - np.array([np.mean(s) for s in scores])

        self._importances = {col: float(mean_importances[i]) for i, col in enumerate(X.columns)}
        self._selected_features = [
            col for col in X.columns if self._importances[col] >= self.threshold
        ]
        self._columns_to_drop = [
            col for col in X.columns if self._importances[col] < self.threshold
        ]
        return self
