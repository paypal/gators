# SPDX-License-Identifier: Apache-2.0
from typing import Annotated

import numpy as np
import polars as pl
from pydantic import Field, PrivateAttr

from ..transformer._base_transformer import ColumnSelection, _BaseTransformer


def find_connected_components(adj_list: dict[int, set[int]]) -> list[set[int]]:
    """
    Find all connected components in an undirected graph represented by an adjacency list.

    Parameters
    ----------
    adj_list : dict[int, int]
        Dictionary representing the adjacency list of the graph.
        The keys are nodes, and the values are sets of neighboring nodes.

    Returns
    -------
    list[Set[int]]
        A list of sets, where each set represents a connected component of the graph.
        Each set contains the nodes that are part of the connected component.

    Examples
    --------
    >>> adj_list = {
    ...     0: {1, 2},
    ...     1: {0, 3},
    ...     2: {0},
    ...     3: {1},
    ...     4: {5},
    ...     5: {4}
    ... }
    >>> find_connected_components(adj_list)
    [{0, 1, 2, 3}, {4, 5}]
    """
    visited = set()
    components: list[set[int]] = []

    def Xs(start: int, component: set[int]) -> None:
        # Iterative DFS (explicit stack) - a recursive version can blow Python's default
        # recursion limit (1000) when a single connected component spans hundreds+ of highly
        # intercorrelated columns (e.g. Vesta's V1-V339 block in the IEEE fraud dataset).
        stack = [start]
        while stack:
            node = stack.pop()
            if node in visited:
                continue
            visited.add(node)
            component.add(node)
            for neighbor in adj_list[node]:
                if neighbor not in visited:
                    stack.append(neighbor)

    for node in adj_list:
        if node not in visited:
            component: set[int] = set()
            Xs(node, component)
            if len(component) > 1:
                components.append(component)

    return components


class CorrelationFilter(_BaseTransformer):
    """Filters out highly correlated numeric columns.

    Identifies groups of highly correlated columns and removes all but one from each group,
    helping to reduce multicollinearity in the dataset.

    Parameters
    ----------
    subset : list[str], polars selector or None, default=None
        List of numeric columns to consider for correlation filtering. If None, all numeric columns are used.
    max_corr : float
        Maximum allowed absolute correlation between columns. Must be > 0 and <= 1.
        Columns with correlation >= max_corr are considered highly correlated.

    Examples
    --------
    >>> from gators.data_cleaning import CorrelationFilter
    >>> import polars as pl

    >>> X ={'A': [1, 2, 3, 4],
    ...         'B': [4, 3, 2, 1],
    ...         'C': [1, 2, 1, 2],
    ...         'y': [1, 1, 0, 0]}
    >>> X = pl.DataFrame(X)
    >>> # Example 1
    >>> corr_filter = CorrelationFilter(max_corr=0.9)
    >>> _ = corr_filter.fit(X)
    >>> result = corr_filter.transform(X)
    >>> result
    shape: (4, 3)
    ┌─────┬─────┬─────┐
    │ A   ┆ C   ┆ y   │
    │ --- ┆ --- ┆ --- │
    │ i64 ┆ i64 ┆ i64 │
    ╞═════╪═════╪═════╡
    │ 1   ┆ 1   ┆ 1   │
    │ 2   ┆ 2   ┆ 1   │
    │ 3   ┆ 1   ┆ 0   │
    │ 4   ┆ 2   ┆ 0   │
    └─────┴─────┴─────┘

    >>> # Example 2
    >>> corr_filter = CorrelationFilter(subset=['A', 'B'], max_corr=1)
    >>> _ = corr_filter.fit(X)
    >>> result = corr_filter.transform(X)
    >>> result
    shape: (4, 3)
    ┌─────┬─────┬─────┐
    │ A   ┆ C   ┆ y   │
    │ --- ┆ --- ┆ --- │
    │ i64 ┆ i64 ┆ i64 │
    ╞═════╪═════╪═════╡
    │ 1   ┆ 1   ┆ 1   │
    │ 2   ┆ 2   ┆ 1   │
    │ 3   ┆ 1   ┆ 0   │
    │ 4   ┆ 2   ┆ 0   │
    └─────┴─────┴─────┘
    """

    subset: ColumnSelection | None = None
    max_corr: Annotated[float, Field(gt=0.0, le=1.0)]
    _to_drop: list[str] = PrivateAttr(default_factory=list)

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> "CorrelationFilter":
        """Fit the transformer by identifying highly correlated columns to drop.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame with numeric columns.
        y : pl.Series, default=None
            Target series (not used, present for sklearn compatibility).

        Returns
        -------
        CorrelationFilter
            The fitted transformer instance.
        """
        if not self._subset:
            self._subset = [col for col in X.columns if X[col].dtype.is_numeric()]

        # Filter out constant columns (zero variance) to avoid division by zero warning
        stds = X.select(pl.col(self._subset).std()).row(0) if self._subset else ()
        non_constant_cols = [col for col, s in zip(self._subset, stds, strict=True) if s != 0]

        # If no non-constant columns or only one, nothing to filter
        if len(non_constant_cols) <= 1:
            self._to_drop = []
            return self

        _X_corr_np = np.abs(X[non_constant_cols].corr().to_numpy())
        n = _X_corr_np.shape[0]
        mask = np.triu(np.ones((n, n)), k=1).astype(bool)

        rows, cols = np.where((mask) & (_X_corr_np >= self.max_corr))

        if len(rows) == 0:
            self._to_drop = []
            return self

        adj_list: dict[int, set[int]] = {i: set() for i in range(n)}
        for i, j in zip(rows.tolist(), cols.tolist(), strict=False):
            adj_list[i].add(j)
            adj_list[j].add(i)

        components = find_connected_components(adj_list)

        to_drop = set()
        for component in components:
            sorted_component = sorted(component)
            to_drop.update(sorted_component[1:])

        self._to_drop = [non_constant_cols[i] for i in sorted(to_drop)]
        return self

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Transform the DataFrame by dropping highly correlated columns.

        Parameters
        ----------
        X : pl.DataFrame
            Input DataFrame to transform.

        Returns
        -------
        pl.DataFrame
            DataFrame with highly correlated columns removed.
        """
        return X.drop(self._to_drop)
