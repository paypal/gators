# SPDX-License-Identifier: Apache-2.0
import polars as pl


def map_substring_replacements(X: pl.DataFrame, old: str, new: str) -> dict:
    """
    Create a mapping to replace substrings in string column values.

    This function is primarily used to handle column names containing whitespaces
    that are generated after one-hot encoding. LightGBM (and some other ML libraries)
    throw errors when column names contain whitespaces, so this utility helps create
    a mapping to replace them (e.g., spaces with underscores).

    Parameters
    ----------
    X : pl.DataFrame
        Input DataFrame with string columns to process.
    old : str
        Substring to search for in the string values (e.g., " " for whitespace).
    new : str
        Replacement substring (e.g., "_" for underscore).

    Returns
    -------
    dict
        Nested dictionary mapping column names to value replacements:
        {column_name: {old_value: new_value, ...}, ...}

    Examples
    --------
    >>> import polars as pl
    >>> X = pl.DataFrame({
    ...     'categories': ['cat A', 'cat B', 'cat A', 'dog C'],
    ...     'numbers': [1, 2, 3, 4]
    ... })
    >>> # Replace spaces with underscores in string values
    >>> mapping = map_substring_replacements(X, old=' ', new='_')
    >>> list(mapping)
    ['categories']
    >>> sorted(mapping['categories'].items())
    [('cat A', 'cat_A'), ('cat B', 'cat_B'), ('dog C', 'dog_C')]

    Notes
    -----
    - Only processes string and categorical columns (pl.String, pl.Categorical, or pl.Enum dtype)
    - Only includes columns where the substring is found
    - Common use case: After one-hot encoding, column names like "color__light blue"
      should be changed to "color__light_blue" for LightGBM compatibility
    """
    columns = [
        col
        for col, dtype in X.schema.items()
        if dtype == pl.String or isinstance(dtype, (pl.Categorical, pl.Enum))
    ]
    if not columns:
        return {}

    # Deduplicate first, then search only the distinct values, for all columns in one
    # parallel pass (each column's matches gathered into a single list value).
    def _matching_values(column: str) -> pl.Expr:
        # maintain_order: the value list and the contains() mask must align row for row.
        values = pl.col(column).unique(maintain_order=True).cast(pl.String)
        return values.filter(values.str.contains(old, literal=True)).implode()

    matches = X.select([_matching_values(c) for c in columns]).row(0)

    mapping = {}
    for column, categories in zip(columns, matches, strict=True):
        if categories:
            mapping[column] = {cat: cat.replace(old, new) for cat in categories}
    return mapping
