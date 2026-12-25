# SPDX-License-Identifier: Apache-2.0
"""Choose the preprocessing steps of a gradient-boosted tree model from the column dtypes."""

from dataclasses import dataclass, field
from itertools import combinations
from typing import Annotated, Any, Literal, cast

import polars as pl
from pydantic import Field, PrivateAttr
from sklearn.utils.validation import has_fit_parameter

from ..clippers import CustomClipper
from ..data_cleaning import (
    CastColumns,
    DropColumns,
    DropConstantColumns,
    RenameColumns,
    SentinelToNull,
    UnnestStruct,
)
from ..encoders import CountEncoder, MultiHotEncoder, OneHotEncoder, TargetEncoder
from ..feature_generation import ListFeatures, MathFeatures
from ..feature_generation_dt import (
    BusinessTimeFeatures,
    CyclicFeatures,
    DiffFeatures,
    HolidayFeatures,
    OrdinalFeatures,
)
from ..feature_generation_str import CombineFeatures, TfidfFeatures, WordStatistics
from ..imputers import BooleanImputer, NumericImputer, StringImputer
from ..pipeline.pipeline import Pipeline
from ..transformer._base_transformer import _BaseTransformer
from ._task import infer_task

Role = Literal[
    "numeric", "boolean", "categorical", "text", "datetime", "elapsed", "list", "labels", "drop"
]

_DATE_COMPONENTS = ["year", "month", "day_of_month", "day_of_week", "day_of_year"]
# Components that wrap around, so that December is next to January.
_CYCLIC_COMPONENTS = ["month", "day_of_month", "day_of_week"]
_ANGLES = [0.0, 90.0]  # sine and cosine
_LIST_FUNCS: list[Any] = ["length", "mean", "std", "min", "max"]
# Endings of the generated columns, except those that come from values such as categories.
_ENDINGS = [
    "is_null",
    "length__is_null",
    *_LIST_FUNCS,
    *_DATE_COMPONENTS,
    "hour",
    *(f"{c}__{f}" for c in [*_CYCLIC_COMPONENTS, "hour"] for f in ("sin0", "sin90")),
    "is_business_day",
    "is_business_hour",
    "is_holiday",
    "days_to_holiday",
    "days_from_holiday",
]
_VALUE_ENDINGS = [
    "MISSING",
    "count_enc",
    "n_words",
    "avg_word_length",
    "n_unique_words",
    "max_word_length",
    "min_word_length",
]
# Larger numbers are clipped: they, or their differences, would be infinite as 32-bit floats.
_MAX_NUMBER = 1e38

# Only unambiguous, year-first formats: day-first and month-first strings look the same.
_DATE_FORMATS: list[tuple[Any, str]] = [
    (pl.Date, "%Y-%m-%d"),
    (pl.Date, "%Y/%m/%d"),
    (pl.Datetime, "%Y-%m-%d %H:%M:%S%.f"),
    (pl.Datetime, "%Y-%m-%dT%H:%M:%S%.f"),
    # A literal Z keeps the UTC times naive, so they can be compared with the other columns.
    (pl.Datetime, "%Y-%m-%d %H:%M:%S%.fZ"),
    (pl.Datetime, "%Y-%m-%dT%H:%M:%S%.fZ"),
    # Offsets such as +02:00, +0200 or +02, also mixed with Z. These parse to zoned UTC times.
    (pl.Datetime, "%Y-%m-%d %H:%M:%S%.f%#z"),
    (pl.Datetime, "%Y-%m-%dT%H:%M:%S%.f%#z"),
]
# More date columns than this give no pairwise differences: their number grows quadratically.
_MAX_PAIRED_DATES = 4
# Likewise for `pair_features`: at most 66 pairs of numbers and 36 pairs of categories.
_MAX_PAIRED_NUMBERS = 12
_MAX_PAIRED_CATEGORIES = 9
# Ratios are clipped to it, because a larger number becomes infinite in the Float32 of a model.
_MAX_RATIO = 1e38


@dataclass
class _Column:
    """Planning decision for one column."""

    name: str
    dtype: Any
    role: str
    reason: str
    n_unique: int = 0
    parse: tuple[Any, str | None] | None = None  # dtype and format of a String to parse
    transformers: list[str] = field(default_factory=list)

    @property
    def parsed_dtype(self) -> Any:
        return self.parse[0] if self.parse else self.dtype

    # Whether the label "length" takes the name of the number of labels.
    has_length_label: bool = False

    @property
    def length(self) -> str:
        """Name of the generated column that holds the length of a list."""
        return f"{self.name}{'_' if self.has_length_label else '__'}length"


def _is_enum(dtype: Any) -> bool:
    return isinstance(dtype, pl.Enum) or dtype == pl.Enum


def _is_label(dtype: Any) -> bool:
    return dtype in (pl.String, pl.Categorical) or _is_enum(dtype)


class FeaturePlanner(_BaseTransformer):
    """Choose, then fit, the preprocessing steps that suit boosted trees for each column.

    ``fit`` reads the dtype and a few statistics of every column, gives the column a role, and
    builds an ordinary ``Pipeline`` from the roles. ``plan_`` explains each choice and
    ``build`` returns the unfitted pipeline, to edit it or put another model after it.

    Missing values are imputed, and a ``{column}__is_null`` indicator keeps the missingness
    visible to the model. The indicator is dropped when the training column has no nulls. Nothing
    is scaled, clipped or discretized, which boosted trees do not need.

    ============= ================================== =========================================
    Role          Columns                            Transformers
    ============= ================================== =========================================
    numeric       integers, floats, Decimal,         ``SentinelToNull`` for the infinities of
                  String holding numbers             floats, ``NumericImputer`` (mean)
    boolean       Boolean                            ``BooleanImputer`` (constant False)
    categorical   String, Categorical, Enum          ``StringImputer`` (constant "MISSING"),
                                                     then ``OneHotEncoder`` up to
                                                     ``max_onehot`` values, else
                                                     ``CountEncoder`` and cross-fitted
                                                     ``TargetEncoder``
    text          String of several words            ``StringImputer`` (constant ""),
                                                     ``WordStatistics``, ``TfidfFeatures``
    datetime      Date, Datetime, String holding     ``OrdinalFeatures``, ``CyclicFeatures``,
                  year-first dates                   ``BusinessTimeFeatures``,
                                                     ``HolidayFeatures`` with
                                                     ``holiday_country``, ``DiffFeatures``
                                                     between dates, ``CastColumns`` to
                                                     integer, ``NumericImputer``
    elapsed       Duration, Time                     ``CyclicFeatures`` for the hour of a Time,
                                                     ``CastColumns`` to integer,
                                                     ``NumericImputer``
    list          List or Array of numbers           ``ListFeatures``, ``NumericImputer``
    labels        List of strings                    ``ListFeatures``, ``MultiHotEncoder``,
                                                     ``NumericImputer``
    drop          constant, identifier-like,         ``DropColumns``
                  Object, Binary, nested lists
    ============= ================================== =========================================

    Struct columns are first flattened by ``UnnestStruct``, and each field gets its own role.

    Parameters
    ----------
    task : {"auto", "binary", "multiclass", "regression"}, default="auto"
        Learning task, which sets the target encoding. ``"auto"`` infers it from ``y``: two
        distinct values are binary, labels and integers with at most 20 distinct values are
        multiclass, and the rest is regression.
    roles : dict[str, str] or None, default=None
        Roles that override the detected ones, by column name. Use it for what a dtype cannot
        show, such as ``{"store_id": "categorical", "row_number": "drop"}``. Struct fields are
        named ``struct__field``.
    impute : {"mean", "median"} or None, default="mean"
        Statistic that replaces the nulls of numeric columns. None turns off every imputer,
        those of the other roles included, and leaves the nulls to the model, which learns a
        direction for them at each split.
    holiday_country : str or None, default=None
        Country code of ``HolidayFeatures``, such as ``"US"``. None adds no holiday features,
        because the data does not tell which country applies.
    pair_features : bool, default=False
        Add the difference and the ratio of each pair of numeric columns (``MathFeatures``), and
        the frequency of each pair of categorical values (``CombineFeatures`` and
        ``CountEncoder``). Only the first 12 numeric and the first 9 categorical columns are
        paired, which adds at most 168 columns. They help when columns are comparable, such as
        two prices or two coordinates, and can be noise otherwise. ``AutoGBT`` tries both.
    max_onehot : int, default=10
        Largest number of distinct values, null included, of a one-hot encoded column.
    id_ratio : float, default=0.95
        A String column above ``max_onehot`` whose share of distinct values exceeds this is
        dropped as an identifier, unless it is text.
    text_min_words : float, default=4.0
        Mean number of words from which a String column above ``max_onehot`` is text.
    max_text_features : int, default=50
        Largest number of TF-IDF columns of a text column, and of labels of a list column.
    encoding_cv : int, default=5
        Number of folds of the cross-fitted target encoding (see ``TargetEncoder``).
    random_state : int or None, default=0
        Seed of the target-encoding folds.

    Examples
    --------
    >>> import polars as pl
    >>> from gators.automl import FeaturePlanner
    >>> X = pl.DataFrame({
    ...     "amount": [10.0, None, 25.0, 40.0],
    ...     "plan": ["free", "pro", "free", None],
    ...     "source": ["web", "web", "web", "web"],
    ... })
    >>> planner = FeaturePlanner().fit(X, pl.Series([0, 1, 0, 1]))
    >>> planner.plan_.select("column", "role", "transformers").rows()
    [('amount', 'numeric', 'SentinelToNull + NumericImputer'), \
('plan', 'categorical', 'StringImputer + OneHotEncoder'), ('source', 'drop', 'DropColumns')]
    >>> planner.transform(X).columns
    ['amount', 'plan__free', 'plan__pro', 'plan__MISSING', 'amount__is_null']
    >>> planner.transform(X)["amount"].to_list()
    [10.0, 25.0, 25.0, 40.0]

    A role that the dtype cannot show is set by hand:

    >>> stores = pl.DataFrame({"store_id": [7, 9, 7, 9], "sales": [1.0, 2.0, 3.0, 5.0]})
    >>> FeaturePlanner(roles={"store_id": "categorical"}).fit_transform(stores).columns
    ['sales', 'store_id__7', 'store_id__9']

    Notes
    -----
    - The plan reads ``X`` only. The target is used by the steps, when the pipeline is fitted.
    - Without ``y``, columns above ``max_onehot`` are count encoded only.
    - Integer codes and integer identifiers look like quantities. They are kept as numbers;
      ``plan_`` points out integer columns whose values are all distinct.
    """

    task: Literal["auto", "binary", "multiclass", "regression"] = "auto"
    roles: dict[str, Role] | None = None
    impute: Literal["mean", "median"] | None = "mean"
    holiday_country: str | None = None
    pair_features: bool = False
    max_onehot: Annotated[int, Field(ge=2)] = 10
    id_ratio: Annotated[float, Field(gt=0, le=1)] = 0.95
    text_min_words: Annotated[float, Field(gt=1)] = 4.0
    max_text_features: Annotated[int, Field(ge=1)] = 50
    encoding_cv: Annotated[int, Field(ge=2)] = 5
    random_state: int | None = 0
    _pipeline: Pipeline | None = PrivateAttr(default=None)
    _plan: pl.DataFrame | None = PrivateAttr(default=None)

    @property
    def pipeline_(self) -> Pipeline:
        """Fitted preprocessing pipeline."""
        self.check_is_fitted()
        assert self._pipeline is not None
        return self._pipeline

    @property
    def plan_(self) -> pl.DataFrame:
        """One row per column: ``column``, ``dtype``, ``role``, ``transformers``, ``reason``."""
        if self._plan is None:
            self.check_is_fitted()
        assert self._plan is not None
        return self._plan

    def build(self, X: pl.DataFrame | pl.LazyFrame, y: Any = None) -> Pipeline:
        """Plan the steps for ``X`` and return them as an unfitted pipeline.

        Parameters
        ----------
        X : pl.DataFrame or pl.LazyFrame
            Training features.
        y : pl.Series or array-like, default=None
            Target, used only to infer the task when ``task="auto"``.

        Returns
        -------
        Pipeline
            Unfitted pipeline of gators transformers, without a model. ``plan_`` describes it.
        """
        if isinstance(X, pl.LazyFrame):
            X = X.collect()
        if X.is_empty():
            raise ValueError("FeaturePlanner: X has no rows or no columns to plan from.")
        steps: list[tuple[str, Any]] = []
        roles = dict(self.roles or {})

        structs = [
            c for c, dt in X.schema.items() if isinstance(dt, pl.Struct) and roles.get(c) != "drop"
        ]
        if structs:
            steps.append(("unnest", UnnestStruct(subset=structs)))
            X = UnnestStruct(subset=structs).fit_transform(X)
        unknown = sorted(set(roles) - set(X.columns))
        if unknown:
            raise ValueError(f"FeaturePlanner: roles names columns that X does not have: {unknown}")

        columns = self._detect(cast(pl.DataFrame, X), roles)
        if all(column.role == "drop" for column in columns):
            raise ValueError(
                "FeaturePlanner: every column is constant, identifier-like or of an unsupported "
                "dtype. Set `roles` to keep some of them."
            )
        if labels := [c for c in columns if c.role == "labels"]:
            has_length = cast(pl.DataFrame, X).select(
                pl.col(c.name).list.eval(pl.element().cast(pl.String) == "length").list.any().any()
                for c in labels
            )
            for column, clashes in zip(labels, has_length.row(0), strict=True):
                column.has_length_label = bool(clashes)
        sources = [column.name for column in columns]
        frame = cast(pl.DataFrame, X)
        steps += self._steps(
            columns, self._target_type(y), _huge(frame, columns), _clashes(frame, columns)
        )
        self._plan = pl.DataFrame(
            [
                (name, str(c.dtype), c.role, " + ".join(c.transformers), c.reason)
                for name, c in zip(sources, columns, strict=True)
            ],
            schema=dict.fromkeys(["column", "dtype", "role", "transformers", "reason"], pl.String),
            orient="row",
        )
        return Pipeline(steps=steps)

    def _target_type(self, y: Any) -> str | None:
        """Return the ``target_type`` of the target encoder, or None without a target."""
        task: str = self.task
        if task == "auto":
            if y is None:
                return None
            task = infer_task(y if isinstance(y, pl.Series) else pl.Series("y", y))
        return "continuous" if task == "regression" else task

    def _detect(self, X: pl.DataFrame, roles: dict[str, Any]) -> list[_Column]:
        """Give every column a role, from two passes over the frame."""
        stats = self._statistics(X)
        columns = []
        for name, dtype in X.schema.items():
            column = self._detect_column(name, dtype, stats, X.height)
            forced = roles.get(name)
            if forced is not None and forced != column.role:
                _check_role(name, dtype, forced)
                if not (forced in ("numeric", "datetime") and column.parse):
                    column.parse = None
                if forced == "numeric" and dtype == pl.String:
                    column.parse = (pl.Float64, None)
                if forced == "datetime" and dtype == pl.String:
                    raise ValueError(
                        f"FeaturePlanner: column {name!r} does not hold year-first dates. "
                        "Parse it with CastColumns(format=...) first."
                    )
                column.role, column.reason = forced, "set by `roles`"
            columns.append(column)
        return columns

    @staticmethod
    def _statistics(X: pl.DataFrame) -> dict[str, Any]:
        """Compute the statistics that the roles depend on, all columns at once."""
        exprs = []
        for name, dtype in X.schema.items():
            col = pl.col(name)
            exprs.append(col.null_count().alias(f"{name}|nulls"))
            if dtype.is_nested() or dtype in (pl.Object, pl.Binary, pl.Null):
                continue
            values = col.fill_nan(None) if dtype.is_float() else col
            exprs.append(values.n_unique().alias(f"{name}|unique"))
            if dtype == pl.String:
                exprs += [
                    col.str.count_matches(r"\S+").mean().alias(f"{name}|words"),
                    col.cast(pl.Float64, strict=False).count().alias(f"{name}|numbers"),
                    # "007" and "02139" are codes: a number would lose the leading zeros.
                    col.str.contains(r"^\s*[+-]?0\d").any().alias(f"{name}|zeros"),
                ]
                exprs += [
                    col.str.strptime(target, fmt, strict=False).count().alias(f"{name}|date{i}")
                    for i, (target, fmt) in enumerate(_DATE_FORMATS)
                ]
        return X.select(exprs).row(0, named=True)

    def _detect_column(self, name: str, dtype: Any, stats: dict[str, Any], height: int) -> _Column:
        """Return the detected role of one column."""

        def column(role: str, reason: str, **kwargs: Any) -> _Column:
            return _Column(name, dtype, role, reason, n_unique=n_unique, **kwargs)

        n_unique = stats.get(f"{name}|unique", 0)
        n_valid = height - stats[f"{name}|nulls"]
        if n_valid == 0:
            return column("drop", "only nulls")
        if isinstance(dtype, (pl.List, pl.Array)):
            inner = dtype.inner
            if inner.is_numeric():  # type: ignore[union-attr]
                return column("list", "numbers in a list")
            if isinstance(dtype, pl.List) and _is_label(inner):
                return column("labels", "strings in a list")
            return column("drop", f"no transformer for a list of {inner}")
        if f"{name}|unique" not in stats:
            return column("drop", f"no transformer for {dtype}")
        if n_unique <= 1:
            return column("drop", "constant")
        if dtype == pl.Boolean:
            return column("boolean", "true or false")
        if dtype.is_numeric():
            if dtype.is_integer() and n_unique == height > self.max_onehot:
                return column("numeric", "all values are distinct; drop it if it is an identifier")
            return column("numeric", "a number")
        if dtype in (pl.Duration, pl.Time):
            return column("elapsed", "as an integer")
        if dtype.is_temporal():
            return column("datetime", "calendar parts and an integer time")
        if dtype == pl.String:
            if stats[f"{name}|numbers"] == n_valid and not stats[f"{name}|zeros"]:
                return column("numeric", "every string is a number", parse=(pl.Float64, None))
            for i, parse in enumerate(_DATE_FORMATS):
                if stats[f"{name}|date{i}"] == n_valid:
                    return column("datetime", f"every string is a {parse[1]} date", parse=parse)
        if n_unique <= self.max_onehot:
            return column("categorical", f"{n_unique} distinct values")
        if dtype == pl.String:
            words = stats[f"{name}|words"]
            if words >= self.text_min_words:
                return column("text", f"{words:.1f} words on average")
            if n_unique > self.id_ratio * n_valid:
                return column("drop", f"identifier: {n_unique} distinct values in {n_valid} rows")
        return column("categorical", f"{n_unique} distinct values")

    def _steps(
        self,
        columns: list[_Column],
        target_type: str | None,
        huge: list[_Column],
        renamed: dict[str, str],
    ) -> list[tuple[str, Any]]:
        """Turn the roles into pipeline steps, and record the transformers of each column."""
        steps: list[tuple[str, Any]] = []

        def add(name: str, transformer: Any, used: list[_Column]) -> None:
            steps.append((name, transformer))
            for column in used:
                label = type(transformer).__name__
                if label not in column.transformers:
                    column.transformers.append(label)

        def names(selected: list[_Column]) -> list[str]:
            return [c.name for c in selected]

        by_role: dict[str, list[_Column]] = {}
        for column in columns:
            by_role.setdefault(column.role, []).append(column)

        if dropped := by_role.get("drop"):
            add("drop", DropColumns(subset=names(dropped)), dropped)

        if renamed:
            used = [c for c in columns if c.name in renamed]
            add("rename", RenameColumns(column_mapping=renamed), used)
            for column in used:
                column.name = renamed[column.name]

        parses = dict.fromkeys(c.parse for c in columns if c.parse and c.role != "drop")
        for i, (dtype, fmt) in enumerate(parses):
            used = [c for c in columns if c.role != "drop" and c.parse == (dtype, fmt)]
            cast = CastColumns(subset=names(used), dtype=dtype, format=fmt, strict=False)
            add(f"parse_{i}", cast, used)
            if fmt and fmt.endswith("%#z"):
                # Without the zone, the UTC times can be compared with the other columns.
                add(f"to_utc_{i}", CastColumns(subset=names(used), dtype=dtype), used)

        self._add_time_steps(add, by_role)

        list_columns = by_role.get("list", [])
        if list_columns:
            add(
                "lists",
                ListFeatures(subset=names(list_columns), func=_LIST_FUNCS, drop_columns=True),
                list_columns,
            )
        if labels := by_role.get("labels"):
            add("label_counts", ListFeatures(subset=names(labels), func=["length"]), labels)
            if clashing := [c for c in labels if c.length != f"{c.name}__length"]:
                mapping = {f"{c.name}__length": c.length for c in clashing}
                add("rename_counts", RenameColumns(column_mapping=mapping), clashing)
            add(
                "labels",
                MultiHotEncoder(subset=names(labels), max_categories=self.max_text_features),
                labels,
            )

        if text := by_role.get("text"):
            if self.impute:
                fill = StringImputer(
                    strategy="constant", value="", subset=names(text), add_indicator=True
                )
                add("impute_text", fill, text)
            add("word_statistics", WordStatistics(subset=names(text), drop_columns=False), text)
            add(
                "tfidf",
                TfidfFeatures(
                    subset=names(text), max_features=self.max_text_features, drop_columns=True
                ),
                text,
            )

        if self.pair_features:
            _add_category_pairs(add, by_role.get("categorical", []), {c.name for c in columns})
        self._add_category_steps(add, by_role.get("categorical", []), target_type)

        # XGBoost rejects infinities. New data may hold some even if the training data does not.
        floats = [c for c in by_role.get("numeric", []) if c.parsed_dtype.is_float()]
        float_lists = [c for c in list_columns if c.dtype.inner.is_float()]
        if floats or float_lists:
            subset = names(floats) + [
                f"{c.name}__{func}" for c in float_lists for func in _LIST_FUNCS[1:]
            ]
            sentinel = SentinelToNull(subset=subset, values=[float("inf"), float("-inf")])
            add("infinities", sentinel, floats + float_lists)
        if huge:
            clipper = CustomClipper(
                lower_bounds=dict.fromkeys(names(huge), -_MAX_NUMBER),
                upper_bounds=dict.fromkeys(names(huge), _MAX_NUMBER),
            )
            add("clip_huge", clipper, huge)

        if self.impute:
            self._add_numeric_imputers(add, by_role, self.impute)
        if self.pair_features:
            taken = {c.name for c in columns}
            _add_numeric_pairs(add, by_role.get("numeric", []), taken, self.impute)

        # Generated columns can be constant, such as the year of dates within one year.
        steps.append(("constant", DropConstantColumns(include_na=True)))
        return steps

    @staticmethod
    def _add_numeric_imputers(
        add: Any, by_role: dict[str, list[_Column]], strategy: Literal["mean", "median"]
    ) -> None:
        """Impute the Boolean columns, then the numeric ones, generated columns included."""
        if booleans := by_role.get("boolean"):
            subset = [c.name for c in booleans]
            fill = BooleanImputer(
                strategy="constant", value=False, subset=subset, add_indicator=True
            )
            add("impute_boolean", fill, booleans)

        numeric = by_role.get("numeric", [])
        # The mean of an integer column is truncated: 0.7 would become 0.
        if integers := [c for c in numeric if c.parsed_dtype.is_integer()]:
            subset = [c.name for c in integers]
            add("to_float", CastColumns(subset=subset, dtype=pl.Float64), integers)

        # One indicator per source column: that of a list is the null of its length.
        times = by_role.get("datetime", []) + by_role.get("elapsed", [])
        lists = by_role.get("list", []) + by_role.get("labels", [])
        if numeric or times or lists:
            subset = [c.name for c in numeric + times] + [c.length for c in lists]
            fill_numeric = NumericImputer(strategy=strategy, subset=subset, add_indicator=True)
            add("impute_numeric", fill_numeric, numeric + times + lists)
        # The other generated columns: calendar parts, gaps, list and word statistics.
        if generated := times + lists + by_role.get("text", []):
            add("impute_generated", NumericImputer(strategy=strategy), generated)

    def _add_time_steps(self, add: Any, by_role: dict[str, list[_Column]]) -> None:
        """Add the calendar parts, the gaps between dates and the integer times."""
        times = by_role.get("datetime", [])
        dates = [c for c in times if c.parsed_dtype == pl.Date]
        datetimes = [c for c in times if c.parsed_dtype != pl.Date]
        for name, used, extra in [("date", dates, []), ("datetime", datetimes, ["hour"])]:
            if used:
                components: Any = _DATE_COMPONENTS + extra
                subset = [c.name for c in used]
                add(f"{name}_parts", OrdinalFeatures(subset=subset, components=components), used)
                cyclic = CyclicFeatures(
                    subset=subset, components=_CYCLIC_COMPONENTS + extra, angles=_ANGLES
                )
                add(f"{name}_cycles", cyclic, used)
                features = ["is_business_day"] + ["is_business_hour" for _ in extra]
                business = BusinessTimeFeatures(subset=subset, features=features)
                add(f"{name}_business", business, used)
        if times and self.holiday_country:
            holidays = HolidayFeatures(subset=[c.name for c in times], country=self.holiday_country)
            add("holidays", holidays, times)
        if clocks := [c for c in by_role.get("elapsed", []) if c.dtype == pl.Time]:
            subset = [c.name for c in clocks]
            add(
                "time_cycles",
                CyclicFeatures(subset=subset, components=["hour"], angles=_ANGLES),
                clocks,
            )

        if 1 < len(times) <= _MAX_PAIRED_DATES:
            pairs: dict[str, list[tuple[_Column, _Column]]] = {"d": [], "h": []}
            for a, b in combinations(times, 2):
                if pl.Date in (a.parsed_dtype, b.parsed_dtype):
                    pairs["d"].append((a, b))
                # A zoned and a naive Datetime cannot be subtracted.
                elif _time_zone(a) == _time_zone(b):
                    pairs["h"].append((a, b))
            for unit, selected in pairs.items():
                if selected:
                    diff = DiffFeatures(
                        column_pairs=[(a.name, b.name) for a, b in selected],
                        units=[unit],  # type: ignore[list-item]
                    )
                    add(f"gaps_{unit}", diff, [c for pair in selected for c in pair])

        # The integer time orders the dates across years; the raw column is then not needed.
        if elapsed := times + by_role.get("elapsed", []):
            add(
                "time_to_int",
                CastColumns(subset=[c.name for c in elapsed], dtype=pl.Int64),
                elapsed,
            )

    def _add_category_steps(
        self, add: Any, categorical: list[_Column], target_type: str | None
    ) -> None:
        """Add one-hot encoding for few categories, count and target encoding for many."""
        # An Enum cannot hold the imputed value.
        others = [
            c
            for c in categorical
            if not _is_label(c.dtype) or (self.impute is not None and _is_enum(c.dtype))
        ]
        if others:
            subset = [c.name for c in others]
            add("to_string", CastColumns(subset=subset, dtype=pl.String), others)
        if categorical and self.impute:
            subset = [c.name for c in categorical]
            fill = StringImputer(strategy="constant", value="MISSING", subset=subset)
            add("impute_category", fill, categorical)
        few = [c for c in categorical if c.n_unique <= self.max_onehot]
        many = [c for c in categorical if c.n_unique > self.max_onehot]
        if few:
            add("onehot", OneHotEncoder(subset=[c.name for c in few]), few)
        if many:
            subset = [c.name for c in many]
            count = CountEncoder(
                subset=subset, normalize=True, inplace=False, drop_columns=target_type is None
            )
            add("count", count, many)
            if target_type is not None:
                target = TargetEncoder(
                    subset=subset,
                    cv=self.encoding_cv,
                    smooth="auto",
                    target_type=target_type,  # type: ignore[arg-type]
                    random_state=self.random_state,
                )
                add("target", target, many)

    def fit(self, X: pl.DataFrame, y: Any = None, sample_weight: Any = None) -> "FeaturePlanner":
        """Plan the steps, then fit them.

        Parameters
        ----------
        X : pl.DataFrame or pl.LazyFrame
            Training features.
        y : pl.Series or array-like, default=None
            Target, used by the target encoding.
        sample_weight : array-like or None, default=None
            One weight per row, passed to the steps that accept it.

        Returns
        -------
        FeaturePlanner
            The fitted instance.
        """
        pipeline = self.build(X, y)
        self._pipeline = pipeline.fit(X, y, sample_weight=_accepted(pipeline, sample_weight))
        return self

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Apply the planned steps.

        Parameters
        ----------
        X : pl.DataFrame or pl.LazyFrame
            Features.

        Returns
        -------
        pl.DataFrame
            Numeric and Boolean columns only.
        """
        return self.pipeline_.transform(X)  # type: ignore[return-value]

    def fit_transform(
        self, X: pl.DataFrame | pl.LazyFrame, y: Any = None, **fit_params: Any
    ) -> pl.DataFrame:
        """Plan and fit the steps, and return the training features of a model.

        Target encodings are out of fold, unlike those of ``fit(X, y).transform(X)``, which
        would leak the target into a model trained on them.

        Parameters
        ----------
        X : pl.DataFrame or pl.LazyFrame
            Training features.
        y : pl.Series or array-like, default=None
            Target, used by the target encoding.
        **fit_params : Any
            ``sample_weight``, one weight per row.

        Returns
        -------
        pl.DataFrame
            Numeric and Boolean columns only.
        """
        self.fit(cast(pl.DataFrame, X), y, **fit_params)
        # The steps are fitted again, because ``fit`` does not return out-of-fold encodings.
        weight = _accepted(self.pipeline_, fit_params.get("sample_weight"))
        return self.pipeline_.fit_transform(X, y, sample_weight=weight)  # type: ignore[return-value]


def _huge(X: pl.DataFrame, columns: list[_Column]) -> list[_Column]:
    """Return the numeric columns with finite values that 32-bit floats cannot hold."""
    floats = [c for c in columns if c.role == "numeric" and c.dtype == pl.Float64]
    if not floats:
        return []
    found = X.select(
        (pl.col(c.name).is_finite() & (pl.col(c.name).abs() > _MAX_NUMBER)).any() for c in floats
    ).row(0)
    return [c for c, is_huge in zip(floats, found, strict=True) if is_huge]


def _clashes(X: pl.DataFrame, columns: list[_Column]) -> dict[str, str]:
    """Return new names for the columns named like one that is generated from another column."""
    columns = [c for c in columns if c.role != "drop"]
    names = {c.name for c in columns}
    generated = {f"{name}__{ending}" for name in names for ending in _ENDINGS}
    times = [c.name for c in columns if c.role == "datetime"]
    numbers = [c.name for c in columns if c.role == "numeric"]
    for a, b in combinations(times, 2):
        generated |= {f"{a}_minus_{b}__days", f"{a}_minus_{b}__hours"}
    for a, b in combinations(numbers[:_MAX_PAIRED_NUMBERS], 2):
        generated |= {f"{a}__{b}_minus", f"{a}__{b}_div"}
    # Other generated names end with a value of the column.
    for c in columns:
        prefix = f"{c.name}__"
        endings = [name.removeprefix(prefix) for name in names if name.startswith(prefix)]
        if not endings or c.role not in ("categorical", "labels", "text"):
            continue
        fixed = [e for e in endings if e in _VALUE_ENDINGS or e.startswith("tfidf_")]
        generated |= {prefix + ending for ending in fixed}
        if c.role != "text":
            values = X[c.name].explode() if c.role == "labels" else X[c.name]
            generated |= {prefix + v for v in values.cast(pl.String).unique() if v in endings}
    renamed: dict[str, str] = {}
    for name in sorted(names):
        if name in generated:
            # Without the separator, no generated name can equal it.
            new = name.replace("__", "_") + "_raw"
            while new in names:
                new += "_"
            names.add(new)
            renamed[name] = new
    return renamed


def _pair_names(columns: list[_Column], taken: set[str]) -> dict[str, list[str]]:
    """Name each pair of columns, without the names that would replace a column of ``X``."""
    pairs = {f"{a.name}__{b.name}": [a.name, b.name] for a, b in combinations(columns, 2)}
    return {name: pair for name, pair in pairs.items() if name not in taken}


def _add_category_pairs(add: Any, categorical: list[_Column], taken: set[str]) -> None:
    """Add the frequency of each pair of categorical values."""
    used = categorical[:_MAX_PAIRED_CATEGORIES]
    if pairs := _pair_names(used, taken):
        names = list(pairs)
        combine = CombineFeatures(
            column_groups=list(pairs.values()), new_column_names=names, separator="|"
        )
        add("category_pairs", combine, used)
        # In place, the pair of "a" and "b" would share its name with the category "b" of "a".
        count = CountEncoder(subset=names, normalize=True, inplace=False)
        add("count_pairs", count, used)


def _add_numeric_pairs(
    add: Any,
    numeric: list[_Column],
    taken: set[str],
    strategy: Literal["mean", "median"] | None,
) -> None:
    """Add the difference and the ratio of each pair of numeric columns."""
    used = numeric[:_MAX_PAIRED_NUMBERS]
    pairs = _pair_names(used, taken)
    if not pairs:
        return
    # Unsigned integers wrap around below 0, and a Decimal cannot be divided by 0.
    if others := [c for c in used if not c.parsed_dtype.is_float()]:
        subset = [c.name for c in others]
        add("pairs_to_float", CastColumns(subset=subset, dtype=pl.Float64), others)
    names = list(pairs)
    math = MathFeatures(groups=list(pairs.values()), func=["minus", "div"], new_column_names=names)
    add("number_pairs", math, used)
    ratios = [f"{name}_div" for name in names]
    sentinel = SentinelToNull(subset=ratios, values=[float("inf"), float("-inf")])
    add("zero_divisions", sentinel, used)
    clipper = CustomClipper(
        lower_bounds=dict.fromkeys(ratios, -_MAX_RATIO),
        upper_bounds=dict.fromkeys(ratios, _MAX_RATIO),
    )
    add("clip_ratios", clipper, used)
    if strategy:
        add("impute_ratios", NumericImputer(strategy=strategy, subset=ratios), used)


def _time_zone(column: _Column) -> str | None:
    return getattr(column.parsed_dtype, "time_zone", None)


def _accepted(pipeline: Pipeline, sample_weight: Any) -> Any:
    """Return the weights, or None if no step takes them, which ``Pipeline`` would reject."""
    if any(has_fit_parameter(step, "sample_weight") for _, step in pipeline.steps):
        return sample_weight
    return None


def _check_role(name: str, dtype: Any, role: str) -> None:
    """Raise if a column of ``dtype`` cannot take ``role``."""
    scalar = not dtype.is_nested() and dtype not in (pl.Object, pl.Binary, pl.Null)
    inner = getattr(dtype, "inner", None)
    allowed = {
        "drop": True,
        "numeric": dtype.is_numeric() or dtype == pl.String,
        "boolean": dtype == pl.Boolean,
        "categorical": scalar,
        "text": dtype == pl.String,
        "datetime": dtype in (pl.Date, pl.Datetime, pl.String),
        "elapsed": dtype in (pl.Duration, pl.Time),
        "list": inner is not None and inner.is_numeric(),
        "labels": isinstance(dtype, pl.List) and inner is not None and not inner.is_nested(),
    }
    if not allowed[role]:
        raise ValueError(f"FeaturePlanner: column {name!r} of dtype {dtype} cannot be {role!r}.")
