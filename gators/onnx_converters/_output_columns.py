# SPDX-License-Identifier: Apache-2.0
"""Output-column tracing for gators transformers (no onnx dependency).

``get_output_columns`` reports which columns a fitted transformer produces from a
given list of input columns. It is used by ``Pipeline.get_initial_features`` and
``Pipeline.trim_to`` and therefore must work without the optional ``onnx`` extra.
Per-transformer handlers are registered here; the ONNX converter modules import
``get_output_columns`` from this module.
"""

from __future__ import annotations

from functools import singledispatch
from itertools import combinations_with_replacement
from typing import Any

from ..data_cleaning.cast_columns import CastColumns
from ..data_cleaning.correlation_filter import CorrelationFilter
from ..data_cleaning.drop_columns import DropColumns
from ..data_cleaning.drop_constant_columns import DropConstantColumns
from ..data_cleaning.drop_duplicate_columns import DropDuplicateColumns
from ..data_cleaning.drop_high_nan_ratio import DropHighNaNRatio
from ..data_cleaning.drop_low_cardinality import DropLowCardinality
from ..data_cleaning.drop_near_constant_columns import DropNearConstantColumns
from ..data_cleaning.high_cardinality_filter import HighCardinalityFilter
from ..data_cleaning.rename_columns import RenameColumns
from ..data_cleaning.round_significant_digits import RoundSignificantDigits
from ..data_cleaning.select_columns import SelectColumns
from ..data_cleaning.variance_filter import VarianceFilter
from ..decomposition._base_decomposition import _BaseDecomposition
from ..discretizers._base_discretizer import _BaseDiscretizer
from ..encoders._base_encoder import _BaseEncoder
from ..encoders._table_encoder import _TableEncoder
from ..encoders.hash_encoder import HashEncoder
from ..encoders.onehot_encoder import OneHotEncoder
from ..encoders.rare_category_encoder import RareCategoryEncoder
from ..encoders.target_encoder import TargetEncoder
from ..feature_generation.asymmetry_index_features import AsymmetryIndexFeatures
from ..feature_generation.comparison_features import ComparisonFeatures
from ..feature_generation.concentration_index_features import ConcentrationIndexFeatures
from ..feature_generation.condition_features import ConditionFeatures
from ..feature_generation.distance_features import DistanceFeatures
from ..feature_generation.entropy_features import EntropyFeatures
from ..feature_generation.fourier_features import FourierFeatures
from ..feature_generation.function_transformer import FunctionTransformer
from ..feature_generation.generalized_ratio_features import GeneralizedRatioFeatures
from ..feature_generation.group_statistics_features import GroupStatisticsFeatures
from ..feature_generation.hhi_features import HHIFeatures
from ..feature_generation.is_null import IsNull
from ..feature_generation.math_features import MathFeatures
from ..feature_generation.plan_rotation_features import PlanRotationFeatures
from ..feature_generation.polynomial_features import PolynomialFeatures
from ..feature_generation.ratio_features import RatioFeatures
from ..feature_generation.row_statistics_features import RowStatisticsFeatures
from ..feature_generation.rule_features import RuleFeatures
from ..feature_generation.scalar_math_features import ScalarMathFeatures
from ..feature_generation.weighted_sum_features import WeightedSumFeatures
from ..feature_generation_dt.business_time_features import BusinessTimeFeatures
from ..feature_generation_dt.cyclic_features import CyclicFeatures
from ..feature_generation_dt.diff_features import DiffFeatures
from ..feature_generation_dt.duration_to_datetime import DurationToDatetime
from ..feature_generation_dt.holiday_features import HolidayFeatures
from ..feature_generation_dt.ordinal_features import OrdinalFeatures
from ..feature_generation_dt.time_bin_features import TimeBinFeatures
from ..feature_generation_str.combine_features import CombineFeatures
from ..feature_generation_str.contains import Contains
from ..feature_generation_str.endswith import Endswith
from ..feature_generation_str.extract_substring import ExtractSubstring
from ..feature_generation_str.interaction_features import InteractionFeatures
from ..feature_generation_str.length import Length
from ..feature_generation_str.lower import Lower
from ..feature_generation_str.ngram import NGram
from ..feature_generation_str.split import Split
from ..feature_generation_str.split_extract import SplitExtract
from ..feature_generation_str.startswith import Startswith
from ..feature_generation_str.string_similarity import StringSimilarity
from ..feature_generation_str.tfidf_features import TfidfFeatures
from ..feature_generation_str.upper import Upper
from ..feature_selection._base_selector import _BaseSelector
from ..imputers._indicator import indicator_columns
from ..imputers.boolean_imputer import BooleanImputer
from ..imputers.groupby_imputer import GroupByImputer
from ..imputers.iterative_imputer import IterativeImputer
from ..imputers.knn_imputer import KNNImputer
from ..imputers.numeric_imputer import NumericImputer
from ..imputers.string_imputer import StringImputer
from ..pipeline.pipeline import Pipeline
from ..transformer._base_transformer import _BaseTransformer


@singledispatch
def get_output_columns(transformer, input_columns: list[str]) -> list[str]:
    """Return the column names produced after applying ``transformer``.

    Falls back to the _BaseTransformer handler which uses _column_mapping when
    present. Register per transformer type to override (e.g. OneHotEncoder).
    """
    return list(input_columns)  # pragma: no cover


@get_output_columns.register(_BaseTransformer)
def _base_transformer_output_columns(
    transformer: _BaseTransformer, input_columns: list[str]
) -> list[str]:
    """Smart default: derive output columns from _column_mapping when non-empty.

    ``_column_mapping`` maps each source column to a LIST of generated column names
    (supports both 1:1 and 1:many transformers).
    """
    col_map: dict[str, list[str]] = getattr(transformer, "_column_mapping", {})
    if not col_map:
        return list(input_columns)
    new_cols = [name for names in col_map.values() for name in names]
    if getattr(transformer, "drop_columns", True):
        dropped = set(col_map)
        return [c for c in input_columns if c not in dropped] + new_cols
    return list(input_columns) + new_cols


# ── from _data_cleaning_converters.py ────────────────────────────────


def _drop_output_cols(input_columns: list[str], to_drop: list[str]) -> list[str]:
    dropped = set(to_drop or [])
    return [c for c in input_columns if c not in dropped]


@get_output_columns.register(DropColumns)
def _(transformer: DropColumns, input_columns: list[str]) -> list[str]:
    return _drop_output_cols(input_columns, transformer._subset or [])


@get_output_columns.register(SelectColumns)
def _(transformer: SelectColumns, input_columns: list[str]) -> list[str]:
    return [c for c in transformer._subset if c in input_columns]


@get_output_columns.register(DropConstantColumns)
def _(transformer: DropConstantColumns, input_columns: list[str]) -> list[str]:
    return _drop_output_cols(input_columns, transformer._to_drop)


@get_output_columns.register(DropHighNaNRatio)
def _(transformer: DropHighNaNRatio, input_columns: list[str]) -> list[str]:
    return _drop_output_cols(input_columns, transformer._to_drop)


@get_output_columns.register(DropNearConstantColumns)
def _(transformer: DropNearConstantColumns, input_columns: list[str]) -> list[str]:
    return _drop_output_cols(input_columns, transformer._to_drop)


@get_output_columns.register(DropDuplicateColumns)
def _(transformer: DropDuplicateColumns, input_columns: list[str]) -> list[str]:
    return _drop_output_cols(input_columns, transformer.columns_to_drop_)


@get_output_columns.register(VarianceFilter)
def _(transformer: VarianceFilter, input_columns: list[str]) -> list[str]:
    return _drop_output_cols(input_columns, transformer._to_drop)


@get_output_columns.register(CorrelationFilter)
def _(transformer: CorrelationFilter, input_columns: list[str]) -> list[str]:
    return _drop_output_cols(input_columns, transformer._to_drop)


@get_output_columns.register(RenameColumns)
def _(transformer: RenameColumns, input_columns: list[str]) -> list[str]:
    return [transformer.column_mapping.get(c, c) for c in input_columns]


@get_output_columns.register(CastColumns)
def _cast_output_cols(transformer: CastColumns, input_columns: list[str]) -> list[str]:
    if transformer.inplace or not transformer._column_mapping:
        return list(input_columns)
    new_cols = [name for names in transformer._column_mapping.values() for name in names]
    if transformer.drop_columns:
        dropped = set(transformer._column_mapping)
        return [c for c in input_columns if c not in dropped] + new_cols
    return list(input_columns) + new_cols


@get_output_columns.register(RoundSignificantDigits)
def _rsd_output_columns(transformer: RoundSignificantDigits, input_columns: list[str]) -> list[str]:
    if transformer.inplace:
        return list(input_columns)
    subset = set(transformer._subset or [])
    new_cols = [transformer._column_mapping[c][0] for c in (transformer._subset or [])]
    if transformer.drop_columns:
        return [c for c in input_columns if c not in subset] + new_cols
    return list(input_columns) + new_cols


@get_output_columns.register(DropLowCardinality)
def _drop_low_cardinality_output_cols(
    transformer: DropLowCardinality, input_columns: list[str]
) -> list[str]:
    return _drop_output_cols(input_columns, transformer._to_drop)


@get_output_columns.register(HighCardinalityFilter)
def _high_cardinality_filter_output_cols(
    transformer: HighCardinalityFilter, input_columns: list[str]
) -> list[str]:
    return _drop_output_cols(input_columns, transformer._to_drop)


# ── from _decomposition_converters.py ────────────────────────────────


@get_output_columns.register(_BaseDecomposition)
def _decomposition_output_columns(
    transformer: _BaseDecomposition, input_columns: list[str]
) -> list[str]:
    generated = transformer.feature_names_out_
    if transformer.drop_columns:
        dropped = set(transformer._subset or [])
        return [c for c in input_columns if c not in dropped] + generated
    return list(input_columns) + generated


# ── from _discretizer_converters.py ──────────────────────────────────


@get_output_columns.register(_BaseDiscretizer)
def _discretizer_output_columns(
    transformer: _BaseDiscretizer, input_columns: list[str]
) -> list[str]:
    targeted = set(transformer._column_mapping)
    if transformer.drop_columns:
        passthrough = [c for c in input_columns if c not in targeted]
    else:
        passthrough = list(input_columns)
    # inplace=True → output cols keep original names (same as input)
    # inplace=False → _column_mapping values give the new names
    if transformer.inplace:
        return list(input_columns)  # columns stay in place; output schema unchanged
    new_cols = [name for names in transformer._column_mapping.values() for name in names]
    if transformer.drop_columns:
        return passthrough + new_cols
    return passthrough + new_cols


# ── from _encoder_converters.py ──────────────────────────────────────


@get_output_columns.register(_BaseEncoder)
def _encoder_output_columns(transformer: _BaseEncoder, input_columns: list[str]) -> list[str]:
    if transformer.inplace or not transformer._column_mapping:
        return list(input_columns)
    new_cols = [name for names in transformer._column_mapping.values() for name in names]
    if transformer.drop_columns:
        dropped = set(transformer._column_mapping)
        return [c for c in input_columns if c not in dropped] + new_cols
    return list(input_columns) + new_cols


@get_output_columns.register(OneHotEncoder)
def _ohe_output_columns(transformer: OneHotEncoder, input_columns: list[str]) -> list[str]:
    subset = set(transformer._subset or [])
    if transformer.drop_columns:
        result = [col for col in input_columns if col not in subset]
    else:
        result = list(input_columns)
    result += [name for names in transformer._column_mapping.values() for name in names]
    return result


@get_output_columns.register(RareCategoryEncoder)
def _rare_encoder_output_columns(
    transformer: RareCategoryEncoder, input_columns: list[str]
) -> list[str]:
    if transformer.inplace or not transformer._column_mapping:
        return list(input_columns)
    new_cols = [name for names in transformer._column_mapping.values() for name in names]
    if transformer.drop_columns:
        dropped = set(transformer._column_mapping)
        return [c for c in input_columns if c not in dropped] + new_cols
    return list(input_columns) + new_cols


@get_output_columns.register(HashEncoder)
def _hash_encoder_output_columns(transformer: HashEncoder, input_columns: list[str]) -> list[str]:
    if transformer.inplace or not transformer._column_mapping:
        return list(input_columns)
    new_cols = [name for names in transformer._column_mapping.values() for name in names]
    if transformer.drop_columns:
        dropped = set(transformer._column_mapping)
        return [c for c in input_columns if c not in dropped] + new_cols
    return list(input_columns) + new_cols


@get_output_columns.register(_TableEncoder)
def _binary_encoder_output_columns(
    transformer: _TableEncoder, input_columns: list[str]
) -> list[str]:
    subset = set(transformer._subset or [])
    result = (
        [c for c in input_columns if c not in subset]
        if transformer.drop_columns
        else list(input_columns)
    )
    for col in transformer._subset or []:
        result += transformer._column_mapping.get(col, [])
    return result


@get_output_columns.register(TargetEncoder)
def _target_encoder_output_columns(
    transformer: TargetEncoder, input_columns: list[str]
) -> list[str]:
    if not transformer._multiclass:
        return _encoder_output_columns(transformer, input_columns)
    new_cols = [name for names in transformer._column_mapping.values() for name in names]
    if transformer.inplace or transformer.drop_columns:
        dropped = set(transformer._column_mapping)
        return [c for c in input_columns if c not in dropped] + new_cols
    return list(input_columns) + new_cols


# ── from _feature_generation_converters.py ───────────────────────────


@get_output_columns.register(ScalarMathFeatures)
def _smf_output_cols(transformer: ScalarMathFeatures, input_columns: list[str]) -> list[str]:
    new = transformer.new_column_names or transformer._generated_column_names
    return list(input_columns) + list(new)


@get_output_columns.register(IsNull)
def _isnull_output_cols(transformer: IsNull, input_columns: list[str]) -> list[str]:
    return list(input_columns) + [
        name for names in transformer._column_mapping.values() for name in names
    ]


@get_output_columns.register(RatioFeatures)
def _ratio_output_cols(transformer: RatioFeatures, input_columns: list[str]) -> list[str]:
    new = [name for names in transformer._column_mapping.values() for name in names]
    if transformer.drop_columns:
        dropped = set(transformer.numerator_columns) | set(transformer.denominator_columns)
        return [c for c in input_columns if c not in dropped] + new
    return list(input_columns) + new


@get_output_columns.register(WeightedSumFeatures)
def _wsum_output_cols(transformer: WeightedSumFeatures, input_columns: list[str]) -> list[str]:
    new = [name for names in transformer._column_mapping.values() for name in names]
    if transformer.drop_columns:
        dropped = {c for group in transformer.column_groups for c in group}
        return [c for c in input_columns if c not in dropped] + new
    return list(input_columns) + new


@get_output_columns.register(AsymmetryIndexFeatures)
def _asym_output_cols(transformer: AsymmetryIndexFeatures, input_columns: list[str]) -> list[str]:
    new = [name for names in transformer._column_mapping.values() for name in names]
    if transformer.drop_columns:
        dropped = set(transformer.x_columns) | set(transformer.y_columns)
        return [c for c in input_columns if c not in dropped] + new
    return list(input_columns) + new


@get_output_columns.register(FourierFeatures)
def _fourier_output_cols(transformer: FourierFeatures, input_columns: list[str]) -> list[str]:
    new: list[str] = []
    for col in transformer._subset:
        for period in transformer._column_periods[col]:
            period_str = f"{period:g}"
            for k in range(1, transformer.n_harmonics + 1):
                new.append(f"{col}__fourier_sin_p{period_str}_k{k}")
                new.append(f"{col}__fourier_cos_p{period_str}_k{k}")
    if transformer.drop_columns:
        return [c for c in input_columns if c not in set(transformer._subset)] + new
    return list(input_columns) + new


@get_output_columns.register(PolynomialFeatures)
def _poly_output_cols(transformer: PolynomialFeatures, input_columns: list[str]) -> list[str]:
    if transformer._subset is None:  # pragma: no cover
        return list(input_columns)
    new: list[str] = []
    if transformer.include_bias:
        new.append("bias")
    for deg in range(2, transformer.degree + 1):
        for combo in combinations_with_replacement(transformer._subset, deg):
            if transformer.interaction_only and len(set(combo)) != deg:
                continue
            new.append("__".join(combo))
    return list(input_columns) + new


_CMP_OP_NAMES = {">": "gt", "<": "lt", ">=": "gte", "<=": "lte", "==": "eq", "!=": "ne"}


def _cmp_col_name(col_a: str, col_b: str, op: str) -> str:
    if op in ("is_null", "is_not_null"):
        return f"{col_a}__{op}"
    return f"{col_a}_{_CMP_OP_NAMES[op]}_{col_b}"


@get_output_columns.register(ComparisonFeatures)
def _cmp_output_cols(transformer: ComparisonFeatures, input_columns: list[str]) -> list[str]:
    new = [
        _cmp_col_name(a, b, op)
        for a, b, op in zip(
            transformer.subset_a, transformer.subset_b, transformer.operators, strict=False
        )
    ]
    if transformer.drop_columns:
        dropped = set(transformer.subset_a) | set(transformer.subset_b)
        return [c for c in input_columns if c not in dropped] + new
    return list(input_columns) + new


@get_output_columns.register(ConditionFeatures)
def _cond_output_cols(transformer: ConditionFeatures, input_columns: list[str]) -> list[str]:
    return list(input_columns) + list(transformer._generated_column_names)


@get_output_columns.register(HHIFeatures)
def _hhi_output_cols(transformer: HHIFeatures, input_columns: list[str]) -> list[str]:
    new = list(transformer.new_column_names or [])
    if transformer.drop_columns:
        dropped = {c for group in transformer.column_groups for c in group}
        return [c for c in input_columns if c not in dropped] + new
    return list(input_columns) + new


@get_output_columns.register(EntropyFeatures)
def _entropy_output_cols(transformer: EntropyFeatures, input_columns: list[str]) -> list[str]:
    new = list(transformer.new_column_names or [])
    if transformer.drop_columns:
        dropped = {c for group in transformer.column_groups for c in group}
        return [c for c in input_columns if c not in dropped] + new
    return list(input_columns) + new


@get_output_columns.register(MathFeatures)
def _math_output_cols(transformer: MathFeatures, input_columns: list[str]) -> list[str]:
    new = []
    for group in transformer.groups:
        group_key = "_".join(group)
        mapped = transformer._column_mapping.get(group_key, [group_key])[0]
        for op in transformer.func:
            new.append(f"{mapped}_{op}")
    if transformer.drop_columns:
        dropped = {c for group in transformer.groups for c in group}
        return [c for c in input_columns if c not in dropped] + new
    return list(input_columns) + new


@get_output_columns.register(RowStatisticsFeatures)
def _rowstats_output_cols(
    transformer: RowStatisticsFeatures, input_columns: list[str]
) -> list[str]:
    new = list(transformer.new_column_names or [])
    if transformer.drop_columns:
        dropped = {c for cols in transformer.column_groups.values() for c in cols}
        return [c for c in input_columns if c not in dropped] + new
    return list(input_columns) + new


@get_output_columns.register(ConcentrationIndexFeatures)
def _conc_output_cols(
    transformer: ConcentrationIndexFeatures, input_columns: list[str]
) -> list[str]:
    new = list(transformer.new_column_names or [])
    if transformer.drop_columns:
        dropped = {
            col
            for num, denoms in zip(
                transformer.numerator_columns, transformer.denominator_columns, strict=False
            )
            for col in [num] + denoms
        }
        return [c for c in input_columns if c not in dropped] + new
    return list(input_columns) + new


@get_output_columns.register(GeneralizedRatioFeatures)
def _gratio_output_cols(
    transformer: GeneralizedRatioFeatures, input_columns: list[str]
) -> list[str]:
    new = list(transformer.new_column_names or [])
    if transformer.drop_columns:
        dropped = {
            col
            for groups in (transformer.numerator_columns, transformer.denominator_columns)
            for group in groups
            for col in group
        }
        return [c for c in input_columns if c not in dropped] + new
    return list(input_columns) + new


@get_output_columns.register(PlanRotationFeatures)
def _planrot_output_cols(transformer: PlanRotationFeatures, input_columns: list[str]) -> list[str]:
    return list(input_columns) + list(transformer.column_names)


@get_output_columns.register(DistanceFeatures)
def _dist_output_cols(transformer: DistanceFeatures, input_columns: list[str]) -> list[str]:
    new = list(transformer.new_column_names or [])
    if transformer.drop_columns:
        dropped = set(transformer.lats + transformer.longs)
        return [c for c in input_columns if c not in dropped] + new
    return list(input_columns) + new


@get_output_columns.register(RuleFeatures)
def _rule_output_cols(transformer: RuleFeatures, input_columns: list[str]) -> list[str]:
    return list(input_columns) + list(transformer.new_column_names)


@get_output_columns.register(GroupStatisticsFeatures)
def _gsf_output_columns(
    transformer: GroupStatisticsFeatures, input_columns: list[str]
) -> list[str]:
    new_cols = [name for names in transformer._column_mapping.values() for name in names]
    if transformer.drop_columns:
        dropped = set(transformer._subset)
        return [c for c in input_columns if c not in dropped] + new_cols
    return list(input_columns) + new_cols


@get_output_columns.register(FunctionTransformer)
def _ft_output_cols(transformer: FunctionTransformer, input_columns: list[str]) -> list[str]:
    if transformer.exprs is not None:
        return list(input_columns) + [c for c in transformer.exprs if c not in input_columns]
    new = [n for n in transformer._new_column_names.values() if n not in input_columns]
    return list(input_columns) + new


# ── from _feature_generation_dt_converters.py ────────────────────────


@get_output_columns.register(BusinessTimeFeatures)
def _btf_output_columns(transformer: BusinessTimeFeatures, input_columns: list[str]) -> list[str]:
    from ..feature_generation_dt.business_time_features import _ALL_FEATURES_ORDER

    ordered_features = [f for f in _ALL_FEATURES_ORDER if f in transformer.features]
    generated = [
        f"{col}__{feature}" for col in (transformer._subset or []) for feature in ordered_features
    ]
    if transformer.drop_columns:
        dropped = set(transformer._subset or [])
        return [c for c in input_columns if c not in dropped] + generated
    return list(input_columns) + generated


@get_output_columns.register(OrdinalFeatures)
def _of_output_columns(transformer: OrdinalFeatures, input_columns: list[str]) -> list[str]:
    generated = [
        f"{col}__{comp}" for col in (transformer._subset or []) for comp in transformer.components
    ]
    if transformer.drop_columns:
        dropped = set(transformer._subset or [])
        return [c for c in input_columns if c not in dropped] + generated
    return list(input_columns) + generated


@get_output_columns.register(CyclicFeatures)
def _cf_output_columns(transformer: CyclicFeatures, input_columns: list[str]) -> list[str]:
    generated = [
        f"{col}__{comp}__sin{int(a) if a == int(a) else round(a, 2)}"
        for col in (transformer._subset or [])
        for comp in transformer.components
        for a in transformer.angles
    ]
    if transformer.drop_columns:
        dropped = set(transformer._subset or [])
        return [c for c in input_columns if c not in dropped] + generated
    return list(input_columns) + generated


_UNIT_NAMES = {"d": "days", "h": "hours", "m": "minutes", "s": "seconds"}


def _diff_cols_used(transformer: DiffFeatures) -> set[str]:
    cols: set[str] = set()
    if transformer.column_pairs:
        for a, b in transformer.column_pairs:
            cols.update([a, b])
    if transformer.reference_dates:
        cols.update(transformer.reference_dates.keys())
    return cols


@get_output_columns.register(DiffFeatures)
def _df_output_columns(transformer: DiffFeatures, input_columns: list[str]) -> list[str]:
    generated: list[str] = []
    if transformer.column_pairs:
        for a, b in transformer.column_pairs:
            for u in transformer.units:
                generated.append(f"{a}_minus_{b}__{_UNIT_NAMES[u]}")
    if transformer.reference_dates:
        for col in transformer.reference_dates:
            for u in transformer.units:
                generated.append(f"{col}_since_ref__{_UNIT_NAMES[u]}")
    dt_cols = _diff_cols_used(transformer)
    if transformer.drop_columns:
        return [c for c in input_columns if c not in dt_cols] + generated
    return list(input_columns) + generated


@get_output_columns.register(TimeBinFeatures)
def _tbf_output_columns(transformer: TimeBinFeatures, input_columns: list[str]) -> list[str]:
    generated = [
        f"{col}__{b}" for col in (transformer._subset or []) for b in transformer.bin_types
    ]
    if transformer.drop_columns:
        dropped = set(transformer._subset or [])
        return [c for c in input_columns if c not in dropped] + generated
    return list(input_columns) + generated


@get_output_columns.register(DurationToDatetime)
def _dtd_output_columns(transformer: DurationToDatetime, input_columns: list[str]) -> list[str]:
    generated = [f"{col}__datetime" for col in transformer._subset]
    if transformer.drop_columns:
        dropped = set(transformer._subset)
        return [c for c in input_columns if c not in dropped] + generated
    return list(input_columns) + generated


@get_output_columns.register(HolidayFeatures)
def _hf_output_columns(transformer: HolidayFeatures, input_columns: list[str]) -> list[str]:
    dist_feats = {"nearest_holiday_distance", "days_to_holiday", "days_from_holiday"}
    generated = [
        f"{col}__{feat}"
        for col in (transformer._subset or [])
        for feat in transformer.features
        # distance features are only generated when holidays were fitted (mirrors Polars)
        if feat not in dist_feats or transformer._holidays
    ]
    if transformer.drop_columns:
        dropped = set(transformer._subset or [])
        return [c for c in input_columns if c not in dropped] + generated
    return list(input_columns) + generated


# ── from _feature_generation_str_converters.py ───────────────────────


def _str_normalizer_output_columns(
    transformer: _BaseTransformer, input_columns: list[str]
) -> list[str]:
    if transformer.inplace or not transformer._column_mapping:
        return list(input_columns)
    new_cols = [name for names in transformer._column_mapping.values() for name in names]
    if transformer.drop_columns:
        dropped = set(transformer._column_mapping)
        return [c for c in input_columns if c not in dropped] + new_cols
    return list(input_columns) + new_cols


@get_output_columns.register(Lower)
def _lower_output_cols(transformer: Lower, input_columns: list[str]) -> list[str]:
    return _str_normalizer_output_columns(transformer, input_columns)


@get_output_columns.register(Upper)
def _upper_output_cols(transformer: Upper, input_columns: list[str]) -> list[str]:
    return _str_normalizer_output_columns(transformer, input_columns)


@get_output_columns.register(Split)
def _split_output_cols(transformer: Split, input_columns: list[str]) -> list[str]:
    by_clean = transformer.by.replace(" ", "_")
    new_cols = [
        f"{col}__split_{by_clean}_{i}"
        for col in transformer._subset
        for i in range(transformer.max_splits)
    ]
    if transformer.drop_columns:
        dropped = set(transformer._subset)
        return [c for c in input_columns if c not in dropped] + new_cols
    return list(input_columns) + new_cols


@get_output_columns.register(SplitExtract)
def _split_extract_output_cols(transformer: SplitExtract, input_columns: list[str]) -> list[str]:
    by_clean = transformer.by.replace(" ", "_")
    new_cols = [f"{col}__split_{by_clean}_{transformer.n}" for col in transformer._subset]
    if transformer.drop_columns:
        dropped = set(transformer._subset)
        return [c for c in input_columns if c not in dropped] + new_cols
    return list(input_columns) + new_cols


@get_output_columns.register(CombineFeatures)
def _combine_features_output_columns(
    transformer: CombineFeatures, input_columns: list[str]
) -> list[str]:
    all_group_cols = {col for group in transformer.column_groups for col in group}
    base = (
        [c for c in input_columns if c not in all_group_cols]
        if transformer.drop_columns
        else list(input_columns)
    )
    return base + list(transformer.new_column_names or [])


@get_output_columns.register(NGram)
@get_output_columns.register(StringSimilarity)
def _ngram_similarity_output_cols(
    transformer: NGram | StringSimilarity, input_columns: list[str]
) -> list[str]:
    # The keys of _column_mapping are not all of the source columns.
    if isinstance(transformer, StringSimilarity):
        sources = transformer.subset_a + transformer.subset_b
    else:
        sources = transformer._subset or []
    base = _drop_output_cols(input_columns, sources if transformer.drop_columns else [])
    return base + [name for names in transformer._column_mapping.values() for name in names]


@get_output_columns.register(Length)
def _length_output_cols(transformer: Length, input_columns: list[str]) -> list[str]:
    # Length has no drop_columns: it always keeps its source columns.
    return list(input_columns) + [
        n for names in transformer._column_mapping.values() for n in names
    ]


@get_output_columns.register(ExtractSubstring)
def _extract_substring_output_cols(
    transformer: ExtractSubstring, input_columns: list[str]
) -> list[str]:
    end_str = "None" if transformer.end is None else str(transformer.end)
    new_cols = [
        f"{col}__start{transformer.start}_end{end_str}"
        for col in (transformer._subset or [])
        if col in set(input_columns)
    ]
    return list(input_columns) + new_cols


def _if_generated_cols(transformer: InteractionFeatures) -> list[str]:
    from itertools import combinations as _comb

    cols = []
    for i in range(2, transformer.degree + 1):
        for combo in _comb(transformer._subset or [], i):
            cols.append("__".join(combo))
    return cols


@get_output_columns.register(InteractionFeatures)
def _if_output_columns(transformer: InteractionFeatures, input_columns: list[str]) -> list[str]:
    return list(input_columns) + _if_generated_cols(transformer)


def _tfidf_generated_cols(transformer: TfidfFeatures) -> list[str]:
    return [
        name
        for col in (transformer._subset or [])
        for name in transformer._column_mapping.get(col, [])
    ]


@get_output_columns.register(TfidfFeatures)
def _tfidf_output_columns(transformer: TfidfFeatures, input_columns: list[str]) -> list[str]:
    generated = _tfidf_generated_cols(transformer)
    if transformer.drop_columns:
        dropped = set(transformer._subset or [])
        return [c for c in input_columns if c not in dropped] + generated
    return list(input_columns) + generated


@get_output_columns.register(Contains)
def _co_output_columns(transformer: Contains, input_columns: list[str]) -> list[str]:
    generated = [
        f"{col}__contains_{sub}" for col, subs in transformer.contains_dict.items() for sub in subs
    ]
    return list(input_columns) + generated


def _sw_generated_cols(transformer: Startswith) -> list[str]:
    return [
        f"{col}__startswith_{sub}"
        for col, subs in transformer.startswith_dict.items()
        for sub in subs
    ]


def _ew_generated_cols(transformer: Endswith) -> list[str]:
    return [
        f"{col}__endswith_{sub}" for col, subs in transformer.endswith_dict.items() for sub in subs
    ]


def _sw_ew_output_columns(generated: list[str], input_columns: list[str]) -> list[str]:
    return list(input_columns) + generated


@get_output_columns.register(Startswith)
def _sw_output_columns(transformer: Startswith, input_columns: list[str]) -> list[str]:
    return _sw_ew_output_columns(_sw_generated_cols(transformer), input_columns)


@get_output_columns.register(Endswith)
def _ew_output_columns(transformer: Endswith, input_columns: list[str]) -> list[str]:
    return _sw_ew_output_columns(_ew_generated_cols(transformer), input_columns)


# ── from _feature_selection_converters.py ────────────────────────────


@get_output_columns.register(_BaseSelector)
def _selector_output_columns(transformer: _BaseSelector, input_columns: list[str]) -> list[str]:
    """Return ``input_columns`` without the columns the selector drops."""
    dropped = set(transformer._columns_to_drop)
    return [c for c in input_columns if c not in dropped]


# ── from _imputer_converters.py ──────────────────────────────────────


@get_output_columns.register(NumericImputer)
@get_output_columns.register(StringImputer)
@get_output_columns.register(BooleanImputer)
@get_output_columns.register(GroupByImputer)
@get_output_columns.register(IterativeImputer)
@get_output_columns.register(KNNImputer)
def _imputer_output_cols(transformer: Any, input_columns: list[str]) -> list[str]:
    columns = list(input_columns)
    # IterativeImputer and KNNImputer always fill in place, whatever
    # ``inplace``/``drop_columns`` say.
    fills_in_place = transformer.inplace or isinstance(transformer, (IterativeImputer, KNNImputer))
    if not fills_in_place and transformer._column_mapping:
        if transformer.drop_columns:
            columns = [c for c in columns if c not in transformer._column_mapping]
        columns += [name for names in transformer._column_mapping.values() for name in names]
    return columns + [c for c in indicator_columns(transformer) if c not in columns]


# ── from _export.py (nested pipelines) ─────────────────────────────


def _flatten_steps(pipeline: Pipeline, prefix: str = "") -> list[tuple[str, Any]]:
    """Return the steps of ``pipeline`` with every nested ``Pipeline`` expanded in place.

    A nested pipeline's steps are named ``"{outer}__{inner}"``.
    """
    flat: list[tuple[str, Any]] = []
    for name, step in pipeline.steps:
        if isinstance(step, Pipeline):
            flat += _flatten_steps(step, prefix=f"{prefix}{name}__")
        else:
            flat.append((f"{prefix}{name}", step))
    return flat


@get_output_columns.register(Pipeline)
def _pipeline_output_columns(pipeline: Pipeline, input_columns: list[str]) -> list[str]:
    """Chain ``get_output_columns`` through the steps of a (nested) pipeline."""
    columns = list(input_columns)
    for _, step in _flatten_steps(pipeline):
        columns = get_output_columns(step, columns)
    return columns
