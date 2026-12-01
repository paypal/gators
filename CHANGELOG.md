# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.4.0] - 2026-12-01

### Added
- **Lazy execution**: `transform` accepts a `pl.LazyFrame` and returns a `pl.LazyFrame`, so a
  fitted transformer or `Pipeline` becomes part of one Polars query that runs on `collect()`,
  including `collect(engine="streaming")` and `sink_parquet`. Schema validation reads only the
  frame's schema. `KNNImputer` and `IterativeImputer` compute with NumPy and collect the frame
  at their step (A4).
- **Column selectors**: `subset` accepts a `polars.selectors` selector (`cs.numeric() - cs.by_name("id")`,
  `cs.starts_with("amt_")`); the resolved columns are exposed as `subset_` (A1).
- **sklearn meta-estimators**: `clone`, `check_is_fitted`, `cross_val_score` and `GridSearchCV` work
  with gators transformers and `Pipeline`, fitted or not (A5).
- **Schema validation**: `transform` raises `SchemaError` naming each missing column or changed dtype;
  `align_schema(X, fill_missing=False)` reorders, drops extra columns and casts back to the fitted
  schema (A6).
- **`y`-aware pipelines**: `transform_x_y(X, y)` on every transformer and `Pipeline`; row-removing
  steps drop the same rows from `y`, and `Pipeline.fit` fits later steps on the realigned `y` (F1).
- `inverse_transform` for `Pipeline`, the discretizers and the ordinal, one-hot, binary, base-N,
  contrast, target, WOE and count encoders (A3).
- New transformers (23):
  - Data cleaning: `DropMissingRows` (F1), `SentinelToNull` (F4).
  - Clippers: `OutlierTrimmer` (F2).
  - Encoders: `LabelEncoder` for the target `y` (B6); `BaseNEncoder`, `SumEncoder`, `HelmertEncoder`,
    `BackwardDifferenceEncoder`, `PolynomialEncoder` (B7).
  - Feature generation: `FunctionTransformer` (E1), `ExpandingWindowFeatures`, `EWMFeatures` (E3),
    `SplineFeatures` (E4).
  - Scalers: `MaxAbsScaler` (C3), `QuantileTransformer` (C2), `Normalizer` (C4).
  - Decomposition, a new module: `PCA`, `TruncatedSVD` (E2).
  - Feature selection: `SelectKBest`, `SelectPercentile` (D1), `SelectFromModel` (D2), `RFE`,
    `RFECV` (D3).
- New parameters:
  - Encoders: `handle_unknown` / `handle_missing` (B2) and an output `dtype` (B8);
    `OneHotEncoder(drop=, max_categories=)` (B1); `OrdinalEncoder` explicit category order and
    `encoding_method="ordered"` (B3); `CountEncoder(normalize=)` (B5); `TargetEncoder(smooth=, cv=,
    shuffle=, random_state=, target_type=)` with out-of-fold `fit_transform` and multiclass targets (B4).
  - `IsNull(dtype=)` (B8).
  - `BoxCox` and `YeoJohnson` estimate missing `lambdas` in `fit`, exposed as `lambdas_` (C1).
  - `MinmaxScaler(feature_range=)` (C3).
  - `NumericImputer` strategies `gaussian_tail`, `iqr_tail` (F3) and `interpolate` (F6).
  - `RollingStatisticsFeatures(shift=)` (E3).
  - `CastColumns` and `OrdinalFeatures` take `format`, `time_zone` and `source_time_zone` (E5);
    `OrdinalFeatures` adds `month_start`, `month_end`, `quarter_start`, `quarter_end`,
    `year_start`, `year_end` and `days_in_month` (E6).
  - `TfidfFeatures(ngram_range=, stop_words=, max_df=, mode=)` with `tf`, `count` and `binary`
    output modes; `NGram(ngram_range=)` (E7).
- ONNX converters for the six original feature selectors, `DropLowCardinality`,
  `HighCardinalityFilter`, `Replace`, `KNNImputer`, a nested `Pipeline` (G1), and for every new
  transformer that maps rows one by one.

### Changed
- **Breaking:** `transform` and `fit_transform` on a `LazyFrame` return a `LazyFrame`; they used to
  collect and return a `DataFrame`. Call `.collect()` on the result to get the previous output.
  `align_schema` likewise keeps a `LazyFrame` lazy.
- `fit` no longer overwrites `subset`: `get_params` and `clone` return the parameters as given, and a
  refit on a frame with other columns detects its columns again. `OneHotEncoder` keeps learned
  categories in `column_categories_` instead of overwriting `column_categories`.
- Imputer auto-detection (`subset=None`) handles Categorical, Enum and temporal columns:
  `StringImputer` picks up Categorical and Enum columns, and `NumericImputer` selects numeric
  columns only instead of raising on a Categorical column or turning a Date into a Datetime.
  Temporal columns named in `NumericImputer(subset=)` keep their dtype (F5).

### Fixed
- `get_feature_names_out` returns the exact output columns for every transformer and `Pipeline`;
  about 45 transformers used to return their input columns (A2).
- `CyclicFeatures` no longer raises on a `Date` column; it tried to parse it as a string.
- `CustomDiscretizer` accepts `-inf` / `inf` bin edges, as its documentation says, instead of
  raising a `ShapeError`.
- `KNNImputer(subset=None)` no longer raises when fitted on a frame without nulls.
- `compute_iv` returns the features in input column order instead of a random order.
- Docstring examples run and show the actual output; a test now runs them all.
- `Pipeline.get_initial_features()` and `trim_to()` work without the `onnx` extra; the
  column tracing they rely on no longer imports onnx (#30).
- `TreeBasedDiscretizer` no longer needs pandas; it reads the split thresholds from
  `booster_.dump_model()` (#29).
- `TargetEncoder` encodes a column whose categories `min_count` all dropped as unknown instead
  of leaving it unencoded.
- The clippers and `OutlierTrimmer` pass a frame with no numeric column through unchanged.

## [1.0.1] - 2026-03-13

### Added
- Initial public release of Gators
- 60+ preprocessing transformers across multiple categories:
  - Data cleaning (13 transformers)
  - Categorical encoding (9 encoders)
  - Feature generation for numeric, string, and datetime data (29 generators)
  - Missing value imputation (4 imputers)
  - Discretization (6 discretizers)
  - Feature scaling (3 scalers)
- Pipeline support for chaining transformers
- Comprehensive test suite with 867 tests and 87% coverage
- CI/CD with GitHub Actions
- MIT License

[Unreleased]: https://github.com/paypal/gators/compare/v1.0.1...HEAD
[1.0.1]: https://github.com/paypal/gators/releases/tag/v1.0.1
