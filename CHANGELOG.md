# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- **ONNX export**: exported `TfidfFeatures`, `Lower` and `Upper` models accept a batch with no rows.
  ONNX Runtime raised an error. Export models again to get the fix.

## [2.0.0] - 2026-12-26

### Added

- **AutoML**: `AutoGBT` plans the preprocessing from the column dtypes, tunes XGBoost
  and LightGBM with cross-validation and early stopping, and refits the best model on all rows. The search mixes random settings
  with small changes to the best one, runs the folds in parallel, gives small data fewer threads and
  stops at `time_budget`. `FeaturePlanner`
  does the planning alone and returns an ordinary `Pipeline`. It imputes missing values and adds
  indicators (`impute=None` leaves them to the model), and derives calendar, cyclic and
  business-time features from dates, plus holidays with `holiday_country`. `pair_features` adds
  differences and ratios of numeric columns and counts of category pairs; `AutoGBT` keeps them only
  if they clearly improve the cross-validation score. Needs the new
  `automl` extra (M1).
- **AutoML search**: `time_budget` now covers the whole fit, including the refit, and starts with a
  faster first model (M6). `AutoGBT` tries several settings side by side, and scales the patience
  of early stopping to the learning rate. One fold is enough to reject the pair features (M8).
- **AutoML blends**: `AutoGBT(ensemble_size=5)` blends up to 5 of the best trials, each refitted on
  all rows. The default of 1 keeps a single model, which predicts faster (M5).
  Shallow trees trained on the validation predictions then correct the blend if that clearly
  improves the cross-validation score; `stacked_` tells whether they are used, and `to_onnx`
  exports them.
- **ONNX export of AutoML models**: `AutoGBT.to_onnx()` returns the preprocessing and the best
  XGBoost or LightGBM model as one graph. The `onnx` extra now installs `onnxmltools`, which
  converts the model. `benchmarks/run_automl_onnx_benchmarks.py` times its predictions against
  Python (M2).
- **AutoML benchmark**: `benchmarks/run_automl_benchmarks.py` compares `AutoGBT` with FLAML,
  AutoGluon and three baselines on OpenML datasets, following the AutoML Benchmark protocol (M2).
  `--suite unseen` runs 12 datasets that were not used in development, `--budget` takes several
  budgets, and `automl_reference.csv` holds fixed scores to measure later versions against (M3).
- **Lenient date parsing**: `CastColumns(strict=False)` turns strings that do not match the
  date format into nulls instead of raising (M1).
- **Model handoff**: `ModelHandoff` converts a frame to a C-contiguous NumPy array, integer
  category codes or an Arrow table, with the column order and dtypes recorded in `fit`; it lists
  the category columns in `categorical_features_` and `categorical_indices_` (P4).
- **Final model step**: `Pipeline` can end with an estimator and then has `predict`,
  `predict_proba`, `decision_function`, `score` and `classes_`. The model gets a float64 NumPy
  array unless a `ModelHandoff` comes before it. Prediction keeps every row: steps that remove
  rows act only in `fit` (P2).
- **Target transformation**: `TransformedTargetRegressor` fits a regressor on a target
  transformed by any gators transformer with an `inverse_transform`, and maps predictions back (N3).
- **JSON persistence**: `save("x.json")` writes a fitted transformer or pipeline as versioned JSON,
  which `load` reads without running code; other file names keep using pickle. Models and Python
  functions cannot be saved as JSON and raise `SerializationError` (P3).
- **Sample weights**: `fit(sample_weight=)` on the scalers, imputers, encoders, discretizers and
  feature selectors that learn statistics from the rows. `Pipeline.fit(sample_weight=)` passes the
  weights to each step that accepts them, and `step__parameter` reaches a single step. Not covered:
  `KNNImputer`, `MinmaxScaler`, `MaxAbsScaler`, `SelectKBest`, `SelectPercentile`, `PSIFilter` and
  `FeatureStabilitySelector` (T1).
- **Data-quality checks**: `DataQualityCheck` records null rates, ranges and categories in `fit`,
  then warns or raises in `transform` when a frame departs from them; `report(X)` returns the
  results as a frame (T2).
- **List and struct columns**: `MultiHotEncoder`, `ListFeatures` and `UnnestStruct` (N1).
- **Missing-value indicators**: `add_indicator=True` on every imputer adds the columns `IsNull`
  would (N2).
- **ONNX export of string transformers**: `CharacterStatistics`, `ExtractSubstring`, `Length`,
  `NGram`, `Occurrences`, `PatternDetector`, `RegexExtractFeatures`, `StringSimilarity` and
  `WordStatistics` export to graphs using `onnxruntime-extensions` ops. The new `onnx-extensions`
  extra installs what is needed to run them. The graphs read a null string as `""` (O1).

### Changed

- ONNX export no longer raises `OnnxNotSupportedError`, or passes the step through with
  `errors="coerce"`, for the nine string transformers listed above (O1).
- ONNX graphs of discretizers with up to 10 edges per column add up their comparisons directly:
  1.24× the speed of Polars at 100,000 rows on the `impute_clip_discretize` benchmark, from 0.72×.
  The graph is larger (20 kB, from 12 kB). Export models again to get it (O2).
- **Breaking:** `StandardScaler` divides by the population standard deviation (`ddof=0`),
  as scikit-learn does, instead of the sample one (`ddof=1`); outputs now match
  `sklearn.preprocessing.StandardScaler`.
- **Breaking:** `YeoJohnson(inplace=False)` names its output columns `{col}__yeojohnson`,
  fixing the misspelled `{col}__yeojonhson`.
- **Breaking:** `BusinessTimeFeatures` numbers `weekend_days` from 0=Monday to 6=Sunday, as
  documented. It used Polars' 1–7 numbering, so the default `[5, 6]` marked Friday and
  Saturday as the weekend instead of Saturday and Sunday. If you passed custom days in the old
  numbering, subtract 1 from each.
- `YeoJohnson` and `BoxCox` estimate lambdas ~50× faster (25 s → 0.5 s at 1M rows × 20
  columns) with a real-valued log-likelihood, scipy's optimizer and bounds, and columns
  fitted in parallel; lambdas match scipy's to the likelihood's rounding floor.
- `Normalizer.transform` computes the row norm once instead of once per column (~45× faster).
- `QuantileTransformer.fit` sorts each column once in Polars (~14× faster, bit-identical
  quantiles); `transform`/`inverse_transform` map columns in parallel threads (~2× faster).
- `PCA` and `TruncatedSVD` fit 9–29× faster with a tiered exact solver: a Gram eigensolver
  is used when an error bound shows the kept components are accurate, otherwise
  CholeskyQR2, then Householder QR. Results match a full SVD to ~1e-11. `transform` runs one
  batched BLAS product per chunk (eager 3×, lazy 5–18× faster; streaming-safe). Fitting on
  NaN or infinite values now raises a clear `ValueError`.
- `Pipeline.transform` runs a large eager frame (4M+ cells) through all Gators steps as one
  lazy Polars query and collects it once, instead of materialising a frame after every step:
  about 1.9× faster at 1–2M rows. Smaller frames and `verbose=True` keep the per-step path;
  non-Gators steps get the collected frame.
- Clipper `transform` clips float columns of large eager frames (100k+ rows) with `np.clip`
  on the Arrow buffers, keeping nulls and NaN: about 10× faster at 1M rows × 8 columns.
  Smaller, wide and lazy frames keep Polars' `clip`; results are unchanged.
- `QuantileClipper`, `IQRClipper`, `MADClipper` and `OutlierTrimmer` fit 2–4× faster on
  columns with nulls (nulls dropped before the quantile kernels; MAD in one query).
- Discretizer `transform` builds bin indices with a tree of comparisons (up to 24 breaks) or
  `search_sorted` instead of `cut`, and runs large eager frames (200k+ rows) on the streaming
  engine: 5–11× faster at 1M rows × 10 columns. Integer columns without nulls skip the
  missing-value check.
- `QuantileDiscretizer` and `EqualSizeDiscretizer` fit all quantiles of a column in one
  sorted pass (6–7× faster).
- `KMeansDiscretizer` drops scikit-learn's `KMeans` for an exact 1-D solver: dynamic
  programming up to 1024 distinct values, otherwise k-means++ with prefix-sum Lloyd
  iterations (about 70× faster, inertia never worse than scikit-learn's in our checks).
  Nulls and NaN are now left out of the clustering instead of being filled with the median.
- `TreeBasedDiscretizer` grows its own best-first histogram tree (20× faster) and no longer
  needs lightgbm; the `tree` extra is kept for compatibility. `random_state` is ignored
  because the fit is deterministic.
- String feature generators (`feature_generation_str`) run as one lazy Polars query, so shared
  sub-expressions are computed once and columns are processed in parallel. At 200k rows:
  `NGram` 25–34× faster (vectorised fit, one Aho-Corasick pass per column in transform),
  `TfidfFeatures` up to 9× faster, `StringSimilarity` 4× (rapidfuzz `cpdist` instead of a
  Python call per row), `CharacterStatistics` 3×, `SplitExtract` 5×, `RegexExtractFeatures` 4×.
- `Contains` matches substrings literally, as documented and as its ONNX export does; pass
  `regex=True` for the previous regular-expression matching (not exportable to ONNX).

- Feature selectors compute their statistics in batched Polars passes and NumPy matrix
  products instead of one expression per column or column pair (50k rows, results unchanged):
  `MutualInformationSelector` 9–11× faster at 150 columns and 45× at 500, `PSIFilter` 14× and
  10×, `CorrelationSelector` 4× and 30× (one correlation matrix instead of a `pl.corr` per
  pair). `PermutationImportanceSelector` copies the data once and takes a new `n_jobs`
  parameter to score columns in parallel threads, with identical importances.
- `CorrelationSelector` skips Object, List and Struct columns instead of failing to cast them;
  `MutualInformationSelector` treats NaN in numeric columns as missing, like null.
- Encoders, imputers, data-cleaning filters and the numeric and datetime feature generators
  build their output in fewer Polars passes. `IterativeImputer` fits each column with the
  normal equations, falling back to `lstsq` when they are ill-conditioned. `NumericImputer`
  finds every mode in one pass, with ties going to the smallest value. `HighCardinalityFilter`
  counts distinct values with a HyperLogLog estimate and makes an exact count only near the
  threshold. `DropNearConstantColumns` counts majority values without hashing. Results are
  unchanged.
- `KNNImputer` measures each row's distance on the features it has, as its ONNX export
  does, and shares one KD-tree among rows with the same available features. Before, distances
  used complete rows only. A row with no feature available gets the column median.
- `TimeWindowFeatures` accepts data that is not sorted by `time_column` and keeps each row in
  place, instead of raising. Without groups, all aggregations share one rolling window.
- Transformers cache their schema check and `get_feature_names_out` for each fit, and clear
  the cache on any refit or `set_params`. Repeated `transform` calls on frames with the same
  schema skip the check.
- `run_session` precomputes a plan for each ONNX session: string lookups at the graph's edges
  run in Polars, pass-through columns are not fed to ONNX Runtime, and inputs are converted in
  one `select`. The session it creates uses a fixed number of intra-op threads unless
  `intra_op_num_threads` is given. In the ONNX benchmarks this is 15–23× faster at 10,000
  rows. One-hot and discretizer graphs are smaller (one code lookup per column, one
  `ReduceSum` for bin indices).
- `run_session` runs the string parts of a graph once per distinct value and looks the results
  up for each row, when values repeat. Repeated lookups in a graph are merged. ONNX graphs of
  `QuantileTransformer` find each value's position with a balanced tree, and those of
  `KNNImputer` only search the rows with a value to fill. Over all exportable transformers at
  100,000 rows this is about 15× faster in total. Single rows, mostly distinct strings and
  graphs already on par with Polars do not gain. Models must be exported again to get the new
  `QuantileTransformer` and `KNNImputer` graphs.

### Fixed

- ONNX graphs of scalers and numeric feature generators compute in floating point when their columns
  are integers or mix number types, as Polars does. `StandardScaler`, `MinmaxScaler`, `RobustScaler`,
  `ScalarMathFeatures` and `GroupStatisticsFeatures`, among others, gave wrong values, and others,
  such as `Log1pScaler` and `PolynomialFeatures`, gave a graph that did not load. Comparisons,
  conditions and rules on integers no longer truncate a fractional value. Export these models again.
- Scalers with `inplace=False, drop_columns=False`, and clippers with `inplace=False`, can be exported
  to ONNX.
- ONNX graphs treat missing values as Polars does in `WeightedSumFeatures`, `RowStatisticsFeatures`,
  `MathFeatures`, `HHIFeatures`, `EntropyFeatures`, `ConcentrationIndexFeatures` and
  `GeneralizedRatioFeatures`, which gave NaN where Polars skips the null or the reverse, and in
  `ComparisonFeatures`, `ConditionFeatures`, `RuleFeatures` and `ScalarMathFeatures` (`** 0`), which
  gave a number where Polars gives null. `is_null` and `is_not_null` checks on string columns now
  load. Export models again to get the fix.
- ONNX graphs of clippers with only a lower or an upper bound no longer return NaN for every row.
- ONNX graphs exported with `nullable=True` clip integers to the same bounds as Polars, and load when
  `IterativeImputer` or `KNNImputer` fills an integer column.
- ONNX graphs of `RatioFeatures` no longer round the ratio down to a whole number when both
  columns are integers. Export models again to get the fix.
- Exporting a string transformer that needs onnxruntime-extensions, followed by an encoder, no
  longer crashes Python.
- The ONNX graph of `KNNImputer` no longer crashes Python on x86 machines with ONNX Runtime 1.23
  when a batch has no missing values to fill. Export models again to get the fix.
- ONNX export accepts pipelines with `Categorical` or `Enum` inputs, which it now declares as
  strings. The graph was invalid before.
- ONNX graphs of `CombineFeatures` spell a null as `"null"`, as Polars does, so a later encoder
  finds the combined category. An empty string is spelled the same way, because ONNX cannot tell
  the two apart. Export models again to get it.
- ONNX export with `nullable=True` keeps nulls in integer, Boolean, date and time columns, which are
  otherwise fed as 0 or `False`. It is a new option of `pipeline_to_onnx` and `pipeline_to_scoring_onnx`, and
  `AutoGBT.to_onnx()` uses it.
- ONNX graphs of datetime features in a pipeline read `Date`, `Time` and `ms`/`ns` columns in their own
  unit, not as microseconds: this gave wrong weekdays, hours, holidays and differences. Differences
  between columns with different units, and `DurationToDatetime` with an `ms` or `ns` reference, are
  fixed too. `NumericImputer` graphs fill integer columns with the rounded statistic,
  and `CyclicFeatures` graphs look up the sines Polars computes, so trees split on the same side
  as in Python. `RenameColumns` as a first step no longer declares dates as floats.
- ONNX graphs of datetime features give the right parts for datetimes before 1970 that are not at
  midnight; they rounded epoch values toward 1970 instead of down.
- ONNX graphs of `CastColumns` turn a null string into a null number, and `run_session` accepts
  `Time` columns.
- **`MathFeatures` division**: `div` keeps the decimals when the columns are integers. 1 / 5 gave 0
  instead of 0.2. Dividing an integer by 0 now gives infinity, or NaN for 0 / 0, as it does with
  floats, instead of null.
- **`MathFeatures` name clash**: two groups whose joined column names are equal, such as
  `["a_b", "c"]` and `["a", "b_c"]`, no longer make `transform` fail.
- `NumericImputer` ignores NaN when it computes the mean or median. One NaN in a float column made
  the mean fall back to 0, and shifted the median.
- ONNX export: discretizers put integer values in the wrong bin when a bin edge was fractional.
  Export these models again to get the fix.
- `NGram` and `TfidfFeatures` no longer fail with a duplicate-column error when two terms map
  to the same column name (e.g. `error` and `error!`); later ones get a `__2`, `__3` suffix.
- `DiffFeatures` refitted with fewer `reference_dates` no longer keeps the dropped columns'
  outputs.
- Supervised transformers accept a NumPy array, list or pandas Series as `y`, as passed by
  `GridSearchCV` and `cross_val_score`, and give the same result as with a Polars Series.
- `get_feature_names_out` no longer recurses without end under sklearn's `set_output`.
- ONNX export: a scaler placed after an encoder keeps the encoder's FLOAT output type instead
  of declaring DOUBLE.
- `handle_unknown="error"` no longer triggers Polars' `is_in` deprecation warning.
- ONNX export: `Endswith` returned 0 for a suffix overlapping itself (`"aaa"` ending in
  `"aa"`), and `Startswith` and `Endswith` graphs failed on a batch with no rows or only empty
  strings. Export these models again to get the fix.
- `run_session` no longer fails on an empty frame for `Lower`, `Upper` and `TfidfFeatures`.

- `TreeBasedDiscretizer` now creates at most `num_bins` bins (it made up to 16 for
  `num_bins=8`, and 28 for a multiclass target).
- `QuantileDiscretizer` with `num_bins=1` now fits one bin instead of leaving no bins.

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

[Unreleased]: https://github.com/paypal/gators/compare/v2.0.0...HEAD
[2.0.0]: https://github.com/paypal/gators/compare/v1.4.0...v2.0.0
[1.0.1]: https://github.com/paypal/gators/releases/tag/v1.0.1
