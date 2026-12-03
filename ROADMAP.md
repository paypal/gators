# Roadmap

What gators does not do yet, as a list of independent work items.

The list comes from a gap analysis against the libraries gators users
already know: scikit-learn (`preprocessing`, `impute`, `feature_selection`,
`compose`), feature-engine, category_encoders, and the usual sklearn and
Polars pipeline idioms. An item is here only if it is preprocessing or
feature engineering (or the API and pipeline machinery around them), is in
everyday use in those libraries, in the Polars ecosystem or in production
preprocessing, and is missing from gators.

## Where this list stands

- Checked on 2026-11-15 against gators 1.3.2 (commit `2f76a00`), in two
  passes.
- The first pass found 25 items. Each gap was confirmed by reading the
  code: the public parameters and the `fit`/`transform` of each
  transformer, the base class and the pipeline. Nothing was executed.
- The second pass added A5, A6, B8, E5, E6, E7, F4, F5, F6 and G1, and
  extended B4 and E3. It looked at what the first pass covered lightly:
  sklearn interoperability, inference-time robustness, ONNX coverage,
  datetime and string features, and imputers. These gaps were confirmed by
  reading the code and by running it in a scratch environment (Python
  3.12, polars 2.1.0, scikit-learn 1.9.1, pydantic 2.14.3, onnx 1.18.0).
  The errors and outputs stated in those rows were observed by running.
  Missing parameters and missing transformers were confirmed by reading,
  as were the string auto-parsing in E5 and the current-row exclusion of
  `TimeWindowFeatures` in E3.
- **Rank** is a judgement of how often the capability is used in the
  reference libraries (1 = most used). It is not based on download or
  usage statistics.
- **Status** is `absent` when gators has no equivalent, and `partial` when
  an existing transformer covers some of it. The detail tables say what
  exists, so only the missing part needs building.
- **Status** `done` means the item is built and merged. As of 2026-11-20
  all 35 items are `done` on the `roadmap/wave-0` branch (waves 0 to 3 of
  the execution plan below). The "What exists today" columns describe
  gators 1.3.2 before this work; `CHANGELOG.md` `[Unreleased]` lists what
  each item added.

## Priority order

| Rank | ID | Feature | Module | Status |
|---:|---|---|---|---|
| 1 | E1 | Custom function / Polars-expression transformer | feature_generation | done |
| 2 | B1 | One-hot: drop a reference category, cap the number of categories | encoders | done |
| 3 | A1 | Column selection by dtype or name pattern | transformer (base `subset`) | done |
| 4 | A5 | sklearn meta-estimator compatibility (`clone`, `cross_val_score`, `GridSearchCV`) | transformer | done |
| 5 | B2 | Configurable handling of unseen and missing categories | encoders | done |
| 6 | A2 | Output feature names for `Pipeline` and every transformer | transformer, pipeline | done |
| 7 | A6 | Input schema validation at `transform` | transformer, pipeline | done |
| 8 | A3 | `inverse_transform` beyond scalers | encoders, discretizers, pipeline | done |
| 9 | B3 | Ordinal encoding with a user-defined or target-ordered order | encoders | done |
| 10 | B4 | Target encoding with smoothing, internal cross-fitting and multiclass targets | encoders | done |
| 11 | G1 | ONNX converters for feature selectors and the other unconverted transformers | onnx_converters | done |
| 12 | D1 | Univariate top-k / percentile selection | feature_selection | done |
| 13 | C1 | Automatic lambda estimation for power transforms | scalers | done |
| 14 | C2 | Quantile / rank transform to uniform or normal | scalers | done |
| 15 | D2 | Selection from a fitted model's importances or coefficients | feature_selection | done |
| 16 | F4 | Convert sentinel values to null | data_cleaning | done |
| 17 | E2 | PCA / truncated SVD | new `decomposition` module | done |
| 18 | F1 | Drop rows with missing values, keeping X and y aligned | data_cleaning, pipeline | done |
| 19 | F5 | Categorical, Enum and temporal columns in imputer auto-detection | imputers | done |
| 20 | D3 | Recursive feature elimination | feature_selection | done |
| 21 | B5 | Frequency (normalised count) encoding | encoders | done |
| 22 | E5 | Datetime parsing with a custom format, and time-zone conversion | feature_generation_dt, data_cleaning | done |
| 23 | A4 | Lazy end-to-end execution | transformer, pipeline | done |
| 24 | C3 | Scaling to a custom range | scalers | done |
| 25 | E3 | Expanding, exponentially weighted and shifted window features | feature_generation | done |
| 26 | E6 | Period-boundary datetime components | feature_generation_dt | done |
| 27 | F2 | Outlier row removal | clippers | done |
| 28 | F6 | Interpolation imputation | imputers | done |
| 29 | B6 | Label encoding of the target `y` | encoders | done |
| 30 | B8 | Output dtype control for encoded and indicator columns | encoders, feature_generation | done |
| 31 | C4 | Row-wise normalisation to unit norm | scalers | done |
| 32 | E7 | Text vectoriser options: n-gram range, stop words, `max_df`, count mode | feature_generation_str | done |
| 33 | E4 | Spline basis features | feature_generation | done |
| 34 | F3 | End-of-tail imputation | imputers | done |
| 35 | B7 | Contrast and base-N encoders | encoders | done |

## Open work

### A. Base class and pipeline

These live in `gators/transformer/_base_transformer.py` and
`gators/pipeline/pipeline.py`, so each one benefits every transformer.

| ID | Feature | Reference | Why it matters | What exists today |
|---|---|---|---|---|
| A1 | Column selection by dtype or name pattern | `sklearn.compose.make_column_selector` with `ColumnTransformer`; `polars.selectors` | "All floats except ids" or "columns matching `amt_*`" without hand-listing names. | `subset` is `list[str]`. `subset=None` auto-detects each transformer's default dtype. `SelectColumns` and `DropColumns` take name lists only. |
| A2 | Output feature names for `Pipeline` and every transformer | `sklearn.pipeline.Pipeline.get_feature_names_out` | Needed for feature-importance reports, model signatures and debugging. | `_BaseTransformer.get_feature_names_out` relies on `_column_mapping` or `_selected_features`. `Pipeline` does not override it, and about 20 transformers set neither (`DropColumns`, `SelectColumns`, `PolynomialFeatures`, the data_cleaning droppers, several feature generators), so they return the input columns. This is closer to a bug than a gap. |
| A3 | `inverse_transform` beyond scalers | `sklearn` `OrdinalEncoder`, `OneHotEncoder`, `KBinsDiscretizer` and `Pipeline.inverse_transform` | Mapping encoded values or predictions back to original labels and units. | All 9 scalers implement it. Encoders, discretizers and `Pipeline` raise `NotImplementedError`. |
| A4 | Lazy end-to-end execution | Polars `LazyFrame` idiom: `scan_*`, transforms, then `collect` or streaming | Lets Polars optimise the whole transform as one query and handle larger-than-memory data. | A `LazyFrame` is accepted but collected on entry to `fit` and `transform`. The output is always a `DataFrame`. |
| A5 | sklearn meta-estimator compatibility (`clone`, `cross_val_score`, `GridSearchCV`) | `sklearn.base.clone`; `sklearn.model_selection.cross_val_score`, `GridSearchCV`; `sklearn.utils.validation.check_is_fitted` | Cross-validating preprocessing together with a model is the standard guard against leakage, and it clones every step. | Works only for unfitted transformers whose list, tuple and dict parameters are all `None`. `clone` raises `RuntimeError` as soon as `subset=[...]` is set, for `RobustScaler()` (its default `quantile_range` tuple), for `BoxCox(lambdas=...)` and for a `gators.Pipeline` holding such steps. `fit` overwrites `subset=None` with the detected columns, so a fitted transformer cannot be cloned, or refitted on a frame with other columns. `check_is_fitted` rejects fitted transformers (no `__sklearn_is_fitted__`). |
| A6 | Input schema validation at `transform` | sklearn's `feature_names_in_` check; `feature_engine.preprocessing.MatchVariables`, `MatchCategories` | Inference frames drift: a column goes missing or arrives with another dtype. Users expect an error that names the column, or an option to align the frame. | `_input_columns` and `_input_dtypes` are recorded at `fit` but never checked. A missing column or a changed dtype surfaces as a raw Polars `ColumnNotFoundError` or `InvalidOperationError` from the first expression that touches it. Extra and reordered columns pass silently. Nothing aligns a frame to the fitted schema. |

### B. Encoders

Ten encoder classes exist. B1 to B5 are missing parameters on those
classes, not new classes.

| ID | Feature | Reference | Why it matters | What exists today |
|---|---|---|---|---|
| B1 | One-hot: drop a reference category, cap the number of categories | `sklearn.preprocessing.OneHotEncoder(drop=, max_categories=)`; `feature_engine.encoding.OneHotEncoder(drop_last=, top_categories=)` | `drop='first'` and `'if_binary'` are routine for linear models. A cap keeps high-cardinality columns from exploding. | `OneHotEncoder` has `min_count` and explicit `column_categories` only. |
| B2 | Configurable handling of unseen and missing categories | `sklearn` `handle_unknown=`, `unknown_value=`, `encoded_missing_value=`; `category_encoders` `handle_unknown=`, `handle_missing=` | Unseen categories at inference are the most common production encoding problem. Users expect to choose between an error, a value and NaN. | Hard-coded. `_BaseEncoder.transform` maps unseen values to `0.0`, including in `TargetEncoder` (not the global mean). `OneHotEncoder` gives all zeros and turns nulls into a `MISSING__` category. Only `WOEEncoder` has a `default`. |
| B3 | Ordinal encoding with a user-defined or target-ordered order | `sklearn.preprocessing.OrdinalEncoder(categories=)`; `feature_engine.encoding.OrdinalEncoder(encoding_method='ordered')` | True ordinals (low < medium < high) need an explicit order. Target ordering is feature-engine's default. | `OrdinalEncoder` orders by frequency only. |
| B4 | Target encoding with smoothing, internal cross-fitting and multiclass targets | `sklearn.preprocessing.TargetEncoder(smooth=, cv=, target_type=)`; `category_encoders.TargetEncoder`, `MEstimateEncoder` | Shrinkage and out-of-fold encoding are the standard defences against target leakage. sklearn encodes a multiclass target as one column per class. | `TargetEncoder` is the raw category mean with `min_count`. `LeaveOneOutEncoder` and `CatBoostEncoder` have `smoothing`. Nothing encodes the training set out of fold. A multiclass target is not handled: string labels raise, and integer labels are averaged as numbers. |
| B5 | Frequency (normalised count) encoding | `feature_engine.encoding.CountFrequencyEncoder(encoding_method='frequency')`; `category_encoders.CountEncoder(normalize=True)` | Frequencies stay comparable across datasets of different size. | `CountEncoder` returns raw counts only. |
| B6 | Label encoding of the target `y` | `sklearn.preprocessing.LabelEncoder`, `LabelBinarizer` | String class labels must become integers before most models, and predictions must map back. | Nothing. Every transformer acts on `X`; `y` is passed through as a `pl.Series`. Needs a convention for transformers that act on `y`. |
| B7 | Contrast and base-N encoders | `category_encoders.BaseNEncoder`, `SumEncoder`, `HelmertEncoder`, `BackwardDifferenceEncoder`, `PolynomialEncoder` | Contrast coding is the statistical-modelling alternative to one-hot. Base-N trades width for cardinality. | `BinaryEncoder` is the base-2 case. No general base and no contrast coding. |
| B8 | Output dtype control for encoded and indicator columns | `sklearn.preprocessing.OneHotEncoder(dtype=)`, `OrdinalEncoder(dtype=)` | One-hot and flag columns cost 8 bytes per value as `Float64`. `UInt8`, `Boolean` or `Float32` matter on wide frames. | Fixed. The `_BaseEncoder` subclasses, `OneHotEncoder` and `IsNull` always emit `Float64`. Only the ONNX export has a `float_datatype` option. |

### C. Scalers

| ID | Feature | Reference | Why it matters | What exists today |
|---|---|---|---|---|
| C1 | Automatic lambda estimation for power transforms | `sklearn.preprocessing.PowerTransformer`; `feature_engine.transformation.BoxCoxTransformer`, `YeoJohnsonTransformer` | Users expect `fit` to learn the lambda. | `BoxCox` and `YeoJohnson` require a `lambdas` dict. Their `fit` learns nothing. |
| C2 | Quantile / rank transform to uniform or normal | `sklearn.preprocessing.QuantileTransformer` | Robust, widely used normalisation for skewed features. | Only a within-group `pct_rank` in `GroupStatisticsFeatures`. |
| C3 | Scaling to a custom range | `sklearn.preprocessing.MaxAbsScaler`; `MinMaxScaler(feature_range=)` | `[-1, 1]` scaling and sparsity-preserving max-abs scaling are routine for neural networks and sparse data. | No max-abs scaler. `MinmaxScaler` is fixed to `[0, 1]`. Both fit the `_offset`/`_scale` pattern the scalers already use. |
| C4 | Row-wise normalisation to unit norm | `sklearn.preprocessing.Normalizer(norm='l1' \| 'l2' \| 'max')` | Standard before cosine-similarity and text-style models. | Nothing rescales rows. `RowStatisticsFeatures` computes row min, max, mean, median, std, range, sum and count as new columns. |

### D. Feature selection

The existing selectors lean towards risk modelling (information value,
PSI, stability). The generic sklearn trio is missing.

| ID | Feature | Reference | Why it matters | What exists today |
|---|---|---|---|---|
| D1 | Univariate top-k / percentile selection | `sklearn.feature_selection.SelectKBest`, `SelectPercentile` with `f_classif`, `chi2`, `f_regression` | The default first-pass filter in sklearn pipelines. | `MutualInformationSelector` and `InformationValueSelector` are threshold-only: no `k`, no percentile, no F or chi-squared scores. `select_k_best_stable_features` is a model-based function, not a transformer. |
| D2 | Selection from a fitted model's importances or coefficients | `sklearn.feature_selection.SelectFromModel` | L1 or tree-importance selection is a one-liner in sklearn. | `PermutationImportanceSelector` (score drop) and `FeatureStabilitySelector` (importances across folds). No simple threshold or top-k on `feature_importances_` or `coef_`. |
| D3 | Recursive feature elimination | `sklearn.feature_selection.RFE`, `RFECV`; `feature_engine.selection.RecursiveFeatureElimination` | The standard wrapper method once filters are exhausted. | Nothing. |

### E. Feature generation

| ID | Feature | Reference | Why it matters | What exists today |
|---|---|---|---|---|
| E1 | Custom function / Polars-expression transformer | `sklearn.preprocessing.FunctionTransformer` | The standard escape hatch for one-off steps (plain log, exp, abs, any `pl.Expr`) without writing a class. | Nothing. `ScalarMathFeatures` covers only `+ - * / ** // %` with a scalar, and no transformer applies a plain log, exp or abs. |
| E2 | PCA / truncated SVD | `sklearn.decomposition.PCA`, `TruncatedSVD` | The most common dimensionality-reduction step in preprocessing pipelines. | Nothing. `PlanRotationFeatures` rotates by user-given angles only. Note that `sklearn.decomposition` is outside the four sklearn modules this analysis was scoped to. |
| E3 | Expanding, exponentially weighted and shifted window features | `feature_engine.timeseries.forecasting.ExpandingWindowFeatures`, `WindowFeatures(periods=)`; Polars `ewm_mean`, `cum_*` | Cumulative and decayed statistics are staples of fraud and time-series features. A window that includes the current row leaks it. | `RollingStatisticsFeatures` has fixed row windows with mean, std, min, max and sum. It includes the current row and has no shift option. `TimeWindowFeatures` has time windows that exclude the current row. |
| E4 | Spline basis features | `sklearn.preprocessing.SplineTransformer` | Smooth non-linear terms for linear models, better behaved than high-degree polynomials. | Nothing. `PolynomialFeatures` and `FourierFeatures` are the only basis expansions. |
| E5 | Datetime parsing with a custom format, and time-zone conversion | `feature_engine.datetime.DatetimeFeatures(format=, dayfirst=, utc=)`; Polars `str.to_datetime(format=)`, `dt.convert_time_zone` | Timestamps arrive as strings in local formats, and often in UTC. Hour-of-day and business-hour features are wrong unless converted to local time first. | `CastColumns(dtype=pl.Datetime)` parses only `%Y-%m-%d %H:%M:%S` (and `%Y-%m-%d` for `pl.Date`): ISO strings with a `T` and day-first formats raise. `OrdinalFeatures` parses string columns with `str.to_datetime()` and no format. Nothing converts time zones: features are extracted in the column's own zone. |
| E6 | Period-boundary datetime components | `feature_engine.datetime.DatetimeFeatures` with `month_start`, `month_end`, `quarter_start`, `quarter_end`, `year_start`, `year_end`, `days_in_month` | Month-end and quarter-end effects drive payment, payroll and billing data. | `OrdinalFeatures` has 14 components (`century` to `second`, plus `weekend` and `leap_year`) and rejects these. `TimeBinFeatures` has a `time_of_month` bin. |
| E7 | Text vectoriser options: n-gram range, stop words, `max_df`, count mode | `sklearn.feature_extraction.text.CountVectorizer`, `TfidfVectorizer` | These options are set in almost every sklearn text pipeline. | `TfidfFeatures` has `max_features`, `min_df`, `lowercase` and `separator` only: single tokens, no stop words, no `max_df`, no raw-count output. `NGram` counts the top n-grams for one fixed `n`. Note that `sklearn.feature_extraction` is outside the four sklearn modules this analysis was scoped to. |

### F. Data cleaning, clippers and imputers

F1 and F2 remove rows, so both depend on one design decision:
`Pipeline.transform` returns `X` only and cannot realign `y`.
`DropDuplicateRows` already has this problem.

| ID | Feature | Reference | Why it matters | What exists today |
|---|---|---|---|---|
| F1 | Drop rows with missing values, keeping X and y aligned | `feature_engine.imputation.DropMissingData`; `feature_engine.pipeline.Pipeline.transform_x_y` | Complete-case filtering is a basic cleaning step. | Nothing. `DropHighNaNRatio` drops columns, not rows. |
| F2 | Outlier row removal | `feature_engine.outliers.OutlierTrimmer` | Some workflows remove outliers from training data instead of capping them. | The five clippers compute the same bounds but only cap. A trimmer can reuse the `_BaseClipper` bounds. |
| F3 | End-of-tail imputation | `feature_engine.imputation.EndTailImputer` | Fills missing values with a value at the edge of the distribution (mean plus k standard deviations, or an IQR fence) so that missingness stays visible to the model. | `NumericImputer` has `min`, `max` and `constant` but no tail value. `GaussianClipper` and `IQRClipper` already compute the bounds needed. |
| F4 | Convert sentinel values to null | `sklearn.impute.SimpleImputer(missing_values=)`; pandas `na_values`; Polars `replace`, `fill_nan` | Real data encodes missing as `-999`, `""`, `"N/A"` or `inf`. The imputers and `IsNull` only see nulls. | Nothing. `Replace` is a regex substring replacement on String columns: it cannot produce a null and raises on numeric columns. `NumericImputer` treats NaN as missing. |
| F5 | Categorical, Enum and temporal columns in imputer auto-detection | `feature_engine.imputation.CategoricalImputer` (object and categorical dtypes); `sklearn.impute.SimpleImputer(strategy='most_frequent')` | Categorical and Enum are the idiomatic Polars dtypes for categories. An imputer fitted on a mixed frame with `subset=None` should just work. | `StringImputer` imputes Categorical and Enum columns only when they are named in `subset`; `subset=None` detects `pl.String` only. `NumericImputer(subset=None)` takes every column that is not String or Boolean: it raises on a Categorical column and fills a Date column with the mean date, turning it into Datetime. Closer to a bug than a gap. |
| F6 | Interpolation imputation | Polars `interpolate`, `interpolate_by`; pandas `interpolate` | Linear interpolation is the default gap-filler for ordered and time-series data. | `NumericImputer` has `forward` and `backward` fill only. |

### G. ONNX export

| ID | Feature | Reference | Why it matters | What exists today |
|---|---|---|---|---|
| G1 | ONNX converters for feature selectors and the other unconverted transformers | `skl2onnx`, which converts sklearn's selectors | A selector is the usual last step of a preprocessing pipeline, and one unconverted step makes `pipeline_to_onnx` raise `OnnxNotSupportedError`. | 86 of 107 transformers have a converter. The README lists the 7 `feature_generation_str` ones that do not. Also missing: all 6 selectors (`CorrelationSelector`, `FeatureStabilitySelector`, `InformationValueSelector`, `MutualInformationSelector`, `PermutationImportanceSelector`, `PSIFilter`), `DropLowCardinality`, `HighCardinalityFilter`, `Replace`, `KNNImputer`, and a `Pipeline` nested as a step. The selectors and the two filters only drop columns. `GroupLagFeatures`, `RollingStatisticsFeatures`, `TimeWindowFeatures` and `DropDuplicateRows` have none either, but they depend on other rows and cannot run row by row. |

## Execution plan

How to build the open items in parallel sessions with as few file
conflicts and as little re-reading as possible. Items that share files or
code context are grouped into one **lane**. A lane is one session that
does its items in the order listed, so it reads its module once. Lanes in
the same **wave** have no ordering dependency and can run at the same
time. Start a wave only when the lanes it depends on are merged.

### Rules for every lane

- Run each lane in its own git worktree (`claude --worktree <lane>`), not
  in the shared tree, so one lane's test runs never see another lane's
  half-finished edits. Merge the worktrees at the end of each wave in the
  order listed.
- Edit only the files the lane owns: its module's source, tests,
  `__init__.py`, `docs/source/api/<module>.rst` and the converter file
  named for it. Where two lanes share a file (listed under "Shared"), add
  new functions or classes; do not reorganise what is there.
- Do not edit `CHANGELOG.md`, `README.md`, `ROADMAP.md`,
  `pyproject.toml` or `gators/__init__.py`. The final consolidation step
  does that once.
- Give every new or changed transformer an ONNX converter in the same
  lane when it can run row by row. If it cannot, say so in the lane's
  closing summary so consolidation can list it in the README.
- Run the tests of the modules you touched while working, and
  `pytest -x --no-cov` once before finishing.

### Wave 0: the subset contract (one session, before anything else)

| Lane | Items | Owns | Why first |
|---|---|---|---|
| 0 | A5, then A1 | `transformer/_base_transformer.py`, and `fit` in the 58 transformers that assign `self.subset` | `fit` overwriting `subset` is the cause of A5 and touches every module. A1 changes how `subset` is resolved in the same place. Fix both with one shared resolver (for example, resolved columns kept in a private attribute, `subset` left as the user gave it) so every later lane builds on the new pattern instead of the old one. |

### Wave 1: eight lanes in parallel

| Lane | Items, in order | Owns | Shared with |
|---|---|---|---|
| 1 Base and pipeline | A6, A2, A3 (Pipeline and discretizers only) | `_base_transformer.py`, `pipeline/`, `discretizers/`, `_discretizer_converters.py`; `_column_mapping` additions in the ~20 transformers A2 names | Lanes 5 and 7 (A2 adds output names to some data_cleaning and feature_generation files) |
| 2 Encoders | B2, B8, B1, B3, B5 | `encoders/` except `target_encoder.py` internals beyond B2, `feature_generation/is_null.py` (B8), `_encoder_converters.py` | Lane 7 (`is_null.py` is in feature_generation) |
| 3 Scalers | C1, C3, C2, C4 | `scalers/`, `_scaler_converters.py` | none |
| 4 ONNX and selection | G1, D1, D2, D3 | `feature_selection/`, new `_feature_selection_converters.py`, `_export.py` (nested `Pipeline`), G1 converters for `DropLowCardinality`, `HighCardinalityFilter`, `Replace`, `KNNImputer` | Lanes 5 and 6 (`_data_cleaning_converters.py`, `_imputer_converters.py`) |
| 5 Imputers and sentinels | F4, F5, F3, F6 | `imputers/`, the new sentinel transformer in `data_cleaning/`, `_imputer_converters.py` | Lanes 4 and 6 |
| 6 Datetime | E5, E6 | `feature_generation_dt/`, `data_cleaning/cast_columns.py`, `_feature_generation_dt_converters.py` | Lanes 4 and 5 (`_data_cleaning_converters.py`) |
| 7 Numeric features | E1, E3, E4 | `feature_generation/`, `_feature_generation_converters.py` | Lanes 1 and 2 |
| 8 Text and decomposition | E7, E2 | `feature_generation_str/tfidf_features.py`, `ngram.py`, `_feature_generation_str_converters.py`; new `decomposition/` module with its docs pages and `api_reference.rst` entry | none |

G1 goes first in lane 4 so that the generic column-dropping converter
exists before D1 to D3 add new selectors; build it on `_BaseSelector` so
they inherit it. Lane 8 can split in two if E2 is wanted early: the two
items share no files.

Merge order at the end of wave 1: 1, 2, 7, 4, 5, 6, 3, 8. Lanes 1, 2 and
7 overlap in feature_generation, and lanes 4, 5 and 6 in the converter
files.

### Wave 2: three lanes in parallel

| Lane | Items, in order | Depends on | Owns |
|---|---|---|---|
| 9 Encoders, second pass | B4, A3 (encoders), B7 | Lane 2 (B2 and B8 change `_BaseEncoder`, which B4 and B7 build on; inverse mapping needs the final unseen and missing handling) | `encoders/`, `_encoder_converters.py` |
| 10 Row removal and targets | F1, F2, B6 | Lanes 1 and 5 | `pipeline/` (one `y`-aware convention, such as `transform_x_y`, that also fixes `DropDuplicateRows`), `data_cleaning/`, `clippers/`, a new label encoder in `encoders/` |
| 11 Spare | none | | Use this slot for any wave 1 item that did not finish. |

Lane 10 starts with the design decision the F section describes: how
`Pipeline` returns a realigned `y`. F1, F2 and B6 all depend on it, so
they stay in one session. B6 is a new file in `encoders/` and does not
conflict with lane 9.

### Wave 3: A4, then consolidation (one session each, serial)

| Step | Items | Why last |
|---|---|---|
| 12 | A4 | Lazy execution changes the `fit` and `transform` wrappers and every `transform` that uses an eager-only call (`.row()`, `.to_list()`, `.height`). It must see the final code of every other item. |
| 13 Consolidation | none | Update `CHANGELOG.md` `[Unreleased]`, the README transformer count and ONNX list, the docs index, and the **Status** column of this file from the merged diff. Run the full suite with coverage once. |

### Critical path

Wave 0, then lane 2, then lane 9, then A4, then consolidation: five
sessions in sequence.
The other ten lanes fit alongside. Splitting the large lanes further
would not shorten the run, because each extra session re-reads the same
module and adds merge work on the same files.
