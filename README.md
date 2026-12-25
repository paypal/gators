<picture align="center">
  <source media="(prefers-color-scheme: dark)" srcset="https://paypal.github.io/gators/_images/GATORS_LOGO.png">
  <img alt="Gators Logo" src="https://paypal.github.io/gators/_images/GATORS_LOGO.png">
</picture>

# Gators: A Lightning-Fast Data Preprocessing And Feature Engineering Python Library


| | |
|:--|:-:|
| Package | [![PyPI version](https://img.shields.io/pypi/v/gators)](https://pypi.org/project/gators/) [![Python versions](https://img.shields.io/pypi/pyversions/gators)](https://pypi.org/project/gators/) |
| Quality | [![License](https://img.shields.io/github/license/paypal/gators)](https://github.com/paypal/gators/blob/master/LICENSE) [![Coverage](https://raw.githubusercontent.com/paypal/gators/master/coverage.svg)](https://github.com/paypal/gators/actions/workflows/build.yml) |
| Documentation | [![Documentation](https://img.shields.io/badge/docs-online-blue)](https://paypal.github.io/gators/) |
| Code style | [![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff) |
| Downloads | [![Downloads](https://static.pepy.tech/badge/gators)](https://pepy.tech/project/gators) [![Downloads/Month](https://static.pepy.tech/badge/gators/month)](https://pepy.tech/project/gators) |
| Community | [![GitHub Stars](https://img.shields.io/github/stars/paypal/gators?style=social)](https://github.com/paypal/gators) [![GitHub Forks](https://img.shields.io/github/forks/paypal/gators?style=social)](https://github.com/paypal/gators) [![Contributors](https://img.shields.io/github/contributors/paypal/gators)](https://github.com/paypal/gators/graphs/contributors) [![Last Commit](https://img.shields.io/github/last-commit/paypal/gators)](https://github.com/paypal/gators/commits/master) |


📚 **[Full Documentation](https://paypal.github.io/gators/)**


## What is Gators?

Gators is a library built on top of Polars, designed to streamline your entire ML workflow from raw data to production-ready models — benchmarked faster than scikit-learn and feature-engine across common preprocessing tasks (see Benchmarks below).

Built by the PSP Data Team at PayPal, Gators makes data preprocessing and feature engineering both **faster and simpler**.

## ⚡ Key Features

- **🚀 Lightning Fast**: Benchmarked faster than scikit-learn and feature-engine on common preprocessing tasks
- **🔄 Unified API**: Consistent sklearn-style `.fit()` and `.transform()` interface
- **📦 Production Ready**: Deploy the same Python code from notebook to production
- **🎯 Comprehensive**: 136 preprocessing transformers across 12 categories
- **🔗 Pipeline Support**: Chain transformers, and a final model if you want one, with the Pipeline class
- **💤 Lazy Execution**: `transform` on a Polars `LazyFrame` returns a `LazyFrame`, so a fitted pipeline runs as one optimised Polars query, streaming included
- **📤 ONNX Export**: Export fitted pipelines to ONNX for low-latency inference (most transformers supported; see [ONNX Export](#-onnx-export) for the exceptions)
- **🎓 Easy to Learn**: If you know sklearn, you already know Gators

## 📊 Benchmarks

Gators transformers are timed head-to-head against their closest `scikit-learn`
and `feature-engine` equivalents (same algorithm, `fit` + `transform`, best-of-3
runs) on a 500,000-row synthetic dataset:

| Transformer | gators (s) | scikit-learn (s) | feature-engine (s) | speedup vs sklearn | speedup vs feature-engine |
|---|---:|---:|---:|---:|---:|
| NumericImputer (mean) | 0.002 | 0.020 | 0.010 | 8.9x | 4.4x |
| StandardScaler | 0.003 | 0.010 | n/a | 3.7x | n/a |
| QuantileClipper | 0.004 | n/a | 0.045 | n/a | 11.6x |
| EqualSizeDiscretizer (5 bins) | 0.016 | 0.086 | 0.143 | 5.5x | 9.1x |
| OneHotEncoder | 0.020 | 0.218 | 0.227 | 10.7x | 11.1x |
| OrdinalEncoder | 0.009 | 0.202 | 0.322 | 22.3x | 35.6x |
| TargetEncoder | 0.010 | 0.357 | 0.245 | 36.1x | 24.8x |
| WOEEncoder | 0.010 | n/a | 0.258 | n/a | 27.0x |

`n/a` = no equivalent implementation exists in that library. Measured on an
Apple M4; hardware, dataset shape, and library versions all affect
absolute numbers, so results are fully reproducible with one command:

```bash
pip install -e ".[benchmarks]"
python benchmarks/run_benchmarks.py
```

### ONNX serving

Fitted pipelines exported to ONNX and run with `run_session`, against the same
pipelines in Polars. A speedup below 1x means ONNX is slower:

| Pipeline | 1 row: Polars (ms) | 1 row: ONNX (ms) | ONNX speedup | 100,000 rows: Polars (ms) | 100,000 rows: ONNX (ms) | ONNX speedup |
|---|---:|---:|---:|---:|---:|---:|
| Impute, scale | 0.34 | 0.19 | 1.8x | 0.68 | 0.53 | 1.3x |
| Impute, clip, discretize | 0.93 | 0.27 | 3.5x | 1.68 | 1.35 | 1.2x |
| Impute, one-hot encode, scale | 1.17 | 0.48 | 2.4x | 4.08 | 3.49 | 1.2x |
| Impute, quantile transform | 1.01 | 0.23 | 4.4x | 9.05 | 18.2 | 0.50x |
| Text flags, repeated texts | 0.44 | 0.19 | 2.3x | 6.83 | 5.08 | 1.3x |
| TF-IDF, repeated texts | 2.09 | 0.28 | 7.4x | 21.0 | 5.32 | 3.9x |
| Text flags, mostly unique texts | 0.38 | 0.17 | 2.3x | 7.21 | 144.3 | 0.05x |
| TF-IDF, mostly unique texts | 2.06 | 0.27 | 7.5x | 22.1 | 92.6 | 0.24x |

ONNX is faster on single rows in every pipeline. On large batches it depends on the
pipeline, and Polars is much faster on text that rarely repeats, because `run_session`
computes text features once per distinct value. "Repeated texts" are drawn from 1,000
distinct descriptions, and those timings exclude the first call, which takes 3–5 ms
longer at 100,000 rows.

```bash
pip install -e ".[onnx,benchmarks]"
python benchmarks/run_onnx_benchmarks.py
```

A fitted `AutoGBT`, with its preprocessing and best model in one graph, over 12 OpenML datasets:

| Rows per call | Python (ms), 1 thread | ONNX (ms), 1 thread | ONNX speedup*, 1 thread | ONNX faster on, 1 thread | ONNX speedup*, 10 threads | ONNX faster on, 10 threads |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.89 | 0.35 | 4.24x | 12 of 12 | 2.63x | 11 of 12 |
| 10 | 2.03 | 0.45 | 3.65x | 12 of 12 | 4.37x | 12 of 12 |
| 100 | 2.74 | 1.69 | 1.70x | 10 of 12 | 1.56x | 7 of 12 |
| 1,000 | 7.81 | 9.87 | 0.87x | 6 of 12 | 0.94x | 4 of 12 |
| 10,000 | 45.1 | 89.2 | 0.66x | 5 of 12 | 0.61x | 3 of 12 |
| 100,000 | 415 | 896 | 0.59x | 4 of 12 | 0.50x | 3 of 12 |

*Geometric mean over the datasets of Python time / ONNX time. The times are medians over the datasets.

ONNX suits online serving and Python batch scoring. See
[benchmarks/README.md](benchmarks/README.md#prediction-time-python-vs-onnx) for the details, or run
`python benchmarks/run_automl_onnx_benchmarks.py`.

### AutoML

`AutoGBT` against other AutoML libraries on 12 OpenML datasets, with 3 folds each and 30 seconds
per fit. The normalized score is 0 for a constant predictor and 1 for the best framework:

| Framework | Mean rank | Normalized score | Best on | Median predict (s) |
|---|---:|---:|---:|---:|
| gators AutoGBT | 1.92 | 0.989 | 4 | 0.008 |
| AutoGluon (best_quality) | 2.08 | 0.990 | 4 | 0.459 |
| AutoGluon (medium_quality) | 2.67 | 0.972 | 2 | 0.042 |
| FLAML | 4.33 | -0.010 | 0 | 0.008 |
| XGBoost (default settings) | 4.92 | 0.894 | 1 | 0.003 |
| Random forest (500 trees) | 5.17 | 0.901 | 1 | 0.044 |
| Constant predictor | 6.92 | 0.000 | 0 | 0.000 |

`AutoGBT` is about level with AutoGluon `best_quality`, which combines several model families, and
predicts faster. FLAML's normalized score comes from one dataset on which its final model diverged;
without that dataset it is 0.957, against 0.988 for `AutoGBT`. On 12 other datasets that were not
used to develop `AutoGBT`, the normalized scores are 0.953 for `AutoGBT`, 0.955 and 0.946 for the two
AutoGluon presets, and 0.916 for FLAML (one fold each). The budget is short and there are few folds,
so small gaps mean little.

See [`benchmarks/`](benchmarks/) for full methodology, caveats, and raw results.

## �🛠️ What Can Gators Do?

### 🧹 Data Cleaning (19)
Clean and prepare your data with powerful transformers:
- `CastColumns` - Convert column data types
- `CorrelationFilter` - Remove highly correlated features
- `DropColumns` - Remove specified columns
- `DropConstantColumns` - Remove columns with constant values
- `DropDuplicateColumns` - Remove duplicate columns
- `DropDuplicateRows` - Remove duplicate rows
- `DropHighNaNRatio` - Remove columns with high missing value ratio
- `DropLowCardinality` - Remove low-cardinality columns
- `DropMissingRows` - Remove rows with missing values, keeping `y` aligned
- `DropNearConstantColumns` - Remove near-constant columns
- `HighCardinalityFilter` - Filter high-cardinality features
- `RenameColumns` - Rename columns
- `Replace` - Replace values in data
- `RoundDigits` - Round numeric columns to a fixed number of decimal places
- `RoundSignificantDigits` - Round numeric columns to a fixed number of significant figures
- `SelectColumns` - Keep only specified columns
- `SentinelToNull` - Convert sentinel values (`-999`, `"N/A"`, `inf`) to null
- `UnnestStruct` - Flatten struct columns into one column per field
- `VarianceFilter` - Remove low-variance features

### ✂️ Clippers (6)
Detect and clip or remove outliers:
- `CustomClipper` - Custom min/max bounds per column
- `GaussianClipper` - Clip based on mean ± n standard deviations
- `IQRClipper` - Clip based on interquartile range
- `MADClipper` - Clip based on median absolute deviation
- `OutlierTrimmer` - Remove rows outside any clipper's bounds, keeping `y` aligned
- `QuantileClipper` - Clip based on quantile thresholds

### 🔢 Categorical Encoding (17)
Transform categorical variables with advanced encoding techniques:
- `BackwardDifferenceEncoder` - Backward-difference contrast coding
- `BaseNEncoder` - Base-N representation encoding
- `BinaryEncoder` - Binary representation encoding
- `CatBoostEncoder` - CatBoost-style target encoding
- `CountEncoder` - Count or frequency encoding
- `HashEncoder` - Hashing trick for high-cardinality features
- `HelmertEncoder` - Helmert contrast coding
- `LabelEncoder` - Encode target labels `y` as integers and back
- `LeaveOneOutEncoder` - Leave-one-out target encoding
- `MultiHotEncoder` - Multi-hot encoding of list columns such as tags
- `OneHotEncoder` - Classic one-hot encoding, with a dropped reference and a category cap
- `OrdinalEncoder` - Ordinal encoding by frequency, a given order or the target mean
- `PolynomialEncoder` - Orthogonal polynomial contrast coding
- `RareCategoryEncoder` - Replace rare/infrequent categories with a single label
- `SumEncoder` - Sum (deviation) contrast coding
- `TargetEncoder` - Target mean encoding with smoothing, cross-fitting and multiclass targets
- `WOEEncoder` - Weight of Evidence encoding

### 🎯 Feature Generation - Numeric (26)
Create powerful numeric features:

**Mathematical Operations:**
- `AsymmetryIndexFeatures` - Generate asymmetry index features
- `ConcentrationIndexFeatures` - Generate concentration index features
- `DistanceFeatures` - Calculate distance features
- `EntropyFeatures` - Generate Shannon entropy features
- `FourierFeatures` - Generate Fourier basis features
- `FunctionTransformer` - Apply a named function, a callable or Polars expressions
- `GeneralizedRatioFeatures` - Generate generalized ratio features
- `HHIFeatures` - Herfindahl–Hirschman Index features
- `IsNull` - Generate null-indicator features
- `MathFeatures` - Apply mathematical operations between column groups
- `PlanRotationFeatures` - Rotate features in feature space
- `PolynomialFeatures` - Generate polynomial and interaction features
- `RatioFeatures` - Create ratio features between columns
- `ScalarMathFeatures` - Apply scalar operations to columns
- `SplineFeatures` - Generate B-spline basis features
- `WeightedSumFeatures` - Weighted sum of features

**Aggregation & Statistics:**
- `EWMFeatures` - Generate exponentially weighted statistics
- `ExpandingWindowFeatures` - Generate expanding-window statistics
- `GroupLagFeatures` - Generate lag features by group
- `GroupStatisticsFeatures` - Generate group-based statistics
- `RollingStatisticsFeatures` - Generate rolling-window statistics
- `RowStatisticsFeatures` - Generate row-level statistics

**List columns:**
- `ListFeatures` - Aggregate list columns (length, sum, mean, contains, ...)

**Rule-based:**
- `ComparisonFeatures` - Generate comparison features
- `ConditionFeatures` - Create conditional features
- `RuleFeatures` - Apply custom business rules


### 📝 Feature Generation - String (19)
Extract insights from text data:
- `CharacterStatistics` - Extract character-level statistics
- `CombineFeatures` - Concatenate selected string columns
- `Contains` - Binary indicator: string contains pattern
- `Endswith` - Binary indicator: string ends with pattern
- `ExtractSubstring` - Extract a fixed-position substring
- `InteractionFeatures` - Exhaustive pairwise string concatenation
- `Length` - String length
- `Lower` - Convert to lowercase
- `NGram` - Generate character or word n-gram features
- `Occurrences` - Count pattern occurrences
- `PatternDetector` - Detect regex patterns
- `RegexExtractFeatures` - Extract named groups via regex
- `Split` - Split strings on a delimiter
- `SplitExtract` - Split and extract the nth token
- `Startswith` - Binary indicator: string starts with pattern
- `StringSimilarity` - Fuzzy string similarity (Levenshtein / Jaro-Winkler)
- `TfidfFeatures` - Generate TF-IDF features
- `Upper` - Convert to uppercase
- `WordStatistics` - Extract word-level statistics

### 📅 Feature Generation - DateTime (8)
Unlock temporal patterns:
- `BusinessTimeFeatures` - Business hours/days calculations
- `CyclicFeatures` - Circular encoding for cyclical time features
- `DiffFeatures` - Calculate time differences between columns
- `DurationToDatetime` - Convert duration to datetime components
- `HolidayFeatures` - Detect and encode public holidays
- `OrdinalFeatures` - Extract year, month, day, hour, etc.
- `TimeBinFeatures` - Bin times into categorical buckets
- `TimeWindowFeatures` - Generate time-window aggregation features

### 🔄 Missing Value Imputation (6)
Handle missing data intelligently:
- `BooleanImputer` - Impute boolean columns (constant or most-frequent)
- `GroupByImputer` - Group-based imputation (median/mean per group)
- `IterativeImputer` - Multivariate iterative imputation
- `KNNImputer` - K-nearest neighbours imputation
- `NumericImputer` - Impute numeric columns (mean, median, mode, constant, end of tail, forward/backward fill, interpolation)
- `StringImputer` - Impute string columns (mode or constant)

Every imputer takes `add_indicator=True` to add a column flagging the values it filled.

### 📊 Discretization (7)
Convert continuous variables into bins:
- `CustomDiscretizer` - User-defined bin edges
- `EqualLengthDiscretizer` - Equal-width binning
- `EqualSizeDiscretizer` - Equal-frequency binning
- `GeometricDiscretizer` - Geometric progression binning
- `KMeansDiscretizer` - K-means clustering-based binning
- `QuantileDiscretizer` - Quantile-based binning
- `TreeBasedDiscretizer` - Decision tree-based optimal binning

### ⚖️ Feature Scalers (12)
Normalize and transform your features:
- `ArcSinSquareRootScaler` - Arcsine square-root transformation
- `ArcSinhScaler` - Inverse hyperbolic sine transformation
- `BoxCox` - Box-Cox power transformation, with lambdas estimated in `fit`
- `Log1pScaler` - Log1p scaling — log(1 + x)
- `MaxAbsScaler` - Scale by the maximum absolute value to [-1, 1]
- `MinmaxScaler` - Min-max normalization to [0, 1] or a custom range
- `Normalizer` - Row-wise scaling to unit l1, l2 or max norm
- `PowerScaler` - Power transformation
- `QuantileTransformer` - Map to a uniform or normal distribution through quantiles
- `RobustScaler` - Median/IQR-based robust scaling
- `StandardScaler` - Z-score standardization
- `YeoJohnson` - Yeo-Johnson power transformation, with lambdas estimated in `fit`

### 📐 Decomposition (2)
Reduce dimensionality:
- `PCA` - Principal component analysis, with optional whitening
- `TruncatedSVD` - Truncated singular value decomposition

### ✨ Feature Selection (11)
Select the most informative features:
- `CorrelationSelector` - Drop features by pairwise Pearson correlation
- `FeatureStabilitySelector` - Keep features stable across data splits
- `InformationValueSelector` - Filter by Information Value (IV)
- `MutualInformationSelector` - Filter by mutual information with target
- `PermutationImportanceSelector` - Filter by permutation feature importance
- `PSIFilter` - Filter by Population Stability Index
- `RFE` - Recursive feature elimination
- `RFECV` - Recursive feature elimination with cross-validated feature count
- `SelectFromModel` - Select by a fitted model's importances or coefficients
- `SelectKBest` - Keep the k best features by a univariate score
- `SelectPercentile` - Keep a percentile of features by a univariate score

### 🔗 Pipeline (3)
Chain all transformers together:
- `DataQualityCheck` - Warn or raise when a frame has more nulls, values out of range or unseen categories than the training data
- `ModelHandoff` - Convert the frame to a NumPy array, integer category codes or an Arrow table, in the fitted column order
- `Pipeline` - sklearn-compatible pipeline for chaining transformers, with an optional final model

A pipeline can end with a model. It then has `predict`, `predict_proba` and `score`, and can be
cross-validated, tuned and saved as one object. `TransformedTargetRegressor` fits a regressor on a
transformed target and maps the predictions back:

```python
from sklearn.linear_model import Ridge
from gators.pipeline import DataQualityCheck, Pipeline, TransformedTargetRegressor
from gators.scalers import Log1pScaler

pipe = Pipeline(steps=[
    ("check", DataQualityCheck()),                    # warn when new data drifts from X_train
    ("impute", NumericImputer(strategy="median", add_indicator=True)),
    ("scale", StandardScaler()),
    ("model", TransformedTargetRegressor(regressor=Ridge(), transformer=Log1pScaler())),
])
pipe.fit(X_train, y_train, sample_weight=weights)     # weights go to every step that takes them
predictions = pipe.predict(X_test)
```

`save("steps.json")` writes a fitted transformer, or a pipeline without a model, as JSON: no code
runs on load, unlike with pickle, which stays the format for every other file name.

A fitted transformer or `Pipeline` also runs lazily: `transform` on a `pl.LazyFrame` returns
a `pl.LazyFrame`, so the whole pipeline becomes one Polars query that runs on `collect()`
(or `collect(engine="streaming")`, `sink_parquet`). `fit` needs the data and collects once.
`KNNImputer` and `IterativeImputer` compute with NumPy, so they collect the frame at their step.

```python
X_out = fitted_pipeline.transform(pl.scan_parquet("big.parquet")).collect(engine="streaming")
```

### 🤖 AutoML
- `AutoGBT` - Preprocess, tune and train an XGBoost or LightGBM model from a raw Polars frame
- `FeaturePlanner` - Choose the preprocessing of a tree model from the column dtypes

```python
from gators.automl import AutoGBT            # pip install "gators[automl]"

auto = AutoGBT(n_trials=20, metric="auc").fit(X_train, y_train)
auto.plan_                                   # role and transformers of each column
auto.leaderboard_                            # one row per trial
predictions = auto.predict(X_test)           # labels of y_train
auto.best_pipeline_                          # ordinary gators Pipeline
auto.to_onnx()                               # preprocessing and model in one ONNX graph
```

The search tries both libraries and keeps the better model. `model="xgboost"` or `model="lightgbm"`
keeps it to one.

It also tries pair features: the difference and ratio of numeric columns, and how often two
categories occur together. They are kept only if they clearly improve the cross-validation score;
`pair_features=True` or `False` fixes the choice.

`time_budget=30` limits the whole fit to about 30 seconds, including the refit of the best model on
all rows. `ensemble_size=5` blends up to 5 of the best models instead of keeping one, which makes
predictions slower. Shallow trees then correct the blend, but only if that clearly improves the
cross-validation score (`auto.stacked_` tells whether they are used).

Integer codes look like quantities, so name them:
`AutoGBT(planner=FeaturePlanner(roles={"store_id": "categorical"}))`.

Numeric nulls get the mean and categories the constant `"MISSING"`, with indicator columns for the
imputed numbers. `FeaturePlanner(impute=None)` leaves the nulls to the model instead, and
`holiday_country="US"` adds holiday features to the dates.

### 📤 ONNX Export
Export a fitted `Pipeline` or single transformer to a validated ONNX graph for low-latency, language-agnostic inference:

```python
from gators.onnx_converters import pipeline_to_onnx

model = pipeline_to_onnx(fitted_pipeline)  # → onnx.ModelProto
# Run with onnxruntime, Triton, or any ONNX-compatible runtime
```

Most transformers are supported. These are not:

- Steps that read other rows or remove rows, since an ONNX graph maps each row on its own:
  `EWMFeatures`, `ExpandingWindowFeatures`, `GroupLagFeatures`, `RollingStatisticsFeatures`,
  `TimeWindowFeatures`, `DropDuplicateRows`, `DropMissingRows`, `OutlierTrimmer`.
- `MultiHotEncoder`, `ListFeatures` and `UnnestStruct`, whose list and struct inputs are not tensors.
- `DataQualityCheck` and `ModelHandoff`, which check or convert the frame, and
  `LabelEncoder`, which encodes the target `y`, not `X`.
- `AutoGBT` and `FeaturePlanner`, which wrap a pipeline. Export a fitted `AutoGBT`, its model
  included, with `auto.to_onnx()`; for `FeaturePlanner`, export its `pipeline_`.
- A final model. Export the steps before it (`pipeline_to_onnx(pipeline[:-1])`), then join the
  model's own export with `pipeline_to_scoring_onnx`.

`CharacterStatistics`, `ExtractSubstring`, `Length`, `NGram`, `Occurrences`, `PatternDetector`,
`RegexExtractFeatures`, `StringSimilarity` and `WordStatistics` export to graphs that use the custom
ops of `onnxruntime-extensions`. Running them needs that package
(`pip install "gators[onnx-extensions]"`, Python 3.13 or older as of version 0.15.2). They read a
null string as `""`, and are slower than Polars on large batches of distinct texts.

Some converters also reject particular settings: `FunctionTransformer` with a callable or
expressions, `GroupStatisticsFeatures` with `rank`/`pct_rank`, `IterativeImputer` with
`max_iter > 1`, `Replace` with regex patterns, `Contains` with `regex=True`, regex syntax that
RE2 reads differently in `PatternDetector` and `RegexExtractFeatures`, and datetime components
extracted in a time zone other than UTC. Use
`check_pipeline_onnx_compatibility(pipeline)` to audit a pipeline before exporting - unsupported
steps raise `OnnxNotSupportedError` (or pass through unchanged with `errors="coerce"`).

## 🚀 Quick Start

```python
import polars as pl
from gators.data_cleaning import DropHighNaNRatio, VarianceFilter
from gators.encoders import OneHotEncoder
from gators.imputers import NumericImputer
from gators.scalers import StandardScaler
from gators.pipeline import Pipeline

# Load your data
X = pl.read_csv("data.csv")

# Build a preprocessing pipeline
pipeline = Pipeline(steps=[
    ('drop_nan',  DropHighNaNRatio(max_ratio=0.5)),  # drop columns with >50% missing values
    ('impute',    NumericImputer(strategy='median')), # fill numeric nulls with column median
    ('variance',  VarianceFilter(min_std_dev=0.01)),      # remove near-zero-variance columns
    ('encode',    OneHotEncoder()),                   # one-hot encode all string/categorical columns
    ('scale',     StandardScaler()),                  # z-score standardize numeric columns
])

# Fit on training data, transform train + test
X_train_processed = pipeline.fit_transform(X_train)
X_test_processed  = pipeline.transform(X_test)

# Export to ONNX for production inference
from gators.onnx_converters import pipeline_to_onnx
onnx_model = pipeline_to_onnx(pipeline)
```

## 📦 Installation

Requires Python 3.10 or higher.

```bash
pip install gators
```

With ONNX export support:

```bash
pip install "gators[onnx]"
```

To also run exported string transformers such as `NGram` or `Length` (Python 3.13 or older):

```bash
pip install "gators[onnx-extensions]"
```

Or install from source:

```bash
git clone https://github.com/paypal/gators.git
cd gators
pip install -e .
```

## 📚 Documentation

For detailed documentation, tutorials, and API reference, visit:

**[https://paypal.github.io/gators/](https://paypal.github.io/gators/)**

## 🎯 Use Cases

Gators is perfect for:

- **Fraud Detection** - Extensive feature engineering for anomaly detection
- **Risk Modeling** - Create powerful predictive features
- **Customer Analytics** - Transform complex customer data
- **Time Series** - Rich datetime feature engineering
- **NLP Tasks** - String feature extraction and encoding
- **Production ML** - Export preprocessing to ONNX and run anywhere

## 🏢 Used By

Gators powers ML pipelines at:
- PayPal (internal use)

## 🤝 Contributing

We welcome contributions! Please check out our [contributing guidelines](https://github.com/paypal/gators/blob/master/CONTRIBUTING.md).

## 📄 License

Gators is licensed under the Apache License 2.0. See [LICENSE](https://github.com/paypal/gators/blob/master/LICENSE) file for details.

## 🙏 Credits

Developed by the PSP Data Team at PayPal.

---

**Built by data scientists, for data scientists**

