API Reference
=============

Complete reference for all Gators transformers, organized by functionality.

.. toctree::
   :maxdepth: 2
   :hidden:

   api/data_cleaning
   api/clippers
   api/encoders
   api/feature_generation
   api/feature_generation_str
   api/feature_generation_dt
   api/imputers
   api/discretizers
   api/scalers
   api/decomposition
   api/pipeline
   api/feature_selection
   api/automl
   api/onnx_converters

Overview
--------

Gators provides **136 transformers** across 12 categories, all with a consistent sklearn-compatible API.
Each transformer implements ``.fit()`` and ``.transform()`` methods and works seamlessly with Polars DataFrames.
``transform`` also accepts a ``LazyFrame`` and returns a ``LazyFrame``, so a fitted ``Pipeline`` runs as
one Polars query; ``fit`` collects a ``LazyFrame`` once.


Data Cleaning
~~~~~~~~~~~~~

Quality filters, type casting, deduplication, missing-row removal, sentinel-to-null conversion, struct flattening, rounding, and data quality transformations. **(19 transformers)**

:doc:`View Data Cleaning API <api/data_cleaning>`

Clippers
~~~~~~~~

Outlier detection and clipping strategies: Custom, Gaussian, IQR, MAD, and Quantile, plus OutlierTrimmer to remove outlier rows. **(6 transformers)**

:doc:`View Clippers API <api/clippers>`

Encoders
~~~~~~~~

Categorical encoding: BackwardDifference, BaseN, Binary, CatBoost, Count, Hash, Helmert, LeaveOneOut, MultiHot, OneHot, Ordinal, Polynomial, RareCategory, Sum, Target, WOE, and LabelEncoder for the target. **(17 transformers)**

:doc:`View Encoders API <api/encoders>`

Feature Generation
~~~~~~~~~~~~~~~~~~

Create numeric features: polynomial, splines, ratios, Fourier, custom functions, group aggregations, rolling, expanding and exponentially weighted windows, list aggregates, and custom rules. **(26 transformers)**

:doc:`View Feature Generation API <api/feature_generation>`

String Features
~~~~~~~~~~~~~~~

Extract information from text: length, patterns, n-grams, TF-IDF, regex extraction, fuzzy similarity, and text statistics. **(19 transformers)**

:doc:`View String Features API <api/feature_generation_str>`

DateTime Features
~~~~~~~~~~~~~~~~~

Temporal feature engineering: cyclic encoding, holidays, business hours, time windows, and date differences. **(8 transformers)**

:doc:`View DateTime Features API <api/feature_generation_dt>`

Imputers
~~~~~~~~

Handle missing values with mean, median, mode, constant, end-of-tail, interpolation, KNN, iterative, or group-based strategies. **(6 transformers)**

:doc:`View Imputers API <api/imputers>`

Discretizers
~~~~~~~~~~~~

Bin continuous variables using equal-width, quantile, geometric, k-means, tree-based, or custom strategies. **(7 transformers)**

:doc:`View Discretizers API <api/discretizers>`

Scalers
~~~~~~~

Normalize and transform features: Standard, MinMax, MaxAbs, Robust, Quantile, BoxCox, Yeo-Johnson, Log1p, row-wise Normalizer, and more. **(12 transformers)**

:doc:`View Scalers API <api/scalers>`

Decomposition
~~~~~~~~~~~~~

Linear dimensionality reduction: PCA (with whitening) and truncated SVD, fitted with NumPy and exported to ONNX as a single matrix product. **(2 transformers)**

:doc:`View Decomposition API <api/decomposition>`

Pipeline
~~~~~~~~

Chain multiple transformers together for streamlined preprocessing workflows.

:doc:`View Pipeline API <api/pipeline>`

Feature Selection
~~~~~~~~~~~~~~~~~

Select important features using Pearson correlation, Information Value, mutual information, permutation importance, Population Stability Index, univariate top-k or percentile scores, a fitted model's importances, and recursive feature elimination. **(11 transformers)**

:doc:`View Feature Selection API <api/feature_selection>`

AutoML
~~~~~~

Preprocessing chosen from the column dtypes, and a tuned XGBoost or LightGBM model.

:doc:`View AutoML API <api/automl>`

ONNX Export
~~~~~~~~~~~

Export any fitted ``Pipeline`` or single transformer to a validated ONNX graph for low-latency, language-agnostic inference.

.. code-block:: python

    from gators.onnx_converters import pipeline_to_onnx, to_onnx_graph

    # Export a complete pipeline
    onnx_model = pipeline_to_onnx(fitted_pipeline)

    # Export a single transformer
    onnx_model = to_onnx_graph(fitted_transformer)

Most transformer classes are covered by ONNX converters. The exceptions are transformers whose
operations have no ONNX-representable equivalent: steps that read other rows or
remove rows (``EWMFeatures``, ``ExpandingWindowFeatures``, ``GroupLagFeatures``,
``RollingStatisticsFeatures``, ``TimeWindowFeatures``, ``DropDuplicateRows``, ``DropMissingRows``,
``OutlierTrimmer``); transformers of list and struct columns (``MultiHotEncoder``,
``ListFeatures``, ``UnnestStruct``); ``DataQualityCheck`` and ``ModelHandoff``; and
``LabelEncoder``, which encodes the target ``y``. Some string transformers, such as ``Length`` and
``NGram``, need ``onnxruntime-extensions`` to run once exported. See each transformer's
docstring for ONNX support notes.

:doc:`View ONNX Export API <api/onnx_converters>`
