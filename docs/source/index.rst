
.. image:: _static/GATORS_LOGO.png
   :align: center
   :alt: Gators Logo

.. toctree::
   :maxdepth: 2
   :caption: Getting Started
   :hidden:

   about
   installation
   quickstart
   upgrading

.. toctree::
   :maxdepth: 2
   :caption: API Reference
   :hidden:

   api_reference

.. toctree::
   :maxdepth: 2
   :caption: Examples
   :hidden:

   examples

.. toctree::
   :maxdepth: 2
   :caption: Benchmarking
   :hidden:

   benchmarking

Gators is a **lightning-fast data preprocessing and feature engineering** library built on top of `Polars <https://pola.rs/>`_, 
designed to streamline your entire ML workflow from raw data to production-ready models — benchmarked faster than
scikit-learn and feature-engine across common preprocessing tasks (see Benchmarks below).

Built by the PSP Data Team at PayPal, Gators makes data preprocessing and feature engineering both **faster** and **simpler**.

Key Features
============

* 🚀 **Lightning Fast**: Benchmarked faster than scikit-learn and feature-engine on common preprocessing tasks
* 🔄 **Unified API**: Consistent sklearn-style ``.fit()`` and ``.transform()`` interface
* 📦 **Production Ready**: Deploy the same Python code from notebook to production
* 🎯 **Comprehensive**: 136 preprocessing transformers across 12 categories
* 🔗 **Pipeline Support**: Chain transformers, and a final model if you want one, with the Pipeline class
* 💤 **Lazy Execution**: ``transform`` on a Polars ``LazyFrame`` returns a ``LazyFrame``, so a fitted pipeline runs as one optimised Polars query, streaming included
* 📤 **ONNX Export**: Export fitted pipelines to ONNX for low-latency inference (most transformers supported; steps that read other rows, remove rows or take list columns can't convert)
* 🤖 **AutoML**: :class:`~gators.automl.AutoGBT` chooses the preprocessing, tunes XGBoost and LightGBM, and exports both as one ONNX graph
* 🎓 **Easy to Learn**: If you know sklearn, you already know Gators

Benchmarks
==========

Gators transformers are timed head-to-head against their closest scikit-learn and feature-engine
equivalents (same algorithm, ``fit`` + ``transform``, best-of-3 runs) on a 500,000-row synthetic dataset:

.. list-table::
   :header-rows: 1
   :widths: 26 12 16 16 14 16

   * - Transformer
     - gators (s)
     - scikit-learn (s)
     - feature-engine (s)
     - speedup vs sklearn
     - speedup vs feature-engine
   * - NumericImputer (mean)
     - 0.002
     - 0.020
     - 0.010
     - 8.9x
     - 4.4x
   * - StandardScaler
     - 0.003
     - 0.010
     - n/a
     - 3.7x
     - n/a
   * - QuantileClipper
     - 0.004
     - n/a
     - 0.045
     - n/a
     - 11.6x
   * - EqualSizeDiscretizer (5 bins)
     - 0.016
     - 0.086
     - 0.143
     - 5.5x
     - 9.1x
   * - OneHotEncoder
     - 0.020
     - 0.218
     - 0.227
     - 10.7x
     - 11.1x
   * - OrdinalEncoder
     - 0.009
     - 0.202
     - 0.322
     - 22.3x
     - 35.6x
   * - TargetEncoder
     - 0.010
     - 0.357
     - 0.245
     - 36.1x
     - 24.8x
   * - WOEEncoder
     - 0.010
     - n/a
     - 0.258
     - n/a
     - 27.0x

``n/a`` means no equivalent implementation exists in that library.

Fitted pipelines can also be exported to ONNX and run with ``run_session``. Against the same pipelines in
Polars (a speedup below 1x means ONNX is slower):

.. list-table::
   :header-rows: 1
   :widths: 28 12 12 12 12 12 12

   * - Pipeline
     - 1 row: Polars (ms)
     - 1 row: ONNX (ms)
     - ONNX speedup
     - 100,000 rows: Polars (ms)
     - 100,000 rows: ONNX (ms)
     - ONNX speedup
   * - Impute, scale
     - 0.34
     - 0.19
     - 1.8x
     - 0.68
     - 0.53
     - 1.3x
   * - Impute, clip, discretize
     - 0.93
     - 0.27
     - 3.5x
     - 1.68
     - 1.35
     - 1.2x
   * - Impute, one-hot encode, scale
     - 1.17
     - 0.48
     - 2.4x
     - 4.08
     - 3.49
     - 1.2x
   * - Impute, quantile transform
     - 1.01
     - 0.23
     - 4.4x
     - 9.05
     - 18.2
     - 0.50x
   * - Text flags, repeated texts
     - 0.44
     - 0.19
     - 2.3x
     - 6.83
     - 5.08
     - 1.3x
   * - TF-IDF, repeated texts
     - 2.09
     - 0.28
     - 7.4x
     - 21.0
     - 5.32
     - 3.9x
   * - Text flags, mostly unique texts
     - 0.38
     - 0.17
     - 2.3x
     - 7.21
     - 144.3
     - 0.05x
   * - TF-IDF, mostly unique texts
     - 2.06
     - 0.27
     - 7.5x
     - 22.1
     - 92.6
     - 0.24x

ONNX is faster on single rows in every pipeline. On large batches it depends on the
pipeline, and Polars is much faster on text that rarely repeats, because ``run_session``
computes text features once per distinct value. "Repeated texts" are drawn from 1,000
distinct descriptions, and those timings exclude the first call, which takes 3–5 ms
longer at 100,000 rows.

Measured on an Apple M4; see
:doc:`benchmarking` for full methodology, environment details, and reproduction instructions.

Upgrading from 1.4? See :doc:`upgrading` for the breaking changes in 2.0.0.

Quick Start
===========

.. code-block:: python

    import polars as pl
    from gators.data_cleaning import DropHighNaNRatio, VarianceFilter
    from gators.encoders import OneHotEncoder
    from gators.imputers import NumericImputer
    from gators.scalers import StandardScaler
    from gators.pipeline import Pipeline

    # Load your data
    X =  pl.read_csv("data.csv")

    # Build a preprocessing pipeline
    pipeline = Pipeline(steps=[
        ('drop_nan', DropHighNaNRatio(max_ratio=0.5)),  # drop columns with >50% missing values
        ('impute', NumericImputer(strategy='median')),  # impute missing values with median
        ('variance', VarianceFilter(min_std_dev=0.01)),     # remove numerical columns with a std dev < 0.01
        ('encode', OneHotEncoder()),  # one-hot encode categorical variables
        ('scale', StandardScaler())  # standardize numerical features
    ])

    # Fit and transform
    X_processed = pipeline.fit_transform(X)

    # Deploy the same pipeline in production!

What Can Gators Do?
===================

**136 transformers across 12 categories:**

* 🧹 :doc:`Data Cleaning <api/data_cleaning>` - Quality filters, deduplication, missing-row removal, sentinel values, struct flattening, rounding, and type casting (19)
* ✂️ :doc:`Clippers <api/clippers>` - Custom, Gaussian, IQR, MAD, and Quantile outlier clipping, and outlier row removal (6)
* 🧩 :doc:`Encoders <api/encoders>` - OneHot, Target, WOE, CatBoost, Binary, base-N, contrast, Hash, multi-hot, target labels, and more (17)
* 🎯 :doc:`Numeric Features <api/feature_generation>` - Polynomial, ratio, Fourier, splines, custom functions, rolling, expanding and EWM windows, aggregation, list columns, rule-based (26)
* 📝 :doc:`String Features <api/feature_generation_str>` - Length, patterns, n-grams, TF-IDF, regex extraction (19)
* 📅 :doc:`DateTime Features <api/feature_generation_dt>` - Cyclical encoding, holidays, business hours, time windows (8)
* 🔄 :doc:`Imputation <api/imputers>` - Numeric (incl. end-of-tail and interpolation), string, boolean, KNN, iterative, and group-based strategies (6)
* 📊 :doc:`Discretization <api/discretizers>` - Equal-width, quantile, tree-based binning, and more (7)
* ⚖️ :doc:`Scalers <api/scalers>` - Standard, min-max, max-abs, robust, quantile, Box-Cox, Yeo-Johnson, row normalisation, and more (12)
* 📐 :doc:`Decomposition <api/decomposition>` - PCA and truncated SVD (2)
* ✨ :doc:`Feature Selection <api/feature_selection>` - Correlation, stability, IV, mutual information, permutation, k-best, model-based, RFE (11)
* 🔗 :doc:`Pipeline <api/pipeline>` - Chain transformers and a final model, model handoff, data-quality checks (3)
* 🤖 :doc:`AutoML <api/automl>` - Preprocessing chosen from the column dtypes, and a tuned XGBoost or LightGBM model
* 📤 **ONNX Export** - Export most fitted pipelines to ONNX for language-agnostic inference (see the :doc:`ONNX Export API <api/onnx_converters>` for the exceptions)
  

Credits
-------

Developed by the PSP Data Team at PayPal.

**⚡ Built by data scientists, for data scientists**

Standing on the Shoulders of Giants
------------------------------------

    *"If I have seen further, it is by standing on the shoulders of giants."* — Isaac Newton

Gators builds upon the incredible work of the open-source community. We are deeply grateful to:

* **scikit-learn** (`scikit-learn.org <https://scikit-learn.org/>`_) - Inspired Gators' API design
* **feature-engine** (`feature-engine.trainindata.com <https://feature-engine.trainindata.com/>`_) - Inspired Gators' transformer patterns

Gators continues this tradition with Polars-powered performance.

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
