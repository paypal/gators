Benchmarking
============

Gators transformers are timed head-to-head against their closest `scikit-learn <https://scikit-learn.org/>`_
and `feature-engine <https://feature-engine.trainindata.com/>`_ equivalents. Only transformer pairs that
implement the same algorithm are compared, and cases with no equivalent implementation are reported as
``n/a`` rather than omitted or faked.

The full benchmark suite lives in the `benchmarks/ <https://github.com/paypal/gators/tree/master/benchmarks>`_
directory of the repository and can be reproduced on your own machine with:

.. code-block:: bash

    pip install -e ".[benchmarks]"
    python benchmarks/run_benchmarks.py

Methodology
-----------

* **Data**: synthetic DataFrame with 8 numeric columns (10% nulls) and 4 categorical columns (cardinality 20),
  generated once per row count and materialized natively for each library — a Polars ``DataFrame`` for
  Gators, a pandas ``DataFrame`` for scikit-learn / feature-engine. No conversion cost is included in either
  timing.
* **Timing**: for each case, 1 untimed warm-up run followed by 3 timed runs of ``fit(X)`` + ``transform(X)``
  on a fresh estimator instance; the **minimum** of the 3 timed runs is reported.
* **Fairness**: only algorithmically equivalent transformer pairs are compared (e.g. Gators' frequency-based
  ``OrdinalEncoder`` vs ``feature_engine.encoding.OrdinalEncoder(encoding_method="arbitrary")``, not a
  supervised variant).
* **Threading**: Gators/Polars uses all available CPU cores by default; scikit-learn and feature-engine run
  with their default (mostly single-threaded) settings. This mirrors realistic out-of-the-box usage of each
  library rather than a controlled thread-for-thread comparison.

Environment
-----------

* Hardware: Apple M4, 10 cores
* OS: macOS 26.7.3 (arm64)
* Python: 3.14.7
* ``gators`` 2.0.0, ``polars`` 2.1.0, ``scikit-learn`` 1.9.1, ``feature-engine`` 1.9.4, ``pandas`` 3.1.1

Results
-------

50,000 rows
~~~~~~~~~~~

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
     - 0.001
     - 0.002
     - 0.001
     - 4.1x
     - 2.5x
   * - StandardScaler
     - 0.001
     - 0.001
     - n/a
     - 1.9x
     - n/a
   * - QuantileClipper
     - 0.001
     - n/a
     - 0.006
     - n/a
     - 4.4x
   * - EqualSizeDiscretizer (5 bins)
     - 0.002
     - 0.009
     - 0.018
     - 4.2x
     - 8.0x
   * - OneHotEncoder
     - 0.004
     - 0.022
     - 0.033
     - 5.2x
     - 8.0x
   * - OrdinalEncoder
     - 0.002
     - 0.021
     - 0.034
     - 9.4x
     - 15.4x
   * - TargetEncoder
     - 0.002
     - 0.037
     - 0.026
     - 16.0x
     - 11.3x
   * - WOEEncoder
     - 0.003
     - n/a
     - 0.029
     - n/a
     - 9.8x

500,000 rows
~~~~~~~~~~~~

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

Caveats
-------

* These are micro-benchmarks on synthetic data with fixed cardinality/null ratio; real datasets will shift
  absolute numbers (relative ordering tends to be more stable).
* Numbers are single-machine, single-run-session measurements, not averaged over multiple processes/machines
  — treat as directional, not a formal statistical benchmark.
* ``n/a`` means "no comparable implementation exists", not "0x" or "untested".

---

ONNX Serving Benchmark
=======================

A separate script measures native Polars ``transform()`` versus an exported ONNX Runtime session —
the question the fit/transform benchmark above does not answer, namely whether the ONNX export path
is actually worth using at inference time, not just numerically correct.

Methodology
-----------

* **Pipelines**: six fitted ``gators.pipeline.Pipeline`` instances restricted to ONNX-exportable
  transformers, fit on 50,000 rows and evaluated on an independently sampled 100,000-row "serving" set:

  * ``impute_scale``: ``NumericImputer`` → ``StandardScaler``
  * ``impute_clip_discretize``: ``NumericImputer`` → ``QuantileClipper`` → ``EqualSizeDiscretizer``
  * ``impute_encode_scale``: ``NumericImputer`` → ``OneHotEncoder`` → ``StandardScaler``
  * ``impute_quantile``: ``NumericImputer`` → ``QuantileTransformer``
  * ``text_flags``: ``StringImputer`` → ``Lower`` → ``Startswith`` → ``Endswith`` → ``Contains``
  * ``text_tfidf``: ``StringImputer`` → ``TfidfFeatures`` (20 terms per column)

* **Text data**: two text columns with 10% nulls. ``text_flags`` and ``text_tfidf`` draw every value from
  the same 1,000 descriptions; the ``_distinct`` runs of the same pipelines append a reference number,
  so nearly every value is unique.

* **Batch-size sweep**: each pipeline is timed at batch sizes 1 / 10 / 100 / 1,000 / 10,000 / 100,000 —
  batch size 1 is the realistic "one prediction request" serving scenario; larger batches represent
  bulk scoring/offline transform.
* **Correctness first**: for every pipeline, ONNX Runtime output is checked against native Polars
  output (``atol=1e-4``) before any timing is trusted.
* **Timing**: best-of-5 wall-clock time after 2 warm-up calls, one call per batch size.
* **Memory**: ``resource.getrusage().ru_maxrss`` delta around each call — a process-wide, monotonically
  non-decreasing high-water mark, not a precise per-call allocation count. A delta of 0 means "did not
  set a new peak", not "used no memory"; treat these numbers as directional only.
* **ONNX Runtime configuration**: ``CPUExecutionProvider``, default graph optimizations
  (``ORT_ENABLE_ALL``), ``intra_op_num_threads=0`` (let ORT choose; the internal session
  ``run_session`` uses is then capped at 3 threads so it does not contend with Polars' thread pool),
  ``inter_op_num_threads=1`` — the defaults ``create_session`` ships with, tuned for single-request
  latency rather than bulk throughput.

Reproducing
-----------

.. code-block:: bash

    pip install -e ".[onnx,benchmarks]"
    python benchmarks/run_onnx_benchmarks.py

Writes ``benchmarks/results/onnx_results.csv`` and ``benchmarks/results/onnx_summary.md``.

Environment
-----------

* Hardware/OS/Python: macOS 26.7.3, arm64, Python 3.14.7
* ``gators`` 2.0.0, ``polars`` 2.1.0, ``onnx`` 1.18.0, ``onnxruntime`` 1.32.0
* Fit rows: 50,000. Serving rows sampled independently (seed=1) up to 100,000; each batch size is the
  first N rows of that serving set.

Results
-------

impute_scale
~~~~~~~~~~~~

Serialized ONNX graph size: 6,135 bytes.

.. list-table::
   :header-rows: 1
   :widths: 12 14 14 14 16 16 12 12

   * - Batch size
     - gators (s)
     - onnx (s)
     - onnx vs gators
     - gators (rows/s)
     - onnx (rows/s)
     - gators Δpeak-RSS (MB)
     - onnx Δpeak-RSS (MB)
   * - 1
     - 0.000341
     - 0.000187
     - 1.83x
     - 2,930
     - 5,358
     - 0.3
     - 0.0
   * - 10
     - 0.000321
     - 0.000181
     - 1.78x
     - 31,169
     - 55,338
     - 0.1
     - 0.0
   * - 100
     - 0.000324
     - 0.000176
     - 1.84x
     - 308,960
     - 569,395
     - 0.1
     - 0.0
   * - 1,000
     - 0.000310
     - 0.000176
     - 1.76x
     - 3,229,713
     - 5,693,950
     - 0.2
     - 0.0
   * - 10,000
     - 0.000336
     - 0.000217
     - 1.55x
     - 29,725,014
     - 46,171,677
     - 2.3
     - 0.0
   * - 100,000
     - 0.000681
     - 0.000534
     - 1.27x
     - 146,941,703
     - 187,178,290
     - 25.5
     - 0.0

impute_clip_discretize
~~~~~~~~~~~~~~~~~~~~~~

Serialized ONNX graph size: 20,130 bytes.

.. list-table::
   :header-rows: 1
   :widths: 12 14 14 14 16 16 12 12

   * - Batch size
     - gators (s)
     - onnx (s)
     - onnx vs gators
     - gators (rows/s)
     - onnx (rows/s)
     - gators Δpeak-RSS (MB)
     - onnx Δpeak-RSS (MB)
   * - 1
     - 0.000925
     - 0.000267
     - 3.47x
     - 1,081
     - 3,748
     - 0.1
     - 0.0
   * - 10
     - 0.000877
     - 0.000224
     - 3.92x
     - 11,403
     - 44,685
     - 0.0
     - 0.0
   * - 100
     - 0.000858
     - 0.000242
     - 3.54x
     - 116,601
     - 412,443
     - 0.0
     - 0.0
   * - 1,000
     - 0.000898
     - 0.000246
     - 3.64x
     - 1,113,999
     - 4,058,162
     - 0.1
     - 0.1
   * - 10,000
     - 0.001118
     - 0.000426
     - 2.63x
     - 8,945,216
     - 23,490,226
     - 0.2
     - 0.0
   * - 100,000
     - 0.001677
     - 0.001350
     - 1.24x
     - 59,645,123
     - 74,078,628
     - 14.5
     - 1.7

impute_encode_scale
~~~~~~~~~~~~~~~~~~~

Serialized ONNX graph size: 37,537 bytes.

.. list-table::
   :header-rows: 1
   :widths: 12 14 14 14 16 16 12 12

   * - Batch size
     - gators (s)
     - onnx (s)
     - onnx vs gators
     - gators (rows/s)
     - onnx (rows/s)
     - gators Δpeak-RSS (MB)
     - onnx Δpeak-RSS (MB)
   * - 1
     - 0.001168
     - 0.000478
     - 2.44x
     - 856
     - 2,093
     - 0.0
     - 0.0
   * - 10
     - 0.001119
     - 0.000478
     - 2.34x
     - 8,939
     - 20,937
     - 0.0
     - 0.0
   * - 100
     - 0.001148
     - 0.000461
     - 2.49x
     - 87,114
     - 217,077
     - 0.0
     - 0.0
   * - 1,000
     - 0.001147
     - 0.000502
     - 2.28x
     - 872,094
     - 1,991,536
     - 0.0
     - 0.0
   * - 10,000
     - 0.001338
     - 0.000747
     - 1.79x
     - 7,471,747
     - 13,385,376
     - 0.0
     - 0.0
   * - 100,000
     - 0.004083
     - 0.003493
     - 1.17x
     - 24,490,044
     - 28,625,268
     - 115.6
     - 23.0

impute_quantile
~~~~~~~~~~~~~~~

Serialized ONNX graph size: 1,306,042 bytes.

.. list-table::
   :header-rows: 1
   :widths: 12 14 14 14 16 16 12 12

   * - Batch size
     - gators (s)
     - onnx (s)
     - onnx vs gators
     - gators (rows/s)
     - onnx (rows/s)
     - gators Δpeak-RSS (MB)
     - onnx Δpeak-RSS (MB)
   * - 1
     - 0.001010
     - 0.000229
     - 4.41x
     - 991
     - 4,368
     - 0.2
     - 0.0
   * - 10
     - 0.000963
     - 0.000251
     - 3.83x
     - 10,385
     - 39,795
     - 0.0
     - 0.0
   * - 100
     - 0.001031
     - 0.000298
     - 3.46x
     - 97,005
     - 335,430
     - 0.0
     - 0.0
   * - 1,000
     - 0.001393
     - 0.000525
     - 2.65x
     - 717,682
     - 1,904,156
     - 0.0
     - 0.0
   * - 10,000
     - 0.001847
     - 0.003064
     - 0.60x
     - 5,414,795
     - 3,263,219
     - 0.0
     - 0.0
   * - 100,000
     - 0.009054
     - 0.018204
     - 0.50x
     - 11,044,333
     - 5,493,147
     - 17.0
     - 0.0

text_flags
~~~~~~~~~~

Serialized ONNX graph size: 8,451 bytes.

.. list-table::
   :header-rows: 1
   :widths: 12 14 14 14 16 16 12 12

   * - Batch size
     - gators (s)
     - onnx (s)
     - onnx vs gators
     - gators (rows/s)
     - onnx (rows/s)
     - gators Δpeak-RSS (MB)
     - onnx Δpeak-RSS (MB)
   * - 1
     - 0.000443
     - 0.000192
     - 2.31x
     - 2,257
     - 5,211
     - 0.0
     - 0.0
   * - 10
     - 0.000454
     - 0.000196
     - 2.32x
     - 22,028
     - 51,107
     - 0.0
     - 0.0
   * - 100
     - 0.000446
     - 0.000362
     - 1.23x
     - 224,257
     - 276,466
     - 0.0
     - 0.0
   * - 1,000
     - 0.000537
     - 0.001500
     - 0.36x
     - 1,862,055
     - 666,833
     - 0.0
     - 0.0
   * - 10,000
     - 0.001117
     - 0.001355
     - 0.82x
     - 8,955,221
     - 7,379,622
     - 0.0
     - 0.0
   * - 100,000
     - 0.006826
     - 0.005077
     - 1.34x
     - 14,649,600
     - 19,698,611
     - 0.0
     - 0.0

text_tfidf
~~~~~~~~~~

Serialized ONNX graph size: 18,408 bytes.

.. list-table::
   :header-rows: 1
   :widths: 12 14 14 14 16 16 12 12

   * - Batch size
     - gators (s)
     - onnx (s)
     - onnx vs gators
     - gators (rows/s)
     - onnx (rows/s)
     - gators Δpeak-RSS (MB)
     - onnx Δpeak-RSS (MB)
   * - 1
     - 0.002089
     - 0.000281
     - 7.43x
     - 479
     - 3,557
     - 0.0
     - 0.0
   * - 10
     - 0.002570
     - 0.000326
     - 7.88x
     - 3,891
     - 30,655
     - 0.2
     - 0.0
   * - 100
     - 0.002510
     - 0.000462
     - 5.43x
     - 39,845
     - 216,528
     - 0.2
     - 0.0
   * - 1,000
     - 0.002771
     - 0.001344
     - 2.06x
     - 360,826
     - 743,771
     - 0.9
     - 0.0
   * - 10,000
     - 0.004607
     - 0.001468
     - 3.14x
     - 2,170,669
     - 6,812,569
     - 2.5
     - 0.0
   * - 100,000
     - 0.020984
     - 0.005318
     - 3.95x
     - 4,765,592
     - 18,805,536
     - 85.1
     - 0.3

text_flags_distinct
~~~~~~~~~~~~~~~~~~~

Serialized ONNX graph size: 8,451 bytes.

.. list-table::
   :header-rows: 1
   :widths: 12 14 14 14 16 16 12 12

   * - Batch size
     - gators (s)
     - onnx (s)
     - onnx vs gators
     - gators (rows/s)
     - onnx (rows/s)
     - gators Δpeak-RSS (MB)
     - onnx Δpeak-RSS (MB)
   * - 1
     - 0.000383
     - 0.000168
     - 2.27x
     - 2,611
     - 5,938
     - 0.0
     - 0.0
   * - 10
     - 0.000486
     - 0.000226
     - 2.15x
     - 20,571
     - 44,330
     - 0.0
     - 0.0
   * - 100
     - 0.000454
     - 0.000364
     - 1.25x
     - 220,305
     - 274,882
     - 0.0
     - 0.0
   * - 1,000
     - 0.000566
     - 0.001644
     - 0.34x
     - 1,767,306
     - 608,196
     - 0.0
     - 0.0
   * - 10,000
     - 0.001251
     - 0.014018
     - 0.09x
     - 7,990,941
     - 713,377
     - 0.0
     - 0.0
   * - 100,000
     - 0.007206
     - 0.144330
     - 0.05x
     - 13,877,887
     - 692,856
     - 0.0
     - 81.9

text_tfidf_distinct
~~~~~~~~~~~~~~~~~~~

Serialized ONNX graph size: 18,408 bytes.

.. list-table::
   :header-rows: 1
   :widths: 12 14 14 14 16 16 12 12

   * - Batch size
     - gators (s)
     - onnx (s)
     - onnx vs gators
     - gators (rows/s)
     - onnx (rows/s)
     - gators Δpeak-RSS (MB)
     - onnx Δpeak-RSS (MB)
   * - 1
     - 0.002059
     - 0.000274
     - 7.53x
     - 486
     - 3,655
     - 0.0
     - 0.0
   * - 10
     - 0.002561
     - 0.000354
     - 7.24x
     - 3,904
     - 28,282
     - 0.0
     - 0.0
   * - 100
     - 0.002459
     - 0.000480
     - 5.12x
     - 40,664
     - 208,207
     - 0.0
     - 0.0
   * - 1,000
     - 0.002764
     - 0.001384
     - 2.00x
     - 361,805
     - 722,587
     - 0.0
     - 0.0
   * - 10,000
     - 0.004758
     - 0.010410
     - 0.46x
     - 2,101,521
     - 960,580
     - 0.0
     - 0.0
   * - 100,000
     - 0.022053
     - 0.092559
     - 0.24x
     - 4,534,487
     - 1,080,395
     - 0.0
     - 0.0

Headline result
---------------

ONNX Runtime (through ``run_session``) is **faster than native Polars up to 100 rows** in every pipeline,
by 1.2x to 7.9x. On larger batches it depends on the pipeline:

* **Impute with scale, clip and discretize, or one-hot encode**: ONNX stays ahead at 10,000 rows
  (1.5x to 2.6x). At 100,000 rows the ratios are 1.27x (``impute_scale``),
  1.24x (``impute_clip_discretize``) and 1.17x (``impute_encode_scale``).
* **Quantile transform**: ONNX is ahead up to 1,000 rows (2.65x) and slower beyond
  (0.50x at 100,000 rows).
* **Repeated texts**: ``text_tfidf`` is faster at every batch size (3.95x at 100,000 rows).
  ``text_flags`` drops to 0.36x at 1,000 rows, where most values in the batch are still distinct, and
  recovers to 1.34x at 100,000.
* **Mostly unique texts**: Polars is far faster on large batches. ONNX reaches only
  0.05x (``text_flags``) and 0.24x (``text_tfidf``) at 100,000 rows.

``run_session`` computes text features once per distinct value and looks the results up for each row, so
its speed on text depends on how often values repeat. **The ONNX path suits online serving; for batch
scoring, prefer Polars when texts rarely repeat.**

Peak RSS is a high-water mark for the whole run, so a pipeline shows a delta only when it exceeds every
pipeline before it, and the zeros of the later pipelines say little. In the first three pipelines, at
100,000 rows, ONNX Runtime added less than native gators: 0.0 MB against 25.5 MB on ``impute_scale``, 1.7 MB against 14.5 MB on ``impute_clip_discretize``, 23.0 MB against 115.6 MB on ``impute_encode_scale``.

ONNX caveats
------------

* Does not measure concurrent/sustained-load throughput (many simultaneous requests) — only
  single-threaded, single-request-at-a-time latency.
* The repeated-text timings are for calls after the first. ``run_session`` keeps the distinct values it
  has met, and the first call on new texts takes longer: about 2 ms more at 10,000 rows and 3–5 ms more at
  100,000.
* Does not cover non-CPU execution providers, other thread configurations, or ``float32`` graphs (this
  benchmark uses ``pipeline_to_onnx``'s ``float64`` default).
* Does not cover the ``feature_generation_str`` transformers whose graphs need ``onnxruntime-extensions``,
  such as ``Length`` or ``NGram`` — see the ONNX Export section of the root README. They are slower than
  Polars on large batches of distinct texts.

AutoML benchmark
================

``benchmarks/run_automl_benchmarks.py`` compares ``AutoGBT`` with FLAML, AutoGluon and three baselines,
following the protocol of the `AutoML Benchmark <https://github.com/openml/automlbenchmark>`_: 12 OpenML
datasets, the same 3 folds for every framework, 30 seconds and 10 threads per fit. The normalized score is
0 for the constant predictor and 1 for the best framework on a dataset.

Apple M4 (10 cores, 24 GB), macOS 26.7.3, Python 3.12.10; gators 2.0.0, xgboost 2.1.4,
lightgbm 4.7.0, autogluon.tabular 1.6.4, flaml 2.8.0, scikit-learn 1.9.1.

.. list-table::
   :header-rows: 1
   :widths: 30 12 14 10 10 12 12

   * - Framework
     - Mean rank
     - Normalized score
     - Best on
     - Failed runs
     - Median fit (s)
     - Median predict (s)
   * - gators AutoGBT
     - 1.92
     - 0.989
     - 4
     - 0
     - 29.9
     - 0.008
   * - AutoGluon (best_quality)
     - 2.08
     - 0.990
     - 4
     - 0
     - 31.6
     - 0.459
   * - AutoGluon (medium_quality)
     - 2.67
     - 0.972
     - 2
     - 0
     - 30.2
     - 0.042
   * - FLAML
     - 4.33
     - -0.010
     - 0
     - 0
     - 31.2
     - 0.008
   * - XGBoost (default settings)
     - 4.92
     - 0.894
     - 1
     - 0
     - 0.2
     - 0.003
   * - Random forest (500 trees)
     - 5.17
     - 0.901
     - 1
     - 0
     - 0.7
     - 0.044
   * - Constant predictor
     - 6.92
     - 0.000
     - 0
     - 0
     - 0.0
     - 0.000

``AutoGBT`` has the best mean rank (1.92), just ahead of AutoGluon ``best_quality`` (2.08), and nearly
the same normalized score (0.989 and 0.990). It beats FLAML on all 12 datasets, and default XGBoost
and the random forest on 11. It is best on ``car``, ``jungle_chess``, ``okcupid-stem`` and ``abalone``. It
predicts faster than AutoGluon (median 0.008 s, against 0.042 s and 0.459 s).

AutoML scores by dataset
------------------------

.. list-table::
   :header-rows: 1
   :widths: 22 8 9 10 10 10 10 10 10 10

   * - Dataset
     - Rows
     - Metric
     - Constant predictor
     - Random forest (500 trees)
     - XGBoost (default settings)
     - gators AutoGBT
     - FLAML
     - AutoGluon (medium_quality)
     - AutoGluon (best_quality)
   * - credit-g
     - 1,000
     - auc
     - 0.5
     - **0.8051**
     - 0.769
     - 0.804
     - 0.7852
     - 0.7844
     - 0.7981
   * - churn
     - 5,000
     - auc
     - 0.5
     - 0.9011
     - **0.91**
     - 0.9098
     - 0.9085
     - 0.9053
     - 0.9091
   * - Amazon_employee_access
     - 32,769
     - auc
     - 0.5
     - 0.8425
     - 0.8477
     - 0.8808
     - 0.8801
     - 0.8813
     - **0.8841**
   * - adult
     - 48,842
     - auc
     - 0.5
     - 0.9141
     - 0.9302
     - 0.934
     - 0.9319
     - 0.9339
     - **0.9345**
   * - eucalyptus
     - 736
     - logloss
     - 1.564
     - 0.7804
     - 0.9883
     - 0.766
     - 0.7776
     - 0.7389
     - **0.6744**
   * - car
     - 1,728
     - logloss
     - 0.8324
     - 0.1402
     - 0.02271
     - **0.008096**
     - 9.603
     - 0.01728
     - 0.01056
   * - jungle_chess_2pcs_raw_endgame_complete
     - 44,819
     - logloss
     - 0.9349
     - 0.4407
     - 0.2464
     - **0.1392**
     - 0.2268
     - 0.2249
     - 0.1633
   * - okcupid-stem
     - 50,789
     - logloss
     - 0.7789
     - 0.594
     - 0.6076
     - **0.556**
     - 0.5657
     - 0.559
     - 0.5606
   * - Moneyball
     - 1,232
     - rmse
     - 88.56
     - 23.83
     - 28.61
     - 21.36
     - 22.02
     - 21.22
     - **20.91**
   * - house_prices_nominal
     - 1,460
     - rmse
     - 82,396
     - 31,044
     - 30,704
     - 28,269
     - 30,998
     - **28,039**
     - 29,020
   * - abalone
     - 4,177
     - rmse
     - 3.247
     - 2.181
     - 2.259
     - **2.096**
     - 2.147
     - 2.142
     - 2.127
   * - diamonds
     - 53,940
     - rmse
     - 3,990
     - 541.9
     - 541.7
     - 523.6
     - 540.4
     - **518.9**
     - 523.8

Mean over the folds. AUC: higher is better. Log loss and RMSE: lower is better.

AutoML on unseen datasets
-------------------------

The same comparison on 12 datasets that were not used to develop ``AutoGBT``, with one fold each:

.. list-table::
   :header-rows: 1
   :widths: 30 12 14 10 10 12 12

   * - Framework
     - Mean rank
     - Normalized score
     - Best on
     - Failed runs
     - Median fit (s)
     - Median predict (s)
   * - gators AutoGBT
     - 2.17
     - 0.953
     - 4
     - 0
     - 30.1
     - 0.009
   * - AutoGluon (best_quality)
     - 2.25
     - 0.946
     - 4
     - 0
     - 31.9
     - 0.402
   * - AutoGluon (medium_quality)
     - 2.50
     - 0.955
     - 3
     - 0
     - 30.2
     - 0.055
   * - FLAML
     - 4.00
     - 0.916
     - 0
     - 0
     - 30.8
     - 0.008
   * - Random forest (500 trees)
     - 4.83
     - 0.873
     - 1
     - 0
     - 0.9
     - 0.042
   * - XGBoost (default settings)
     - 5.25
     - 0.817
     - 0
     - 0
     - 0.3
     - 0.003
   * - Constant predictor
     - 7.00
     - 0.000
     - 0
     - 0
     - 0.0
     - 0.000

``AutoGBT`` again has the best mean rank, but its normalized score is between those of the two
AutoGluon presets. It beats AutoGluon ``best_quality`` on 5 datasets and ``medium_quality`` on 7. Its
weakest result is ``socmob`` (RMSE 31.6, against 23.15 for the random forest). The scores of each
dataset are in ``benchmarks/results/automl/automl_summary.md``.

AutoML with short budgets
-------------------------

Mean gap of ``AutoGBT`` to the best framework of the frozen reference, which had 30 seconds. 0 is that
framework and 1 the constant predictor. "Before" is the ``AutoGBT`` of the reference code:

.. list-table::
   :header-rows: 1
   :widths: 30 12 14 10 10 12 12

   * - Datasets
     - Folds
     - Budget
     - Gap, before
     - Gap, now
     - Longest fit, before
     - Longest fit, now
   * - Development
     - 3
     - 1.5 s
     - 0.032
     - 0.036
     - 5.8 s
     - 1.8 s
   * - Development
     - 3
     - 5 s
     - 0.027
     - 0.025
     - 7.0 s
     - 5.7 s
   * - Development
     - 3
     - 30 s
     - 0.010
     - 0.013
     - 36.3 s
     - 35.3 s
   * - Unseen
     - 1
     - 1.5 s
     - 0.058
     - 0.093
     - 52.4 s
     - 1.8 s
   * - Unseen
     - 1
     - 5 s
     - 0.056
     - 0.065
     - 54.2 s
     - 5.6 s
   * - Unseen
     - 1
     - 30 s
     - 0.047
     - 0.050
     - 50.7 s
     - 34.9 s

The budget now covers the whole fit, so fits stay close to it. At 30 seconds the scores are slightly
behind the earlier version. On the unseen datasets they are clearly behind at 1.5 seconds and
somewhat at 5 seconds, where the earlier version often ran over the budget.

AutoML caveats
--------------

* **Short budget.** 30 seconds is far below the 1 and 4 hours of AMLB. AutoGluon ``best_quality`` in
  particular is built for longer runs, so expect other gaps at larger budgets.
* **Small gaps are noise.** With 3 folds, only consistent differences mean much. Against FLAML,
  ``AutoGBT`` is better on 31 of the 36 folds, against AutoGluon ``medium_quality`` on 23 and against
  ``best_quality`` on 20. The unseen datasets have a single fold.
* **FLAML on ``car``.** In 2 of 3 folds FLAML selects a LightGBM model with a learning rate of 1.0,
  which diverges when it is refitted on all rows (log loss 16.4 and 12.4). Plain LightGBM with the
  same parameters diverges too. The scores are kept, and they alone pull the normalized score of
  FLAML down to -0.010. Without ``car`` it is 0.957, against 0.988 for ``AutoGBT``, which still has
  the best mean rank (2.00).
* **Overruns.** The budget of ``AutoGBT`` includes the final refit, whose time is estimated. Its
  slowest 30-second fit took 35 seconds, against 34 for AutoGluon and 43 for FLAML.
* **Datasets used in development.** ``AutoGBT`` was improved after earlier runs of this benchmark: a
  better search, then LightGBM, then pair features, then the whole-fit budget. The changes were
  checked on the same 12 datasets, some of them on the folds used here, so its scores there may be
  optimistic. The unseen datasets are the fairer comparison, though not a perfectly
  clean one: their results led to one change, removing a step that tested settings on one fold. The rule that keeps or drops the pair features was also checked on 8 other
  AMLB datasets. The other frameworks were not rerun.
* **Not the official AMLB results.** The folds are not the official OpenML splits, and 12 datasets
  are a small part of the suites.
* **One final model.** ``AutoGBT`` runs with its default of a single XGBoost or LightGBM model, while
  AutoGluon combines several model families. ``ensemble_size=5`` blends several models: at 30 seconds
  its gap was 0.048 against 0.050 on the unseen datasets, and its predictions took longer.

AutoML prediction time: Python vs ONNX
--------------------------------------

``run_automl_onnx_benchmarks.py`` times the predictions of a fitted ``AutoGBT``, preprocessing included,
in Python (Polars, then XGBoost or LightGBM) and as the single ONNX graph of ``AutoGBT.to_onnx()``.

* **Models**: one fit per dataset above, on the first fold with 30 seconds.
* **Correctness first**: both versions predict all test rows of the fold before anything is timed,
  and a dataset fails if they differ by more than 1e-4 (absolute for probabilities, relative for
  regressions). The largest difference was 8.3e-06.
* **Timing**: median of at least 5 calls after 2 warm-up calls, from a Polars frame of raw columns to
  NumPy predictions or, for ONNX, to the output frame of ``run_session``. Batches are drawn
  from the test rows with replacement.

.. list-table::
   :header-rows: 1

   * - Rows per call
     - Python (ms), 1 thread
     - ONNX (ms), 1 thread
     - ONNX speedup\*, 1 thread
     - ONNX faster on, 1 thread
     - ONNX speedup\*, 10 threads
     - ONNX faster on, 10 threads
   * - 1
     - 1.89
     - 0.35
     - 4.24x
     - 12 of 12
     - 2.63x
     - 11 of 12
   * - 10
     - 2.03
     - 0.45
     - 3.65x
     - 12 of 12
     - 4.37x
     - 12 of 12
   * - 100
     - 2.74
     - 1.69
     - 1.70x
     - 10 of 12
     - 1.56x
     - 7 of 12
   * - 1,000
     - 7.81
     - 9.87
     - 0.87x
     - 6 of 12
     - 0.94x
     - 4 of 12
   * - 10,000
     - 45.1
     - 89.2
     - 0.66x
     - 5 of 12
     - 0.61x
     - 3 of 12
   * - 100,000
     - 415
     - 896
     - 0.59x
     - 4 of 12
     - 0.50x
     - 3 of 12

\*Geometric mean over the datasets of Python time / ONNX time. The times are medians over the datasets.

**ONNX suits online serving, Python batch scoring.** For single rows most of the Python time is
preprocessing, which ONNX makes much cheaper. On large batches the trees dominate, and XGBoost and
LightGBM usually evaluate them faster than ONNX Runtime. ``jungle_chess`` and ``abalone``, both LightGBM
models, are the exceptions: there ONNX is faster at every size,
on one and on ten threads. For single rows, open the session
with one thread, as ten threads were slower on every dataset.

* The models were fitted before the whole-fit budget and the early pair decision were added, and
  were not timed again.
* One model per dataset was timed. The model type, its number of trees and its features differ
  between the datasets, so this does not compare XGBoost with LightGBM.
* ``jungle_chess`` was fitted and timed again after the run, because the computer went to sleep during
  its first timing. The computer ran on battery power.

See ``benchmarks/results/automl/automl_onnx_summary.md`` for each dataset.

.. code-block:: bash

    pip install -e ".[automl,onnx,benchmarks]"
    python benchmarks/run_automl_onnx_benchmarks.py       # about 15 minutes

