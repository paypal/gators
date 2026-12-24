Benchmarking
============

Gators transformers are timed head-to-head against their closest `scikit-learn <https://scikit-learn.org/>`_
and `feature-engine <https://feature-engine.trainindata.com/>`_ equivalents. Only transformer pairs that
implement the same algorithm are compared, and cases with no equivalent implementation are reported as
``n/a`` rather than omitted or faked.

The full benchmark suite lives in the `benchmarks/ <https://github.com/paypal/gators/tree/main/benchmarks>`_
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
* ``gators`` 1.4.0, ``polars`` 2.1.0, ``scikit-learn`` 1.9.1, ``feature-engine`` 1.9.4, ``pandas`` 3.1.1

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
* ``gators`` 1.4.0, ``polars`` 2.1.0, ``onnx`` 1.18.0, ``onnxruntime`` 1.32.0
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
     - 0.000332
     - 0.000194
     - 1.71x
     - 3,016
     - 5,154
     - 0.4
     - 0.1
   * - 10
     - 0.000323
     - 0.000189
     - 1.71x
     - 30,952
     - 52,805
     - 0.1
     - 0.0
   * - 100
     - 0.000321
     - 0.000165
     - 1.94x
     - 311,809
     - 604,230
     - 0.1
     - 0.0
   * - 1,000
     - 0.000309
     - 0.000180
     - 1.72x
     - 3,239,296
     - 5,563,282
     - 0.1
     - 0.0
   * - 10,000
     - 0.000334
     - 0.000206
     - 1.63x
     - 29,917,725
     - 48,622,290
     - 2.6
     - 0.0
   * - 100,000
     - 0.000686
     - 0.000547
     - 1.25x
     - 145,790,238
     - 182,676,424
     - 24.5
     - 0.0

impute_clip_discretize
~~~~~~~~~~~~~~~~~~~~~~

Serialized ONNX graph size: 12,377 bytes.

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
     - 0.000958
     - 0.000291
     - 3.29x
     - 1,044
     - 3,432
     - 0.2
     - 0.0
   * - 10
     - 0.000859
     - 0.000287
     - 3.00x
     - 11,638
     - 34,869
     - 0.0
     - 0.0
   * - 100
     - 0.000876
     - 0.000291
     - 3.00x
     - 114,177
     - 343,101
     - 0.1
     - 0.0
   * - 1,000
     - 0.000905
     - 0.000344
     - 2.63x
     - 1,105,024
     - 2,909,794
     - 0.0
     - 0.0
   * - 10,000
     - 0.001208
     - 0.000563
     - 2.15x
     - 8,275,296
     - 17,776,450
     - 0.0
     - 0.0
   * - 100,000
     - 0.001715
     - 0.002391
     - 0.72x
     - 58,326,042
     - 41,824,240
     - 14.2
     - 4.8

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
     - 0.001157
     - 0.000470
     - 2.46x
     - 864
     - 2,127
     - 0.0
     - 0.0
   * - 10
     - 0.001181
     - 0.000452
     - 2.61x
     - 8,464
     - 22,099
     - 0.0
     - 0.0
   * - 100
     - 0.001031
     - 0.000445
     - 2.32x
     - 96,997
     - 224,951
     - 0.0
     - 0.0
   * - 1,000
     - 0.001095
     - 0.000485
     - 2.26x
     - 913,068
     - 2,063,272
     - 0.0
     - 0.0
   * - 10,000
     - 0.001374
     - 0.000781
     - 1.76x
     - 7,277,136
     - 12,797,264
     - 0.0
     - 0.0
   * - 100,000
     - 0.004069
     - 0.003451
     - 1.18x
     - 24,574,299
     - 28,979,207
     - 117.0
     - 22.9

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
     - 0.001004
     - 0.000243
     - 4.13x
     - 996
     - 4,112
     - 0.2
     - 0.0
   * - 10
     - 0.000906
     - 0.000231
     - 3.92x
     - 11,038
     - 43,298
     - 0.0
     - 0.0
   * - 100
     - 0.001079
     - 0.000290
     - 3.71x
     - 92,718
     - 344,332
     - 0.0
     - 0.0
   * - 1,000
     - 0.001568
     - 0.000538
     - 2.91x
     - 637,873
     - 1,858,159
     - 0.0
     - 0.0
   * - 10,000
     - 0.001951
     - 0.003064
     - 0.64x
     - 5,125,466
     - 3,263,663
     - 0.0
     - 0.0
   * - 100,000
     - 0.009193
     - 0.018336
     - 0.50x
     - 10,878,434
     - 5,453,703
     - 5.7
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
     - 0.000386
     - 0.000187
     - 2.07x
     - 2,594
     - 5,357
     - 0.0
     - 0.0
   * - 10
     - 0.000453
     - 0.000220
     - 2.06x
     - 22,065
     - 45,489
     - 0.0
     - 0.0
   * - 100
     - 0.000470
     - 0.000397
     - 1.18x
     - 212,879
     - 252,074
     - 0.0
     - 0.0
   * - 1,000
     - 0.000528
     - 0.001512
     - 0.35x
     - 1,893,043
     - 661,321
     - 0.0
     - 0.0
   * - 10,000
     - 0.001184
     - 0.001334
     - 0.89x
     - 8,447,137
     - 7,493,909
     - 0.0
     - 0.0
   * - 100,000
     - 0.006818
     - 0.005213
     - 1.31x
     - 14,666,339
     - 19,181,278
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
     - 0.002109
     - 0.000288
     - 7.32x
     - 474
     - 3,470
     - 0.0
     - 0.0
   * - 10
     - 0.002611
     - 0.000334
     - 7.82x
     - 3,830
     - 29,955
     - 0.0
     - 0.0
   * - 100
     - 0.002512
     - 0.000457
     - 5.50x
     - 39,808
     - 218,799
     - 0.0
     - 0.0
   * - 1,000
     - 0.002741
     - 0.001359
     - 2.02x
     - 364,775
     - 735,587
     - 0.0
     - 0.0
   * - 10,000
     - 0.004642
     - 0.001455
     - 3.19x
     - 2,154,457
     - 6,873,046
     - 0.0
     - 0.0
   * - 100,000
     - 0.021098
     - 0.005379
     - 3.92x
     - 4,739,833
     - 18,589,520
     - 83.6
     - 1.1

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
     - 0.000448
     - 0.000187
     - 2.40x
     - 2,234
     - 5,358
     - 0.0
     - 0.0
   * - 10
     - 0.000468
     - 0.000224
     - 2.09x
     - 21,377
     - 44,634
     - 0.0
     - 0.0
   * - 100
     - 0.000466
     - 0.000372
     - 1.25x
     - 214,688
     - 269,028
     - 0.0
     - 0.0
   * - 1,000
     - 0.000563
     - 0.001661
     - 0.34x
     - 1,775,278
     - 602,108
     - 0.0
     - 0.0
   * - 10,000
     - 0.001212
     - 0.014231
     - 0.09x
     - 8,252,807
     - 702,704
     - 0.0
     - 0.0
   * - 100,000
     - 0.007077
     - 0.146203
     - 0.05x
     - 14,130,780
     - 683,982
     - 0.0
     - 83.7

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
     - 0.002065
     - 0.000252
     - 8.19x
     - 484
     - 3,967
     - 0.0
     - 0.0
   * - 10
     - 0.002560
     - 0.000332
     - 7.72x
     - 3,906
     - 30,151
     - 0.0
     - 0.0
   * - 100
     - 0.002432
     - 0.000485
     - 5.02x
     - 41,120
     - 206,292
     - 0.0
     - 0.0
   * - 1,000
     - 0.002741
     - 0.001404
     - 1.95x
     - 364,808
     - 712,187
     - 0.0
     - 0.0
   * - 10,000
     - 0.004715
     - 0.010350
     - 0.46x
     - 2,121,059
     - 966,184
     - 0.0
     - 0.0
   * - 100,000
     - 0.022108
     - 0.094579
     - 0.23x
     - 4,523,343
     - 1,057,320
     - 0.0
     - 0.0

Headline result
---------------

ONNX Runtime (through ``run_session``) is **faster than native Polars up to 100 rows** in every pipeline,
by 1.2x to 8.2x. On larger batches it depends on the pipeline:

* **Impute with scale, clip and discretize, or one-hot encode**: ONNX stays ahead at 10,000 rows
  (1.6x to 2.1x). At 100,000 rows the ratios are 1.25x (``impute_scale``),
  0.72x (``impute_clip_discretize``) and 1.18x (``impute_encode_scale``).
* **Quantile transform**: ONNX is ahead up to 1,000 rows (2.91x) and slower beyond
  (0.50x at 100,000 rows).
* **Repeated texts**: ``text_tfidf`` is faster at every batch size (3.92x at 100,000 rows).
  ``text_flags`` drops to 0.35x at 1,000 rows, where most values in the batch are still distinct, and
  recovers to 1.31x at 100,000.
* **Mostly unique texts**: Polars is far faster on large batches. ONNX reaches only
  0.05x (``text_flags``) and 0.23x (``text_tfidf``) at 100,000 rows.

``run_session`` computes text features once per distinct value and looks the results up for each row, so
its speed on text depends on how often values repeat. **The ONNX path suits online serving; for batch
scoring, prefer Polars when texts rarely repeat.**

Peak RSS is a high-water mark for the whole run, so a pipeline shows a delta only when it exceeds every
pipeline before it, and the zeros of the later pipelines say little. In the first three pipelines, at
100,000 rows, ONNX Runtime added less than native gators: 0.0 MB against 24.5 MB on ``impute_scale``, 4.8 MB against 14.2 MB on ``impute_clip_discretize``, 22.9 MB against 117.0 MB on ``impute_encode_scale``.

ONNX caveats
------------

* Does not measure concurrent/sustained-load throughput (many simultaneous requests) — only
  single-threaded, single-request-at-a-time latency.
* The repeated-text timings are for calls after the first. ``run_session`` keeps the distinct values it
  has met, and the first call on new texts takes longer: about 2 ms more at 10,000 rows and 3–5 ms more at
  100,000.
* Does not cover non-CPU execution providers, other thread configurations, or ``float32`` graphs (this
  benchmark uses ``pipeline_to_onnx``'s ``float64`` default).
* Pipelines containing the ``feature_generation_str`` transformers with no ONNX converter at all cannot
  take this path by construction — see the ONNX Export section of the root README.
