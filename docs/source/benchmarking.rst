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
