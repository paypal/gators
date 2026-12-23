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

* **Pipelines**: three fitted ``gators.pipeline.Pipeline`` instances restricted to ONNX-exportable
  transformers, fit on 50,000 rows and evaluated on an independently sampled 100,000-row "serving" set:

  * ``impute_scale``: ``NumericImputer`` → ``StandardScaler``
  * ``impute_clip_discretize``: ``NumericImputer`` → ``QuantileClipper`` → ``EqualSizeDiscretizer``
  * ``impute_encode_scale``: ``NumericImputer`` → ``OneHotEncoder`` → ``StandardScaler``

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
     - 0.000356
     - 0.000169
     - 2.11x
     - 2,807
     - 5,930
     - 0.5
     - 0.0
   * - 10
     - 0.000337
     - 0.000196
     - 1.72x
     - 29,718
     - 51,075
     - 0.0
     - 0.0
   * - 100
     - 0.000347
     - 0.000195
     - 1.79x
     - 287,873
     - 514,139
     - 0.1
     - 0.0
   * - 1,000
     - 0.000302
     - 0.000214
     - 1.42x
     - 3,306,233
     - 4,678,363
     - 0.2
     - 0.0
   * - 10,000
     - 0.000358
     - 0.000287
     - 1.25x
     - 27,913,468
     - 34,893,906
     - 3.0
     - 0.2
   * - 100,000
     - 0.000722
     - 0.000937
     - 0.77x
     - 138,480,180
     - 106,747,396
     - 24.5
     - 6.2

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
     - 0.000755
     - 0.000280
     - 2.70x
     - 1,324
     - 3,576
     - 0.3
     - 0.0
   * - 10
     - 0.000708
     - 0.000333
     - 2.13x
     - 14,121
     - 30,053
     - 0.0
     - 0.0
   * - 100
     - 0.000688
     - 0.000338
     - 2.03x
     - 145,357
     - 295,639
     - 0.0
     - 0.0
   * - 1,000
     - 0.000712
     - 0.000372
     - 1.92x
     - 1,404,658
     - 2,690,885
     - 0.2
     - 0.1
   * - 10,000
     - 0.000945
     - 0.000591
     - 1.60x
     - 10,577,343
     - 16,907,343
     - 0.1
     - 0.0
   * - 100,000
     - 0.001744
     - 0.002962
     - 0.59x
     - 57,323,015
     - 33,764,289
     - 21.2
     - 14.2

impute_encode_scale
~~~~~~~~~~~~~~~~~~~~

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
     - 0.001193
     - 0.000443
     - 2.69x
     - 838
     - 2,258
     - 0.0
     - 0.0
   * - 10
     - 0.001152
     - 0.000485
     - 2.37x
     - 8,683
     - 20,599
     - 0.0
     - 0.0
   * - 100
     - 0.001045
     - 0.000459
     - 2.27x
     - 95,740
     - 217,628
     - 0.0
     - 0.0
   * - 1,000
     - 0.001093
     - 0.000540
     - 2.02x
     - 914,879
     - 1,851,423
     - 0.0
     - 0.0
   * - 10,000
     - 0.001431
     - 0.000830
     - 1.72x
     - 6,987,105
     - 12,044,565
     - 0.4
     - 0.0
   * - 100,000
     - 0.004429
     - 0.004241
     - 1.04x
     - 22,576,549
     - 23,581,196
     - 131.9
     - 28.7

Headline result
---------------

ONNX Runtime (through ``run_session``) is **faster than native Polars from a single row up to 10,000
rows** in all three pipelines — ~2–2.7x at batch size 1–100 and ~1.3–1.7x at 10,000 — and **within ~2x
of Polars at 100,000 rows** (``impute_encode_scale`` 1.04x, i.e. on par; ``impute_clip_discretize``
0.59x; ``impute_scale`` 0.77x).

Earlier results showed ONNX 12–68x *slower* than Polars from 10,000 rows up. ``run_session`` closed
that gap by moving string work (category → code lookups on the way in, bin code → label decoding on the
way out) and untouched pass-through columns from the graph to Polars, feeding null-free columns without
copying, and using leaner encoder and discretizer graphs. At 100,000 rows that is ~60x faster for
``impute_scale`` and ~30x / ~23x faster for ``impute_clip_discretize`` / ``impute_encode_scale`` than
before. Native Polars still wins on pure numeric pipelines at large batches, where it parallelizes one
query plan across cores; **the ONNX path is the better choice for online serving and competitive for
batch scoring**.

Peak-RSS overhead is negligible for both runtimes below 10,000-row batches (under 3 MB for every
pipeline tested). At 100,000 rows ONNX Runtime adds less than native gators in every pipeline: 6.2 MB
against 24.5 MB on ``impute_scale``, 14.2 MB against 21.2 MB on ``impute_clip_discretize``, and 28.7 MB
against 131.9 MB on ``impute_encode_scale`` (a high-water-mark delta, so directional only). Both stay
well within the memory budget of a single serving container at the batch sizes typical of
request-time scoring.

ONNX caveats
------------

* Does not measure concurrent/sustained-load throughput (many simultaneous requests) — only
  single-threaded, single-request-at-a-time latency.
* Does not cover non-CPU execution providers, other thread configurations, or ``float32`` graphs (this
  benchmark uses ``pipeline_to_onnx``'s ``float64`` default).
* Pipelines containing the ``feature_generation_str`` transformers with no ONNX converter at all cannot
  take this path by construction — see the ONNX Export section of the root README.
