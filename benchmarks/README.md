# Gators Benchmarks

Reproducible timing comparisons of `gators` against `scikit-learn` and
`feature-engine` for transformers that have a genuinely equivalent
implementation in more than one library. The goal is a credible, rerunnable
number — not a marketing multiplier.

## Methodology

- **Data**: synthetic DataFrame with 8 numeric columns (10% nulls) and 4
  categorical columns (cardinality 20), generated once per row count and
  materialized natively for each library — a polars `DataFrame` for `gators`,
  a pandas `DataFrame` for `scikit-learn` / `feature-engine`. No conversion
  cost is included in either timing.
- **Timing**: for each case, 1 untimed warm-up run followed by 3 timed runs of
  `fit(X)` + `transform(X)` on a fresh estimator instance; the **minimum** of
  the 3 timed runs is reported (reduces noise from OS scheduling/GC).
- **Fairness**: only transformer pairs that implement the same algorithm are
  compared (e.g. gators' frequency-based `OrdinalEncoder` vs
  `feature_engine.encoding.OrdinalEncoder(encoding_method="arbitrary")`, not
  against a supervised variant). Where no equivalent exists in a library
  (e.g. WOE encoding isn't in scikit-learn, `StandardScaler` isn't
  reimplemented in feature-engine), the cell is reported as `n/a` rather than
  omitted or faked.
- **Single-threaded fairness note**: gators/Polars uses all available CPU
  cores by default; scikit-learn and feature-engine here run with their
  default (mostly single-threaded) settings. This mirrors realistic
  out-of-the-box usage of each library, not a controlled thread-for-thread
  comparison.
- **Correctness first**: `check_parity.py` asserts algorithm-level
  invariants (no nulls remain, values stay in bounds, bin/category counts
  match the source data) for every case before timings are trusted. Exact
  value-for-value equality isn't checked, since each library orders
  categories/bins differently.

## Reproducing

```bash
pip install -e ".[benchmarks]"
python benchmarks/check_parity.py   # verify all implementations produce correct output first
python benchmarks/run_benchmarks.py
```

This writes `results/results_<n_rows>.csv` and `results/summary.md`, and
prints the same summary to stdout. Results depend on hardware, OS, and
library versions — always regenerate on your own machine before citing a
number.

## Environment for the numbers below

- Hardware: Apple M4, 10 cores
- OS: macOS 26.7.3 (arm64)
- Python: 3.14.7
- `gators` 1.4.0, `polars` 2.1.0, `scikit-learn` 1.9.1, `feature-engine` 1.9.4, `pandas` 3.1.1

## Results

See [results/summary.md](results/summary.md) for the full generated tables
(50,000 and 500,000 row datasets). Summary at 500,000 rows:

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

## Caveats

- These are micro-benchmarks on synthetic data with fixed cardinality/null
  ratio; real datasets will shift absolute numbers (relative ordering tends
  to be more stable).
- Numbers are single-machine, single-run-session measurements, not averaged
  over multiple processes/machines — treat as directional, not a formal
  statistical benchmark.
- `n/a` means "no comparable implementation exists", not "0x" or "untested".

## Extended benchmark matrix

A separate script sweeps rows, feature count, missingness, cardinality, and
thread count — the axes the single-point comparison above cannot speak to,
and in particular a **controlled, single-thread-vs-single-thread**
comparison that isolates how much of the headline speedup above comes from
Polars' default multi-threading rather than the transformer implementation
itself.

### Design: one-factor-at-a-time, not a full factorial grid

A full grid across every axis (rows × features × missingness × cardinality ×
threads × libraries) is combinatorially intractable on a single laptop, and
some cells don't fit in memory regardless of time budget (10,000,000 rows ×
1,000 float64 columns is 80GB for one array). We instead sweep **one axis at
a time** around a fixed baseline (8 numeric + 4 categorical columns,
cardinality 20, 10% nulls). This is a deliberate scope decision: OFAT cannot
detect interaction effects between axes, and the ranges covered here
(10⁴–10⁶ rows, ~6–80 columns) are narrower than a full 10⁴–10⁷ rows /
10–1,000 feature study would require — both stated as open follow-up work,
not hidden.

### Reproducing

```bash
python benchmarks/run_benchmarks.py           # first, if results_50000.csv / results_500000.csv don't exist yet
python benchmarks/run_matrix_benchmarks.py
```

Writes one CSV per axis plus `results/matrix/summary.md`. The row and thread
sweeps reuse `run_benchmarks.py`'s existing 50,000/500,000-row output
directly (for the sklearn/feature-engine reference numbers) rather than
re-measuring them, so results stay consistent across scripts.

### Headline result 1 — the speedups grow with rows, then level off

Extending the row axis down to 10,000 and up to 1,000,000 rows shows the
speedup vs. scikit-learn growing steeply up to 500,000 rows and then levelling
off: `TargetEncoder` goes from 5.8x (10k rows) → 16.0x (50k) → 36.1x (500k) →
38.1x (1,000,000 rows), and `OrdinalEncoder` from 3.2x → 9.4x → 22.3x → 23.9x.
`OneHotEncoder` peaks at 10.7x at 500k and is 10.2x at 1,000,000 rows. On the
feature-count axis the encoders' gap holds or widens with more columns
(`TargetEncoder`: 25.6x at 6 features, 31.6x at 12, 39.3x at 60, 37.1x at 80).

### Headline result 2 — a controlled, thread-isolated comparison lowers the "true" speedup

Using `POLARS_MAX_THREADS=1` (set before Polars' first import, via a
subprocess, since the thread pool is fixed for the process's lifetime), we
re-measured three transformers at 500,000 rows with Gators pinned to one
thread, holding scikit-learn's (already single-threaded) numbers fixed:

| Transformer | gators, 1 thread (s) | gators, default threads (s) | sklearn (s) | speedup, 1-thread-vs-1-thread | speedup, default-vs-1-thread |
|---|---:|---:|---:|---:|---:|
| NumericImputer (mean) | 0.0048 | 0.0021 | 0.0201 | **4.21x** | 9.73x |
| OneHotEncoder | 0.0562 | 0.0253 | 0.2178 | **3.87x** | 8.60x |
| TargetEncoder | 0.0416 | 0.0111 | 0.3567 | **8.57x** | 32.15x |

With thread count controlled for, Gators is still **~3.9–8.6x** faster than
scikit-learn. Multi-threading accounts for roughly half of the default
speedup for `NumericImputer` and `OneHotEncoder`, and about three-quarters
for `TargetEncoder`. Both numbers are reported together deliberately: the
default-vs-default number reflects realistic out-of-the-box usage (section
above); the thread-isolated number is the fairer algorithmic comparison. The
default-thread timings here come from a separate subprocess run, so they
differ slightly from the main 500,000-row table.

### Headline result 3 — `OneHotEncoder` falls behind scikit-learn at high cardinality

The cardinality sweep (a single categorical column, cardinality 5 → 1,000,
50,000 rows) shows that `OneHotEncoder`'s speedup over scikit-learn is
cardinality-dependent: 3.6x faster at cardinality 5, 3.6x at cardinality 20,
2.1x at cardinality 100, and **0.90x** (0.0138s vs. 0.0123s, i.e. Gators is
slower) at cardinality 1,000 — the only point anywhere in this matrix where a
Gators transformer is slower than scikit-learn. The other encoders stay
4–11x faster at every cardinality. `feature-engine`, by contrast, gets
dramatically slower as cardinality grows (about 72x slower than Gators at
cardinality 1,000), so the reversal is specific to the scikit-learn
comparison. At very high cardinality, prefer scikit-learn's `OneHotEncoder`
if raw fit+transform speed matters.

### What this still does not show


A full factorial grid (to detect interaction effects between axes), rows
beyond 1,000,000 or features beyond ~80 (memory-bound on this hardware),
thread sweeps for the other 5 transformer cases, multi-machine variance, and
how `OneHotEncoder`'s deficit develops past cardinality 1,000 and whether it
appears in other wide-output transformers.
See `paper/gators_paper.md` Section 9 for the prioritized follow-up list.


## ONNX serving benchmark

A separate script measures native Polars `transform()` versus an exported
ONNX Runtime session — the question the fit/transform benchmark above does
not answer, namely whether the ONNX export path (see the root README's ONNX
Export section) is actually worth using at inference time, not just
numerically correct.

### Methodology

- **Pipelines**: six fitted `gators.pipeline.Pipeline`s restricted to
  ONNX-exportable transformers (`impute_scale`, `impute_clip_discretize`,
  `impute_encode_scale`, `impute_quantile`, `text_flags`, `text_tfidf`), fit on
  50,000 rows, evaluated on an independently sampled 100,000-row "serving" set.
- **Text data**: two text columns with 10% nulls. `text_flags` and `text_tfidf`
  draw every value from the same 1,000 descriptions; the `_distinct` runs of the
  same pipelines append a reference number, so nearly every value is unique.
- **Batch-size sweep**: each pipeline is timed at batch sizes
  1 / 10 / 100 / 1,000 / 10,000 / 100,000 — batch size 1 is the realistic
  "one prediction request" serving scenario; larger batches represent bulk
  scoring/offline transform.
- **Correctness first**: for every pipeline, ONNX Runtime output is checked
  against native Polars output (`atol=1e-4`) before any timing is trusted —
  same principle as `check_parity.py`.
- **Timing**: best-of-5 wall-clock time after 2 warm-up calls, one call per
  batch size (not chunked further).
- **Memory**: `resource.getrusage().ru_maxrss` delta around each call. This is
  a process-wide, monotonically non-decreasing high-water mark, not a precise
  per-call allocation count — a delta of 0 means "did not set a new peak",
  not "used no memory". Treat these numbers as directional only.
- **ONNX Runtime configuration**: `CPUExecutionProvider`, default graph
  optimizations (`ORT_ENABLE_ALL`), `intra_op_num_threads=0` (let ORT choose;
  the internal session `run_session` uses is then capped at 3 threads so it
  does not contend with Polars' thread pool), `inter_op_num_threads=1` — the
  defaults `create_session` ships with, tuned for single-request latency rather
  than bulk throughput. A thread-swept
  comparison is listed as follow-up work, not included here.

### Reproducing

```bash
pip install -e ".[onnx,benchmarks]"
python benchmarks/run_onnx_benchmarks.py
```

Writes `results/onnx_results.csv` and `results/onnx_summary.md`, and prints
the same summary to stdout.

### Headline result

ONNX Runtime (through `run_session`) is **faster than native Polars up to 100 rows** in every pipeline,
by 1.2x to 7.9x. On larger batches it depends on the pipeline:

* **Impute with scale, clip and discretize, or one-hot encode**: ONNX stays ahead at 10,000 rows
  (1.5x to 2.6x). At 100,000 rows the ratios are 1.27x (`impute_scale`),
  1.24x (`impute_clip_discretize`) and 1.17x (`impute_encode_scale`).
* **Quantile transform**: ONNX is ahead up to 1,000 rows (2.65x) and slower beyond
  (0.50x at 100,000 rows).
* **Repeated texts**: `text_tfidf` is faster at every batch size (3.95x at 100,000 rows).
  `text_flags` drops to 0.36x at 1,000 rows, where most values in the batch are still distinct, and
  recovers to 1.34x at 100,000.
* **Mostly unique texts**: Polars is far faster on large batches. ONNX reaches only
  0.05x (`text_flags`) and 0.24x (`text_tfidf`) at 100,000 rows.

`run_session` computes text features once per distinct value and looks the results up for each row, so
its speed on text depends on how often values repeat. **The ONNX path suits online serving; for batch
scoring, prefer Polars when texts rarely repeat.**

See [results/onnx_summary.md](results/onnx_summary.md) for full per-pipeline tables.

### What this does *not* show

- Concurrent/sustained-load throughput (many simultaneous requests) — this
  only measures single-threaded, single-request-at-a-time latency.
- The repeated-text timings are for calls after the first. `run_session` keeps the distinct values it
  has met, and the first call on new texts takes longer: about 2 ms more at 10,000 rows and 3–5 ms more at
  100,000.
- Non-CPU execution providers, other thread configurations, or `float32`
  graphs (the benchmark uses `pipeline_to_onnx`'s `float64` default).
- The `feature_generation_str` transformers whose graphs need `onnxruntime-extensions`, such as
  `Length` or `NGram` (see ONNX Export in the root README). They are slower than Polars on large
  batches of distinct texts.
