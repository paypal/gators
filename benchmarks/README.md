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
- `gators` 2.0.0, `polars` 2.1.0, `scikit-learn` 1.9.1, `feature-engine` 1.9.4, `pandas` 3.1.1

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

## AutoML benchmark

`run_automl_benchmarks.py` measures the predictive quality of `gators.automl.AutoGBT` against
FLAML, AutoGluon and three baselines on real data. It follows the protocol of the
[AutoML Benchmark](https://github.com/openml/automlbenchmark) (AMLB), which AutoGluon also reports.

### Methodology

- **Data**: 12 OpenML datasets of the AMLB suites, four each of binary, multiclass and regression,
  with 736 to 53,940 rows. They were chosen for their size and column types before any framework
  was run. `--suite unseen` runs 12 other AMLB datasets that were not used to develop
  `AutoGBT`, with 748 to 72,983 rows, and `--suite amlb` runs all 104 AMLB datasets.
- **Folds**: the first 3 of 10 shuffled folds, stratified for classification, and the same for every
  framework. The unseen datasets were run on the first fold only. No framework sees the test rows before predicting.
- **Budget**: 30 seconds per fit and all threads, one fit at a time, each in its own process.
  `AutoGBT` and FLAML search until the budget is spent; the baselines ignore it. Frameworks may
  overrun, so the actual fit times are reported.
- **Metrics**: as in AMLB, AUC for binary, log loss for multiclass and RMSE for regression. Each
  framework is told to optimize that metric.
- **Settings**: defaults otherwise. AutoGluon runs with two presets, `medium_quality` and
  `best_quality`, because the second one is designed for longer budgets.
- **Baselines**: the constant predictor (class shares or mean), a random forest of 500 trees, and
  XGBoost with default settings and native categories.
- **Frozen reference**: `results/automl/automl_reference.csv` keeps the 30-second scores of all
  frameworks, with `AutoGBT` as it was before the budget, blending and early pair decision were
  added. Later versions are measured against it, so the target does not move when `AutoGBT` changes.
- **Aggregation**: scores are averaged over the folds of a dataset. *Mean rank* averages the rank on
  each dataset. *Normalized score* is 0 for the constant predictor and 1 for the best framework on
  the dataset, averaged over the datasets. A failed run counts as the constant predictor.

### Results

Apple M4 (10 cores, 24 GB), macOS 26.7.3, Python 3.12.10; gators 2.0.0, xgboost 2.1.4,
lightgbm 4.7.0, autogluon.tabular 1.6.4, flaml 2.8.0, scikit-learn 1.9.1.

| Framework | Mean rank | Normalized score | Best on | Failed runs | Median fit (s) | Median predict (s) |
|---|---:|---:|---:|---:|---:|---:|
| gators AutoGBT | 1.92 | 0.989 | 4 | 0 | 29.9 | 0.008 |
| AutoGluon (best_quality) | 2.08 | 0.990 | 4 | 0 | 31.6 | 0.459 |
| AutoGluon (medium_quality) | 2.67 | 0.972 | 2 | 0 | 30.2 | 0.042 |
| FLAML | 4.33 | -0.010 | 0 | 0 | 31.2 | 0.008 |
| XGBoost (default settings) | 4.92 | 0.894 | 1 | 0 | 0.2 | 0.003 |
| Random forest (500 trees) | 5.17 | 0.901 | 1 | 0 | 0.7 | 0.044 |
| Constant predictor | 6.92 | 0.000 | 0 | 0 | 0.0 | 0.000 |

`AutoGBT` has the best mean rank (1.92), just ahead of AutoGluon `best_quality` (2.08), and nearly
the same normalized score (0.989 and 0.990). It beats FLAML on all 12 datasets, and default XGBoost
and the random forest on 11. It is best on `car`, `jungle_chess`, `okcupid-stem` and `abalone`. It
predicts faster than AutoGluon (median 0.008 s, against 0.042 s and 0.459 s).

| Dataset | Rows | Metric | Constant predictor | Random forest (500 trees) | XGBoost (default settings) | gators AutoGBT | FLAML | AutoGluon (medium_quality) | AutoGluon (best_quality) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| credit-g | 1,000 | auc | 0.5 | **0.8051** | 0.769 | 0.804 | 0.7852 | 0.7844 | 0.7981 |
| churn | 5,000 | auc | 0.5 | 0.9011 | **0.91** | 0.9098 | 0.9085 | 0.9053 | 0.9091 |
| Amazon_employee_access | 32,769 | auc | 0.5 | 0.8425 | 0.8477 | 0.8808 | 0.8801 | 0.8813 | **0.8841** |
| adult | 48,842 | auc | 0.5 | 0.9141 | 0.9302 | 0.934 | 0.9319 | 0.9339 | **0.9345** |
| eucalyptus | 736 | logloss | 1.564 | 0.7804 | 0.9883 | 0.766 | 0.7776 | 0.7389 | **0.6744** |
| car | 1,728 | logloss | 0.8324 | 0.1402 | 0.02271 | **0.008096** | 9.603 | 0.01728 | 0.01056 |
| jungle_chess_2pcs_raw_endgame_complete | 44,819 | logloss | 0.9349 | 0.4407 | 0.2464 | **0.1392** | 0.2268 | 0.2249 | 0.1633 |
| okcupid-stem | 50,789 | logloss | 0.7789 | 0.594 | 0.6076 | **0.556** | 0.5657 | 0.559 | 0.5606 |
| Moneyball | 1,232 | rmse | 88.56 | 23.83 | 28.61 | 21.36 | 22.02 | 21.22 | **20.91** |
| house_prices_nominal | 1,460 | rmse | 82,396 | 31,044 | 30,704 | 28,269 | 30,998 | **28,039** | 29,020 |
| abalone | 4,177 | rmse | 3.247 | 2.181 | 2.259 | **2.096** | 2.147 | 2.142 | 2.127 |
| diamonds | 53,940 | rmse | 3,990 | 541.9 | 541.7 | 523.6 | 540.4 | **518.9** | 523.8 |

Mean over the folds. AUC: higher is better. Log loss and RMSE: lower is better.

#### Unseen datasets

The same comparison on 12 datasets that were not used to develop `AutoGBT`, with one fold each:

| Framework | Mean rank | Normalized score | Best on | Failed runs | Median fit (s) | Median predict (s) |
|---|---:|---:|---:|---:|---:|---:|
| gators AutoGBT | 2.17 | 0.953 | 4 | 0 | 30.1 | 0.009 |
| AutoGluon (best_quality) | 2.25 | 0.946 | 4 | 0 | 31.9 | 0.402 |
| AutoGluon (medium_quality) | 2.50 | 0.955 | 3 | 0 | 30.2 | 0.055 |
| FLAML | 4.00 | 0.916 | 0 | 0 | 30.8 | 0.008 |
| Random forest (500 trees) | 4.83 | 0.873 | 1 | 0 | 0.9 | 0.042 |
| XGBoost (default settings) | 5.25 | 0.817 | 0 | 0 | 0.3 | 0.003 |
| Constant predictor | 7.00 | 0.000 | 0 | 0 | 0.0 | 0.000 |

`AutoGBT` again has the best mean rank, but its normalized score is between those of the two
AutoGluon presets. It beats AutoGluon `best_quality` on 5 datasets and `medium_quality` on 7. Its
weakest result is `socmob` (RMSE 31.6, against 23.15 for the random forest). The scores of each
dataset are in [results/automl/automl_summary.md](results/automl/automl_summary.md).

#### Short budgets

Mean gap of `AutoGBT` to the best framework of the frozen reference, which had 30 seconds. 0 is that
framework and 1 the constant predictor. "Before" is the `AutoGBT` of the reference code:

| Datasets | Folds | Budget | Gap, before | Gap, now | Longest fit, before | Longest fit, now |
|---|---:|---:|---:|---:|---:|---:|
| Development | 3 | 1.5 s | 0.032 | 0.036 | 5.8 s | 1.8 s |
| Development | 3 | 5 s | 0.027 | 0.025 | 7.0 s | 5.7 s |
| Development | 3 | 30 s | 0.010 | 0.013 | 36.3 s | 35.3 s |
| Unseen | 1 | 1.5 s | 0.058 | 0.093 | 52.4 s | 1.8 s |
| Unseen | 1 | 5 s | 0.056 | 0.065 | 54.2 s | 5.6 s |
| Unseen | 1 | 30 s | 0.047 | 0.050 | 50.7 s | 34.9 s |

The budget now covers the whole fit, so fits stay close to it. At 30 seconds the scores are slightly
behind the earlier version. On the unseen datasets they are clearly behind at 1.5 seconds and
somewhat at 5 seconds, where the earlier version often ran over the budget.

### Caveats

- **Short budget.** 30 seconds is far below the 1 and 4 hours of AMLB. AutoGluon `best_quality` in
  particular is built for longer runs, so expect other gaps at larger budgets.
- **Small gaps are noise.** With 3 folds, only consistent differences mean much. Against FLAML,
  `AutoGBT` is better on 31 of the 36 folds, against AutoGluon `medium_quality` on 23 and against
  `best_quality` on 20. The unseen datasets have a single fold.
- **FLAML on `car`.** In 2 of 3 folds FLAML selects a LightGBM model with a learning rate of 1.0,
  which diverges when it is refitted on all rows (log loss 16.4 and 12.4). Plain LightGBM with the
  same parameters diverges too. The scores are kept, and they alone pull the normalized score of
  FLAML down to -0.010. Without `car` it is 0.957, against 0.988 for `AutoGBT`, which still has
  the best mean rank (2.00).
- **Overruns.** The budget of `AutoGBT` includes the final refit, whose time is estimated. Its
  slowest 30-second fit took 35 seconds, against 34 for AutoGluon and 43 for FLAML.
- **Datasets used in development.** `AutoGBT` was improved after earlier runs of this benchmark: a
  better search, then LightGBM, then pair features, then the whole-fit budget. The changes were
  checked on the same 12 datasets, some of them on the folds used here, so its scores there may be
  optimistic. The unseen datasets are the fairer comparison, though not a perfectly
  clean one: their results led to one change, removing a step that tested settings on one fold. The rule that keeps or drops the pair features was also checked on 8 other
  AMLB datasets. The other frameworks were not rerun.
- **Not the official AMLB results.** The folds are not the official OpenML splits, and 12 datasets
  are a small part of the suites.
- **One final model.** `AutoGBT` runs with its default of a single XGBoost or LightGBM model, while
  AutoGluon combines several model families. `ensemble_size=5` blends several models: at 30 seconds
  its gap was 0.048 against 0.050 on the unseen datasets, and its predictions took longer.

### Reproducing

AutoGluon and FLAML have strict requirements, so use a separate environment:

```bash
python3.12 -m venv automl-env && source automl-env/bin/activate
pip install -e ".[automl]" pandas "flaml[automl]" "autogluon.tabular[lightgbm,catboost,xgboost,ray]"
python benchmarks/run_automl_benchmarks.py            # about 70 minutes
```

Frameworks that are not installed are skipped. `--frameworks`, `--datasets`, `--folds`, `--budget`
and `--threads` change the run, and `--rerun autogbt` repeats a framework after its code changed.
Every finished fit is saved, so an interrupted run resumes. The unseen datasets, the short budgets
and the longer AMLB setting are:

```bash
python benchmarks/run_automl_benchmarks.py --suite unseen --folds 1
python benchmarks/run_automl_benchmarks.py --frameworks autogbt --budget 1.5 5 30
python benchmarks/run_automl_benchmarks.py --suite amlb --folds 10 --budget 3600
```

The script writes `results/automl/automl_results.csv` (one row per fit) and
`results/automl/automl_summary.md`.

### Prediction time: Python vs ONNX

`run_automl_onnx_benchmarks.py` times the predictions of a fitted `AutoGBT`, preprocessing included,
in Python (Polars, then XGBoost or LightGBM) and as the single ONNX graph of `AutoGBT.to_onnx()`.

- **Models**: one fit per dataset above, on the first fold with 30 seconds.
- **Correctness first**: both versions predict all test rows of the fold before anything is timed,
  and a dataset fails if they differ by more than 1e-4 (absolute for probabilities, relative for
  regressions). The largest difference was 8.3e-06.
- **Timing**: median of at least 5 calls after 2 warm-up calls, from a Polars frame of raw columns to
  NumPy predictions or, for ONNX, to the output frame of `run_session`. Batches are drawn
  from the test rows with replacement.

| Rows per call | Python (ms), 1 thread | ONNX (ms), 1 thread | ONNX speedup*, 1 thread | ONNX faster on, 1 thread | ONNX speedup*, 10 threads | ONNX faster on, 10 threads |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.89 | 0.35 | 4.24x | 12 of 12 | 2.63x | 11 of 12 |
| 10 | 2.03 | 0.45 | 3.65x | 12 of 12 | 4.37x | 12 of 12 |
| 100 | 2.74 | 1.69 | 1.70x | 10 of 12 | 1.56x | 7 of 12 |
| 1,000 | 7.81 | 9.87 | 0.87x | 6 of 12 | 0.94x | 4 of 12 |
| 10,000 | 45.1 | 89.2 | 0.66x | 5 of 12 | 0.61x | 3 of 12 |
| 100,000 | 415 | 896 | 0.59x | 4 of 12 | 0.50x | 3 of 12 |

*Geometric mean over the datasets of Python time / ONNX time. The times are medians over the datasets.

**ONNX suits online serving, Python batch scoring.** For single rows most of the Python time is
preprocessing, which ONNX makes much cheaper. On large batches the trees dominate, and XGBoost and
LightGBM usually evaluate them faster than ONNX Runtime. `jungle_chess` and `abalone`, both LightGBM
models, are the exceptions: there ONNX is faster at every size,
on one and on ten threads. For single rows, open the session
with one thread, as ten threads were slower on every dataset.

- The models were fitted before the whole-fit budget and the early pair decision were added, and
  were not timed again.
- One model per dataset was timed. The model type, its number of trees and its features differ
  between the datasets, so this does not compare XGBoost with LightGBM.
- `jungle_chess` was fitted and timed again after the run, because the computer went to sleep during
  its first timing. The computer ran on battery power.

See [results/automl/automl_onnx_summary.md](results/automl/automl_onnx_summary.md) for each dataset.

```bash
pip install -e ".[automl,onnx,benchmarks]"
python benchmarks/run_automl_onnx_benchmarks.py       # about 15 minutes
```
