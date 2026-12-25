# Roadmap

What gators does not do yet, as a list of independent work items.

## Where this list stands

- Checked on 2026-12-24 against the `main` branch (commit `d8e0a98`): 131
  transformers in 13 modules.
- The previous roadmap (35 items, from a 2026-11-15 gap analysis against
  scikit-learn, feature-engine, category_encoders and Polars idioms) is
  finished. `CHANGELOG.md` `[Unreleased]` lists what each item added.
- Every gap below was confirmed by reading or searching the code. Nothing
  still open here has been prototyped.
- **Rank** is a judgement of how much the item matters to users of
  preprocessing libraries (1 = most). It is not based on usage statistics.
- **Status** is `absent` when gators has nothing for it, and `partial` when
  something covers part of it. The detail tables say what exists, so only
  the missing part needs building. `done` items are listed in `CHANGELOG.md`
  `[Unreleased]`; their detail rows describe the state before the work.

## Priority order

| Rank | ID | Feature | Module | Status |
|---:|---|---|---|---|
| 1 | P4 | Model handoff: a fitted, schema-checked conversion from a Polars frame to model input | pipeline (new step) | done |
| 2 | P2 | A final model step: `predict`, `predict_proba` and `score` on `Pipeline` | pipeline | done |
| 3 | P3 | Safe, version-tolerant persistence of fitted transformers | transformer | done |
| 4 | T1 | `sample_weight` in `fit` | scalers, imputers, encoders, discretizers, feature_selection | done |
| 5 | T2 | Inference-time data-quality checks against the fitted profile | transformer, pipeline | done |
| 6 | N1 | List, Array and Struct columns | new transformers in encoders, feature_generation, data_cleaning | done |
| 7 | O1 | ONNX export of the string transformers that have none | onnx_converters | done |
| 8 | O2 | ONNX serving at least as fast as Polars on large batches for every pipeline | onnx_converters | partial |
| 9 | N2 | Missing-value indicator option on the imputers | imputers | done |
| 10 | N3 | Target transformation with inverse for regression | pipeline | done |
| 11 | M1 | AutoML for XGBoost and LightGBM: dtype-based preprocessing plan, tuning and refit | automl (new module) | done |
| 12 | M2 | AutoML benchmark against FLAML and AutoGluon | benchmarks | done |
| 13 | M3 | AutoML benchmark that can measure the targets: frozen reference, unseen datasets, short budgets | benchmarks | done |
| 14 | M5 | Blend the best trials, each refitted on all rows, with shallow trees that correct the blend | automl | done |
| 15 | M6 | A time budget that covers the whole fit, and a cheap first model | automl | done |
| 16 | M8 | Decide on pair features early | automl | done |

## Open work

### P. Pipeline and persistence

| ID | Feature | Reference | Why it matters | What exists today |
|---|---|---|---|---|
| P4 | Model handoff | `DataFrame.to_numpy()`, `to_arrow()`; sklearn's `feature_names_in_` check; LightGBM `categorical_feature` | scikit-learn, XGBoost and LightGBM are optimised for NumPy input, so every gators pipeline ends in a conversion. Done by hand it is a source of silent errors: columns in another order at serving than at training, float64 where float32 would halve memory, a copy of the whole frame, categorical columns the model cannot read. A fitted handoff step records the column order and dtypes at `fit` and applies them at `transform`. | Nothing; users call `to_numpy()` themselves. Checked on 2026-12-24 (scikit-learn 1.9.1, LightGBM 4.7.0, Polars 2.1.0): scikit-learn and LightGBM accept an all-numeric Polars frame, but LightGBM aborts the Python process (`Unsupported Arrow type: dictionary`) on a `pl.Categorical` column. XGBoost and CatBoost were not installed and are not checked. The step needs an output option per target: a C-contiguous NumPy array of a chosen float dtype; integer codes plus the list of categorical columns, for models with native categorical support; or an Arrow table. |
| P2 | A final model step | `sklearn.pipeline.Pipeline` ending in an estimator | One object to fit, cross-validate, tune and save. | `_validate_steps` requires `transform` on every step, and `Pipeline` has no `predict`, `predict_proba` or `score`. Users wrap a gators `Pipeline` inside an sklearn `Pipeline`, which loses lazy fusion and `transform_x_y` row removal. Builds on P4: the model step receives the handoff's output. |
| P3 | Safe, version-tolerant persistence | `skops.io`; sklearn's model persistence guidance | Pickles run arbitrary code on load and break across gators, Polars and Python versions. Models outlive the environment that trained them. | `save` and `load` on `_BaseTransformer` use `pickle` only. ONNX export is a portable path for inference, but not for refitting or inspecting a transformer. Option: serialise the public parameters plus the fitted private attributes to JSON, with a format version. |

### T. Fitting and inference

| ID | Feature | Reference | Why it matters | What exists today |
|---|---|---|---|---|
| T1 | `sample_weight` in `fit` | `sklearn` `StandardScaler.fit(sample_weight=)`, `KBinsDiscretizer.fit(sample_weight=)`; metadata routing of fit parameters in `Pipeline` | Survey, importance-sampled and class-reweighted data give wrong means, quantiles and encodings without weights. | No transformer accepts `sample_weight`, and `Pipeline.fit` does not route fit parameters to steps. |
| T2 | Inference-time data-quality checks | `feature_engine` `MatchCategories`; Great Expectations and pandera checks; sklearn's `feature_names_in_` check | Drift shows up as values, not only as schema: a jump in nulls, values outside the training range, unseen categories. Users want a warning or an error at `transform`, or a report. | A6 validates the schema (missing columns, dtypes) at `transform`. `PSIFilter` measures drift but only as a selector at `fit`. Nothing records a fit-time profile (null rates, ranges, category sets) or compares a serving frame against it. |

### N. New transformers and options

| ID | Feature | Reference | Why it matters | What exists today |
|---|---|---|---|---|
| N1 | List, Array and Struct columns | `sklearn.preprocessing.MultiLabelBinarizer`; Polars `list.*`, `arr.*`, `struct.unnest` | Tags, event sequences and nested JSON arrive as list and struct columns in Polars. Users need multi-hot encoding, list aggregates (length, sum, mean, contains) and flattening. | No transformer reads `pl.List`, `pl.Array` or `pl.Struct` columns. |
| N2 | Missing-value indicator option on the imputers | `sklearn.impute.SimpleImputer(add_indicator=True)`; `feature_engine` `AddMissingIndicator` | Keeps missingness visible to the model in the same step that removes it. | `IsNull` adds indicator columns as a separate step placed before the imputer. No imputer has an `add_indicator` option. |
| N3 | Target transformation with inverse for regression | `sklearn.compose.TransformedTargetRegressor` | Log or Box-Cox on a skewed target, with predictions mapped back. | `LabelEncoder` covers class labels. The scalers can be applied to `y` by hand, but nothing ties the forward and inverse transforms of a regression target to a pipeline. Depends on P2. |

### M. AutoML

#### AutoML targets

The goal was a model 5× better, fitted 20× faster. AUC, log loss and RMSE cannot improve
fivefold from the level before M3 to M8, so it was read as two targets. **Neither is met.**

| Target | Before | Goal | Now |
|---|---:|---:|---:|
| Mean gap to the best framework (1 − normalized score), 30 s fits | 0.010 | 0.002 | 0.013 |
| Time of the whole fit that matches the score of the earlier 30 s fits | 30 s | 1.5 s | not reached on average |

Mean gap at each budget, against the frozen reference (0 is its best framework, 1 the constant
predictor). "Before" is `AutoGBT` before M5 to M8, "now" is the default single model:

| Datasets | Folds | Budget | Before | Now | Longest fit, before | Longest fit, now |
|---|---:|---:|---:|---:|---:|---:|
| Development | 3 | 1.5 s | 0.032 | 0.036 | 5.8 s | 1.8 s |
| Development | 3 | 5 s | 0.027 | 0.025 | 7.0 s | 5.7 s |
| Development | 3 | 30 s | 0.010 | 0.013 | 36.3 s | 35.3 s |
| Unseen | 1 | 1.5 s | 0.058 | 0.093 | 52.4 s | 1.8 s |
| Unseen | 1 | 5 s | 0.056 | 0.065 | 54.2 s | 5.6 s |
| Unseen | 1 | 30 s | 0.047 | 0.050 | 50.7 s | 34.9 s |

- **What improved is the time.** Fits now stay close to the budget. Before, a 1.5 s budget
  could take 52 s (connect-4).
- **At 30 s the score is about level**: slightly behind on both sets of datasets.
- **At 1.5 s and 5 s the new version is less accurate on the unseen datasets.** Part of the
  difference is that the earlier version overran these budgets.
- **Blending with stacking** (`ensemble_size=5`) had a gap of 0.015 against 0.017 for the single
  model on the development datasets (30 s, 2 folds), and 0.048 against 0.050 on the unseen ones.
  Its predictions take longer, so it is an option and not the default.
- **What is left of the gap** comes mostly from small datasets: eucalyptus (0.10) in development,
  and socmob (0.29) and blood-transfusion (0.14) in the unseen datasets.
- **Limits:** 3 folds per development dataset and one per unseen dataset, on a 10-core Apple M4.
  Small differences are noise. Scores of every version tested are kept locally in
  `benchmarks/results/automl/profiling_2026-12-25/`, which git ignores.

#### Items

| ID | Feature | Reference | Why it matters | What exists today |
|---|---|---|---|---|
| M1 | AutoML for XGBoost and LightGBM | FLAML, AutoGluon | Choosing the encoders for each column, tuning with early stopping and keeping the target out of the validation folds is repeated work that is easy to get wrong. | A `Pipeline` can end with an XGBoost or LightGBM model, but the user picks every step, and early stopping needs a validation set preprocessed by hand. |
| M2 | AutoML benchmark | AMLB (`openml/automlbenchmark`) | Without a comparison on real data, nobody can tell whether `AutoGBT` is competitive or where it loses. | `AutoGBT` has only been checked on small scikit-learn datasets. |
| M3 | Benchmark that can measure the targets | AMLB; `benchmarks/run_automl_benchmarks.py` | The normalized score is relative to the best framework of the same run, so it moves when AutoGBT improves. One dataset, eucalyptus (736 rows), makes up 66% of today's gap, so the score target would mostly measure that dataset. The 12 datasets were also used to develop AutoGBT. | 12 datasets, 3 of 10 folds, one 30 s budget. Needed: reference scores stored in the repository; datasets that were not used in development; all 10 folds on the small datasets; budgets of 1.5, 5 and 30 s; the time of the whole fit. |
| M5 | Blend of refitted trials | Greedy ensemble selection (Caruana et al., 2004); AutoGluon | With weights chosen on the out-of-fold predictions and each member refitted on all rows, the blend beat the single refit on 9 of 12 datasets, tied on 1 and lost on 2. The refit matters: the same blend made of the fold models lost on 8 of 12. | `fit` keeps one model and discards the out-of-fold predictions. Add it as an option (`ensemble_size=1` by default) to keep `best_pipeline_`, `best_params_`, `feature_importances_` and `to_onnx` working. Members share one preprocessing step, or two with pair features. Prediction time grows with the number of members (up to 8 in the test), and today's 0.011 s against 0.459 s for AutoGluon `best_quality` is an advantage to protect. |
| M6 | Whole-fit budget and cheap first model | FLAML's low-cost start | With a 1.5 s budget the fit took 1.8 s (median) and up to 4.0 s, and only 1 to 3 trials finished on 8 of 12 datasets. Its score matched the 30 s fit on 3 of 22 folds. A learning rate of 0.3 instead of 0.1 made the first model 1.5 to 2.5× faster, with a validation score at most 4% worse. | `time_budget` leaves out the refit, the first trial always runs to the end, and a trial cut by the deadline is thrown away. Reserve time for the refit from the measured cost of a fold, start at a high learning rate, and keep the folds a cut trial has finished. Preprocessing the folds one after the other took up to 1.5 s (house_prices, 79 columns), the whole budget: run them in parallel. |
| M8 | Early decision on pair features | OpenFE; AutoGluon feature generation | On jungle_chess the test log loss of the fold models fell from 0.25 to 0.19 once pair features were used, but that trial finished 12.5 s into the fit. No 1.5 s fit reaches it. | Pairs are tried only after trials without them, on all folds, with up to 168 more columns. Compare the two plans on one fold with a cheap model, then keep only the pair columns that model uses. The early comparison and the pruning have not been measured. |

### O. ONNX export

| ID | Feature | Reference | Why it matters | What exists today |
|---|---|---|---|---|
| O1 | ONNX export of the string transformers that have none | `onnxruntime-extensions` string and regex custom ops | A pipeline with one unsupported step cannot be exported at all. | 9 `feature_generation_str` transformers have no converter (`CharacterStatistics`, `ExtractSubstring`, `Length`, `NGram`, `Occurrences`, `PatternDetector`, `RegexExtractFeatures`, `StringSimilarity`, `WordStatistics`) because the standard ONNX op set cannot express them. Custom ops would add an optional dependency and tie serving to runtimes that ship them. The steps that read other rows (`EWMFeatures`, `RollingStatisticsFeatures`, …) stay out of scope. |
| O2 | ONNX serving at least as fast as Polars on large batches | `benchmarks/results/onnx_summary.md` | ONNX is chosen for serving. It should not be the slower option at batch scoring. | The discretizer part is built: `impute_clip_discretize` went from 0.72× to 1.24× at 100,000 rows. Still slower than native gators at 100,000 rows: `impute_quantile` (0.50×), and the text pipelines when texts rarely repeat (`text_flags_distinct` 0.05×, `text_tfidf_distinct` 0.24×). |

## Dropped items

Kept for reference, so they are not proposed again without a new reason.

- **P1: column-wise branches** (sklearn `ColumnTransformer`, `FeatureUnion`).
  - sklearn needs them because a NumPy array has no column names: a step cannot say which
    columns it acts on, or leave the others alone.
  - Gators works on named Polars columns, so this is already covered:
    - every step takes `subset`, with the dtype and name-pattern selectors from A1;
    - columns outside the subset pass through unchanged;
    - `SelectColumns` and `DropColumns` do what `remainder="drop"` does;
    - transformers with `inplace=False` add suffixed columns next to the originals, which
      covers FeatureUnion's raw-plus-transformed case.
  - What is left, a branch that drops or reshapes its columns (such as PCA on one group of
    columns joined back to the rest), can be done with `inplace=False` or a short custom step.
- **T3: out-of-core and incremental fitting** (sklearn `partial_fit`).
  - `partial_fit` is sklearn's way of fitting on NumPy batches. With Polars, statistics
    such as means, counts, extremes and quantiles can be computed by a lazy query on the
    streaming engine, with no new API.
  - The models downstream need their training data in memory as a NumPy array (see P4), so
    the data that preprocessing is fitted on must fit in memory anyway. Fitting
    preprocessing on more rows than the model sees rarely helps.
  - Reopen only if users need statistics fitted on full history while the model trains on
    a sample. The fix would then be fitting a LazyFrame on the streaming engine, not
    `partial_fit`.

- **AutoML speed-ups that measured too small or negative** (2026-12-25).
  - Reusing the XGBoost and LightGBM datasets between trials: building them takes 1% to 10%
    of the time of a fit.
  - More threads per model: 10 threads were slower than 4 in all 10 cases tried (5 datasets,
    both libraries), by 1.3 to 3.0×. Run more fits side by side instead.
  - Averaging the fold models instead of refitting: worse than the refit on 9 of 12 datasets
    (median loss 0.3% higher, 74% higher on car).
  - M4, screening each setting on one fold and finishing only the best few: built, measured and
    removed. The mean gap at 30 s was 0.023 with it and 0.017 without on the development datasets
    (2 folds), and 0.078 against 0.050 on the unseen ones. One fold is too noisy to choose a
    setting. Trying settings side by side and scaling `early_stopping_rounds` to the learning
    rate, both part of M4, were kept.
  - Keeping only the pair columns that a first model uses (part of M8): in a one-fold test on 7
    datasets the model used nearly all of them. Dropping the least useful ones saved 10% to 30%
    of the fitting time and sometimes hurt the score.

## Execution notes

- **One item per session.** The items touch different modules, except where
  noted below.
- **Shared work:**
  - P4 and P2 both change `pipeline/pipeline.py`, and P2 builds on P4, so
    build them in order in one session.
  - N3 builds on P2.
  - T1's fit-parameter routing also lives in `pipeline/pipeline.py`, so
    start it after P4 and P2 are merged.
  - P3 and T2 both add fitted state to `_BaseTransformer`, so build P3
    first. T2's profile can then be saved with the format P3 defines.
  - Judge later AutoML changes with `benchmarks/run_automl_benchmarks.py` against the frozen
    reference. Tune on the development datasets, and keep the unseen ones for the final check.
- **ONNX converters.** Give every new transformer or option an ONNX
  converter when it can run row by row. If it cannot, add it to the
  README's list of exceptions.
- **Housekeeping.** Update `CHANGELOG.md` `[Unreleased]` with each item,
  and set its **Status** here to `done` when it is merged.
