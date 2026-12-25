# SPDX-License-Identifier: Apache-2.0
"""Benchmark ``gators.automl.AutoGBT`` against other AutoML frameworks on OpenML data.

The protocol follows the AutoML Benchmark (AMLB, Gijsbers et al., JMLR 2024), which is also the
one AutoGluon reports: real datasets of the AMLB suites, the same outer folds, time budget and
threads for every framework, and one process per run.

Usage
-----
    python benchmarks/run_automl_benchmarks.py                              # default suite
    python benchmarks/run_automl_benchmarks.py --frameworks autogbt flaml --datasets 31 188
    python benchmarks/run_automl_benchmarks.py --suite amlb --budget 3600 --folds 10

Each finished run is saved to ``automl_results.csv`` in ``--output-dir``, so an interrupted
benchmark resumes where it stopped. Frameworks that are not installed are skipped. See
``benchmarks/README.md`` for the methodology and caveats.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
import traceback
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent.parent
# Running a script puts its folder first on the path, where ``datasets.py`` would hide the
# Hugging Face ``datasets`` package that AutoML frameworks may import.
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != ROOT / "benchmarks"]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RESULTS_DIR = ROOT / "benchmarks" / "results" / "automl"
N_SPLITS = 10
SEED = 0

# OpenML dataset ids, all from the AMLB suites. They were chosen for their size and column types
# before any framework was run.
DEFAULT_DATASETS = {
    31: "classification",  # credit-g: 1,000 rows, mostly categorical
    40701: "classification",  # churn: 5,000 rows
    4135: "classification",  # Amazon_employee_access: 32,769 rows, high-cardinality ids
    1590: "classification",  # adult: 48,842 rows, missing values
    188: "classification",  # eucalyptus: 736 rows, 5 classes, missing values
    40975: "classification",  # car: 1,728 rows, 4 classes, all categorical
    41027: "classification",  # jungle_chess: 44,819 rows, 3 classes, numeric
    42734: "classification",  # okcupid-stem: 50,789 rows, 3 classes, many missing values
    41021: "regression",  # Moneyball: 1,232 rows, missing values
    42563: "regression",  # house_prices_nominal: 1,460 rows, 79 mixed columns
    42726: "regression",  # abalone: 4,177 rows
    42225: "regression",  # diamonds: 53,940 rows
}
AMLB_STUDIES = {271: "classification", 269: "regression"}

# Metric of each task, as in AMLB, and whether larger is better.
METRICS = {"binary": ("auc", True), "multiclass": ("logloss", False), "regression": ("rmse", False)}

RUN_KEY = ["framework", "dataset_id", "fold", "budget_s", "threads"]


# Frameworks: each function fits on the training rows and returns a function that predicts the
# test rows, as class probabilities with their labels or as numbers.

Predictor = Callable[[pd.DataFrame], Any]


def fit_constant(X: pd.DataFrame, y: pd.Series, task: str, **_: Any) -> Predictor:
    if task == "regression":
        return lambda X_test: np.full(len(X_test), y.mean())
    prior = y.value_counts(normalize=True)
    return lambda X_test: (np.tile(prior.to_numpy(), (len(X_test), 1)), prior.index)


def _sklearn_predictor(model: Any, task: str) -> Predictor:
    if task == "regression":
        return model.predict
    return lambda X_test: (model.predict_proba(X_test), model.classes_)


def fit_random_forest(
    X: pd.DataFrame, y: pd.Series, task: str, threads: int, seed: int, **_: Any
) -> Predictor:
    from sklearn.compose import make_column_selector, make_column_transformer
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OrdinalEncoder

    forest = RandomForestRegressor if task == "regression" else RandomForestClassifier
    model = make_pipeline(
        make_column_transformer(
            (
                OrdinalEncoder(
                    handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1
                ),
                make_column_selector(dtype_include="category"),
            ),
            remainder=SimpleImputer(strategy="median"),
        ),
        forest(n_estimators=500, n_jobs=threads, random_state=seed),
    )
    return _sklearn_predictor(model.fit(X, y), task)


def fit_xgboost(
    X: pd.DataFrame, y: pd.Series, task: str, threads: int, seed: int, **_: Any
) -> Predictor:
    import xgboost

    options = {"enable_categorical": True, "n_jobs": threads, "random_state": seed}
    if task == "regression":
        return xgboost.XGBRegressor(**options).fit(X, y).predict
    codes, labels = pd.factorize(y, sort=True)
    model = xgboost.XGBClassifier(**options).fit(X, codes)
    return lambda X_test: (model.predict_proba(X_test), labels)


def fit_autogbt(
    X: pd.DataFrame, y: pd.Series, task: str, budget: float, threads: int, seed: int
) -> Predictor:
    import polars as pl

    from gators.automl import AutoGBT

    # The number of trials is left to the time budget.
    model = AutoGBT(
        task=task,
        metric=METRICS[task][0],
        n_trials=100_000,
        time_budget=budget,
        random_state=seed,
        n_jobs=threads,
    ).fit(pl.from_pandas(X), pl.Series(y.to_numpy()))
    if task == "regression":
        return lambda X_test: model.predict(pl.from_pandas(X_test))
    return lambda X_test: (model.predict_proba(pl.from_pandas(X_test)), model.classes_)


def fit_flaml(
    X: pd.DataFrame, y: pd.Series, task: str, budget: float, threads: int, seed: int
) -> Predictor:
    from flaml import AutoML

    metric = {"binary": "roc_auc", "multiclass": "log_loss", "regression": "rmse"}[task]
    model = AutoML()
    model.fit(
        X,
        y,
        task="regression" if task == "regression" else "classification",
        metric=metric,
        time_budget=budget,
        n_jobs=threads,
        seed=seed,
        verbose=0,
        log_file_name="flaml.log",
    )
    return _sklearn_predictor(model, task)


def _fit_autogluon(presets: str) -> Callable[..., Predictor]:
    def fit(
        X: pd.DataFrame, y: pd.Series, task: str, budget: float, threads: int, **_: Any
    ) -> Predictor:
        from autogluon.tabular import TabularPredictor

        metric = {
            "binary": "roc_auc",
            "multiclass": "log_loss",
            "regression": "root_mean_squared_error",
        }[task]
        predictor = TabularPredictor(
            label="__target__",
            problem_type=task,
            eval_metric=metric,
            path="autogluon",
            verbosity=1,
        ).fit(
            X.assign(__target__=y), time_limit=budget, presets=presets, num_cpus=threads, num_gpus=0
        )
        if task == "regression":
            return lambda X_test: predictor.predict(X_test).to_numpy()

        def predict(X_test: pd.DataFrame) -> tuple[np.ndarray, pd.Index]:
            proba = predictor.predict_proba(X_test)
            return proba.to_numpy(), proba.columns

        return predict

    return fit


# Name: (label in the summary, installed package, fit function).
FRAMEWORKS: dict[str, tuple[str, str, Callable[..., Predictor]]] = {
    "constant": ("Constant predictor", "scikit-learn", fit_constant),
    "random_forest": ("Random forest (500 trees)", "scikit-learn", fit_random_forest),
    "xgboost": ("XGBoost (default settings)", "xgboost", fit_xgboost),
    "autogbt": ("gators AutoGBT", "xgboost", fit_autogbt),
    "flaml": ("FLAML", "flaml", fit_flaml),
    "autogluon_medium": (
        "AutoGluon (medium_quality)",
        "autogluon.tabular",
        _fit_autogluon("medium_quality"),
    ),
    "autogluon_best": (
        "AutoGluon (best_quality)",
        "autogluon.tabular",
        _fit_autogluon("best_quality"),
    ),
}
MODULES = {"scikit-learn": "sklearn", "autogluon.tabular": "autogluon.tabular"}


def is_installed(framework: str) -> bool:
    package = FRAMEWORKS[framework][1]
    try:
        return importlib.util.find_spec(MODULES.get(package, package)) is not None
    except ModuleNotFoundError:
        return False


# Data and scoring


def load_dataset(dataset_id: int, kind: str) -> tuple[str, pd.DataFrame, pd.Series, str]:
    """Return the name, features, target and task of an OpenML dataset (cached on disk)."""
    from sklearn.datasets import fetch_openml

    data = fetch_openml(data_id=dataset_id, as_frame=True, parser="auto")
    X, y = data.data, data.target
    keep = y.notna().to_numpy()
    X, y = X.loc[keep].reset_index(drop=True), y.loc[keep].reset_index(drop=True)
    # Every framework gets text columns as categories, with the categories of all rows.
    X = X.astype(dict.fromkeys(X.select_dtypes(["object", "string", "bool"]).columns, "category"))
    if kind == "regression":
        return data.details["name"], X, y.astype(float), "regression"
    y = pd.Series(y.astype(str).to_numpy(dtype=object), name="target")
    return data.details["name"], X, y, "binary" if y.nunique() == 2 else "multiclass"


def split(X: pd.DataFrame, y: pd.Series, task: str, fold: int) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.model_selection import KFold, StratifiedKFold

    splitter = KFold if task == "regression" else StratifiedKFold
    folds = splitter(n_splits=N_SPLITS, shuffle=True, random_state=SEED).split(X, y)
    return list(folds)[fold]


def score(y: pd.Series, prediction: Any, task: str) -> float:
    from sklearn.metrics import log_loss, roc_auc_score

    if task == "regression":
        return float(np.sqrt(np.mean((y.to_numpy() - np.asarray(prediction, dtype=float)) ** 2)))
    proba, labels = prediction
    # One column per known class, 0 for a class that the training rows do not have.
    classes = sorted(set(map(str, labels)) | set(y))
    proba = pd.DataFrame(np.asarray(proba, dtype=float), columns=[str(c) for c in labels])
    proba = proba.reindex(columns=classes, fill_value=0.0).to_numpy()
    if not np.isfinite(proba).all():
        raise ValueError("The predictions are not finite.")
    if task == "binary":
        return float(roc_auc_score(y == classes[1], proba[:, 1]))
    proba = np.clip(proba, 1e-15, 1.0)
    return float(log_loss(y, proba / proba.sum(axis=1, keepdims=True), labels=classes))


# Runs


def run_worker(job: dict[str, Any]) -> dict[str, Any]:
    """Fit and score one framework on one fold, in the current process."""
    warnings.filterwarnings("ignore")
    name, X, y, task = load_dataset(job["dataset_id"], job["kind"])
    train, test = split(X, y, task, job["fold"])
    X_train, y_train = X.iloc[train].reset_index(drop=True), y.iloc[train].reset_index(drop=True)
    X_test, y_test = X.iloc[test].reset_index(drop=True), y.iloc[test].reset_index(drop=True)

    result = {"dataset": name, "task": task, "rows": len(X), "columns": X.shape[1]}
    result["metric"] = METRICS[task][0]
    try:
        start = time.perf_counter()
        predict = FRAMEWORKS[job["framework"]][2](
            X_train,
            y_train,
            task=task,
            budget=job["budget_s"],
            threads=job["threads"],
            seed=SEED + job["fold"],
        )
        fit_s = time.perf_counter() - start
        start = time.perf_counter()
        prediction = predict(X_test)
        predict_s = time.perf_counter() - start
        result |= {
            "score": score(y_test, prediction, task),
            "fit_s": round(fit_s, 3),
            "predict_s": round(predict_s, 4),
            "status": "ok",
        }
    except Exception as error:  # a failure is a result of the benchmark
        traceback.print_exc()
        result["status"] = f"{type(error).__name__}: {error}".splitlines()[0][:200]
    return result


def run_job(job: dict[str, Any]) -> dict[str, Any]:
    """Run one job in its own process and working directory, with a limit on its duration."""
    threads = str(job["threads"])
    limits = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "POLARS_MAX_THREADS")
    env = os.environ | dict.fromkeys(limits, threads)
    timeout = 3 * job["budget_s"] + 300
    with tempfile.TemporaryDirectory() as folder:
        output = Path(folder) / "result.json"
        command = [sys.executable, str(Path(__file__).resolve()), "--worker", json.dumps(job)]
        try:
            process = subprocess.run(
                [*command, str(output)],
                cwd=folder,
                env=env,
                timeout=timeout,
                capture_output=True,
                text=True,
            )
        except subprocess.TimeoutExpired:
            return {"status": f"timeout after {timeout:.0f} s"}
        if output.exists():
            result = json.loads(output.read_text())
        else:
            result = {"status": f"process ended with code {process.returncode}"}
        if result["status"] != "ok":
            print(process.stderr[-2000:], file=sys.stderr)
        return result


def package_version(framework: str) -> str:
    package = FRAMEWORKS[framework][1]
    version = f"{package} {importlib.metadata.version(package)}"
    if framework == "autogbt":
        import gators

        lightgbm = importlib.metadata.version("lightgbm")
        version = f"gators {gators.__version__}, {version}, lightgbm {lightgbm}"
    return version


# Summary


def _number(value: float) -> str:
    return f"{value:,.0f}" if abs(value) >= 1000 else f"{value:.4g}"


def summarize(runs: pd.DataFrame) -> str:
    """Return the markdown summary of the runs of one budget and thread count."""
    runs = runs.copy()
    frameworks = [f for f in FRAMEWORKS if f in set(runs["framework"])]
    index = ["dataset", "fold"]
    ok = runs[runs["status"] == "ok"]
    scores = ok.pivot(index=index, columns="framework", values="score").reindex(columns=frameworks)
    # Only folds that every framework has attempted are compared.
    attempted = runs.groupby(index)["framework"].nunique() == len(frameworks)
    scores = scores.reindex(attempted.index[attempted])
    if scores.empty:
        return "No fold has been run by every framework yet.\n"
    failures = scores.isna().sum()
    # As in AMLB, a failed run counts as the constant predictor.
    if "constant" in frameworks:
        scores = scores.apply(lambda column: column.fillna(scores["constant"]))

    tasks = runs.drop_duplicates("dataset").set_index("dataset")
    sign = tasks["metric"].map({metric: 1 if up else -1 for metric, up in METRICS.values()})
    means = scores.groupby("dataset").mean()
    order = {task: i for i, task in enumerate(METRICS)}
    means = means.loc[
        sorted(means.index, key=lambda d: (order[tasks.at[d, "task"]], tasks.at[d, "rows"]))
    ]
    signed = means.mul(sign.reindex(means.index), axis=0)
    ranks = signed.rank(axis=1, ascending=False)
    wins = signed.eq(signed.max(axis=1), axis=0).sum()
    # 0 is the constant predictor and 1 the best framework on the dataset.
    normalized = None
    if "constant" in frameworks:
        shifted = signed.sub(signed["constant"], axis=0)
        normalized = shifted.div(shifted.max(axis=1), axis=0).mean()
    times = ok.set_index(index)[["framework", "fit_s", "predict_s"]]
    times = times[times.index.isin(scores.index)].groupby("framework").median()

    n_folds = scores.groupby("dataset").size()
    folds = (
        f"{n_folds.min()}"
        if n_folds.min() == n_folds.max()
        else (f"{n_folds.min()}–{n_folds.max()}")
    )
    lines = [
        f"{len(means)} datasets, {folds} outer folds each, {runs['budget_s'].iloc[0]:g} s "
        f"budget, {runs['threads'].iloc[0]} threads.\n",
        "| Framework | Mean rank | Normalized score | Best on | Failed runs | Median fit (s) "
        "| Median predict (s) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for f in sorted(frameworks, key=lambda f: ranks[f].mean()):
        value = "n/a" if normalized is None else f"{normalized[f]:.3f}"
        fit_s, predict_s = times.loc[f] if f in times.index else (np.nan, np.nan)
        lines.append(
            f"| {FRAMEWORKS[f][0]} | {ranks[f].mean():.2f} | {value} | {wins[f]} | {failures[f]} "
            f"| {fit_s:.1f} | {predict_s:.3f} |"
        )

    if "autogbt" in frameworks:
        lines += [
            "\n### AutoGBT against each framework\n",
            "Datasets on which the mean score of AutoGBT is better, equal or worse.\n",
            "| Framework | Better | Equal | Worse |",
            "|---|---:|---:|---:|",
        ]
        for f in frameworks:
            if f != "autogbt":
                difference = signed["autogbt"] - signed[f]
                lines.append(
                    f"| {FRAMEWORKS[f][0]} | {(difference > 0).sum()} | {(difference == 0).sum()} "
                    f"| {(difference < 0).sum()} |"
                )

    lines += [
        "\n### Scores\n",
        "Mean over the folds. AUC: higher is better. Log loss and RMSE: lower is better.\n",
        "| Dataset | Rows | Metric | " + " | ".join(FRAMEWORKS[f][0] for f in frameworks) + " |",
        "|---|---:|---|" + "---:|" * len(frameworks),
    ]
    for dataset, row in means.iterrows():
        best = signed.loc[dataset].max()
        cells = [
            f"**{_number(row[f])}**" if signed.at[dataset, f] == best else _number(row[f])
            for f in frameworks
        ]
        info = tasks.loc[dataset]
        lines.append(
            f"| {dataset} | {int(info['rows']):,} | {info['metric']} | {' | '.join(cells)} |"
        )

    failed = runs[runs["status"] != "ok"]
    if len(failed):
        lines += ["\n### Failures\n"]
        lines += [
            f"- {r.framework}, {r.dataset}, fold {r.fold}: {r.status}" for r in failed.itertuples()
        ]
    return "\n".join(lines) + "\n"


def write_summary(results: pd.DataFrame, path: Path) -> str:
    versions = sorted({v for cell in results["version"].dropna() for v in cell.split(", ")})
    text = (
        "# AutoML benchmark results\n\n"
        f"Generated on {platform.platform()}, Python {platform.python_version()}.\n\n"
        f"{', '.join(versions)}.\n"
    )
    for (budget, threads), runs in results.groupby(["budget_s", "threads"]):
        text += f"\n## {budget:g} s, {threads} threads\n\n{summarize(runs)}"
    path.write_text(text)
    return text


# Command line


def amlb_datasets() -> dict[int, str]:
    """Return the ids of the 104 datasets of the two AMLB suites."""
    datasets = {}
    for study, kind in AMLB_STUDIES.items():
        with urlopen(f"https://www.openml.org/api/v1/json/study/{study}", timeout=60) as reply:
            ids = json.load(reply)["study"]["data"]["data_id"]
        datasets |= {int(i): kind for i in ids}
    return datasets


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n")[0], formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--frameworks", nargs="+", choices=FRAMEWORKS, default=list(FRAMEWORKS))
    parser.add_argument("--suite", choices=["default", "amlb"], default="default")
    parser.add_argument(
        "--datasets", nargs="+", type=int, help="OpenML ids, to run part of a suite"
    )
    parser.add_argument("--folds", type=int, default=3, help=f"outer folds to run, of {N_SPLITS}")
    parser.add_argument("--budget", type=float, default=30.0, help="seconds per fit")
    parser.add_argument("--threads", type=int, default=os.cpu_count(), help="threads per fit")
    parser.add_argument(
        "--rerun", nargs="+", choices=FRAMEWORKS, default=[], help="run these again, not resume"
    )
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    if not 1 <= args.folds <= N_SPLITS:
        parser.error(f"--folds must be between 1 and {N_SPLITS}")
    return args


def main() -> None:
    args = parse_args()
    suite = DEFAULT_DATASETS if args.suite == "default" else amlb_datasets()
    if args.datasets:
        if unknown := set(args.datasets) - set(suite):
            raise SystemExit(f"Not in the {args.suite} suite: {sorted(unknown)}")
        suite = {i: suite[i] for i in args.datasets}
    frameworks = [f for f in FRAMEWORKS if f in {*args.frameworks, *args.rerun}]
    for framework in [f for f in frameworks if not is_installed(f)]:
        print(f"Skipped {framework}: {FRAMEWORKS[framework][1]} is not installed.")
        frameworks.remove(framework)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "automl_results.csv"
    results = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=RUN_KEY)
    done = set(results[RUN_KEY].itertuples(index=False, name=None))
    # Fold by fold, so that a partial benchmark compares all frameworks on the same data.
    jobs = [
        {
            "framework": framework,
            "dataset_id": dataset_id,
            "kind": kind,
            "fold": fold,
            "budget_s": args.budget,
            "threads": args.threads,
        }
        for fold in range(args.folds)
        for dataset_id, kind in suite.items()
        for framework in frameworks
    ]
    jobs = [
        j for j in jobs if j["framework"] in args.rerun or tuple(j[k] for k in RUN_KEY) not in done
    ]

    unavailable: set[int] = set()
    for number, job in enumerate(jobs, start=1):
        dataset_id = job["dataset_id"]
        if dataset_id in unavailable:
            continue
        try:  # downloaded here, so that a network error is not a failure of the framework
            name, X, _, task = load_dataset(dataset_id, job["kind"])
        except Exception as error:
            print(f"Skipped dataset {dataset_id}: {type(error).__name__}: {error}")
            unavailable.add(dataset_id)
            continue
        row = {k: job[k] for k in RUN_KEY}
        row |= {"dataset": name, "task": task, "rows": len(X), "columns": X.shape[1]}
        row |= {"metric": METRICS[task][0], "version": package_version(job["framework"])}
        row |= run_job(job)
        same = (results[RUN_KEY] == [job[k] for k in RUN_KEY]).all(axis=1)
        results = pd.concat([results[~same], pd.DataFrame([row])], ignore_index=True)
        results.to_csv(path, index=False)
        print(
            f"[{number}/{len(jobs)}] {name} fold {job['fold']} {job['framework']}: "
            f"{row.get('score', float('nan')):.5g} {row['metric']}, "
            f"fit {row.get('fit_s', float('nan')):.1f} s, {row['status']}",
            flush=True,
        )
    if len(results):
        print("\n" + write_summary(results, args.output_dir / "automl_summary.md"))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        Path(sys.argv[3]).write_text(json.dumps(run_worker(json.loads(sys.argv[2]))))
    else:
        main()
