# SPDX-License-Identifier: Apache-2.0
"""Prediction time of a fitted ``AutoGBT``: Python (Polars + XGBoost/LightGBM) vs ONNX Runtime.

For each dataset of ``run_automl_benchmarks.py``, ``AutoGBT`` is fitted on the first outer fold.
Its preprocessing and best model are exported as one graph with ``AutoGBT.to_onnx``, and both
versions predict the same raw rows at several batch sizes, on one thread and on all cores.

Usage
-----
    pip install -e ".[automl,onnx,benchmarks]"
    python benchmarks/run_automl_onnx_benchmarks.py
    python benchmarks/run_automl_onnx_benchmarks.py --datasets 31 188 --budget 10 --threads 1

Writes ``automl_onnx_results.csv`` and ``automl_onnx_summary.md`` to ``benchmarks/results/automl``.
See ``benchmarks/README.md`` for the methodology and caveats.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import pickle
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import warnings
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != ROOT / "benchmarks"]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import polars as pl  # noqa: E402

from benchmarks.run_automl_benchmarks import (  # noqa: E402
    DEFAULT_DATASETS,
    METRICS,
    RESULTS_DIR,
    SEED,
    load_dataset,
    split,
)

BATCH_SIZES = [1, 10, 100, 1_000, 10_000, 100_000]
# Largest accepted difference: absolute for probabilities, relative for regressions.
PARITY_TOLERANCE = 1e-4
WARMUP = 2
MIN_REPEATS, MAX_REPEATS, MIN_SECONDS = 5, 300, 0.3


def median_ms(function: Callable[[pl.DataFrame], Any], X: pl.DataFrame) -> float:
    """Median duration of a call in ms, over at least ``MIN_REPEATS`` calls after a warm-up."""
    for _ in range(WARMUP):
        function(X)
    times: list[float] = []
    while len(times) < MIN_REPEATS or (sum(times) < MIN_SECONDS and len(times) < MAX_REPEATS):
        start = time.perf_counter()
        function(X)
        times.append(time.perf_counter() - start)
    return statistics.median(times) * 1_000


def fit(dataset_id: int, budget: float, path: Path) -> None:
    """Fit ``AutoGBT`` on the first outer fold and save it with the raw test rows."""
    from gators.automl import AutoGBT

    name, X, y, task = load_dataset(dataset_id, DEFAULT_DATASETS[dataset_id])
    train, test = split(X, y, task, fold=0)
    auto = AutoGBT(
        task=task,
        metric=METRICS[task][0],
        n_trials=100_000,
        time_budget=budget,
        random_state=SEED,
        n_jobs=os.cpu_count(),
    ).fit(pl.from_pandas(X.iloc[train]), pl.Series(y.iloc[train].to_numpy()))
    path.write_bytes(pickle.dumps((name, task, auto, pl.from_pandas(X.iloc[test]))))


def count_trees(auto: Any) -> int:
    model = auto.best_pipeline_.steps[-1][1]
    if auto.best_model_ == "xgboost":
        return len(model.get_booster().get_dump())
    return model.booster_.num_trees()


def measure(path: Path, threads: int) -> list[dict[str, Any]]:
    """Check that both versions agree on the test rows, then time them at each batch size."""
    from gators.onnx_converters import create_session, pipeline_to_onnx, run_session

    name, task, auto, X_test = pickle.loads(path.read_bytes())
    auto.best_pipeline_.steps[-1][1].set_params(n_jobs=threads)
    predict = auto.predict if task == "regression" else auto.predict_proba
    preprocessing = auto.best_pipeline_[:-2]

    graph = auto.to_onnx()
    start = time.perf_counter()
    session = create_session(graph, intra_op_num_threads=threads)
    load_ms = (time.perf_counter() - start) * 1_000
    preprocessing_session = create_session(
        pipeline_to_onnx(preprocessing), intra_op_num_threads=threads
    )

    expected = np.asarray(predict(X_test), dtype=float)
    output = run_session(session, X_test).to_series(-1).to_numpy().reshape(expected.shape)
    difference = np.abs(output - expected)
    if task == "regression":
        difference = difference / np.maximum(np.abs(expected), 1.0)
    if not difference.max() <= PARITY_TOLERANCE:
        raise AssertionError(f"{name}: ONNX differs from Python by up to {difference.max():.3g}")

    common = {
        "dataset": name,
        "task": task,
        "model": auto.best_model_,
        "trees": count_trees(auto),
        "raw_columns": X_test.width,
        "model_columns": len(preprocessing.get_feature_names_out()),
        "threads": threads,
        "graph_mb": round(graph.ByteSize() / 1e6, 3),
        "load_ms": round(load_ms, 2),
        "max_difference": float(difference.max()),
    }
    timed: dict[str, Callable[[pl.DataFrame], Any]] = {
        "python_ms": predict,
        "onnx_ms": partial(run_session, session),
        "python_preprocessing_ms": preprocessing.transform,
        "onnx_preprocessing_ms": partial(run_session, preprocessing_session),
    }
    rows = []
    sampled = X_test.sample(max(BATCH_SIZES), with_replacement=True, seed=SEED)
    for size in BATCH_SIZES:
        X = sampled.head(size).rechunk()
        times = {column: round(median_ms(function, X), 4) for column, function in timed.items()}
        rows.append(common | {"batch_size": size} | times)
    return rows


def run_worker(job: dict[str, Any]) -> None:
    """Run a fit or a measurement in its own process, so that its thread limits apply."""
    threads = str(job.get("threads", os.cpu_count()))
    limits = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "POLARS_MAX_THREADS")
    command = [sys.executable, str(Path(__file__).resolve()), "--worker", json.dumps(job)]
    subprocess.run(command, env=os.environ | dict.fromkeys(limits, threads), check=True)


def geometric_mean(values: pd.Series) -> float:
    return float(np.exp(np.log(values).mean()))


def to_table(frame: pd.DataFrame) -> str:
    lines = ["| " + " | ".join(map(str, frame.columns)) + " |"]
    lines.append("|---" + "|---:" * (frame.shape[1] - 1) + "|")
    lines += ["| " + " | ".join(map(str, row)) + " |" for row in frame.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def summarize(results: pd.DataFrame) -> str:
    """Return the Markdown summary of the results."""
    results = results.assign(speedup=results["python_ms"] / results["onnx_ms"])
    text = ""
    for threads, runs in results.groupby("threads"):
        title = f"{threads} thread" + ("s" if threads > 1 else "")
        text += f"\n## {title}\n\nMedian over the datasets of the time per call, in ms.\n\n"
        rows = []
        for size, group in runs.groupby("batch_size"):
            rows.append(
                {
                    "Batch size": f"{size:,}",
                    "Python": f"{group['python_ms'].median():.3g}",
                    "of which preprocessing": f"{group['python_preprocessing_ms'].median():.3g}",
                    "ONNX": f"{group['onnx_ms'].median():.3g}",
                    "preprocessing alone, ONNX": f"{group['onnx_preprocessing_ms'].median():.3g}",
                    "ONNX speedup*": f"{geometric_mean(group['speedup']):.2f}x",
                    "ONNX faster on": f"{(group['speedup'] > 1).sum()} of {len(group)}",
                }
            )
        text += to_table(pd.DataFrame(rows))
        text += "\n*Geometric mean over the datasets of Python time / ONNX time.\n"
        text += "\nPython / ONNX time per call in ms, by dataset:\n\n"
        python, onnx = (runs[c].map("{:.3g}".format) for c in ("python_ms", "onnx_ms"))
        cells = runs.assign(cell=python + " / " + onnx)
        table = cells.pivot(index="dataset", columns="batch_size", values="cell")
        table.columns = [f"{size:,}" for size in table.columns]
        text += to_table(table.reset_index().rename(columns={"dataset": "Dataset"}))
    models = results.drop_duplicates("dataset")
    text += "\n## Exported models\n\n"
    text += to_table(
        pd.DataFrame(
            {
                "Dataset": models["dataset"],
                "Best model": models["model"],
                "Trees": models["trees"],
                "Raw columns": models["raw_columns"],
                "Model columns": models["model_columns"],
                "Graph (MB)": models["graph_mb"].round(2),
                "Session load (ms)": models["load_ms"].round().astype(int),
                "Max difference": models["max_difference"].map("{:.1e}".format),
            }
        )
    )
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--datasets", nargs="+", type=int, default=list(DEFAULT_DATASETS))
    parser.add_argument("--budget", type=float, default=30, help="seconds per fit")
    parser.add_argument("--threads", nargs="+", type=int, default=[1, os.cpu_count()])
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker:
        warnings.filterwarnings("ignore")
        job = json.loads(args.worker)
        if "threads" in job:
            rows = measure(Path(job["model"]), job["threads"])
            Path(job["output"]).write_text(json.dumps(rows))
        else:
            fit(job["dataset_id"], job["budget"], Path(job["model"]))
        return

    packages = ("gators", "polars", "xgboost", "lightgbm", "onnxruntime", "onnxmltools")
    versions = ", ".join(f"{p} {importlib.metadata.version(p)}" for p in packages)
    header = (
        "# AutoGBT prediction time: Python vs ONNX Runtime\n\n"
        f"{platform.platform()}, {os.cpu_count()} cores, Python {platform.python_version()}, "
        f"{versions}. {args.budget:g} s per fit.\n"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    failed = []
    with tempfile.TemporaryDirectory() as folder:
        for dataset_id in args.datasets:
            model, output = str(Path(folder) / "model.pkl"), Path(folder) / "rows.json"
            try:
                print(f"[{dataset_id}] fitting", file=sys.stderr, flush=True)
                run_worker({"dataset_id": dataset_id, "budget": args.budget, "model": model})
                for threads in args.threads:
                    print(
                        f"[{dataset_id}] timing, {threads} thread(s)", file=sys.stderr, flush=True
                    )
                    run_worker({"model": model, "threads": threads, "output": str(output)})
                    rows += json.loads(output.read_text())
            except subprocess.CalledProcessError:
                failed.append(dataset_id)
                continue
            # Saved after each dataset, so that a later failure loses nothing.
            results = pd.DataFrame(rows)
            results.to_csv(args.output_dir / "automl_onnx_results.csv", index=False)
            summary = header + summarize(results)
            (args.output_dir / "automl_onnx_summary.md").write_text(summary)
    if rows:
        print(summary)
    if failed:
        sys.exit(f"Failed datasets: {failed}")


if __name__ == "__main__":
    main()
