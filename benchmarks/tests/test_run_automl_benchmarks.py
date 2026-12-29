# SPDX-License-Identifier: Apache-2.0
"""Tests of the reference scores of the AutoML benchmark: ``pytest benchmarks/tests --no-cov``."""

import pandas as pd
import pytest

pytest.importorskip("sklearn")

from benchmarks import run_automl_benchmarks as b

SCORES = {  # constant, best framework, AutoGBT
    188: ("eucalyptus", "logloss", 1.5, 0.5, 0.6),  # gap 0.1
    31: ("credit-g", "auc", 0.5, 0.8, 0.8),  # gap 0
}


def _run(framework, dataset_id, score, fold=0, budget=30.0, fit_s=30.0, status="ok"):
    name, metric, *_ = SCORES[dataset_id]
    return {
        "framework": framework, "dataset_id": dataset_id, "fold": fold, "budget_s": budget,
        "threads": 10, "dataset": name, "task": "binary" if metric == "auc" else "multiclass",
        "rows": 1000, "columns": 5, "metric": metric, "version": "x 1", "score": score,
        "fit_s": fit_s, "predict_s": 0.1, "status": status,
    }  # fmt: skip


@pytest.fixture
def results():
    rows = []
    for dataset_id, (_, _, constant, best, autogbt) in SCORES.items():
        for fold in range(2):
            for framework in b.FRAMEWORKS:
                score = {"constant": constant, "autogbt": autogbt, "flaml": best}.get(
                    framework, (constant + best) / 2
                )
                rows.append(_run(framework, dataset_id, score, fold))
    return pd.DataFrame(rows)


def test_suites_are_disjoint():
    checked_with_pair_features = {23, 54, 40984, 1489, 1067, 287, 42688, 216}
    assert not set(b.UNSEEN_DATASETS) & (set(b.DEFAULT_DATASETS) | checked_with_pair_features)


def test_reference_keeps_complete_folds_at_its_budget(results):
    incomplete = results.drop(results.index[(results.framework == "flaml") & (results.fold == 1)])
    short = pd.DataFrame([_run("autogbt", 188, 0.7, budget=1.5)])
    reference = b.freeze_reference(pd.concat([incomplete, short]))
    assert set(reference["fold"]) == {0}
    assert set(reference["budget_s"]) == {30.0}
    assert len(reference) == 2 * len(b.FRAMEWORKS)


def test_reference_needs_every_framework(results):
    with pytest.raises(ValueError, match="flaml"):
        b.freeze_reference(results[results["framework"] != "flaml"])


def test_gaps_do_not_move_the_reference(results):
    reference = b.freeze_reference(results)
    runs = pd.DataFrame(
        [
            _run("autogbt", 188, 0.4),  # better than every framework of the reference
            _run("autogbt", 31, 0.77),
            _run("autogbt", 188, 0.6, budget=1.5, fit_s=2.0),
            _run("autogbt", 31, None, budget=1.5, status="ValueError: x"),
            _run("autogbt", 31, 0.9, fold=7),  # not in the reference
        ]
    )
    gaps = b.reference_gaps(runs, reference).set_index(["budget_s", "dataset"])
    assert gaps["gap"].to_dict() == pytest.approx(
        {
            (30.0, "eucalyptus"): -0.1,
            (30.0, "credit-g"): 0.1,
            (1.5, "eucalyptus"): 0.1,
            (1.5, "credit-g"): 1.0,  # a failed run counts as the constant predictor
        }
    )
    assert gaps["frozen_gap"].xs("eucalyptus", level="dataset").tolist() == pytest.approx([0.1] * 2)


def test_target_tables(results):
    reference = b.freeze_reference(results)
    runs = pd.DataFrame(
        [
            _run("autogbt", 188, 0.4),
            _run("autogbt", 31, 0.77),
            _run("autogbt", 188, 0.55, budget=1.5, fit_s=2.0),
        ]
    )
    text = b.summarize_targets(runs, reference)
    # The gain on eucalyptus does not hide the loss on credit-g: (0 + 0.1) / 2.
    assert "| 30 | 2 | 2 | 0.0500 | 0.0000 | 0.0500 | 1 of 2 |" in text
    assert "| eucalyptus | 1,000 | 1 | 0.1000 | 0.0500 | -0.1000 | 2.0 |" in text
    assert "| credit-g | 1,000 | 1 | 0.0000 | – | 0.1000 | not reached |" in text


def test_summary_separates_the_suites(results, tmp_path):
    unseen = results.assign(dataset_id=results["dataset_id"].map({188: 181, 31: 1464}))
    text = b.write_summary(pd.concat([results, unseen]), tmp_path / "s.md", results)
    assert "## Development datasets, 30 s, 10 threads\n\n2 datasets" in text
    assert "## Unseen datasets, 30 s, 10 threads\n\n2 datasets" in text
    assert "## Development datasets, AutoGBT against the reference" in text
