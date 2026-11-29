import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml
from scripts import analyze_lightgcnpp_tuning as analyzer
from scripts import tune
from src.data.processed import SPLIT_COLUMNS
from src.training.artifacts import data_fingerprint, write_json
from src.tuning import (
    FINAL_SEEDS,
    LIGHTGCNPP_FIXED_L2,
    LIGHTGCNPP_FIXED_LEARNING_RATE,
    LIGHTGCNPP_TUNING_MODEL,
    TuningCandidate,
    lightgcnpp_trials,
    tuning_data,
)
from test_tuning import make_run


@pytest.fixture
def analysis_files(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    train = [(user, 1, 5, 1, "positive") for user in range(1, 774)]
    train.extend([(9000, item, 5, 1, "positive") for item in (2, 3)])
    for name, rows in (
        ("train", train),
        ("validation", [(1, 2, 5, 2, "positive")]),
        ("test", [(user, 3, 5, 3, "positive") for user in range(1, 774)]),
    ):
        pd.DataFrame(rows, columns=SPLIT_COLUMNS).to_csv(data_dir / f"{name}.csv", index=False)
    pd.DataFrame([(1, 773), (2, 1), (3, 1)], columns=["movie_id", "train_positive_count"]).to_csv(
        data_dir / "catalog.csv", index=False
    )
    fingerprints = data_fingerprint(data_dir)
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(
        yaml.safe_dump(
            {
                "artifacts": {
                    "splits": {
                        name: {"sha256": fingerprints[f"{name}.csv"]}
                        for name in ("train", "validation", "test")
                    },
                    "catalog": {"sha256": fingerprints["catalog.csv"]},
                },
                "periods": {"train": {"n_positive": len(train)}},
            }
        ),
        encoding="utf-8",
    )
    data = tuning_data(data_dir, manifest)
    root = tmp_path / "tuning"
    records = []
    for candidate, seed in lightgcnpp_trials():
        make_run(candidate.output_dir(root, seed), candidate, seed, data)
        records.append(tune._load_completed(candidate, seed, root, reused=True, data=data))
    ledger = tmp_path / "ledger.json"
    write_json(ledger, {"spec": tune._spec("lightgcnpp"), "trials": records})
    selection = tmp_path / "selection.json"
    report = tmp_path / "report.md"
    selection.write_bytes(b"previous selection")
    report.write_bytes(b"previous report")
    final = tmp_path / "final"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "analyze_lightgcnpp_tuning",
            "--ledger",
            str(ledger),
            "--data-dir",
            str(data_dir),
            "--manifest",
            str(manifest),
            "--final-runs",
            str(final),
            "--selection-output",
            str(selection),
            "--report-output",
            str(report),
        ],
    )
    return SimpleNamespace(
        ledger=ledger, selection=selection, report=report, final=final, data=data
    )


def make_finals(files):
    candidates = (
        TuningCandidate(analyzer.BASELINE_MODEL, 1e-3, 1e-3),
        TuningCandidate(LIGHTGCNPP_TUNING_MODEL, 1e-3, 1e-3, 0.75, 0.0, 0.0),
    )
    for candidate in candidates:
        for seed in FINAL_SEEDS:
            directory = analyzer._final_run_dir(files.final, candidate.model, seed)
            make_run(directory, candidate, seed, files.data, set(range(1, 774)))


def assert_rejected(files, error, match):
    previous = files.selection.read_bytes(), files.report.read_bytes()
    with pytest.raises(error, match=match):
        analyzer.main()
    assert (files.selection.read_bytes(), files.report.read_bytes()) == previous


@pytest.mark.parametrize(
    "change,match",
    [
        ("two_runs", "incomplete tuning grid: 2/18"),
        ("duplicate", "duplicate tuning combination"),
        ("unexpected", "unexpected or duplicate tuning combination"),
        ("partial", "ledger.status"),
        ("label", "ledger.label"),
        ("spec", "fixed LightGCN[+][+] tuning protocol"),
        ("pilot", "completed epochs=12"),
        ("ledger", "ledger.validation"),
        ("config", "cli.model"),
        ("checkpoint_metadata", "checkpoint_sha256"),
        ("checkpoint_bytes", "checkpoint_sha256"),
        ("data", "data_sha256"),
        ("test", "contains test metrics"),
        ("best_epoch", "best_epoch"),
        ("history", "validation history"),
        ("selection_metric", "selection NDCG"),
        ("initial_l2", "cli.regularization_on"),
    ],
)
def test_cli_rejects_invalid_tuning_before_publication(analysis_files, change, match):
    files = analysis_files
    ledger = json.loads(files.ledger.read_text())
    record = ledger["trials"][0]
    path = Path(record["output_dir"]) / "metrics.json"
    run = json.loads(path.read_text())
    if change == "two_runs":
        ledger["trials"] = ledger["trials"][:2]
        run = {"validation": run["validation"]}
    elif change == "duplicate":
        ledger["trials"][-1] = record
    elif change == "unexpected":
        record["alpha"] = 0.9
    elif change == "partial":
        record["status"] = "partial"
    elif change == "label":
        record["label"] = ledger["trials"][-1]["label"]
    elif change == "spec":
        ledger["spec"]["epochs"] = 12
    elif change == "pilot":
        run["epochs"] = run["epochs"][:12]
        run["validation_history"] = run["validation_history"][:12]
    elif change == "ledger":
        record["validation"]["ndcg@20"] = 0.8
    elif change == "config":
        run.pop("cli")
    elif change == "checkpoint_metadata":
        run.pop("checkpoint_sha256")
    elif change == "checkpoint_bytes":
        (path.parent / "best.pt").write_bytes(b"tampered")
    elif change == "data":
        run["data_sha256"] = {}
    elif change == "test":
        run["test"] = {}
    elif change == "best_epoch":
        run["best_epoch"] = 100
    elif change == "history":
        run["validation_history"][-1]["epoch"] = 99
    elif change == "selection_metric":
        run["validation_ndcg@20_at_selection"] = 0.9
    elif change == "initial_l2":
        run["cli"]["regularization_on"] = "propagated"
    write_json(path, run)
    write_json(files.ledger, ledger)
    assert_rejected(files, ValueError, match)


@pytest.mark.parametrize("model", [analyzer.BASELINE_MODEL, LIGHTGCNPP_TUNING_MODEL])
@pytest.mark.parametrize(
    "change,match",
    [
        ("learning_rate", "cli.learning_rate"),
        ("regularization", "cli.regularization"),
        ("alpha", "model_config"),
        ("initial_l2", "regularization_on"),
        ("proportion", "explicit_negative_proportion"),
        ("budget", "completed epochs=99"),
        ("wrong_ids", "test: missing IDs=\\[1\\]; extra IDs=\\[9999\\]"),
        ("aggregate", "test.ndcg@20 differs from per-user mean"),
        ("checkpoint", "checkpoint_sha256"),
        ("data", "data_sha256"),
    ],
)
def test_cli_checks_both_final_models(analysis_files, model, change, match):
    files = analysis_files
    make_finals(files)
    path = analyzer._final_run_dir(files.final, model, 42) / "metrics.json"
    run = json.loads(path.read_text())
    if change in ("learning_rate", "regularization"):
        run["cli"][change] = run["training_config"][change] = 0.02
    elif change == "alpha":
        run["model_config"]["alpha"] = 0.6
    elif change == "initial_l2":
        run["regularization_on"] = "propagated"
    elif change == "proportion":
        run["cli"]["explicit_negative_proportion"] = 0.5
    elif change == "budget":
        run["epochs"].pop()
    elif change == "wrong_ids":
        run["test_per_user"]["9999"] = run["test_per_user"].pop("1")
        assert len(run["test_per_user"]) == 773
    elif change == "aggregate":
        run["test"]["ndcg@20"] = 0.9
    elif change == "checkpoint":
        run["checkpoint_sha256"] = "wrong"
    elif change == "data":
        run["data_sha256"] = {}
    write_json(path, run)
    assert_rejected(files, ValueError, match)


def test_cli_complete_grid_and_finals_accept_early_best_epoch(analysis_files):
    files = analysis_files
    make_finals(files)
    analyzer.main()
    selection = json.loads(files.selection.read_text())
    assert len(selection["aggregates"]) == 9
    assert selection["incomplete_candidates"] == []
    assert selection["failed_trials"] == []
    assert selection["final_test_complete"] is True
    selected = selection["selected"]
    assert (selected["alpha"], selected["beta"], selected["gamma"]) == (0.75, 0, 0)
    assert selected["learning_rate"] == LIGHTGCNPP_FIXED_LEARNING_RATE
    assert selected["regularization"] == LIGHTGCNPP_FIXED_L2
    assert selected["mean_validation_ndcg@20"] == pytest.approx(0.2)
    report = files.report.read_text(encoding="utf-8")
    assert "completed | 40 | 0.200000" in report
    assert "Paired LightGCN++ minus corrected LightGCN on test NDCG@20:" in report
    assert "| +0.0000 | [+0.0000, +0.0000] | 1 |" in report


@pytest.mark.parametrize("missing", ["all", "one", "test"])
def test_cli_missing_finals_preserve_published_report(analysis_files, missing):
    files = analysis_files
    files.report.write_text(
        "Paired LightGCN++ minus corrected LightGCN on test NDCG@20:\nverified results\n",
        encoding="utf-8",
    )
    if missing != "all":
        make_finals(files)
        path = analyzer._final_run_dir(files.final, LIGHTGCNPP_TUNING_MODEL, 44) / "metrics.json"
        if missing == "one":
            path.unlink()
        else:
            run = json.loads(path.read_text())
            run.pop("test")
            run.pop("test_per_user")
            write_json(path, run)
    assert_rejected(files, ValueError, "preserving the completed test report")


def test_cli_selection_without_finals(analysis_files):
    analyzer.main()
    selection = json.loads(analysis_files.selection.read_text())
    assert selection["final_test_complete"] is False
    assert "not yet been retrained" in analysis_files.report.read_text(encoding="utf-8")


def test_cli_report_write_failure_restores_selection(analysis_files, monkeypatch):
    original_replace = Path.replace

    def replace(path, target):
        if target == analysis_files.report:
            raise OSError("injected report replacement failure")
        return original_replace(path, target)

    monkeypatch.setattr(Path, "replace", replace)
    assert_rejected(analysis_files, OSError, "injected report replacement failure")
