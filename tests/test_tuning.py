import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
from scripts import analyze_tuning, tune
from src.data.splitting import DEFAULT_BOUNDARIES
from src.evaluation.metrics import DEFAULT_METRICS
from src.training.artifacts import sha256, write_json
from src.training.bpr import BPRTrainingConfig
from src.tuning import (
    L2_COEFFICIENTS,
    LEARNING_RATES,
    LIGHTGCNPP_ALPHA_VALUES,
    LIGHTGCNPP_BETA_VALUES,
    LIGHTGCNPP_GAMMA_VALUES,
    LIGHTGCNPP_TUNING_MODEL,
    TUNING_MODELS,
    TUNING_SEEDS,
    TuningCandidate,
    TuningData,
    lightgcnpp_candidates,
    lightgcnpp_trials,
    select_candidate,
    select_lightgcnpp_candidate,
    tuning_candidates,
    tuning_trials,
    validate_ledger,
    validate_run,
)


def test_equal_trial_budget_per_model():
    candidates = tuning_candidates()
    for model in TUNING_MODELS:
        model_candidates = [candidate for candidate in candidates if candidate.model == model]
        assert len(model_candidates) == len(LEARNING_RATES) * len(L2_COEFFICIENTS)

    trials = tuning_trials()
    counts = {
        model: sum(1 for candidate, _ in trials if candidate.model == model)
        for model in TUNING_MODELS
    }
    assert len(set(counts.values())) == 1
    assert next(iter(counts.values())) == len(LEARNING_RATES) * len(L2_COEFFICIENTS) * len(
        TUNING_SEEDS
    )


def test_trial_output_directories_are_unique(tmp_path: Path):
    paths = {candidate.output_dir(tmp_path, seed) for candidate, seed in tuning_trials()}
    assert len(paths) == len(tuning_trials())


def test_selection_prefers_mean_then_lower_l2_then_lower_rate():
    high = TuningCandidate("mf_bpr", 5e-4, 1e-4)
    low_l2 = TuningCandidate("mf_bpr", 1e-3, 1e-5)
    low_rate = TuningCandidate("mf_bpr", 1e-4, 1e-5)

    assert select_candidate([(high, 0.2), (low_l2, 0.2)]) == low_l2
    assert select_candidate([(low_l2, 0.2), (low_rate, 0.2)]) == low_rate
    assert select_candidate([(low_rate, 0.2), (high, 0.3)]) == high


def test_lightgcnpp_grid_matches_the_fair_tuning_budget():
    candidates = lightgcnpp_candidates()
    assert len(candidates) == len(LEARNING_RATES) * len(L2_COEFFICIENTS)
    assert len(lightgcnpp_trials()) == len(tuning_trials()) // len(TUNING_MODELS)
    assert len(lightgcnpp_trials()) == len(candidates) * len(TUNING_SEEDS)

    assert Counter(candidate.alpha for candidate in candidates) == {
        value: 3 for value in LIGHTGCNPP_ALPHA_VALUES
    }
    assert Counter(candidate.beta for candidate in candidates) == {
        value: 3 for value in LIGHTGCNPP_BETA_VALUES
    }
    assert Counter(candidate.gamma for candidate in candidates) == {
        value: 3 for value in LIGHTGCNPP_GAMMA_VALUES
    }
    assert len({(candidate.alpha, candidate.beta) for candidate in candidates}) == 9
    assert len({(candidate.alpha, candidate.gamma) for candidate in candidates}) == 9
    assert len({(candidate.beta, candidate.gamma) for candidate in candidates}) == 9


def test_lightgcnpp_candidate_args_include_all_graph_parameters(tmp_path: Path):
    candidate = lightgcnpp_candidates()[0]
    args = candidate.train_args(tmp_path, 1001)

    assert args[args.index("--model") + 1] == LIGHTGCNPP_TUNING_MODEL
    for flag in ("--alpha", "--beta", "--gamma"):
        assert flag in args
    assert candidate.label.startswith(f"{LIGHTGCNPP_TUNING_MODEL}_p0_")
    assert len({trial.output_dir(tmp_path, seed) for trial, seed in lightgcnpp_trials()}) == 18


def test_lightgcnpp_selection_breaks_ties_toward_less_input_pooling():
    low_gamma = TuningCandidate(
        LIGHTGCNPP_TUNING_MODEL, 1e-3, 1e-3, alpha=0.6, beta=-0.1, gamma=0.0
    )
    high_gamma = TuningCandidate(
        LIGHTGCNPP_TUNING_MODEL, 1e-3, 1e-3, alpha=0.6, beta=-0.1, gamma=0.5
    )
    higher_alpha = TuningCandidate(
        LIGHTGCNPP_TUNING_MODEL, 1e-3, 1e-3, alpha=0.75, beta=-0.1, gamma=0.0
    )

    assert select_lightgcnpp_candidate([(high_gamma, 0.2), (low_gamma, 0.2)]) == low_gamma
    assert select_lightgcnpp_candidate([(low_gamma, 0.2), (higher_alpha, 0.2)]) == higher_alpha
    assert select_lightgcnpp_candidate([(low_gamma, 0.1), (high_gamma, 0.2)]) == high_gamma


def make_run(directory, candidate, seed, data, users=None):
    directory.mkdir(parents=True)
    (directory / "best.pt").write_bytes(b"checkpoint fixture")
    config = asdict(
        BPRTrainingConfig(
            learning_rate=candidate.learning_rate, regularization=candidate.regularization
        )
    )
    metrics = {metric.name: 0.2 for metric in DEFAULT_METRICS}
    run = {
        "model": candidate.model,
        "seed": seed,
        "experiment": f"{candidate.model}_p0",
        "target_explicit_negative_proportion": 0.0,
        "regularization_on": "initial",
        "training_config": config,
        "cli": {
            **config,
            "model": candidate.model,
            "seed": seed,
            "explicit_negative_proportion": 0.0,
            "regularization_on": "initial",
            "n_layers": 2,
            "eval_every": 1,
            "patience": 100,
            "alpha": candidate.alpha,
            "beta": candidate.beta,
            "gamma": candidate.gamma,
        },
        "model_config": {
            "embedding_dim": 64,
            "n_layers": 2 if candidate.model.startswith("lightgcn") else None,
            "alpha": candidate.alpha,
            "beta": candidate.beta,
            "gamma": candidate.gamma,
        },
        "split_boundaries": {
            "validation_start": DEFAULT_BOUNDARIES.validation_start.isoformat(),
            "test_start": DEFAULT_BOUNDARIES.test_start.isoformat(),
        },
        "data_sha256": data.fingerprints,
        "manifest_sha256": data.manifest_sha256,
        "checkpoint_sha256": sha256(directory / "best.pt"),
        "git_commit": "fixture",
        "epochs": [{"epoch": i, "n_updates": 1} for i in range(1, 101)],
        "validation_history": [
            {"epoch": i, "ndcg@20": 0.2 if i == 40 else 0.1} for i in range(1, 101)
        ],
        "best_epoch": 40,
        "validation_ndcg@20_at_selection": 0.2,
        "validation": metrics,
        "validation_per_user": {"1": metrics},
    }
    if users is not None:
        run.update(test=metrics, test_per_user={str(user): metrics for user in users})
    write_json(directory / "metrics.json", run)
    return run


@pytest.mark.parametrize("candidate,seed", lightgcnpp_trials()[::2])
def test_lightgcnpp_completed_runs_validate_graph_parameters(tmp_path, candidate, seed):
    data = TuningData({"train.csv": "frozen"}, "manifest", 3, frozenset({1}))
    directory = candidate.output_dir(tmp_path, seed)
    run = make_run(directory, candidate, seed, data)
    record = tune._load_completed(candidate, seed, tmp_path, reused=True, data=data)
    assert record["status"] == "completed"
    run["cli"]["gamma"] = candidate.gamma + 1
    write_json(directory / "metrics.json", run)
    with pytest.raises(ValueError, match=r"cli\.gamma"):
        tune._load_completed(candidate, seed, tmp_path, reused=True, data=data)


def test_ledger_key_accepts_existing_records_without_labels():
    candidate, seed = tuning_trials()[0]
    record = {
        "model": candidate.model,
        "learning_rate": candidate.learning_rate,
        "regularization": candidate.regularization,
        "seed": seed,
    }
    assert tune._sort_key(record) == (candidate.label, seed)


@pytest.fixture
def grid(tmp_path):
    data = TuningData({"train.csv": "frozen"}, "manifest", 3, frozenset({1}))
    root = tmp_path / "tuning"
    records = []
    for candidate, seed in tuning_trials():
        make_run(candidate.output_dir(root, seed), candidate, seed, data)
        records.append(tune._load_completed(candidate, seed, root, reused=True, data=data))
    return root, data, records


def analyzer_args(tmp_path, records, monkeypatch, data):
    ledger = tmp_path / "ledger.json"
    selection = tmp_path / "selection.json"
    report = tmp_path / "report.md"
    write_json(ledger, {"spec": tune._spec(), "trials": records})
    selection.write_bytes(b"previous selection")
    report.write_bytes(b"previous report")
    monkeypatch.setattr(analyze_tuning, "tuning_data", lambda *args: data)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "analyze_tuning",
            "--ledger",
            str(ledger),
            "--selection-output",
            str(selection),
            "--report-output",
            str(report),
            "--tuned-runs",
            str(tmp_path / "final"),
        ],
    )
    return selection, report


@pytest.mark.parametrize("n", [4, 35])
def test_incomplete_grid_preserves_outputs(grid, tmp_path, monkeypatch, n):
    _, data, records = grid
    chosen = records[:2] + records[18:20] if n == 4 else records[:35]
    selection, report = analyzer_args(tmp_path, chosen, monkeypatch, data)
    with pytest.raises(ValueError, match="incomplete tuning grid"):
        analyze_tuning.main()
    assert selection.read_bytes() == b"previous selection"
    assert report.read_bytes() == b"previous report"


def test_full_grid_accepts_best_epoch_before_budget(grid, tmp_path, monkeypatch):
    _, data, records = grid
    selection, report = analyzer_args(tmp_path, records, monkeypatch, data)
    analyze_tuning.main()
    result = json.loads(selection.read_text())
    assert all(len(rows) == 9 for rows in result["aggregates"].values())
    assert result["selected"]["mf_bpr"]["learning_rate"] == 1e-4
    assert "Selected configurations" in report.read_text(encoding="utf-8")


def test_short_pilot_is_not_completed(grid):
    root, data, _ = grid
    candidate, seed = tuning_trials()[0]
    path = candidate.output_dir(root, seed) / "metrics.json"
    run = json.loads(path.read_text())
    run["epochs"] = run["epochs"][:12]
    write_json(path, run)
    with pytest.raises(ValueError, match=r"seed_1001.*completed epochs=12"):
        tune._load_completed(candidate, seed, root, reused=True, data=data)


def test_short_pilot_retries_without_overwriting(grid, monkeypatch):
    root, data, _ = grid
    candidate, seed = tuning_trials()[0]
    path = candidate.output_dir(root, seed) / "metrics.json"
    run = json.loads(path.read_text())
    run["epochs"] = run["epochs"][:12]
    write_json(path, run)
    original = path.read_bytes()

    def train_retry(command, **kwargs):
        output = Path(command[command.index("--device") - 1])
        make_run(output, candidate, seed, data)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(tune.subprocess, "run", train_retry)
    result = tune._run_trial(
        candidate, seed, root=root, log_dir=root / "logs", device="cpu", data=data
    )
    assert result["status"] == "completed"
    assert result["output_dir"].endswith("seed_1001_retry_1")
    assert "completed epochs=12" in result["previous_attempts"][0]["error"]
    assert path.read_bytes() == original


@pytest.mark.parametrize("retry", [False, True])
def test_unfinished_run_does_not_start_duplicate_training(tmp_path, monkeypatch, retry):
    candidate, seed = tuning_trials()[0]
    data = TuningData({}, "manifest", 3, frozenset({1}))
    directory = candidate.output_dir(tmp_path, seed)
    if retry:
        run = make_run(directory, candidate, seed, data)
        run["epochs"] = run["epochs"][:12]
        write_json(directory / "metrics.json", run)
        directory = directory.with_name(f"seed_{seed}_retry_1")
    directory.mkdir(parents=True)
    checkpoint = directory / "best.pt"
    checkpoint.write_bytes(b"in-progress checkpoint")

    def no_training(*args, **kwargs):
        pytest.fail("Unfinished run must not start another training process")

    monkeypatch.setattr(tune.subprocess, "run", no_training)
    result = tune._run_trial(
        candidate, seed, root=tmp_path, log_dir=tmp_path / "logs", device="cpu", data=data
    )
    assert result["status"] == "partial"
    assert result["output_dir"] == str(directory)
    assert checkpoint.read_bytes() == b"in-progress checkpoint"
    assert sorted(directory.parent.iterdir()) == (
        sorted([candidate.output_dir(tmp_path, seed), directory]) if retry else [directory]
    )
    assert not (tmp_path / "logs").exists()


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("failure", ["stage_report", "publish_selection", "publish_report"])
def test_output_failure_preserves_both_files(grid, tmp_path, monkeypatch, existing, failure):
    _, data, records = grid
    selection, report = analyzer_args(tmp_path, records, monkeypatch, data)
    if not existing:
        selection.unlink()
        report.unlink()
    original_stage = analyze_tuning._stage_output
    original_replace = Path.replace

    def stage(path, content):
        if failure == "stage_report" and path == report:
            raise OSError("injected report staging failure")
        return original_stage(path, content)

    def replace(path, target):
        fail_target = selection if failure == "publish_selection" else report
        if failure != "stage_report" and target == fail_target:
            raise OSError("injected publishing failure")
        return original_replace(path, target)

    monkeypatch.setattr(analyze_tuning, "_stage_output", stage)
    monkeypatch.setattr(Path, "replace", replace)
    with pytest.raises(OSError, match="injected"):
        analyze_tuning.main()
    if existing:
        assert selection.read_bytes() == b"previous selection"
        assert report.read_bytes() == b"previous report"
    else:
        assert not selection.exists()
        assert not report.exists()
    assert not list(tmp_path.glob(".selection.json.*"))
    assert not list(tmp_path.glob(".report.md.*"))


def test_report_directory_preserves_selection(grid, tmp_path, monkeypatch):
    _, data, records = grid
    selection, report = analyzer_args(tmp_path, records, monkeypatch, data)
    report.unlink()
    report.mkdir()
    with pytest.raises(IsADirectoryError, match="not a regular file"):
        analyze_tuning.main()
    assert selection.read_bytes() == b"previous selection"
    assert report.is_dir()


def test_output_paths_must_differ(tmp_path):
    path = tmp_path / "report"
    path.write_bytes(b"original")
    with pytest.raises(ValueError, match="different output paths"):
        analyze_tuning._write_outputs(path, {"selected": {}}, path, "new report")
    assert path.read_bytes() == b"original"


@pytest.mark.parametrize(
    "change,match",
    [
        ("duplicate", "duplicate tuning combination"),
        ("ledger", "ledger.validation"),
        ("data", "data_sha256"),
        ("test", "contains test metrics"),
        ("history", "epoch history"),
        ("updates", "n_updates"),
    ],
)
def test_invalid_grid_artifacts(grid, change, match):
    _, data, records = grid
    path = Path(records[0]["output_dir"]) / "metrics.json"
    run = json.loads(path.read_text())
    if change == "duplicate":
        records[-1] = records[0]
    elif change == "ledger":
        records[0]["validation"]["ndcg@20"] = 0.8
    elif change == "data":
        run["data_sha256"] = {}
    elif change == "test":
        run["test"] = {}
    elif change == "history":
        run["epochs"][-1]["epoch"] = 99
    elif change == "updates":
        run["epochs"][0]["n_updates"] = 2
    write_json(path, run)
    with pytest.raises(ValueError, match=match):
        validate_ledger(records, data)


@pytest.mark.parametrize("change", [None, "lr", "patience", "one_user", "wrong_ids"])
def test_final_results_validate_before_publication(grid, tmp_path, monkeypatch, change):
    _, data, records = grid
    selection, report = analyzer_args(tmp_path, records, monkeypatch, data)
    users = set(range(1, 774))
    monkeypatch.setattr(
        analyze_tuning,
        "load_processed_splits",
        lambda path: SimpleNamespace(train=None, catalog_ids=[]),
    )
    monkeypatch.setattr(analyze_tuning, "_evaluation_split", lambda splits: None)
    monkeypatch.setattr(analyze_tuning.Popularity, "from_train", lambda *args: None)
    monkeypatch.setattr(
        analyze_tuning, "evaluate_per_user", lambda *args, **kwargs: dict.fromkeys(users)
    )
    for model in TUNING_MODELS:
        for seed in (42, 43, 44):
            candidate = TuningCandidate(model, 1e-4, 1e-5)
            directory = analyze_tuning._tuned_run_dir(tmp_path / "final", model, seed)
            make_run(directory, candidate, seed, data, users)
    path = analyze_tuning._tuned_run_dir(tmp_path / "final", "mf_bpr", 42) / "metrics.json"
    run = json.loads(path.read_text())
    if change == "lr":
        run["cli"]["learning_rate"] = run["training_config"]["learning_rate"] = 1e-3
    elif change == "patience":
        run["cli"]["patience"] = 10
    elif change == "one_user":
        run["test_per_user"] = {"1": run["test_per_user"]["1"]}
    elif change == "wrong_ids":
        run["test_per_user"]["9999"] = run["test_per_user"].pop("1")
    write_json(path, run)
    if change is None:
        analyze_tuning.main()
        assert "Fair-tuning test comparison" in report.read_text(encoding="utf-8")
        assert "patience 10" in report.read_text(encoding="utf-8")
    else:
        with pytest.raises(ValueError, match="seed_42"):
            analyze_tuning.main()
        assert selection.read_bytes() == b"previous selection"
        assert report.read_bytes() == b"previous report"


def test_checkpoint_tampering_is_rejected(grid):
    root, data, _ = grid
    candidate, seed = tuning_trials()[0]
    directory = candidate.output_dir(root, seed)
    (directory / "best.pt").write_bytes(b"changed checkpoint")
    with pytest.raises(ValueError, match="checkpoint_sha256"):
        validate_run(directory, candidate, seed, data)


def test_validation_cohort_must_match_canonical_users(grid):
    root, data, _ = grid
    candidate, seed = tuning_trials()[0]
    directory = candidate.output_dir(root, seed)
    path = directory / "metrics.json"
    run = json.loads(path.read_text())
    run["validation_per_user"]["2"] = run["validation_per_user"].pop("1")
    write_json(path, run)
    with pytest.raises(ValueError, match=r"validation.*missing IDs"):
        validate_run(directory, candidate, seed, data)


def test_missing_finals_preserve_published_test_report(grid, tmp_path, monkeypatch):
    _, data, records = grid
    selection, report = analyzer_args(tmp_path, records, monkeypatch, data)
    previous = "Paired tuned LightGCN minus tuned MF on test NDCG@20:\nverified results\n"
    report.write_text(previous, encoding="utf-8")
    with pytest.raises(ValueError, match="preserving the completed test report"):
        analyze_tuning.main()
    assert report.read_text(encoding="utf-8") == previous
    assert selection.read_bytes() == b"previous selection"
