"""Select tuned configurations and report the fair-tuning comparison.

Selection uses validation NDCG@20 from the predeclared grid only. If the selected
configurations have been retrained for seeds 42/43/44 and evaluated on test, this
script also reports the separate fair-tuning test comparison. The controlled
comparison is read from ``docs/analysis.json`` and is not mixed with it.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
from src.evaluation.paired import exact_users
from src.training.artifacts import write_json
from src.tuning import (
    FINAL_SEEDS,
    L2_COEFFICIENTS,
    LEARNING_RATES,
    TUNING_BATCH_SIZE,
    TUNING_EMBEDDING_DIM,
    TUNING_EPOCHS,
    TUNING_EXPLICIT_NEGATIVE_PROPORTION,
    TUNING_LAYERS,
    TUNING_MODELS,
    TUNING_PATIENCE,
    TUNING_REGULARIZATION_ON,
    TUNING_SEEDS,
    TuningCandidate,
    select_candidate,
)

from scripts.analyze_results import _paired_bootstrap, _wilcoxon_signed_rank

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("recall@10", "recall@20", "ndcg@10", "ndcg@20")
PRIMARY_METRIC = "ndcg@20"


@dataclass(frozen=True)
class CandidateAggregate:
    candidate: TuningCandidate
    mean_ndcg20: float
    std_ndcg20: float
    seeds: tuple[int, ...]


def _load_ledger(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"missing tuning ledger: {path}")
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def _verify_no_test_metrics(trials: list[dict[str, Any]]) -> None:
    for trial in trials:
        if trial["status"] != "completed":
            continue
        path = Path(trial["output_dir"]) / "metrics.json"
        if not path.is_file():
            raise FileNotFoundError(f"missing tuning metrics: {path}")
        run = json.loads(path.read_text(encoding="utf-8"))
        if "test" in run or "test_per_user" in run:
            raise ValueError(f"tuning artifact contains test metrics: {path}")


def _candidate(model: str, learning_rate: float, regularization: float) -> TuningCandidate:
    return TuningCandidate(model, learning_rate, regularization)


def _aggregate(
    trials: list[dict[str, Any]],
    model: str,
) -> tuple[list[CandidateAggregate], list[dict[str, Any]]]:
    completed = [trial for trial in trials if trial["status"] == "completed"]
    aggregates: list[CandidateAggregate] = []
    incomplete: list[dict[str, Any]] = []
    for learning_rate in LEARNING_RATES:
        for regularization in L2_COEFFICIENTS:
            candidate = _candidate(model, learning_rate, regularization)
            matching = [
                trial
                for trial in completed
                if trial["model"] == model
                and trial["learning_rate"] == learning_rate
                and trial["regularization"] == regularization
            ]
            seeds = tuple(sorted(int(trial["seed"]) for trial in matching))
            if seeds != TUNING_SEEDS:
                incomplete.append(
                    {
                        "model": model,
                        "learning_rate": learning_rate,
                        "regularization": regularization,
                        "completed_seeds": list(seeds),
                    }
                )
                continue
            values = [float(trial["validation"]["ndcg@20"]) for trial in matching]
            aggregates.append(
                CandidateAggregate(
                    candidate=candidate,
                    mean_ndcg20=float(np.mean(values)),
                    std_ndcg20=float(np.std(values, ddof=1)),
                    seeds=seeds,
                )
            )
    return aggregates, incomplete


def _selected(aggregates: list[CandidateAggregate]) -> CandidateAggregate:
    selected = select_candidate(
        [(aggregate.candidate, aggregate.mean_ndcg20) for aggregate in aggregates]
    )
    return next(aggregate for aggregate in aggregates if aggregate.candidate == selected)


def _tuned_run_dir(root: Path, model: str, seed: int) -> Path:
    percent = round(TUNING_EXPLICIT_NEGATIVE_PROPORTION * 100)
    return root / f"{model}_tuned_p{percent}" / f"seed_{seed}"


def _repo_relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _train_command(candidate: TuningCandidate, output_dir: Path, seed: int) -> str:
    return " ".join(
        [
            "uv",
            "run",
            "python",
            "-m",
            "scripts.train",
            "--model",
            candidate.model,
            "--explicit-negative-proportion",
            str(TUNING_EXPLICIT_NEGATIVE_PROPORTION),
            "--seed",
            str(seed),
            "--learning-rate",
            f"{candidate.learning_rate:g}",
            "--regularization",
            f"{candidate.regularization:g}",
            "--embedding-dim",
            str(TUNING_EMBEDDING_DIM),
            "--n-layers",
            str(TUNING_LAYERS),
            "--batch-size",
            str(TUNING_BATCH_SIZE),
            "--epochs",
            str(TUNING_EPOCHS),
            "--patience",
            str(TUNING_PATIENCE),
            "--regularization-on",
            TUNING_REGULARIZATION_ON,
            "--output-dir",
            _repo_relative(output_dir),
        ]
    )


def _load_tuned_test_runs(root: Path, model: str) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for seed in FINAL_SEEDS:
        path = _tuned_run_dir(root, model, seed) / "metrics.json"
        if not path.is_file():
            raise FileNotFoundError(f"missing tuned test metrics: {path}")
        run = json.loads(path.read_text(encoding="utf-8"))
        if run.get("seed") != seed or run.get("model") != model:
            raise ValueError(f"{path}: mismatched seed or model")
        if "test_per_user" not in run:
            raise ValueError(f"{path}: explicit test evaluation required")
        runs.append(run)
    return runs


def _seed_averaged_users(runs: list[dict[str, Any]], metric: str) -> dict[int, float]:
    samples: dict[int, list[float]] = {}
    reference: set[int] | None = None
    for run in runs:
        per_user = run["test_per_user"]
        current = {int(user_id) for user_id in per_user}
        if reference is None:
            reference = current
        else:
            exact_users(reference, current, context=f"tuned seed {run['seed']}")
        for user_id, values in per_user.items():
            samples.setdefault(int(user_id), []).append(float(values[metric]))
    missing = [user for user, values in samples.items() if len(values) != len(runs)]
    if missing:
        raise ValueError(f"tuned users missing seed metrics: {missing[:5]}")
    return {user: float(np.mean(values)) for user, values in samples.items()}


def _test_summary(runs: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    return {
        metric: {
            "mean": float(np.mean([run["test"][metric] for run in runs])),
            "std": float(np.std([run["test"][metric] for run in runs], ddof=1)),
        }
        for metric in METRICS
    }


def _controlled_metric(analysis: dict[str, Any], experiment: str, metric: str) -> float:
    value = analysis["aggregates"][experiment]["test"][metric]["mean"]
    return float(value)


def _format_metric(summary: dict[str, dict[str, float]], metric: str) -> str:
    return f"{summary[metric]['mean']:.4f} ± {summary[metric]['std']:.4f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, default=ROOT / "runs" / "tuning" / "ledger.json")
    parser.add_argument("--tuned-runs", type=Path, default=ROOT / "runs" / "tuned")
    parser.add_argument(
        "--analysis",
        type=Path,
        default=ROOT / "docs" / "analysis.json",
    )
    parser.add_argument(
        "--selection-output",
        type=Path,
        default=ROOT / "docs" / "tuning-selection.json",
    )
    parser.add_argument(
        "--report-output",
        type=Path,
        default=ROOT / "docs" / "tuning-results.md",
    )
    args = parser.parse_args()

    ledger = _load_ledger(args.ledger)
    trials: list[dict[str, Any]] = ledger["trials"]
    _verify_no_test_metrics(trials)

    aggregates: dict[str, list[CandidateAggregate]] = {}
    incomplete: dict[str, list[dict[str, Any]]] = {}
    selected: dict[str, CandidateAggregate] = {}
    for model in TUNING_MODELS:
        model_aggregates, model_incomplete = _aggregate(trials, model)
        if not model_aggregates:
            raise ValueError(f"{model}: no complete candidate")
        aggregates[model] = model_aggregates
        incomplete[model] = model_incomplete
        selected[model] = _selected(model_aggregates)

    provenance = {
        "git_commit": next(
            (trial.get("git_commit") for trial in trials if trial["status"] == "completed"),
            None,
        ),
        "manifest_sha256": next(
            (trial.get("manifest_sha256") for trial in trials if trial["status"] == "completed"),
            None,
        ),
        "data_sha256": next(
            (trial.get("data_sha256") for trial in trials if trial["status"] == "completed"),
            None,
        ),
    }

    selection_payload = {
        "spec": ledger["spec"],
        "ledger": _repo_relative(args.ledger),
        "provenance": provenance,
        "aggregates": {
            model: [
                {
                    "learning_rate": aggregate.candidate.learning_rate,
                    "regularization": aggregate.candidate.regularization,
                    "mean_validation_ndcg@20": aggregate.mean_ndcg20,
                    "std_validation_ndcg@20": aggregate.std_ndcg20,
                    "seeds": list(aggregate.seeds),
                }
                for aggregate in model_aggregates
            ]
            for model, model_aggregates in aggregates.items()
        },
        "incomplete_candidates": incomplete,
        "selected": {
            model: {
                "learning_rate": aggregate.candidate.learning_rate,
                "regularization": aggregate.candidate.regularization,
                "mean_validation_ndcg@20": aggregate.mean_ndcg20,
                "std_validation_ndcg@20": aggregate.std_ndcg20,
                "final_train_commands": [
                    _train_command(
                        aggregate.candidate,
                        _tuned_run_dir(args.tuned_runs, model, seed),
                        seed,
                    )
                    for seed in FINAL_SEEDS
                ],
                "final_evaluate_commands": [
                    "uv run python -m scripts.evaluate_checkpoint "
                    f"--run-dir {_repo_relative(_tuned_run_dir(args.tuned_runs, model, seed))}"
                    for seed in FINAL_SEEDS
                ],
            }
            for model, aggregate in selected.items()
        },
        "failed_trials": [trial for trial in trials if trial["status"] != "completed"],
    }
    write_json(args.selection_output, selection_payload)

    report = [
        "# Fair validation-tuning results",
        "",
        "This report answers the equal-tuning-budget question. It is separate from",
        "the controlled comparison in `results.md`, which fixes the same",
        "hyperparameters for both models. Selection here uses validation NDCG@20",
        "only; test metrics are absent from every tuning artifact.",
        "",
        "## Specification",
        "",
        f"- Models: {', '.join(TUNING_MODELS)}.",
        f"- Learning rates: {', '.join(f'{value:g}' for value in LEARNING_RATES)}.",
        f"- L2 coefficients: {', '.join(f'{value:g}' for value in L2_COEFFICIENTS)}.",
        f"- Tuning seeds: {', '.join(str(seed) for seed in TUNING_SEEDS)}.",
        "- 9 candidates x 2 seeds = 18 validation runs per model, 36 total.",
        "- Fixed: 0% explicit negatives, 64 dimensions, 2 layers, batch 8192,",
        f"  full {TUNING_EPOCHS}-epoch budget, initial-embedding L2.",
        "- Selection: highest mean validation NDCG@20; ties prefer lower L2,",
        "  then lower learning rate.",
        "",
        "## All attempted trials",
        "",
        "| Model | Learning rate | L2 | Seed | Status | Best epoch | Validation NDCG@20 |",
        "| --- | ---: | ---: | ---: | --- | ---: | ---: |",
    ]
    for trial in sorted(
        trials,
        key=lambda item: (
            item["model"],
            item["learning_rate"],
            item["regularization"],
            item["seed"],
        ),
    ):
        validation = trial.get("validation", {})
        score = validation.get("ndcg@20")
        score_cell = f"{score:.6f}" if score is not None else "—"
        best_epoch = trial.get("best_epoch")
        epoch_cell = str(best_epoch) if best_epoch is not None else "—"
        report.append(
            f"| {trial['model']} | {trial['learning_rate']:g} | "
            f"{trial['regularization']:g} | {trial['seed']} | {trial['status']} | "
            f"{epoch_cell} | {score_cell} |"
        )

    report.extend(
        [
            "",
            "## Candidate aggregates",
            "",
            "| Model | Learning rate | L2 | Mean validation NDCG@20 | Sample SD |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for model, model_aggregates in aggregates.items():
        for aggregate in sorted(
            model_aggregates,
            key=lambda item: (-item.mean_ndcg20, item.candidate.regularization),
        ):
            report.append(
                f"| {model} | {aggregate.candidate.learning_rate:g} | "
                f"{aggregate.candidate.regularization:g} | {aggregate.mean_ndcg20:.6f} | "
                f"{aggregate.std_ndcg20:.6f} |"
            )

    report.extend(
        [
            "",
            "## Selected configurations",
            "",
            "| Model | Learning rate | L2 | Mean validation NDCG@20 |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for model, aggregate in selected.items():
        report.append(
            f"| {model} | {aggregate.candidate.learning_rate:g} | "
            f"{aggregate.candidate.regularization:g} | {aggregate.mean_ndcg20:.6f} |"
        )

    tuned_available = all(
        (_tuned_run_dir(args.tuned_runs, model, seed) / "metrics.json").is_file()
        for model in TUNING_MODELS
        for seed in FINAL_SEEDS
    )
    if tuned_available:
        analysis = json.loads(args.analysis.read_text(encoding="utf-8"))
        tuned_runs = {
            model: _load_tuned_test_runs(args.tuned_runs, model) for model in TUNING_MODELS
        }
        tuned_summary = {model: _test_summary(runs) for model, runs in tuned_runs.items()}
        tuned_users = {
            model: _seed_averaged_users(runs, PRIMARY_METRIC) for model, runs in tuned_runs.items()
        }
        comparison = _paired_bootstrap(tuned_users["lightgcn_bpr"], tuned_users["mf_bpr"])
        wilcoxon = _wilcoxon_signed_rank(tuned_users["lightgcn_bpr"], tuned_users["mf_bpr"])
        report.extend(
            [
                "",
                "## Fair-tuning test comparison",
                "",
                "Each model uses its own selected hyperparameters. The controlled",
                "comparison is shown for context but is a different question and is",
                "not pooled with these numbers.",
                "",
                "| Comparison | MF test NDCG@20 | LightGCN test NDCG@20 |",
                "| --- | ---: | ---: |",
                "| Controlled (LR 1e-3, L2 1e-5) | "
                f"{_controlled_metric(analysis, 'mf_bpr_p0', PRIMARY_METRIC):.4f} | "
                f"{_controlled_metric(analysis, 'lightgcn_bpr_p0', PRIMARY_METRIC):.4f} |",
                "| Fair tuning (selected per model) | "
                f"{tuned_summary['mf_bpr'][PRIMARY_METRIC]['mean']:.4f} | "
                f"{tuned_summary['lightgcn_bpr'][PRIMARY_METRIC]['mean']:.4f} |",
                "",
                "| Model | Selected LR | Selected L2 | Test NDCG@20 |",
                "| --- | ---: | ---: | ---: |",
                f"| MF + BPR | {selected['mf_bpr'].candidate.learning_rate:g} | "
                f"{selected['mf_bpr'].candidate.regularization:g} | "
                f"{_format_metric(tuned_summary['mf_bpr'], PRIMARY_METRIC)} |",
                f"| LightGCN + BPR | {selected['lightgcn_bpr'].candidate.learning_rate:g} | "
                f"{selected['lightgcn_bpr'].candidate.regularization:g} | "
                f"{_format_metric(tuned_summary['lightgcn_bpr'], PRIMARY_METRIC)} |",
                "",
                "Paired tuned LightGCN minus tuned MF on test NDCG@20:",
                "",
                "| Difference | 95% paired bootstrap CI | Wilcoxon p |",
                "| ---: | ---: | ---: |",
                f"| {comparison['mean_difference']:+.4f} | "
                f"[{comparison['ci95_lower']:+.4f}, {comparison['ci95_upper']:+.4f}] | "
                f"{wilcoxon['p_value']:.4g} |",
                "",
                "The fair-tuning comparison asks what each model reaches after its own",
                "validation search. The controlled comparison remains the basis for",
                "attributing an effect to graph propagation.",
            ]
        )
    else:
        report.extend(
            [
                "",
                "## Fair-tuning test comparison",
                "",
                "Selected configurations have not yet been retrained for seeds 42/43/44",
                "or evaluated on test. The commands are recorded in",
                "`tuning-selection.json`.",
            ]
        )

    args.report_output.parent.mkdir(parents=True, exist_ok=True)
    args.report_output.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"wrote {args.selection_output}")
    print(f"wrote {args.report_output}")
    for model, aggregate in selected.items():
        print(
            f"{model}: lr={aggregate.candidate.learning_rate:g} "
            f"l2={aggregate.candidate.regularization:g} "
            f"val_ndcg@20={aggregate.mean_ndcg20:.6f} "
            f"± {aggregate.std_ndcg20:.6f}"
        )
    if tuned_available:
        print(
            f"tuned LightGCN - MF: {comparison['mean_difference']:+.4f} "
            f"CI=[{comparison['ci95_lower']:+.4f}, {comparison['ci95_upper']:+.4f}] "
            f"p={wilcoxon['p_value']:.4g}"
        )


if __name__ == "__main__":
    main()
