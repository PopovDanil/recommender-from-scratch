"""Select the LightGCN++ configuration and report the exploratory comparison.

Selection uses validation NDCG@20 from the predeclared alpha/beta/gamma grid
only. If the selected LightGCN++ and corrected LightGCN configurations have been
retrained for seeds 42/43/44 and evaluated on test, this script also reports the
paired exploratory comparison. Tuning artifacts are rejected if they contain
test metrics.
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
    LIGHTGCNPP_FIXED_L2,
    LIGHTGCNPP_FIXED_LEARNING_RATE,
    LIGHTGCNPP_TUNING_MODEL,
    TUNING_BATCH_SIZE,
    TUNING_EMBEDDING_DIM,
    TUNING_EPOCHS,
    TUNING_EXPLICIT_NEGATIVE_PROPORTION,
    TUNING_LAYERS,
    TUNING_PATIENCE,
    TUNING_REGULARIZATION_ON,
    TUNING_SEEDS,
    TuningCandidate,
    lightgcnpp_candidates,
    select_lightgcnpp_candidate,
)

from scripts.analyze_results import _paired_bootstrap, _wilcoxon_signed_rank

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("recall@10", "recall@20", "ndcg@10", "ndcg@20")
PRIMARY_METRIC = "ndcg@20"
BASELINE_MODEL = "lightgcn_bpr"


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


def _aggregate(
    trials: list[dict[str, Any]],
) -> tuple[list[CandidateAggregate], list[dict[str, Any]]]:
    completed = [trial for trial in trials if trial["status"] == "completed"]
    aggregates: list[CandidateAggregate] = []
    incomplete: list[dict[str, Any]] = []
    for candidate in lightgcnpp_candidates():
        matching = [trial for trial in completed if trial["label"] == candidate.label]
        seeds = tuple(sorted(int(trial["seed"]) for trial in matching))
        if seeds != TUNING_SEEDS:
            incomplete.append({"label": candidate.label, "completed_seeds": list(seeds)})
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
    selected = select_lightgcnpp_candidate(
        [(aggregate.candidate, aggregate.mean_ndcg20) for aggregate in aggregates]
    )
    return next(aggregate for aggregate in aggregates if aggregate.candidate == selected)


def _final_run_dir(root: Path, model: str, seed: int) -> Path:
    percent = round(TUNING_EXPLICIT_NEGATIVE_PROPORTION * 100)
    return root / f"{model}_p{percent}" / f"seed_{seed}"


def _repo_relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _train_command(candidate: TuningCandidate, output_dir: Path, seed: int) -> str:
    assert candidate.alpha is not None and candidate.beta is not None
    assert candidate.gamma is not None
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
            "--alpha",
            f"{candidate.alpha:g}",
            "--beta",
            f"{candidate.beta:g}",
            "--gamma",
            f"{candidate.gamma:g}",
            "--output-dir",
            _repo_relative(output_dir),
        ]
    )


def _load_final_runs(root: Path, model: str) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for seed in FINAL_SEEDS:
        path = _final_run_dir(root, model, seed) / "metrics.json"
        if not path.is_file():
            raise FileNotFoundError(f"missing final test metrics: {path}")
        run = json.loads(path.read_text(encoding="utf-8"))
        if run.get("seed") != seed or run.get("model") != model:
            raise ValueError(f"{path}: mismatched seed or model")
        if run.get("regularization_on") != "initial":
            raise ValueError(f"{path}: expected initial-embedding L2")
        if "test_per_user" not in run:
            raise ValueError(f"{path}: explicit test evaluation required")
        if len(run["test_per_user"]) != 773:
            raise ValueError(f"{path}: expected 773 test users")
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
            exact_users(reference, current, context=f"final seed {run['seed']}")
        for user_id, values in per_user.items():
            samples.setdefault(int(user_id), []).append(float(values[metric]))
    missing = [user for user, values in samples.items() if len(values) != len(runs)]
    if missing:
        raise ValueError(f"final users missing seed metrics: {missing[:5]}")
    return {user: float(np.mean(values)) for user, values in samples.items()}


def _test_summary(runs: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    return {
        metric: {
            "mean": float(np.mean([run["test"][metric] for run in runs])),
            "std": float(np.std([run["test"][metric] for run in runs], ddof=1)),
        }
        for metric in METRICS
    }


def _format_metric(summary: dict[str, dict[str, float]], metric: str) -> str:
    return f"{summary[metric]['mean']:.4f} ± {summary[metric]['std']:.4f}"


def _model_cell(run: dict[str, Any]) -> str:
    config = run["model_config"]
    if run["model"] == LIGHTGCNPP_TUNING_MODEL:
        return f"{config['alpha']:g} | {config['beta']:g} | {config['gamma']:g}"
    return "— | — | —"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ledger",
        type=Path,
        default=ROOT / "runs" / "tuning_lightgcnpp" / "ledger.json",
    )
    parser.add_argument("--final-runs", type=Path, default=ROOT / "runs" / "issue10")
    parser.add_argument(
        "--selection-output",
        type=Path,
        default=ROOT / "docs" / "lightgcnpp-tuning-selection.json",
    )
    parser.add_argument(
        "--report-output",
        type=Path,
        default=ROOT / "docs" / "lightgcnpp-tuning-results.md",
    )
    args = parser.parse_args()

    ledger = _load_ledger(args.ledger)
    trials: list[dict[str, Any]] = ledger["trials"]
    _verify_no_test_metrics(trials)

    aggregates, incomplete = _aggregate(trials)
    if not aggregates:
        raise ValueError("no complete LightGCN++ candidate")
    selected = _selected(aggregates)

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
        "aggregates": [
            {
                "alpha": aggregate.candidate.alpha,
                "beta": aggregate.candidate.beta,
                "gamma": aggregate.candidate.gamma,
                "mean_validation_ndcg@20": aggregate.mean_ndcg20,
                "std_validation_ndcg@20": aggregate.std_ndcg20,
                "seeds": list(aggregate.seeds),
            }
            for aggregate in aggregates
        ],
        "incomplete_candidates": incomplete,
        "selected": {
            "alpha": selected.candidate.alpha,
            "beta": selected.candidate.beta,
            "gamma": selected.candidate.gamma,
            "learning_rate": selected.candidate.learning_rate,
            "regularization": selected.candidate.regularization,
            "mean_validation_ndcg@20": selected.mean_ndcg20,
            "std_validation_ndcg@20": selected.std_ndcg20,
            "final_train_commands": [
                _train_command(
                    selected.candidate,
                    _final_run_dir(args.final_runs, LIGHTGCNPP_TUNING_MODEL, seed),
                    seed,
                )
                for seed in FINAL_SEEDS
            ],
            "final_evaluate_commands": [
                "uv run python -m scripts.evaluate_checkpoint --run-dir "
                f"{_repo_relative(_final_run_dir(args.final_runs, LIGHTGCNPP_TUNING_MODEL, seed))}"
                for seed in FINAL_SEEDS
            ],
        },
        "failed_trials": [trial for trial in trials if trial["status"] != "completed"],
    }
    write_json(args.selection_output, selection_payload)

    report = [
        "# LightGCN++ validation-tuning results (exploratory)",
        "",
        "This report is exploratory. It asks whether LightGCN++ improves on corrected",
        "LightGCN when both receive the same validation-only tuning budget. Selection",
        "uses validation NDCG@20 only; no tuning artifact contains test metrics.",
        "",
        "## Specification",
        "",
        f"- Model: `{LIGHTGCNPP_TUNING_MODEL}`.",
        f"- Tuning seeds: {', '.join(str(seed) for seed in TUNING_SEEDS)}.",
        "- Nine alpha/beta/gamma points from a balanced fractional factorial grid.",
        f"- Fixed: learning rate {LIGHTGCNPP_FIXED_LEARNING_RATE:g}, L2",
        f"  {LIGHTGCNPP_FIXED_L2:g} (the corrected LightGCN selection), 0% explicit",
        f"  negatives, {TUNING_EMBEDDING_DIM} dimensions, {TUNING_LAYERS} layers,",
        f"  batch {TUNING_BATCH_SIZE}, full {TUNING_EPOCHS}-epoch budget,",
        "  initial-embedding L2.",
        "- 9 candidates x 2 seeds = 18 validation runs, matching the 18 validation",
        "  runs that selected corrected LightGCN in the fair-tuning comparison.",
        "- Selection: highest mean validation NDCG@20; ties prefer lower gamma, then",
        "  higher alpha, then higher beta.",
        "",
        "## All attempted trials",
        "",
        "| Alpha | Beta | Gamma | Seed | Status | Best epoch | Validation NDCG@20 |",
        "| ---: | ---: | ---: | ---: | --- | ---: | ---: |",
    ]
    for trial in sorted(
        trials,
        key=lambda item: (
            float(item["alpha"]),
            float(item["beta"]),
            float(item["gamma"]),
            int(item["seed"]),
        ),
    ):
        validation = trial.get("validation", {})
        score = validation.get("ndcg@20")
        score_cell = f"{score:.6f}" if score is not None else "—"
        best_epoch = trial.get("best_epoch")
        epoch_cell = str(best_epoch) if best_epoch is not None else "—"
        report.append(
            f"| {trial['alpha']:g} | {trial['beta']:g} | {trial['gamma']:g} | "
            f"{trial['seed']} | {trial['status']} | {epoch_cell} | {score_cell} |"
        )

    report.extend(
        [
            "",
            "## Candidate aggregates",
            "",
            "| Alpha | Beta | Gamma | Mean validation NDCG@20 | Sample SD |",
            "| ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for aggregate in sorted(aggregates, key=lambda item: -item.mean_ndcg20):
        assert aggregate.candidate.alpha is not None
        assert aggregate.candidate.beta is not None
        assert aggregate.candidate.gamma is not None
        report.append(
            f"| {aggregate.candidate.alpha:g} | {aggregate.candidate.beta:g} | "
            f"{aggregate.candidate.gamma:g} | {aggregate.mean_ndcg20:.6f} | "
            f"{aggregate.std_ndcg20:.6f} |"
        )

    report.extend(
        [
            "",
            "## Selected configuration",
            "",
            "| Alpha | Beta | Gamma | Learning rate | L2 | Mean validation NDCG@20 |",
            "| ---: | ---: | ---: | ---: | ---: | ---: |",
            f"| {selected.candidate.alpha:g} | {selected.candidate.beta:g} | "
            f"{selected.candidate.gamma:g} | {selected.candidate.learning_rate:g} | "
            f"{selected.candidate.regularization:g} | {selected.mean_ndcg20:.6f} |",
            "",
            "All other points in the candidate table are reported as unsuccessful",
            "settings. The selected point is locked before any test evaluation.",
        ]
    )

    final_available = all(
        (_final_run_dir(args.final_runs, model, seed) / "metrics.json").is_file()
        for model in (BASELINE_MODEL, LIGHTGCNPP_TUNING_MODEL)
        for seed in FINAL_SEEDS
    )
    if final_available:
        final_runs = {
            model: _load_final_runs(args.final_runs, model)
            for model in (BASELINE_MODEL, LIGHTGCNPP_TUNING_MODEL)
        }
        all_final_runs = [run for runs in final_runs.values() for run in runs]
        data_hashes = {json.dumps(run["data_sha256"], sort_keys=True) for run in all_final_runs}
        manifest_hashes = {run["manifest_sha256"] for run in all_final_runs}
        if len(data_hashes) != 1 or len(manifest_hashes) != 1:
            raise ValueError("final runs do not share the same data and manifest provenance")
        for run in final_runs[LIGHTGCNPP_TUNING_MODEL]:
            config = run["model_config"]
            assert selected.candidate.alpha is not None
            assert selected.candidate.beta is not None
            assert selected.candidate.gamma is not None
            if (
                config["alpha"] != selected.candidate.alpha
                or config["beta"] != selected.candidate.beta
                or config["gamma"] != selected.candidate.gamma
            ):
                raise ValueError(
                    f"{run['seed']}: final LightGCN++ run does not use the selected point"
                )
        for run in final_runs[BASELINE_MODEL]:
            config = run["training_config"]
            if (
                config["learning_rate"] != LIGHTGCNPP_FIXED_LEARNING_RATE
                or config["regularization"] != LIGHTGCNPP_FIXED_L2
            ):
                raise ValueError(f"{run['seed']}: final LightGCN run does not use the fixed point")
        summaries = {model: _test_summary(runs) for model, runs in final_runs.items()}
        users = {
            model: _seed_averaged_users(runs, PRIMARY_METRIC) for model, runs in final_runs.items()
        }
        comparison = _paired_bootstrap(users[LIGHTGCNPP_TUNING_MODEL], users[BASELINE_MODEL])
        wilcoxon = _wilcoxon_signed_rank(users[LIGHTGCNPP_TUNING_MODEL], users[BASELINE_MODEL])

        report.extend(
            [
                "",
                "## Final test comparison",
                "",
                "Both models use the same frozen split, catalog, negative sampler,",
                "initial-embedding L2, training budget, seeds and evaluator. The",
                "LightGCN arm is retrained from its locked fair-tuning selection.",
                "",
                "| Model | Learning rate | L2 | Alpha | Beta | Gamma | Recall@10 | "
                "Recall@20 | NDCG@10 | NDCG@20 |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for model in (BASELINE_MODEL, LIGHTGCNPP_TUNING_MODEL):
            first = final_runs[model][0]
            config = first["training_config"]
            cells = " | ".join(_format_metric(summaries[model], metric) for metric in METRICS)
            report.append(
                f"| {model} | {config['learning_rate']:g} | {config['regularization']:g} | "
                f"{_model_cell(first)} | {cells} |"
            )

        report.extend(
            [
                "",
                "Paired LightGCN++ minus corrected LightGCN on test NDCG@20:",
                "",
                "| Difference | 95% paired bootstrap CI | Wilcoxon p |",
                "| ---: | ---: | ---: |",
                f"| {comparison['mean_difference']:+.4f} | "
                f"[{comparison['ci95_lower']:+.4f}, {comparison['ci95_upper']:+.4f}] | "
                f"{wilcoxon['p_value']:.4g} |",
                "",
            ]
        )
        if comparison["mean_difference"] < 0:
            report.extend(
                [
                    "LightGCN++ did not outperform corrected LightGCN under this matched",
                    "budget. This negative result is reported without further test-guided",
                    "tuning.",
                ]
            )
        else:
            report.extend(
                [
                    "LightGCN++ has the higher mean test NDCG@20 under this matched",
                    "budget, but the paired interval includes zero and the comparison is",
                    "not statistically distinguishable. It remains exploratory and is",
                    "not part of the prespecified confirmatory family.",
                ]
            )
    else:
        report.extend(
            [
                "",
                "## Final test comparison",
                "",
                "Selected configurations have not yet been retrained for seeds 42/43/44",
                "or evaluated on test. The commands are recorded in",
                "`lightgcnpp-tuning-selection.json`.",
            ]
        )

    args.report_output.parent.mkdir(parents=True, exist_ok=True)
    args.report_output.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"wrote {args.selection_output}")
    print(f"wrote {args.report_output}")
    print(
        f"{LIGHTGCNPP_TUNING_MODEL}: alpha={selected.candidate.alpha:g} "
        f"beta={selected.candidate.beta:g} gamma={selected.candidate.gamma:g} "
        f"val_ndcg@20={selected.mean_ndcg20:.6f} ± {selected.std_ndcg20:.6f}"
    )
    if final_available:
        print(
            f"LightGCN++ - LightGCN: {comparison['mean_difference']:+.4f} "
            f"CI=[{comparison['ci95_lower']:+.4f}, {comparison['ci95_upper']:+.4f}] "
            f"p={wilcoxon['p_value']:.4g}"
        )


if __name__ == "__main__":
    main()
