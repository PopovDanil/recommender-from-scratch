"""Replay train-only negatives and run one fixed-epoch, post-hoc MF diagnostic.

The intervention uses a future movie's identity and is not a production sampler.
All random draws happen in the unchanged NegativeSampler on the full train set.
"""

import argparse
import hashlib
import json
import platform
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from src.data.negatives import IntArray, NegativeSampler, SampledNegatives
from src.data.processed import ProcessedSplits, load_processed_splits
from src.data.splitting import POSITIVE, TEST
from src.evaluation.metrics import iter_rankings
from src.models.bpr_mf import BPRMatrixFactorization
from src.training.artifacts import reserve_run, sha256, write_json
from src.training.bpr import BPRTrainingConfig, EpochReport, train_bpr

from scripts.evaluate_checkpoint import load_model, verify_data
from scripts.train import ROOT, _evaluation_split, _save_checkpoint

PAIRS = ((4079, 3035), (911, 224), (1285, 3039))
PROVENANCE = ROOT / "runs/imported-issue6/provenance"
REPLAY = ROOT / "docs/future-negative-replay.json"
RESULT = ROOT / "docs/future-negative-counterfactual.json"
REPORT = ROOT / "docs/future-negative-audit.md"
WORK = ROOT / "runs/issue3"
DATA = ROOT / "data/processed/ml-1m"


def _relative(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def _array_hash(array: IntArray) -> str:
    return hashlib.sha256(array.astype("<i8", copy=False).tobytes()).hexdigest()


def _state_hash(model: BPRMatrixFactorization) -> str:
    digest = hashlib.sha256()
    for key, tensor in sorted(model.state_dict().items()):
        digest.update(key.encode())
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def train_unrated_replacement(
    train: pd.DataFrame, catalog: tuple[int, ...], user: int, target: int
) -> int:
    """Choose the smallest train-unrated catalog ID except the diagnostic target."""
    rated = {int(item) for item in train.loc[train["user_id"] == user, "movie_id"]}
    if target in rated or target not in catalog:
        raise ValueError("Diagnostic target must be a train-unrated catalog item")
    eligible = sorted(set(catalog) - rated - {target})
    if not eligible:
        raise ValueError("No train-unrated replacement")
    return eligible[0]


def replace_target(
    sampled: SampledNegatives, users: IntArray, user: int, target: int, replacement: int
) -> tuple[SampledNegatives, IntArray]:
    """Replace matching negatives after sampling, without touching RNG state or order."""
    indices = np.flatnonzero((users == user) & (sampled.items == target))
    items = sampled.items.copy()
    items[indices] = replacement
    return SampledNegatives(items, sampled.explicit_count), indices


def _sources() -> list[dict[str, Any]]:
    index = json.loads((PROVENANCE / "verified-exports.json").read_text(encoding="utf-8"))
    sources = [
        source
        for source in index["exports"]
        if source["configuration"] in ("mf_bpr_p50", "lightgcn_bpr_p50") and source["seed"] == 42
    ]
    if len(sources) != 2:
        raise ValueError("Expected the prepared MF/LightGCN p50 seed-42 pair")
    for source in sources:
        for field, checksum in (("path", "sha256"), ("metrics", "metrics_sha256")):
            if sha256(Path(source[field])) != source[checksum]:
                raise ValueError(f"Prepared {field} checksum mismatch")
    return sources


def replay(output: Path) -> None:
    """Sample every full epoch before filtering pairs; stop each model at its best epoch."""
    if output.exists():
        raise FileExistsError(output)
    sources = _sources()
    splits = load_processed_splits(DATA)
    models = {}
    export_items = {}
    for source in sources:
        metadata = json.loads(Path(source["metrics"]).read_text(encoding="utf-8"))
        verify_data(metadata, DATA, PROVENANCE / "manifest.yaml")
        model = metadata["model"]
        if metadata["seed"] != 42 or metadata["target_explicit_negative_proportion"] != 0.5:
            raise ValueError("Replay requires seed 42 and p50")
        models[model] = {
            "best_epoch": metadata["best_epoch"],
            "device": metadata["device"],
            "metrics": _relative(Path(source["metrics"])),
            "metrics_sha256": source["metrics_sha256"],
            "export": _relative(Path(source["path"])),
            "export_sha256": source["sha256"],
        }
        rows = [
            json.loads(line)
            for line in Path(source["path"]).read_text(encoding="utf-8").splitlines()
        ]
        for user, movie in PAIRS:
            row = next(row for row in rows if row["user_id"] == user)
            item = next(item for item in row["test_items"] if item["movie_id"] == movie)
            if item["test_label"] != POSITIVE or item["test_rating"] not in (4, 5):
                raise ValueError("Audit pair is not an eligible test positive")
            export_items[model, user, movie] = item

    sampler = NegativeSampler(splits.train, splits.catalog_ids, 0.5, seed=42)
    positives = splits.train[
        (splits.train["label"] == POSITIVE) & splits.train["movie_id"].isin(splits.catalog_ids)
    ].sort_values("user_id", kind="stable")
    if not np.array_equal(positives["movie_id"].to_numpy(), sampler.positive_item_ids):
        raise ValueError("Positive source-row ordering differs from the sampler")
    source_rows = positives.index.to_numpy()
    order_rng = np.random.default_rng(42)
    events: dict[tuple[int, int], list[dict[str, int]]] = {pair: [] for pair in PAIRS}
    epochs = []
    mf_metadata = json.loads(
        Path(next(s["metrics"] for s in sources if s["configuration"] == "mf_bpr_p50")).read_text()
    )
    batch_size = mf_metadata["training_config"]["batch_size"]
    for epoch in range(1, max(model["best_epoch"] for model in models.values()) + 1):
        sampled = sampler.sample()
        order = order_rng.permutation(sampler.n_positives)
        inverse = np.empty_like(order)
        inverse[order] = np.arange(order.size)
        epochs.append(
            {
                "epoch": epoch,
                "raw_negatives_sha256": _array_hash(sampled.items),
                "batch_order_sha256": _array_hash(order),
                "explicit_count": sampled.explicit_count,
            }
        )
        for user, movie in PAIRS:
            for index in np.flatnonzero(
                (sampler.positive_user_ids == user) & (sampled.items == movie)
            ):
                row = splits.train.iloc[int(source_rows[index])]
                events[user, movie].append(
                    {
                        "epoch": epoch,
                        "positive_index": int(index),
                        "train_csv_row_index": int(source_rows[index]),
                        "user_id": user,
                        "positive_movie_id": int(row["movie_id"]),
                        "negative_movie_id": movie,
                        "positive_timestamp": int(row["timestamp"]),
                        "batch_1based": int(inverse[index]) // batch_size + 1,
                        "offset_in_batch_0based": int(inverse[index]) % batch_size,
                    }
                )
    pairs = []
    for user, movie in PAIRS:
        item = export_items["mf_bpr", user, movie]
        pairs.append(
            {
                "user_id": user,
                "movie_id": movie,
                "title": item["title"],
                "test_rating": item["test_rating"],
                "models": {
                    model: {
                        "best_epoch": value["best_epoch"],
                        "rank": export_items[model, user, movie]["rank"],
                        "events": [
                            event
                            for event in events[user, movie]
                            if event["epoch"] <= value["best_epoch"]
                        ],
                    }
                    for model, value in models.items()
                },
            }
        )
    focus = pairs[0]["models"]["mf_bpr"]["events"]
    if len(focus) != 1 or focus[0]["epoch"] != 30:
        raise ValueError(f"The expected single epoch-30 collision was not reproduced: {focus}")
    payload = {
        "seed": 42,
        "explicit_negative_proportion": 0.5,
        "manifest": _relative(PROVENANCE / "manifest.yaml"),
        "manifest_sha256": mf_metadata["manifest_sha256"],
        "data_sha256": mf_metadata["data_sha256"],
        "source_git_commit": mf_metadata["git_commit"],
        "positive_users_sha256": _array_hash(sampler.positive_user_ids),
        "positive_items_sha256": _array_hash(sampler.positive_item_ids),
        "n_triplets_per_epoch": sampler.n_positives,
        "batch_size": batch_size,
        "row_index_convention": "0-based CSV data-row index, excluding the header",
        "models": models,
        "pairs": pairs,
        "epochs": epochs,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, payload)
    print(f"Replay saved to {output}", flush=True)
    for pair in pairs:
        print(pair, flush=True)


class DiagnosticSampler(NegativeSampler):
    def __init__(
        self, splits: ProcessedSplits, audit: dict[str, Any], replacement: int | None
    ) -> None:
        super().__init__(
            splits.train,
            splits.catalog_ids,
            audit["explicit_negative_proportion"],
            seed=audit["seed"],
        )
        self.audit = audit
        self.replacement = replacement
        self.epoch = 0
        self.changes: list[dict[str, int]] = []
        if _array_hash(self.positive_user_ids) != audit["positive_users_sha256"]:
            raise ValueError("Positive user ordering differs from replay")
        if _array_hash(self.positive_item_ids) != audit["positive_items_sha256"]:
            raise ValueError("Positive item ordering differs from replay")

    def sample(self) -> SampledNegatives:
        sampled = super().sample()
        expected = self.audit["epochs"][self.epoch]
        self.epoch += 1
        if _array_hash(sampled.items) != expected["raw_negatives_sha256"]:
            raise ValueError(f"Raw sampler sequence diverged at epoch {self.epoch}")
        if sampled.explicit_count != expected["explicit_count"]:
            raise ValueError("Explicit-negative count differs from replay")
        if self.replacement is None:
            return sampled
        modified, indices = replace_target(
            sampled, self.positive_user_ids, 4079, 3035, self.replacement
        )
        for index in indices:
            self.changes.append(
                {"epoch": self.epoch, "positive_index": int(index), "replacement": self.replacement}
            )
        return modified


def _target_rank(model: BPRMatrixFactorization, splits: ProcessedSplits) -> dict[str, Any]:
    for user, ranking, _ in iter_rankings(_evaluation_split(splits), model, TEST):
        if user != 4079:
            continue
        rank, score = next(
            (rank, score) for rank, (movie, score) in enumerate(ranking, 1) if movie == 3035
        )
        return {"rank": rank, "score": score, "candidate_count": len(ranking)}
    raise ValueError("Diagnostic user or movie is not an eligible test candidate")


def _train_fixed(
    splits: ProcessedSplits,
    audit: dict[str, Any],
    source: dict[str, Any],
    directory: Path,
    replacement: int | None,
    control: dict[str, Any] | None,
) -> tuple[BPRMatrixFactorization, dict[str, Any]]:
    reserve_run(directory)
    config = replace(
        BPRTrainingConfig(**source["training_config"]),
        epochs=audit["models"]["mf_bpr"]["best_epoch"],
    )
    torch.manual_seed(audit["seed"])
    users = sorted(
        int(user)
        for user in splits.train.loc[splits.train["label"] == POSITIVE, "user_id"].unique()
    )
    model = BPRMatrixFactorization(users, splits.catalog_ids, embedding_dim=config.embedding_dim)
    initial = _state_hash(model)
    sampler = DiagnosticSampler(splits, audit, replacement)
    traces = []
    first_epoch = audit["pairs"][0]["models"]["mf_bpr"]["events"][0]["epoch"]

    def on_epoch_end(report: EpochReport) -> bool:
        if control is not None and report.epoch < first_epoch:
            expected = control["epochs"][report.epoch - 1]
            if asdict(report) != expected:
                write_json(
                    directory / "prefix-mismatch.json",
                    {"expected": expected, "actual": asdict(report)},
                )
                raise ValueError(
                    f"Control trajectory mismatch at epoch {report.epoch}; stopped without retries"
                )
        traces.append({**asdict(report), "state_sha256": _state_hash(model)})
        if report.epoch == first_epoch - 1:
            _save_checkpoint(model, directory / "before-intervention.pt")
        write_json(
            directory / "progress.json",
            {
                "epoch": report.epoch,
                "fixed_epoch": config.epochs,
                "replacement_count": len(sampler.changes),
            },
        )
        print(
            f"{directory.name}: epoch={report.epoch}/{config.epochs} "
            f"loss={report.loss:.12f} replacements={len(sampler.changes)}",
            flush=True,
        )
        return False

    history = train_bpr(
        model, sampler, config, seed=audit["seed"], device="cpu", on_epoch_end=on_epoch_end
    )
    _save_checkpoint(model, directory / "fixed.pt")
    result = {
        "fixed_epoch": config.epochs,
        "training_config": asdict(config),
        "initial_state_sha256": initial,
        "epochs": [asdict(report) for report in history],
        "trajectory": traces,
        "changes": sampler.changes,
        "checkpoint_sha256": sha256(directory / "fixed.pt"),
        "rank": _target_rank(model, splits),
    }
    write_json(directory / "diagnostic.json", result)
    return model, result


def diagnostic(control_dir: Path, replay_path: Path) -> None:
    if RESULT.exists() or REPORT.exists() or (WORK / "intervention").exists():
        raise FileExistsError(
            "Diagnostic outputs already exist; inspect them before any new training"
        )
    audit = json.loads(replay_path.read_text(encoding="utf-8"))
    splits = load_processed_splits(DATA)
    source = json.loads((ROOT / audit["models"]["mf_bpr"]["metrics"]).read_text())
    verify_data(source, DATA, PROVENANCE / "manifest.yaml")
    torch.set_num_threads(2)
    environment = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "device": "cpu",
        "torch_threads": torch.get_num_threads(),
        "uv_lock_sha256": sha256(ROOT / "uv.lock"),
    }
    if (control_dir / "metrics.json").is_file():
        control = json.loads((control_dir / "metrics.json").read_text())
        verify_data(control, DATA, Path(control["cli"]["manifest"]))
        for field in (
            "seed",
            "target_explicit_negative_proportion",
            "model",
            "training_config",
            "best_epoch",
        ):
            if control[field] != source[field]:
                raise ValueError(f"Existing local control differs in {field}")
        if control["device"] != "cpu":
            raise ValueError("Existing control is not from the current CPU backend")
        model = load_model(control_dir, splits, control)
        if not isinstance(model, BPRMatrixFactorization):
            raise ValueError("Diagnostic control must be MF")
        control_result = {
            "rank": _target_rank(model, splits),
            "checkpoint_sha256": control["checkpoint_sha256"],
            "metrics": _relative(control_dir / "metrics.json"),
            "metrics_sha256": sha256(control_dir / "metrics.json"),
            "checkpoint": _relative(control_dir / "best.pt"),
            "reused": True,
        }
    else:
        model, control = _train_fixed(splits, audit, source, WORK / "control", None, None)
        control_result = {
            "rank": control["rank"],
            "checkpoint_sha256": control["checkpoint_sha256"],
            "checkpoint": _relative(WORK / "control/fixed.pt"),
            "reused": False,
        }
    replacement = train_unrated_replacement(splits.train, splits.catalog_ids, 4079, 3035)
    print(
        f"Reusing local control={control_result['reused']}; "
        f"rank={control_result['rank']['rank']}; replacement=3035->{replacement}",
        flush=True,
    )
    _, changed = _train_fixed(splits, audit, source, WORK / "intervention", replacement, control)
    expected_changes = [
        {
            "epoch": event["epoch"],
            "positive_index": event["positive_index"],
            "replacement": replacement,
        }
        for event in audit["pairs"][0]["models"]["mf_bpr"]["events"]
    ]
    if changed["changes"] != expected_changes:
        raise ValueError("Interventions differ from the exact replay events")
    result = {
        "label": "post-hoc diagnostic using future movie identity; not a production sampling rule",
        "user_id": 4079,
        "movie_id": 3035,
        "seed": audit["seed"],
        "explicit_negative_proportion": 0.5,
        "fixed_epoch": changed["fixed_epoch"],
        "replacement_movie_id": replacement,
        "replacement_rule": (
            "smallest catalog ID with no training rating for user 4079, excluding 3035"
        ),
        "environment": environment,
        "replay": _relative(replay_path),
        "replay_sha256": sha256(replay_path),
        "data_sha256": audit["data_sha256"],
        "manifest_sha256": audit["manifest_sha256"],
        "control": control_result,
        "intervention": {
            "rank": changed["rank"],
            "checkpoint": _relative(WORK / "intervention/fixed.pt"),
            "checkpoint_sha256": changed["checkpoint_sha256"],
            "changes": changed["changes"],
        },
        "prefix_verification": {
            "epochs": 29,
            "epoch_reports_exactly_equal": True,
            "all_raw_epoch_samples_match_replay": True,
            "positive_order": "unchanged NegativeSampler arrays",
            "batch_order": "unchanged train_bpr, independent default_rng(seed).permutation",
            "state_hashes": _relative(WORK / "intervention/diagnostic.json"),
            "limitation": (
                "Historical control has epoch reports but no intermediate parameter hashes."
            ),
        },
    }
    write_json(RESULT, result)
    REPORT.write_text(render_report(audit, result), encoding="utf-8", newline="\n")
    print(json.dumps(result, indent=2), flush=True)


def render_report(audit: dict[str, Any], result: dict[str, Any]) -> str:
    lines = [
        "# Future-positive negative-sampling audit",
        "",
        "## Replay of corrected controlled runs",
        "",
        "Seed 42, 50% explicit negatives. The unchanged train-only NegativeSampler is",
        "called for the entire train set at every epoch before selecting audit pairs.",
        "MF includes events through its actual best epoch 40; corrected LightGCN through",
        "its best epoch 48. Full test ranks come from the prepared corrected exports.",
        "",
        "| User / movie | Title | Test rating | MF epochs (count) | MF rank | "
        "LightGCN epochs (count) | LightGCN rank |",
        "| --- | --- | ---: | --- | ---: | --- | ---: |",
    ]
    for pair in audit["pairs"]:
        cells = []
        for model in ("mf_bpr", "lightgcn_bpr"):
            entry = pair["models"][model]
            cells.extend(
                [
                    f"{[event['epoch'] for event in entry['events']]} ({len(entry['events'])})",
                    str(entry["rank"]),
                ]
            )
        lines.append(
            f"| {pair['user_id']} / {pair['movie_id']} | {pair['title']} | {pair['test_rating']} | "
            + " | ".join(cells)
            + " |"
        )
    event = audit["pairs"][0]["models"]["mf_bpr"]["events"][0]
    lines.extend(
        [
            "",
            "[Compact replay](future-negative-replay.json) contains each selected occurrence's",
            "epoch, positive-array index, original train CSV row, user/positive/negative IDs,",
            "positive timestamp and batch position. It also records full-array hashes for",
            "every raw negative vector and batch permutation, without storing all triplets.",
            "",
            f"The 4079/3035 collision occurs once: epoch {event['epoch']}, "
            f"positive index {event['positive_index']}, train row {event['train_csv_row_index']}, "
            f"positive movie {event['positive_movie_id']}, batch {event['batch_1based']} "
            f"(offset {event['offset_in_batch_0based']}).",
            "",
            "## One controlled post-hoc diagnostic",
            "",
            "This intervention uses the future identity of movie 3035 and is not a valid",
            "production sampling rule. The ordinary train-only protocol is unchanged.",
            "The smallest train-unrated catalog ID except 3035 is selected without RNG draws:",
            f"**3035 -> {result['replacement_movie_id']}** for user 4079 "
            "at the single replayed occurrence.",
            "",
            f"Both models are compared at fixed epoch **{result['fixed_epoch']}**, chosen from the",
            "original MF validation metadata before the intervention. No new checkpoint is",
            "selected using validation or test. The diagnostic reuses the shared training loop,",
            "initialization, Adam settings, positive ordering and batch-shuffle seed. Sampling",
            "always completes normally before the selected negative is replaced; all other",
            "negative entries and future sampler RNG draws remain unchanged.",
            "",
            "| Current-environment MF p50/seed 42 | Full target rank at epoch 40 |",
            "| --- | ---: |",
            f"| Ordinary control (reused: {result['control']['reused']}) | "
            f"{result['control']['rank']['rank']} |",
            f"| One deterministic replacement | {result['intervention']['rank']['rank']} |",
            "",
            "The existing local control was produced on CPU; the corrected imported runs in",
            "the replay table were produced on CUDA. Those environments give different fitted",
            "parameters and can give different ranks. The intervention comparison uses only",
            "the local CPU control and CPU intervention with the same frozen data and settings.",
            "",
            "Before the first intervention, all epoch reports (including exact floating-point",
            "loss, update count and realized explicit share) match the local control for epochs",
            "1-29. Raw sampler arrays match the full-train replay on every epoch, including",
            "after intervention. Replacement count and positive index match the replay exactly.",
            "The historical control has no intermediate parameter hashes, so direct bitwise",
            "comparison of its intermediate weight tensors is unavailable. Intervention weight",
            "hashes and a pre-intervention checkpoint are retained under `runs/issue3/`.",
            "",
            "## Interpretation and limits",
            "",
            f"Observed full rank: **{result['control']['rank']['rank']} -> "
            f"{result['intervention']['rank']['rank']}**. "
            f"Target score: {result['control']['rank']['score']:.6f} -> "
            f"{result['intervention']['rank']['score']:.6f}.",
            "",
            "The future-positive collision is reproduced. Its occurrence alone does not show",
            "that it harmed the eventual rank. The fixed-epoch rank comparison above measures",
            "only this one user/movie pair, seed, deterministic replacement and CPU execution.",
            "It does not estimate a general effect across movies, users, seeds or backends.",
            "No experiment grid, retraining of the main results, or held-out-aware production",
            "sampler was introduced. Existing checkpoints, metrics and exports were preserved.",
            "",
            "[Diagnostic results](future-negative-counterfactual.json) record data/manifest",
            "checksums, source artifacts, environment, exact replacements and target ranks.",
            "",
            "## Commands",
            "",
            "```bash",
            "uv run python -m scripts.audit_future_negatives replay",
            "uv run python -m scripts.audit_future_negatives diagnostic",
            "```",
            "",
            "Commands refuse to overwrite completed outputs or intervention directories.",
            "Replay accepts `--output` for a fresh destination. Diagnostic training writes",
            "progress/checkpoints to `runs/issue3/intervention/`; its process log is",
            "`runs/issue3/diagnostic.log` when started as recorded in HANDOFF.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    replay_parser = commands.add_parser("replay")
    replay_parser.add_argument("--output", type=Path, default=REPLAY)
    diagnostic_parser = commands.add_parser("diagnostic")
    diagnostic_parser.add_argument("--replay", type=Path, default=REPLAY)
    diagnostic_parser.add_argument(
        "--control", type=Path, default=ROOT / "runs/corrected/mf_bpr_p50/seed_42"
    )
    args = parser.parse_args()
    if args.command == "replay":
        replay(args.output)
    else:
        diagnostic(args.control, args.replay)


if __name__ == "__main__":
    main()
