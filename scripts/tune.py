"""Run a predeclared validation-only tuning grid.

``--grid fair`` runs the equal-budget MF/LightGCN learning-rate/L2 search;
``--grid lightgcnpp`` runs the alpha/beta/gamma search for LightGCN++. Each trial
trains one candidate on one tuning seed and writes validation metrics only. Test
evaluation is never invoked here, and the ledger records completed, failed and
partial trials so unsuccessful attempts are not hidden.
"""

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from src.training.artifacts import write_json
from src.tuning import (
    L2_COEFFICIENTS,
    LEARNING_RATES,
    LIGHTGCNPP_ALPHA_VALUES,
    LIGHTGCNPP_BETA_VALUES,
    LIGHTGCNPP_FIXED_L2,
    LIGHTGCNPP_FIXED_LEARNING_RATE,
    LIGHTGCNPP_GAMMA_VALUES,
    LIGHTGCNPP_POINTS,
    LIGHTGCNPP_TUNING_MODEL,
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
    TuningData,
    lightgcnpp_trials,
    tuning_data,
    tuning_trials,
    validate_run,
)

ROOT = Path(__file__).resolve().parents[1]


def _base_record(candidate: TuningCandidate, seed: int, root: Path) -> dict[str, Any]:
    return {
        "model": candidate.model,
        "learning_rate": candidate.learning_rate,
        "regularization": candidate.regularization,
        "alpha": candidate.alpha,
        "beta": candidate.beta,
        "gamma": candidate.gamma,
        "label": candidate.label,
        "seed": seed,
        "output_dir": str(candidate.output_dir(root, seed)),
    }


def _load_completed(
    candidate: TuningCandidate,
    seed: int,
    root: Path,
    *,
    reused: bool,
    data: TuningData,
    run_dir: Path | None = None,
) -> dict[str, Any]:
    run_dir = run_dir or candidate.output_dir(root, seed)
    metrics = validate_run(run_dir, candidate, seed, data)
    record = _base_record(candidate, seed, root)
    record["output_dir"] = str(run_dir)
    record.update(
        {
            "status": "completed",
            "reused": reused,
            "validation": metrics["validation"],
            "best_epoch": metrics["best_epoch"],
            "git_commit": metrics.get("git_commit"),
            "manifest_sha256": metrics.get("manifest_sha256"),
            "data_sha256": metrics.get("data_sha256"),
            "checkpoint_sha256": metrics.get("checkpoint_sha256"),
        }
    )
    return record


def _run_trial(
    candidate: TuningCandidate,
    seed: int,
    *,
    root: Path,
    log_dir: Path,
    device: str,
    data: TuningData,
) -> dict[str, Any]:
    run_dir = candidate.output_dir(root, seed)
    previous_attempts: list[dict[str, str]] = []
    attempt = 0
    while run_dir.exists():
        if not (run_dir / "metrics.json").is_file():
            record = _base_record(candidate, seed, root)
            record.update(
                status="partial",
                output_dir=str(run_dir),
                previous_attempts=previous_attempts,
                error="No completed metrics; inspect the existing run before retrying",
            )
            return record
        try:
            record = _load_completed(candidate, seed, root, reused=True, data=data, run_dir=run_dir)
        except (ValueError, KeyError, OSError) as exc:
            previous_attempts.append({"output_dir": str(run_dir), "error": str(exc)})
        else:
            record["previous_attempts"] = previous_attempts
            return record
        attempt += 1
        run_dir = candidate.output_dir(root, seed).with_name(f"seed_{seed}_retry_{attempt}")

    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{candidate.label}_{run_dir.name}.log"
    command = [
        sys.executable,
        "-m",
        "scripts.train",
        *candidate.train_args(root, seed),
        "--output-dir",
        str(run_dir),
        "--device",
        device,
    ]
    started = time.monotonic()
    with log_path.open("w", encoding="utf-8") as log:
        completed = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    duration = time.monotonic() - started

    if completed.returncode != 0:
        record = _base_record(candidate, seed, root)
        record["output_dir"] = str(run_dir)
        record.update(
            {
                "status": "failed",
                "returncode": completed.returncode,
                "log": str(log_path),
                "duration_seconds": duration,
            }
        )
        return record

    try:
        record = _load_completed(candidate, seed, root, reused=False, data=data, run_dir=run_dir)
    except (ValueError, KeyError, OSError) as exc:
        record = _base_record(candidate, seed, root)
        record.update(status="invalid", output_dir=str(run_dir), error=str(exc))
    record["previous_attempts"] = previous_attempts
    record["duration_seconds"] = duration
    record["log"] = str(log_path)
    return record


def _sort_key(record: dict[str, Any]) -> tuple[str, int]:
    candidate = TuningCandidate(
        record["model"],
        record["learning_rate"],
        record["regularization"],
        record.get("alpha"),
        record.get("beta"),
        record.get("gamma"),
    )
    return (candidate.label, int(record["seed"]))


def _fair_spec() -> dict[str, Any]:
    return {
        "models": list(TUNING_MODELS),
        "tuning_seeds": list(TUNING_SEEDS),
        "learning_rates": list(LEARNING_RATES),
        "l2_coefficients": list(L2_COEFFICIENTS),
        "explicit_negative_proportion": TUNING_EXPLICIT_NEGATIVE_PROPORTION,
        "embedding_dim": TUNING_EMBEDDING_DIM,
        "n_layers": TUNING_LAYERS,
        "batch_size": TUNING_BATCH_SIZE,
        "epochs": TUNING_EPOCHS,
        "patience": TUNING_PATIENCE,
        "regularization_on": TUNING_REGULARIZATION_ON,
    }


def _lightgcnpp_spec() -> dict[str, Any]:
    return {
        "model": LIGHTGCNPP_TUNING_MODEL,
        "tuning_seeds": list(TUNING_SEEDS),
        "alpha_values": list(LIGHTGCNPP_ALPHA_VALUES),
        "beta_values": list(LIGHTGCNPP_BETA_VALUES),
        "gamma_values": list(LIGHTGCNPP_GAMMA_VALUES),
        "points": [list(point) for point in LIGHTGCNPP_POINTS],
        "learning_rate": LIGHTGCNPP_FIXED_LEARNING_RATE,
        "l2_coefficient": LIGHTGCNPP_FIXED_L2,
        "explicit_negative_proportion": TUNING_EXPLICIT_NEGATIVE_PROPORTION,
        "embedding_dim": TUNING_EMBEDDING_DIM,
        "n_layers": TUNING_LAYERS,
        "batch_size": TUNING_BATCH_SIZE,
        "epochs": TUNING_EPOCHS,
        "patience": TUNING_PATIENCE,
        "regularization_on": TUNING_REGULARIZATION_ON,
    }


def _spec(grid: str = "fair") -> dict[str, Any]:
    return _lightgcnpp_spec() if grid == "lightgcnpp" else _fair_spec()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", choices=("fair", "lightgcnpp"), default="fair")
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--ledger", type=Path, default=None)
    parser.add_argument("--log-dir", type=Path, default=None)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.jobs <= 0:
        raise ValueError("jobs must be positive")

    default_root = ROOT / "runs" / ("tuning_lightgcnpp" if args.grid == "lightgcnpp" else "tuning")
    args.output_root = args.output_root or default_root
    args.ledger = args.ledger or default_root / "ledger.json"
    args.log_dir = args.log_dir or default_root / "logs"

    trials = lightgcnpp_trials() if args.grid == "lightgcnpp" else tuning_trials()
    if args.dry_run:
        for candidate, seed in trials:
            command = " ".join(
                [
                    "uv",
                    "run",
                    "python",
                    "-m",
                    "scripts.train",
                    *candidate.train_args(args.output_root, seed),
                ]
            )
            print(f"{command} --device {args.device}")
        return

    data = tuning_data(ROOT / "data/processed/ml-1m", ROOT / "data/manifest.yaml")
    args.ledger.parent.mkdir(parents=True, exist_ok=True)
    records: dict[tuple[str, int], dict[str, Any]] = {}
    if args.ledger.is_file():
        previous = json.loads(args.ledger.read_text(encoding="utf-8"))
        records = {_sort_key(record): record for record in previous["trials"]}
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        futures = {
            executor.submit(
                _run_trial,
                candidate,
                seed,
                root=args.output_root,
                log_dir=args.log_dir,
                device=args.device,
                data=data,
            ): (candidate, seed)
            for candidate, seed in trials
        }
        for future in as_completed(futures):
            candidate, seed = futures[future]
            record = future.result()
            records[_sort_key(record)] = record
            payload = {
                "spec": _spec(args.grid),
                "trials": sorted(records.values(), key=_sort_key),
            }
            write_json(args.ledger, payload)
            status = record["status"]
            score = record.get("validation", {}).get("ndcg@20")
            suffix = f" val_ndcg@20={score:.6f}" if score is not None else ""
            print(
                f"{candidate.label} seed={seed} {status}{suffix}",
                flush=True,
            )

    failures = [record for record in records.values() if record["status"] != "completed"]
    if failures:
        print(f"{len(failures)} trial(s) failed or were partial; see {args.ledger}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
