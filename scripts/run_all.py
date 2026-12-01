import argparse
import hashlib
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
EXPECTED_ARCHIVE_SHA256 = (
    "a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20"
)


DEFAULTS = dict(
    epochs=100,
    embedding_dim=64,
    learning_rate=1e-3,
    regularization=1e-5,
    batch_size=8192,
    n_layers=2,
    patience=10,
    regularization_on="initial",
)

MAIN_MODELS = ["mf_bpr", "lightgcn_bpr"]
MAIN_PROPORTIONS = [0.0, 0.5]
ALL_PROPORTIONS = [0.0, 0.5, 0.25]
SEEDS = (42, 43, 44)


def _run(cmd: list[str], **kwargs) -> None:
    result = subprocess.run(cmd, cwd=str(ROOT), **kwargs)
    if result.returncode != 0:
        sys.exit(result.returncode)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_archive(archive_path: Path) -> None:
    if archive_path.exists():
        print(f"Archive exists: {archive_path}")
        return
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {SOURCE_URL} ...")
    _run(["curl", "-L", "--output", str(archive_path), SOURCE_URL])


def _validate_checksum(archive_path: Path) -> None:
    actual = _sha256(archive_path)
    if actual != EXPECTED_ARCHIVE_SHA256:
        print(f"ERROR: checksum mismatch!")
        print(f"  expected: {EXPECTED_ARCHIVE_SHA256}")
        print(f"  actual:   {actual}")
        sys.exit(1)
    print("Archive checksum OK")


def _extract_archive(archive_path: Path, data_dir: Path) -> None:
    extract_dir = archive_path.parent / "ml-1m"
    if not extract_dir.exists() or not any(extract_dir.iterdir()):
        print(f"Extracting {archive_path} -> {data_dir}")
        _run(["unzip", "-o", str(archive_path), "-d", str(data_dir)])


def _uv_run(args: list[str], **kwargs) -> None:
    _run(["uv", "run"] + args, **kwargs)


def _train_cmd(
    model: str,
    proportion: float,
    seed: int,
    output_dir: str,
    epochs: int,
) -> list[str]:
    percent = round(proportion * 100)
    cmd = [
        "python", "-m", "scripts.train",
        "--model", model,
        "--explicit-negative-proportion", str(proportion),
        "--seed", str(seed),
        "--output-dir", output_dir,
        "--epochs", str(epochs),
        "--embedding-dim", str(DEFAULTS["embedding_dim"]),
        "--learning-rate", str(DEFAULTS["learning_rate"]),
        "--regularization", str(DEFAULTS["regularization"]),
        "--batch-size", str(DEFAULTS["batch_size"]),
        "--n-layers", str(DEFAULTS["n_layers"]),
        "--patience", str(DEFAULTS["patience"]),
        "--regularization-on", DEFAULTS["regularization_on"],
    ]
    return cmd


def _train_and_evaluate(
    models: list[str],
    proportions: list[float],
    seeds: tuple[int, ...],
    runs_dir: Path,
    epochs: int,
) -> None:
    for model in models:
        for proportion in proportions:
            percent = round(proportion * 100)
            for seed in seeds:
                output_dir = str(runs_dir / f"{model}_p{percent}" / f"seed_{seed}")
                print(f"  Training: {model} p{percent} seed={seed}")
                cmd = _train_cmd(model, proportion, seed, output_dir, epochs)
                _uv_run(cmd)

    
    for run_dir in sorted(runs_dir.glob("*/seed_*")):
        print(f"  Evaluating: {run_dir}")
        _uv_run(["-m", "scripts.evaluate_checkpoint", "--run-dir", str(run_dir)])


def _export_rankings(runs_dir: Path) -> None:
    exports_dir = runs_dir / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)

    
    print("  Exporting popularity rankings ...")
    _uv_run([
        "-m", "scripts.export_rankings",
        "--popularity",
        "--output", str(exports_dir / "popularity.jsonl"),
    ])

   
    for run_dir in sorted(runs_dir.glob("*/seed_*")):
        parent = run_dir.parent
        name = f"{parent.name}_{run_dir.name}"
        print(f"  Exporting: {name}")
        _uv_run([
            "-m", "scripts.export_rankings",
            "--run-dir", str(run_dir),
            "--output", str(exports_dir / f"{name}.jsonl"),
        ])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Fast smoke test: 1 epoch, 1 seed, mf_bpr_p0 only",
    )
    parser.add_argument(
        "--with-lightgcnpp",
        action="store_true",
        help="Also run LightGCN++ configurations (exploratory)",
    )
    parser.add_argument(
        "--full-grid",
        action="store_true",
        help="Also run 25%% sensitivity configurations",
    )
    args = parser.parse_args()

    
    if args.smoke:
        proportions = [0.0]
        seeds = (42,)
        models = ["mf_bpr"]
        epochs = 1
    else:
        proportions = MAIN_PROPORTIONS if not args.full_grid else ALL_PROPORTIONS
        seeds = SEEDS
        models = MAIN_MODELS
        epochs = DEFAULTS["epochs"]

    mode_label = "smoke" if args.smoke else ("full-grid" if args.full_grid else "main")
    print(f"Mode: {mode_label}")
    print(f"Models: {models}")
    print(f"Proportions: {proportions}")
    print(f"Seeds: {seeds}")

    runs_dir = ROOT / "runs" / "corrected"

    
    print("\n=== Step 0: Installing environment ===")
    _run(["uv", "sync", "--frozen"])

    
    print("\n=== Step 1: Downloading MovieLens-1M ===")
    archive_path = ROOT / "data" / "ml-1m.zip"
    data_dir = ROOT / "data"
    _download_archive(archive_path)
    _validate_checksum(archive_path)
    _extract_archive(archive_path, data_dir)

    
    print("\n=== Step 2: Preparing data ===")
    _uv_run(["-m", "scripts.prepare_data"])

    
    print("\n=== Step 3: Running Most Popular baseline ===")
    _uv_run([
        "-m", "scripts.run_popularity",
        "--output", str(runs_dir / "popularity" / "metrics.json"),
    ])

    
    print("\n=== Step 4: Training models ===")
    _train_and_evaluate(models, proportions, seeds, runs_dir, epochs)

    
    if args.with_lightgcnpp:
        print("\n=== Step 4b: Training LightGCN++ ===")
        for proportion in proportions:
            percent = round(proportion * 100)
            for seed in seeds:
                output_dir = str(
                    runs_dir / f"lightgcnpp_bpr_p{percent}" / f"seed_{seed}"
                )
                print(f"  Training: lightgcnpp_bpr p{percent} seed={seed}")
                cmd = _train_cmd(
                    "lightgcnpp_bpr", proportion, seed, output_dir, epochs
                )
                _uv_run(cmd)

        
        for run_dir in sorted(runs_dir.glob("lightgcnpp_bpr_p*/seed_*")):
            print(f"  Evaluating: {run_dir}")
            _uv_run(["-m", "scripts.evaluate_checkpoint", "--run-dir", str(run_dir)])

    
    print("\n=== Step 5: Exporting rankings ===")
    _export_rankings(runs_dir)


    print("\n=== Step 6: Running analysis ===")
    analysis_models = list(models)
    if args.with_lightgcnpp:
        analysis_models.append("lightgcnpp_bpr")
    if args.smoke:
        analysis_output = runs_dir / "smoke-analysis.json"
        table_output = runs_dir / "smoke-tables.md"
    else:
        analysis_output = ROOT / "docs" / "analysis.json"
        table_output = ROOT / "docs" / "final-tables.md"
    analysis_cmd = [
        "-m", "scripts.analyze_results",
        "--runs-dir", str(runs_dir),
        "--output", str(analysis_output),
        "--table-output", str(table_output),
        "--models", *analysis_models,
        "--proportions", *(str(proportion) for proportion in proportions),
        "--seeds", *(str(seed) for seed in seeds),
    ]
    if args.with_lightgcnpp:
        analysis_cmd.append("--include-lightgcnpp")
    _uv_run(analysis_cmd)

    
    print("\n=== Done ===")
    print(f"Hardware: {platform.machine()} {platform.processor()}")
    print(f"OS: {platform.system()} {platform.release()}")
    print(f"Python: {platform.python_version()}")
    print(f"Started: {datetime.now(timezone.utc).isoformat()}")
    print(f"Results: {analysis_output}, {table_output}")
    print(f"Rankings: runs/corrected/exports/")


if __name__ == "__main__":
    main()
