"""Predeclared validation-only tuning grids.

The fair grid gives MF and corrected LightGCN the same nine learning-rate/L2
candidates and two tuning seeds. The exploratory LightGCN++ grid fixes that
selected learning rate and L2 and searches nine alpha/beta/gamma points on the
same seeds. Only validation NDCG@20 is used for selection; test metrics are never
written by the tuning runner.
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

import yaml

from src.data.processed import load_processed_splits
from src.data.splitting import DEFAULT_BOUNDARIES, VALIDATION
from src.evaluation.metrics import DEFAULT_METRICS, EvaluationSplit, evaluate_per_user
from src.evaluation.paired import exact_users
from src.models.popularity import Popularity
from src.training.artifacts import data_fingerprint, sha256

TUNING_SEEDS: Final = (1001, 1002)
LEARNING_RATES: Final = (1e-3, 5e-4, 1e-4)
L2_COEFFICIENTS: Final = (1e-5, 1e-4, 1e-3)
TUNING_MODELS: Final = ("mf_bpr", "lightgcn_bpr")
TUNING_EXPLICIT_NEGATIVE_PROPORTION: Final = 0.0
TUNING_EMBEDDING_DIM: Final = 64
TUNING_LAYERS: Final = 2
TUNING_BATCH_SIZE: Final = 8192
TUNING_EPOCHS: Final = 100
TUNING_PATIENCE: Final = 100
TUNING_REGULARIZATION_ON: Final = "initial"
FINAL_SEEDS: Final = (42, 43, 44)

LIGHTGCNPP_TUNING_MODEL: Final = "lightgcnpp_bpr"
LIGHTGCNPP_ALPHA_VALUES: Final = (0.5, 0.6, 0.75)
LIGHTGCNPP_BETA_VALUES: Final = (0.5, 0.0, -0.1)
LIGHTGCNPP_GAMMA_VALUES: Final = (0.0, 0.2, 0.5)
LIGHTGCNPP_FIXED_LEARNING_RATE: Final = 1e-3
LIGHTGCNPP_FIXED_L2: Final = 1e-3

# Balanced nine-point fractional factorial: each alpha, beta and gamma level
# appears three times and every pair of levels is crossed once.
LIGHTGCNPP_POINTS: Final = (
    (0.5, 0.5, 0.0),
    (0.5, 0.0, 0.2),
    (0.5, -0.1, 0.5),
    (0.6, 0.5, 0.2),
    (0.6, 0.0, 0.5),
    (0.6, -0.1, 0.0),
    (0.75, 0.5, 0.5),
    (0.75, 0.0, 0.0),
    (0.75, -0.1, 0.2),
)


@dataclass(frozen=True)
class TuningData:
    fingerprints: dict[str, str]
    manifest_sha256: str
    n_positives: int
    validation_users: frozenset[int]


def tuning_data(data_dir: Path, manifest: Path) -> TuningData:
    """Verify the split files against the frozen manifest before accepting runs."""
    specification = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    fingerprints = data_fingerprint(data_dir)
    artifacts = specification["artifacts"]
    expected = {f"{name}.csv": value["sha256"] for name, value in artifacts["splits"].items()}
    expected["catalog.csv"] = artifacts["catalog"]["sha256"]
    if fingerprints != expected:
        raise ValueError(f"{data_dir}: processed data differs from {manifest}")
    splits = load_processed_splits(data_dir)
    validation_users = evaluate_per_user(
        EvaluationSplit(splits.train, splits.validation, splits.test, splits.catalog_ids),
        Popularity.from_train(splits.train, splits.catalog_ids),
        period=VALIDATION,
    )
    return TuningData(
        fingerprints,
        sha256(manifest),
        specification["periods"]["train"]["n_positive"],
        frozenset(validation_users),
    )


def _require(actual: object, expected: object, context: Path, field: str) -> None:
    if actual != expected:
        raise ValueError(f"{context}: {field}={actual!r}, expected {expected!r}")


def validate_run(
    run_dir: Path,
    candidate: "TuningCandidate",
    seed: int,
    data: TuningData,
    *,
    test_users: set[int] | None = None,
    proportion: float = TUNING_EXPLICIT_NEGATIVE_PROPORTION,
    patience: int = TUNING_PATIENCE,
) -> dict[str, Any]:
    """Check config, data, checkpoint and actual epoch budget before reusing a run.

    With ``test_users``, require that exact test cohort and consistent macro metrics.
    Controlled runs may stop early under their explicitly supplied patience.
    """
    path = run_dir / "metrics.json"
    run = cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))
    expected_cli: dict[str, object] = {
        "model": candidate.model,
        "seed": seed,
        "explicit_negative_proportion": proportion,
        "epochs": TUNING_EPOCHS,
        "batch_size": TUNING_BATCH_SIZE,
        "embedding_dim": TUNING_EMBEDDING_DIM,
        "n_layers": TUNING_LAYERS,
        "learning_rate": candidate.learning_rate,
        "regularization": candidate.regularization,
        "regularization_on": TUNING_REGULARIZATION_ON,
        "eval_every": 1,
        "patience": patience,
    }
    if candidate.model == LIGHTGCNPP_TUNING_MODEL:
        expected_cli.update(alpha=candidate.alpha, beta=candidate.beta, gamma=candidate.gamma)
    for key, expected in expected_cli.items():
        _require(run.get("cli", {}).get(key), expected, path, f"cli.{key}")
    for key in ("model", "seed", "regularization_on"):
        _require(run.get(key), expected_cli[key], path, key)
    _require(run.get("target_explicit_negative_proportion"), proportion, path, "proportion")
    _require(
        run.get("experiment"), f"{candidate.model}_p{round(proportion * 100)}", path, "experiment"
    )
    for key in ("epochs", "batch_size", "embedding_dim", "learning_rate", "regularization"):
        _require(
            run.get("training_config", {}).get(key),
            expected_cli[key],
            path,
            f"training_config.{key}",
        )
    expected_model = {
        "embedding_dim": TUNING_EMBEDDING_DIM,
        "n_layers": TUNING_LAYERS if candidate.model.startswith("lightgcn") else None,
        "alpha": candidate.alpha,
        "beta": candidate.beta,
        "gamma": candidate.gamma,
    }
    _require(run.get("model_config"), expected_model, path, "model_config")
    _require(run.get("data_sha256"), data.fingerprints, path, "data_sha256")
    _require(run.get("manifest_sha256"), data.manifest_sha256, path, "manifest_sha256")
    _require(run.get("checkpoint_sha256"), sha256(run_dir / "best.pt"), path, "checkpoint_sha256")
    _require(
        run.get("split_boundaries"),
        {
            "validation_start": DEFAULT_BOUNDARIES.validation_start.isoformat(),
            "test_start": DEFAULT_BOUNDARIES.test_start.isoformat(),
        },
        path,
        "split_boundaries",
    )
    epochs = run.get("epochs", [])
    count = len(epochs)
    if not 1 <= count <= TUNING_EPOCHS:
        raise ValueError(f"{path}: invalid completed epoch count {count}")
    if patience == TUNING_PATIENCE:
        _require(count, TUNING_EPOCHS, path, "completed epochs")
    _require([row.get("epoch") for row in epochs], list(range(1, count + 1)), path, "epoch history")
    updates = math.ceil(data.n_positives / TUNING_BATCH_SIZE)
    for row in epochs:
        _require(row.get("n_updates"), updates, path, f"epoch {row['epoch']} n_updates")
    history = run.get("validation_history", [])
    _require(
        [row.get("epoch") for row in history], list(range(1, count + 1)), path, "validation history"
    )
    scores = [float(row["ndcg@20"]) for row in history]
    if not all(math.isfinite(value) and 0 <= value <= 1 for value in scores):
        raise ValueError(f"{path}: invalid validation history scores")
    best_epoch = scores.index(max(scores)) + 1
    _require(run.get("best_epoch"), best_epoch, path, "best_epoch")
    _require(run.get("validation_ndcg@20_at_selection"), max(scores), path, "selection NDCG@20")
    if count < TUNING_EPOCHS:
        _require(count - best_epoch, patience, path, "early stopping stale epochs")
    if test_users is None and any(key.startswith("test") for key in run):
        raise ValueError(f"{path}: tuning artifact contains test metrics")
    periods = ("validation", "test") if test_users is not None else ("validation",)
    for period in periods:
        per_user = run.get(f"{period}_per_user", {})
        if not per_user:
            raise ValueError(f"{path}: missing {period}_per_user")
        expected_users = test_users if period == "test" else set(data.validation_users)
        _require(
            len(per_user), len({int(user) for user in per_user}), path, f"unique {period} user IDs"
        )
        exact_users(
            expected_users or set(), {int(user) for user in per_user}, context=f"{path}: {period}"
        )
        for metric in DEFAULT_METRICS:
            values = [float(row[metric.name]) for row in per_user.values()]
            if not all(math.isfinite(value) and 0 <= value <= 1 for value in values):
                raise ValueError(f"{path}: invalid {period} {metric.name}")
            reported = float(run.get(period, {}).get(metric.name, float("nan")))
            if not math.isclose(reported, sum(values) / len(values), rel_tol=1e-10, abs_tol=1e-12):
                raise ValueError(f"{path}: {period}.{metric.name} differs from per-user mean")
    if not math.isclose(run["validation"]["ndcg@20"], max(scores), rel_tol=1e-7, abs_tol=1e-9):
        raise ValueError(f"{path}: validation NDCG@20 differs from selected checkpoint")
    return run


def validate_ledger(
    trials: list[dict[str, Any]],
    data: TuningData,
    *,
    expected_trials: tuple[tuple["TuningCandidate", int], ...] | None = None,
) -> None:
    """Require the complete predeclared grid and agreement with every run artifact."""
    expected = set(tuning_trials() if expected_trials is None else expected_trials)
    seen = set()
    for trial in trials:
        path = Path(trial["output_dir"])
        candidate = TuningCandidate(
            trial["model"],
            trial["learning_rate"],
            trial["regularization"],
            trial.get("alpha"),
            trial.get("beta"),
            trial.get("gamma"),
        )
        key = (candidate, trial["seed"])
        if key not in expected or key in seen:
            raise ValueError(f"{path}: unexpected or duplicate tuning combination {key}")
        seen.add(key)
        if "label" in trial or candidate.model == LIGHTGCNPP_TUNING_MODEL:
            _require(trial.get("label"), candidate.label, path, "ledger.label")
        _require(trial.get("status"), "completed", path, "ledger.status")
    missing = expected - seen
    if missing:
        combinations = sorted((candidate.label, seed) for candidate, seed in missing)
        raise ValueError(
            f"incomplete tuning grid: {len(seen)}/{len(expected)}; "
            f"missing combinations: {combinations}"
        )
    for trial in trials:
        path = Path(trial["output_dir"])
        candidate = TuningCandidate(
            trial["model"],
            trial["learning_rate"],
            trial["regularization"],
            trial.get("alpha"),
            trial.get("beta"),
            trial.get("gamma"),
        )
        run = validate_run(path, candidate, trial["seed"], data)
        for field in (
            "validation",
            "best_epoch",
            "git_commit",
            "manifest_sha256",
            "data_sha256",
            "checkpoint_sha256",
        ):
            _require(trial.get(field), run.get(field), path, f"ledger.{field}")


@dataclass(frozen=True)
class TuningCandidate:
    model: str
    learning_rate: float
    regularization: float
    alpha: float | None = None
    beta: float | None = None
    gamma: float | None = None

    @property
    def label(self) -> str:
        percent = round(TUNING_EXPLICIT_NEGATIVE_PROPORTION * 100)
        base = f"{self.model}_p{percent}_lr{self.learning_rate:g}_l2_{self.regularization:g}"
        if self.model != LIGHTGCNPP_TUNING_MODEL:
            return base
        assert self.alpha is not None and self.beta is not None and self.gamma is not None
        return f"{base}_a{self.alpha:g}_b{self.beta:g}_g{self.gamma:g}"

    def output_dir(self, root: Path, seed: int) -> Path:
        return root / self.label / f"seed_{seed}"

    def train_args(self, root: Path, seed: int) -> list[str]:
        args = [
            "--model",
            self.model,
            "--explicit-negative-proportion",
            str(TUNING_EXPLICIT_NEGATIVE_PROPORTION),
            "--seed",
            str(seed),
            "--learning-rate",
            f"{self.learning_rate:g}",
            "--regularization",
            f"{self.regularization:g}",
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
            str(self.output_dir(root, seed)),
        ]
        if self.model == LIGHTGCNPP_TUNING_MODEL:
            assert self.alpha is not None and self.beta is not None and self.gamma is not None
            args.extend(
                [
                    "--alpha",
                    f"{self.alpha:g}",
                    "--beta",
                    f"{self.beta:g}",
                    "--gamma",
                    f"{self.gamma:g}",
                ]
            )
        return args


def tuning_candidates() -> tuple[TuningCandidate, ...]:
    return tuple(
        TuningCandidate(model, learning_rate, regularization)
        for model in TUNING_MODELS
        for learning_rate in LEARNING_RATES
        for regularization in L2_COEFFICIENTS
    )


def tuning_trials() -> tuple[tuple[TuningCandidate, int], ...]:
    return tuple((candidate, seed) for candidate in tuning_candidates() for seed in TUNING_SEEDS)


def select_candidate(
    scores: list[tuple[TuningCandidate, float]],
) -> TuningCandidate:
    """Highest mean validation NDCG@20; ties prefer lower L2, then lower learning rate."""
    if not scores:
        raise ValueError("no completed candidates to select from")
    return max(
        scores,
        key=lambda item: (item[1], -item[0].regularization, -item[0].learning_rate),
    )[0]


def lightgcnpp_candidates() -> tuple[TuningCandidate, ...]:
    return tuple(
        TuningCandidate(
            LIGHTGCNPP_TUNING_MODEL,
            LIGHTGCNPP_FIXED_LEARNING_RATE,
            LIGHTGCNPP_FIXED_L2,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
        )
        for alpha, beta, gamma in LIGHTGCNPP_POINTS
    )


def lightgcnpp_trials() -> tuple[tuple[TuningCandidate, int], ...]:
    return tuple(
        (candidate, seed) for candidate in lightgcnpp_candidates() for seed in TUNING_SEEDS
    )


def select_lightgcnpp_candidate(
    scores: list[tuple[TuningCandidate, float]],
) -> TuningCandidate:
    """Highest mean validation NDCG@20; ties prefer less input-layer pooling."""
    if not scores:
        raise ValueError("no completed candidates to select from")

    def key(item: tuple[TuningCandidate, float]) -> tuple[float, float, float, float]:
        candidate, mean = item
        assert candidate.alpha is not None and candidate.beta is not None
        assert candidate.gamma is not None
        return (mean, -candidate.gamma, candidate.alpha, candidate.beta)

    return max(scores, key=key)[0]
