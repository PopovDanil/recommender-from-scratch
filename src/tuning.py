"""Predeclared validation-only tuning grid for MF and corrected LightGCN.

The grid is fixed before any tuning run and before new test results. Both models
receive the same nine learning-rate/L2 candidates and the same two tuning seeds.
Only validation NDCG@20 is used for selection; test metrics are never written by
the tuning runner.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Final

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


@dataclass(frozen=True)
class TuningCandidate:
    model: str
    learning_rate: float
    regularization: float

    @property
    def label(self) -> str:
        percent = round(TUNING_EXPLICIT_NEGATIVE_PROPORTION * 100)
        return f"{self.model}_p{percent}_lr{self.learning_rate:g}_l2_{self.regularization:g}"

    def output_dir(self, root: Path, seed: int) -> Path:
        return root / self.label / f"seed_{seed}"

    def train_args(self, root: Path, seed: int) -> list[str]:
        return [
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
