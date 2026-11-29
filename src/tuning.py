"""Predeclared validation-only tuning grids.

The fair grid gives MF and corrected LightGCN the same nine learning-rate/L2
candidates and two tuning seeds. The exploratory LightGCN++ grid fixes that
selected learning rate and L2 and searches nine alpha/beta/gamma points on the
same seeds. Only validation NDCG@20 is used for selection; test metrics are never
written by the tuning runner.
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
