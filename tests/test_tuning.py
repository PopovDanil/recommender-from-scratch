from pathlib import Path

from src.tuning import (
    L2_COEFFICIENTS,
    LEARNING_RATES,
    TUNING_MODELS,
    TUNING_SEEDS,
    TuningCandidate,
    select_candidate,
    tuning_candidates,
    tuning_trials,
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
