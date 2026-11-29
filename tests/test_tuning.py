from collections import Counter
from pathlib import Path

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
    lightgcnpp_candidates,
    lightgcnpp_trials,
    select_candidate,
    select_lightgcnpp_candidate,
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
