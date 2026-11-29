from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
from scripts.audit_future_negatives import replace_target, train_unrated_replacement
from src.data.negatives import NegativeSampler, SampledNegatives


def test_replacement_uses_only_train_unrated_catalog_items():
    train = pd.DataFrame(
        [(1, 1, "positive"), (1, 2, "negative"), (1, 3, "neutral")],
        columns=["user_id", "movie_id", "label"],
    )
    assert train_unrated_replacement(train, (1, 2, 3, 4, 5), 1, 4) == 5
    with pytest.raises(ValueError, match="train-unrated"):
        train_unrated_replacement(train, (1, 2, 3, 4, 5), 1, 3)


def test_replacement_preserves_other_samples_and_sampler_rng():
    train = pd.DataFrame(
        [(1, 1, "positive"), (1, 2, "positive"), (2, 1, "positive")],
        columns=["user_id", "movie_id", "label"],
    )
    baseline = NegativeSampler(train, (1, 2, 3, 4), 0.5, seed=42)
    intervention = NegativeSampler(train, (1, 2, 3, 4), 0.5, seed=42)
    total_changes = 0
    for _ in range(4):
        expected = baseline.sample()
        raw = intervention.sample()
        state = deepcopy(intervention._rng.bit_generator.state)
        changed, indices = replace_target(raw, intervention.positive_user_ids, 1, 3, 4)
        total_changes += len(indices)
        mask = (intervention.positive_user_ids == 1) & (expected.items == 3)
        assert np.array_equal(indices, np.flatnonzero(mask))
        assert np.array_equal(raw.items, expected.items)
        assert np.array_equal(changed.items[~mask], expected.items[~mask])
        assert np.all(changed.items[mask] == 4)
        assert changed.explicit_count == expected.explicit_count
        assert intervention._rng.bit_generator.state == state == baseline._rng.bit_generator.state
    assert total_changes > 0
    assert np.array_equal(baseline.sample().items, intervention.sample().items)


def test_replacement_does_not_modify_the_original_array_or_other_users():
    raw = SampledNegatives(np.array([3035, 3035, 8]), explicit_count=1)
    users = np.array([4079, 911, 4079])
    changed, indices = replace_target(raw, users, 4079, 3035, 1)
    assert indices.tolist() == [0]
    assert raw.items.tolist() == [3035, 3035, 8]
    assert changed.items.tolist() == [1, 3035, 8]
