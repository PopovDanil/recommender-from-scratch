from copy import deepcopy

import pytest
from scripts.analyze_lightgcn_cases import align_rankings, dislike_counts, summarize_dislikes


def rankings():
    return [
        {
            "user_id": user,
            "candidate_set_size": 100,
            "candidate_sha256": "same",
            "test_items": [
                {"movie_id": movie, "test_label": "negative", "test_rating": 1, "rank": rank}
                for movie, rank in enumerate(ranks, 1)
            ],
        }
        for user, ranks in ((1, [20]), (2, [1, 21, 30, 40]))
    ]


def test_dislike_exposure_macro_averages_users_and_includes_rank20():
    rows = rankings()
    rows.append({"user_id": 3, "test_items": []})
    counts = dislike_counts(rows)
    assert counts == {1: (1, 1), 2: (1, 4)}
    summary = summarize_dislikes(counts)
    assert summary == {"users": 2, "eligible_pairs": 5, "top20_hits": 2, "macro_mean": 0.625}
    assert summary["macro_mean"] != summary["top20_hits"] / summary["eligible_pairs"]


@pytest.mark.parametrize("change", ["user", "dislike", "duplicate"])
def test_alignment_rejects_different_users_or_dislikes(change):
    reference = rankings()
    current = deepcopy(reference)
    if change == "user":
        current[1]["user_id"] = 3
    elif change == "dislike":
        current[1]["test_items"][0]["movie_id"] = 99
    else:
        current.append(deepcopy(current[0]))
    with pytest.raises(ValueError):
        align_rankings(reference, current)
