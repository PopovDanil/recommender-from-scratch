from copy import deepcopy

import pandas as pd
import pytest
from scripts.analyze_popularity import BINS, aggregate_runs, render_table, signature, summarize
from scripts.export_rankings import export_rows
from src.data.processed import ProcessedSplits
from src.evaluation.metrics import DEFAULT_METRICS, EvaluationSplit, evaluate_per_user
from src.models.popularity import Popularity


def test_export_reproduces_canonical_metrics():
    train = pd.DataFrame(
        [
            (1, 1, 5, "positive"),
            (2, 2, 5, "positive"),
            (2, 3, 5, "positive"),
            (2, 4, 5, "positive"),
        ],
        columns=["user_id", "movie_id", "rating", "label"],
    )
    validation = pd.DataFrame([(1, 2, 3, "neutral")], columns=train.columns)
    test = pd.DataFrame([(1, 3, 5, "positive"), (1, 4, 1, "negative")], columns=train.columns)
    catalog = pd.DataFrame({"movie_id": [1, 2, 3, 4], "train_positive_count": [1, 1, 1, 1]})
    splits = ProcessedSplits(train, validation, test, catalog)
    model = Popularity.from_train(train, splits.catalog_ids)
    titles = {i: str(i) for i in range(1, 5)}
    rows = export_rows(splits, model, titles, {"experiment": "popularity"})
    (row,) = rows
    assert row["candidate_set_size"] == 2
    assert [entry["movie_id"] for entry in row["top20"]] == [3, 4]
    assert [entry["test_label"] for entry in row["top20"]] == ["positive", "negative"]
    ranked = [entry["movie_id"] for entry in row["top20"]]
    relevant = {
        entry["movie_id"] for entry in row["test_items"] if entry["test_label"] == "positive"
    }
    expected = evaluate_per_user(
        EvaluationSplit(train, validation, test, catalog), model, period="test"
    )
    for metric in DEFAULT_METRICS:
        assert metric.function(ranked, relevant, metric.k) == pytest.approx(
            expected[1][metric.name]
        )
    stats = summarize(rows, {1: 1, 2: 1, 3: 1, 4: 1})
    assert stats["1-9"]["exposure@20"] == 1
    assert stats["1-9"]["recall@20"] == 1
    assert stats["10-99"]["recall@20"] is None


def popularity_results():
    bins = {
        name: {
            "catalog_items": 10,
            "eligible_users": 5,
            "relevant_test_targets": 7,
            "exposure@20": 0.25,
            "recall@20": 0.2,
        }
        for name in BINS
    }
    results = [
        {
            "configuration": "popularity",
            "seed": None,
            "regularization_on": "not_applicable",
            "bins": deepcopy(bins),
        }
    ]
    for model in ("mf_bpr", "lightgcn_bpr"):
        for percent in (0, 25, 50):
            for seed, recall in zip((42, 43, 44), (0.1, 0.2, 0.3), strict=True):
                run_bins = deepcopy(bins)
                for values in run_bins.values():
                    values["recall@20"] = recall
                results.append(
                    {
                        "configuration": f"{model}_p{percent}",
                        "seed": seed,
                        "regularization_on": "initial",
                        "bins": run_bins,
                    }
                )
    return results


def test_popularity_table_sample_sd_and_counts():
    aggregates = aggregate_runs(popularity_results())
    bin_result = aggregates["mf_bpr_p50"]["bins"]["1-9"]
    assert bin_result["recall@20"] == pytest.approx({"mean": 0.2, "std": 0.1})
    assert bin_result["eligible_users"] == 5
    assert aggregates["popularity"]["bins"]["1-9"]["recall@20"]["std"] is None
    assert "0.200000 ± 0.100000" in render_table(aggregates)


@pytest.mark.parametrize("change", ["missing", "duplicate", "legacy", "population"])
def test_popularity_table_requires_complete_matching_runs(change):
    results = popularity_results()
    if change == "missing":
        results.pop()
    elif change == "duplicate":
        results[-1] = results[-2]
    elif change == "legacy":
        results[-1]["regularization_on"] = "propagated"
    else:
        results[-1]["bins"]["1-9"]["eligible_users"] = 4
    with pytest.raises(ValueError):
        aggregate_runs(results)


def test_signatures_include_dislikes_below_top20():
    rows = [
        {
            "user_id": 1,
            "candidate_set_size": 100,
            "candidate_sha256": "same",
            "test_items": [{"movie_id": 5, "test_label": "negative", "test_rating": 1, "rank": 80}],
        }
    ]
    other = deepcopy(rows)
    other[0]["test_items"] = []
    assert signature(rows) != signature(other)
