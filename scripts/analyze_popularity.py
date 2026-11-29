"""Measure train-popularity exposure and recall from exported test rankings."""

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

import pandas as pd
from src.data.splitting import POSITIVE
from src.experiments import SEEDS

# Log-like fixed thresholds, independent of validation and test results.
BINS = ("1-9", "10-99", "100-999", "1000+")


def popularity_bin(count: int) -> str:
    if count < 1:
        raise ValueError("Catalog popularity must be positive")
    return BINS[0 if count < 10 else 1 if count < 100 else 2 if count < 1000 else 3]


def summarize(rows: list[dict[str, Any]], counts: dict[int, int]) -> dict[str, Any]:
    users = [row["user_id"] for row in rows]
    if len(users) != len(set(users)) or not users:
        raise ValueError("Ranking export must contain unique eligible users")
    result: dict[str, Any] = {}
    for name in BINS:
        exposures = []
        recalls = []
        total_targets = 0
        for row in rows:
            top = row["top20"]
            if not top:
                raise ValueError("Empty candidate ranking")
            exposures.append(
                sum(popularity_bin(counts[item["movie_id"]]) == name for item in top) / len(top)
            )
            targets = [
                item
                for item in row["test_items"]
                if item["test_label"] == POSITIVE
                and popularity_bin(counts[item["movie_id"]]) == name
            ]
            if targets:
                total_targets += len(targets)
                recalls.append(sum(item["rank"] <= 20 for item in targets) / len(targets))
        result[name] = {
            "catalog_items": sum(popularity_bin(c) == name for c in counts.values()),
            "eligible_users": len(recalls),
            "relevant_test_targets": total_targets,
            "exposure@20": sum(exposures) / len(exposures),
            "recall@20": sum(recalls) / len(recalls) if recalls else None,
        }
    return result


def signature(
    rows: list[dict[str, Any]],
) -> dict[int, tuple[int, str, tuple[tuple[int, str, int], ...]]]:
    return {
        row["user_id"]: (
            row["candidate_set_size"],
            row["candidate_sha256"],
            tuple(
                sorted(
                    (item["movie_id"], item["test_label"], item["test_rating"])
                    for item in row["test_items"]
                )
            ),
        )
        for row in rows
    }


def aggregate_runs(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Require the baseline and all 18 controlled runs; use sample SD across seeds."""
    configurations = [
        f"{model}_p{percent}" for model in ("mf_bpr", "lightgcn_bpr") for percent in (0, 50, 25)
    ]
    expected: set[tuple[str, int | None]] = {
        (configuration, seed) for configuration in configurations for seed in SEEDS
    }
    expected.add(("popularity", None))
    keys = [(run["configuration"], run["seed"]) for run in results]
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("Popularity table requires Most Popular and all 18 controlled runs")
    aggregates: dict[str, Any] = {}
    for configuration in ["popularity", *configurations]:
        runs = [run for run in results if run["configuration"] == configuration]
        regularization = "not_applicable" if configuration == "popularity" else "initial"
        if any(run["regularization_on"] != regularization for run in runs):
            raise ValueError(f"{configuration}: unexpected regularization_on")
        bins = {}
        for name in BINS:
            first = runs[0]["bins"][name]
            counts = {
                key: first[key]
                for key in ("catalog_items", "eligible_users", "relevant_test_targets")
            }
            for run in results:
                if any(run["bins"][name][key] != count for key, count in counts.items()):
                    raise ValueError(f"{configuration}: {name} population differs")
            metrics = {}
            for metric in ("exposure@20", "recall@20"):
                values = [run["bins"][name][metric] for run in runs]
                if all(value is None for value in values):
                    metrics[metric] = {"mean": None, "std": None}
                elif any(value is None for value in values):
                    raise ValueError(f"{configuration}: inconsistent empty target bin {name}")
                else:
                    metrics[metric] = {
                        "mean": statistics.mean(values),
                        "std": statistics.stdev(values) if len(values) > 1 else None,
                    }
            bins[name] = {**counts, **metrics}
        aggregates[configuration] = {"seeds": [run["seed"] for run in runs], "bins": bins}
    return aggregates


def render_table(aggregates: dict[str, Any]) -> str:
    lines = [
        "# Popularity groups on the controlled test cohort",
        "",
        "Groups use positive training counts only. Exposure averages over all 773 users;",
        "recall averages over users with at least one positive target in the group.",
        "Learned models show mean ± sample SD across seeds 42, 43, 44.",
        "",
        "| Train positives | Catalog movies | Recall-eligible users | Positive test targets |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name in BINS:
        counts = aggregates["popularity"]["bins"][name]
        lines.append(
            f"| {name} | {counts['catalog_items']} | {counts['eligible_users']} | "
            f"{counts['relevant_test_targets']} |"
        )
    lines.extend(
        [
            "",
            "| Configuration | Train positives | Exposure@20 | Recall@20 |",
            "| --- | --- | ---: | ---: |",
        ]
    )
    for configuration, result in aggregates.items():
        for name in BINS:
            cells = []
            for metric in ("exposure@20", "recall@20"):
                value = result["bins"][name][metric]
                cell = "undefined" if value["mean"] is None else f"{value['mean']:.6f}"
                if value["std"] is not None:
                    cell += f" ± {value['std']:.6f}"
                cells.append(cell)
            lines.append(f"| {configuration} | {name} | {' | '.join(cells)} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rankings", nargs="+", type=Path)
    parser.add_argument("--catalog", type=Path, default=Path("data/processed/ml-1m/catalog.csv"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--table-output", type=Path)
    args = parser.parse_args()
    counts = {
        int(i): int(n)
        for i, n in pd.read_csv(args.catalog)[["movie_id", "train_positive_count"]].itertuples(
            index=False, name=None
        )
    }
    reference = None
    results = []
    for path in args.rankings:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        for row in rows:
            for key in ("configuration", "seed", "regularization_on"):
                if row[key] != rows[0][key]:
                    raise ValueError(f"{path}: inconsistent {key} across users")
        current = signature(rows)
        if len(current) != 773:
            raise ValueError(f"{path}: expected 773 users, got {len(current)}")
        if reference is not None and current != reference:
            raise ValueError(f"{path}: user, target or candidate population differs")
        reference = current
        results.append(
            {
                "source": str(path),
                "configuration": rows[0]["configuration"],
                "seed": rows[0]["seed"],
                "regularization_on": rows[0]["regularization_on"],
                "bins": summarize(rows, counts),
            }
        )
    payload: dict[str, Any] = {"bins": list(BINS), "runs": results}
    table = None
    if args.table_output:
        payload["aggregates"] = aggregate_runs(results)
        table = render_table(payload["aggregates"])
        if args.table_output.exists():
            raise FileExistsError(args.table_output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
        handle.write("\n")
    if table is not None:
        args.table_output.parent.mkdir(parents=True, exist_ok=True)
        args.table_output.write_text(table, encoding="utf-8")


if __name__ == "__main__":
    main()
