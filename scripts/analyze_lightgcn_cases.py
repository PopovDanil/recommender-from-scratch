"""Analyze controlled test-dislike exposure and seed-averaged LightGCN wins/losses.

Only existing canonical ranking exports and saved metrics are read. Rank 20 is
included, lower ranks are better, and dislike exposure averages equally over
users with eligible dislikes, never over user-item pairs.
"""

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any, TypedDict, cast

from src.data.splitting import EXPLICIT_NEGATIVE, POSITIVE
from src.evaluation.metrics import ndcg_at_k
from src.evaluation.paired import exact_users
from src.experiments import EXPLICIT_NEGATIVE_PROPORTIONS, SEEDS
from src.training.artifacts import sha256

from scripts.analyze_popularity import signature
from scripts.analyze_results import BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED, _paired_bootstrap

ROOT = Path(__file__).resolve().parents[1]
DISPLAY_SEED = 42


class Item(TypedDict):
    movie_id: int
    title: str
    rank: int
    test_rating: int | None
    test_label: str


class Ranking(TypedDict):
    user_id: int
    configuration: str
    seed: int | None
    regularization_on: str
    candidate_set_size: int
    candidate_sha256: str
    top20: list[Item]
    test_items: list[Item]


def align_rankings(reference: list[Ranking], current: list[Ranking]) -> None:
    """Require identical users, candidate fingerprints and eligible like/dislike sets."""
    for rows in (reference, current):
        if len(rows) != len({row["user_id"] for row in rows}):
            raise ValueError("Duplicate ranking users")
    exact_users({row["user_id"] for row in reference}, {row["user_id"] for row in current})
    if signature(cast(list[dict[str, Any]], reference)) != signature(
        cast(list[dict[str, Any]], current)
    ):
        raise ValueError("Candidate or eligible test like/dislike sets differ")


def dislike_counts(rows: list[Ranking]) -> dict[int, tuple[int, int]]:
    """Return top-20 dislike hits and eligible dislike denominators per user."""
    counts = {}
    for row in rows:
        dislikes = [item for item in row["test_items"] if item["test_label"] == EXPLICIT_NEGATIVE]
        if any(item["test_rating"] not in (1, 2) for item in dislikes):
            raise ValueError("An explicit test dislike must have rating 1 or 2")
        if dislikes:
            counts[row["user_id"]] = (sum(item["rank"] <= 20 for item in dislikes), len(dislikes))
    return counts


def summarize_dislikes(counts: dict[int, tuple[int, int]]) -> dict[str, float | int]:
    return {
        "users": len(counts),
        "eligible_pairs": sum(total for _, total in counts.values()),
        "top20_hits": sum(hits for hits, _ in counts.values()),
        "macro_mean": statistics.mean(hits / total for hits, total in counts.values()),
    }


def _relative(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def _case(
    user: int, rows: dict[str, Ranking], scores: dict[str, dict[int, float]]
) -> dict[str, Any]:
    mf, graph = rows["mf_bpr"], rows["lightgcn_bpr"]
    mf_top = {item["movie_id"]: item for item in mf["top20"]}
    graph_top = {item["movie_id"]: item for item in graph["top20"]}
    mf_targets = {item["movie_id"]: item for item in mf["test_items"]}
    targets = []
    for item in sorted(
        graph["test_items"], key=lambda item: (item["test_label"], item["movie_id"])
    ):
        old_rank = mf_targets[item["movie_id"]]["rank"]
        targets.append(
            {
                "movie_id": item["movie_id"],
                "title": item["title"],
                "test_rating": item["test_rating"],
                "test_label": item["test_label"],
                "mf_rank": old_rank,
                "lightgcn_rank": item["rank"],
                "rank_gain": old_rank - item["rank"],
            }
        )
    seed_scores = {}
    for model, row in rows.items():
        likes = {item["movie_id"] for item in row["test_items"] if item["test_label"] == POSITIVE}
        seed_scores[model] = ndcg_at_k([item["movie_id"] for item in row["top20"]], likes, 20)
    difference = scores["lightgcn_bpr"][user] - scores["mf_bpr"][user]
    seed_difference = seed_scores["lightgcn_bpr"] - seed_scores["mf_bpr"]
    return {
        "user_id": user,
        "mean_ndcg20": {model: values[user] for model, values in scores.items()},
        "mean_difference": difference,
        "seed42_ndcg20": seed_scores,
        "seed42_difference": seed_difference,
        "seed42_direction_matches_mean": difference * seed_difference > 0,
        "entered_lightgcn_top20": [
            item for item in graph["top20"] if item["movie_id"] not in mf_top
        ],
        "left_mf_top20": [item for item in mf["top20"] if item["movie_id"] not in graph_top],
        "test_items": targets,
    }


def analyze(index_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Verify all 19 prepared exports, reuse canonical NDCG, and pair fixed cohorts."""
    sources = json.loads(index_path.read_text(encoding="utf-8"))["exports"]
    configurations = [
        f"{model}_p{round(p * 100)}"
        for model in ("mf_bpr", "lightgcn_bpr")
        for p in EXPLICIT_NEGATIVE_PROPORTIONS
    ]
    expected = {(name, seed) for name in configurations for seed in SEEDS} | {("popularity", None)}
    keys = [(source["configuration"], source["seed"]) for source in sources]
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("Expected Most Popular and exactly 18 corrected controlled runs")

    reference: list[Ranking] | None = None
    run_results = []
    per_user = []
    values: dict[tuple[str, int | None], dict[int, float]] = {}
    ndcg: dict[tuple[str, int | None], dict[int, float]] = {}
    display: dict[str, dict[int, Ranking]] = {}
    for source in sources:
        path, metrics_path = Path(source["path"]), Path(source["metrics"])
        if sha256(path) != source["sha256"] or sha256(metrics_path) != source["metrics_sha256"]:
            raise ValueError(f"{path}: prepared export or metrics checksum mismatch")
        rows = [
            cast(Ranking, json.loads(line))
            for line in path.read_text(encoding="utf-8").splitlines()
        ]
        if len(rows) != 773:
            raise ValueError(f"{path}: expected 773 primary users")
        align_rankings(reference if reference is not None else rows, rows)
        if reference is None:
            reference = rows
        name, seed = source["configuration"], source["seed"]
        regularization = "not_applicable" if name == "popularity" else "initial"
        saved = json.loads(metrics_path.read_text(encoding="utf-8"))["test_per_user"]
        exact_users({row["user_id"] for row in rows}, {int(user) for user in saved})
        run_scores = {}
        for row in rows:
            if (row["configuration"], row["seed"], row["regularization_on"]) != (
                name,
                seed,
                regularization,
            ):
                raise ValueError(f"{path}: inconsistent configuration/seed/L2 metadata")
            likes = {
                item["movie_id"] for item in row["test_items"] if item["test_label"] == POSITIVE
            }
            score = ndcg_at_k([item["movie_id"] for item in row["top20"]], likes, 20)
            if not math.isclose(score, saved[str(row["user_id"])]["ndcg@20"], abs_tol=1e-12):
                raise ValueError(f"{path}: exported NDCG differs from saved evaluator metrics")
            run_scores[row["user_id"]] = score
        ndcg[name, seed] = run_scores
        counts = dislike_counts(rows)
        summary = summarize_dislikes(counts)
        if summary["users"] != 580 or summary["eligible_pairs"] != 8427:
            raise ValueError(f"{path}: expected 580 dislike users and 8427 eligible pairs")
        values[name, seed] = {user: hits / total for user, (hits, total) in counts.items()}
        run_results.append(
            {
                "configuration": name,
                "seed": seed,
                "source": _relative(path),
                "sha256": source["sha256"],
                "metrics": _relative(metrics_path),
                "metrics_sha256": source["metrics_sha256"],
                **summary,
            }
        )
        for row in rows:
            user = row["user_id"]
            if user not in counts:
                continue
            hits, total = counts[user]
            per_user.append(
                {
                    "configuration": name,
                    "seed": seed,
                    "user_id": user,
                    "numerator": hits,
                    "denominator": total,
                    "value": hits / total,
                    "eligible_dislike_ids": sorted(
                        item["movie_id"]
                        for item in row["test_items"]
                        if item["test_label"] == EXPLICIT_NEGATIVE
                    ),
                }
            )
        if name.endswith("_p50") and seed == DISPLAY_SEED:
            display[name.removesuffix("_p50")] = {row["user_id"]: row for row in rows}

    baseline = next(run for run in run_results if run["configuration"] == "popularity")
    if baseline["top20_hits"] != 173 or not math.isclose(
        baseline["macro_mean"], 0.034381, abs_tol=5e-7
    ):
        raise ValueError("Most Popular does not match the fixed issue #7 reference")
    aggregates = {"popularity": {"mean": baseline["macro_mean"], "std": None}}
    averaged: dict[str, dict[int, float]] = {}
    for name in configurations:
        runs = [run for run in run_results if run["configuration"] == name]
        aggregates[name] = {
            "mean": statistics.mean(run["macro_mean"] for run in runs),
            "std": statistics.stdev(run["macro_mean"] for run in runs),
        }
        averaged[name] = {
            user: statistics.mean(values[name, seed][user] for seed in SEEDS)
            for user in values[name, SEEDS[0]]
        }
    comparisons = {
        f"lightgcn_minus_mf_p{p}": _paired_bootstrap(
            averaged[f"lightgcn_bpr_p{p}"], averaged[f"mf_bpr_p{p}"]
        )
        for p in (0, 50)
    }
    assert reference is not None
    users = sorted(row["user_id"] for row in reference)
    scores = {
        model: {
            user: statistics.mean(ndcg[f"{model}_p50", seed][user] for seed in SEEDS)
            for user in users
        }
        for model in ("mf_bpr", "lightgcn_bpr")
    }
    differences = {user: scores["lightgcn_bpr"][user] - scores["mf_bpr"][user] for user in users}
    wins = sorted(users, key=lambda user: (-differences[user], user))
    losses = sorted(users, key=lambda user: (differences[user], user))
    selected = wins[:2] + losses[:2]
    if any(differences[user] <= 0 for user in wins[:2]) or any(
        differences[user] >= 0 for user in losses[:2]
    ):
        raise ValueError("Expected two positive and two negative qualitative examples")
    cases = [
        _case(user, {model: rows[user] for model, rows in display.items()}, scores)
        for user in selected
    ]
    for user in users:
        per_user.append(
            {
                "configuration": "p50_ndcg_selection",
                "user_id": user,
                "mf_by_seed": [ndcg["mf_bpr_p50", seed][user] for seed in SEEDS],
                "lightgcn_by_seed": [ndcg["lightgcn_bpr_p50", seed][user] for seed in SEEDS],
                "mean_difference": differences[user],
                "win_rank": wins.index(user) + 1,
                "loss_rank": losses.index(user) + 1,
            }
        )
    return {
        "issue": "https://github.com/PopovDanil/recommender-from-scratch/issues/7",
        "primary_users": 773,
        "dislike_users": 580,
        "eligible_dislike_pairs": 8427,
        "definition": (
            "mean_user(count(eligible test dislikes ranked <=20) / count(eligible test dislikes))"
        ),
        "seeds": list(SEEDS),
        "display_seed": DISPLAY_SEED,
        "bootstrap": {"resamples": BOOTSTRAP_RESAMPLES, "seed": BOOTSTRAP_SEED},
        "runs": run_results,
        "aggregates": aggregates,
        "comparisons": comparisons,
        "cases": cases,
        "legacy_candidates": [
            {
                "user_id": user,
                "mean_ndcg20": {model: x[user] for model, x in scores.items()},
                "mean_difference": differences[user],
                "win_rank": wins.index(user) + 1,
                "loss_rank": losses.index(user) + 1,
                "selected": user in selected,
            }
            for user in (911, 1285)
        ],
    }, per_user


def _movie(item: dict[str, Any]) -> str:
    return f"{item['movie_id']}: {str(item['title']).replace('|', '/')}"


def render_report(result: dict[str, Any]) -> str:
    lines = [
        "# LightGCN wins/losses and test-dislike exposure",
        "",
        "## Definition and inputs",
        "",
        "An eligible dislike has test rating 1 or 2 and remains in the training-positive",
        "catalog after masking every train- or validation-rated movie. Existing exports",
        "come from the shared canonical evaluator; no model was trained or re-evaluated.",
        "The same 773 primary users, candidate fingerprints and full eligible like/dislike",
        "sets match across all 19 exports. Exactly 580 users have eligible dislikes,",
        "totalling 8,427 user-movie pairs; their exact IDs and dislike sets match.",
        "",
        "For each of these 580 users, divide the number of eligible dislikes at rank <=20",
        "by all their eligible dislikes, then average users equally. Lower is better.",
        "Most Popular has 173 hits and macro mean 0.034381; 173/8427 = 0.020529 is a",
        "different, pair-weighted quantity. Main Recall/NDCG still use all 773 users.",
        "",
        "## Dislike exposure",
        "",
        "Learned models: mean +/- sample SD over seeds 42, 43, 44. Each seed uses",
        "580 users and 8,427 pairs. Hit counts below follow that same seed order.",
        "",
        "| Configuration | User-macro dislike exposure@20 | Top-20 hits by seed |",
        "| --- | ---: | --- |",
    ]
    for name, aggregate in result["aggregates"].items():
        score = f"{aggregate['mean']:.6f}"
        if aggregate["std"] is not None:
            score += f" +/- {aggregate['std']:.6f}"
        hits = ", ".join(
            str(run["top20_hits"]) for run in result["runs"] if run["configuration"] == name
        )
        lines.append(f"| {name} | {score} | {hits} |")
    lines.extend(
        [
            "",
            "First average each user's metric across the three seeds, then jointly resample",
            f"the 580 users for both models: {BOOTSTRAP_RESAMPLES:,} percentile bootstrap samples,",
            f"fixed RNG seed {BOOTSTRAP_SEED}. Intervals concern users, not newly trained seeds.",
            "",
            "| LightGCN minus MF | Mean difference | 95% paired bootstrap CI |",
            "| --- | ---: | --- |",
        ]
    )
    for name, comparison in result["comparisons"].items():
        lines.append(
            f"| {name} | {comparison['mean_difference']:+.6f} | "
            f"[{comparison['ci95_lower']:+.6f}, {comparison['ci95_upper']:+.6f}] |"
        )
    lines.extend(
        [
            "",
            "Negative differences mean fewer known test dislikes retrieved by LightGCN.",
            "Both observed differences are positive (higher macro dislike exposure for",
            "LightGCN), and both intervals include zero. These intervals do not establish",
            "a reduction or increase relative to MF at either negative proportion.",
            "",
            "## Qualitative cases at 50% explicit negatives",
            "",
            "Select two largest positive and two largest negative mean test NDCG@20",
            "differences (corrected LightGCN minus MF) over seeds 42/43/44 across all 773",
            "users. Ties use ascending user ID. All concrete movie ranks below use the",
            "prespecified seed 42. Lower rank is better; positive rank gain means moving up.",
            "",
        ]
    )
    for case in result["cases"]:
        mean, seed = case["mean_ndcg20"], case["seed42_ndcg20"]
        lines.extend(
            [
                f"### User {case['user_id']}: {'win' if case['mean_difference'] > 0 else 'loss'}",
                "",
                f"Three-seed mean NDCG@20: MF {mean['mf_bpr']:.6f}, "
                f"LightGCN {mean['lightgcn_bpr']:.6f}, "
                f"difference {case['mean_difference']:+.6f}.",
                f"Seed 42: MF {seed['mf_bpr']:.6f}, LightGCN {seed['lightgcn_bpr']:.6f}, "
                f"difference {case['seed42_difference']:+.6f}.",
                "Seed 42 agrees with the mean direction."
                if case["seed42_direction_matches_mean"]
                else "Seed 42 differs from the mean direction (or ties).",
                "",
                "Top-20 membership changes (rank shown in the model retaining the movie):",
                "",
                "| Change | Movie | Test rating | Rank |",
                "| --- | --- | --- | ---: |",
            ]
        )
        for key, change in (
            ("entered_lightgcn_top20", "Entered (LightGCN only)"),
            ("left_mf_top20", "Left (MF only)"),
        ):
            for item in case[key]:
                rating = item["test_rating"] if item["test_rating"] is not None else "unobserved"
                lines.append(f"| {change} | {_movie(item)} | {rating} | {item['rank']} |")
        lines.extend(
            [
                "",
                "Every eligible test like and dislike, including positions below 20:",
                "",
                "| Movie | Test rating | Label | MF rank | LightGCN rank | "
                "Rank gain (MF - LightGCN) |",
                "| --- | ---: | --- | ---: | ---: | ---: |",
            ]
        )
        for item in case["test_items"]:
            lines.append(
                f"| {_movie(item)} | {item['test_rating']} | {item['test_label']} | "
                f"{item['mf_rank']} | {item['lightgcn_rank']} | {item['rank_gain']:+d} |"
            )
        likes = [item for item in case["test_items"] if item["test_label"] == POSITIVE]
        up = sum(item["rank_gain"] > 0 for item in likes)
        down = sum(item["rank_gain"] < 0 for item in likes)
        mf_hits = sum(item["mf_rank"] <= 20 for item in likes)
        graph_hits = sum(item["lightgcn_rank"] <= 20 for item in likes)
        largest = max(likes, key=lambda item: abs(item["rank_gain"]))
        lines.extend(
            [
                "",
                f"At seed 42, eligible likes moving up/down: {up}/{down}; "
                f"top-20 like hits change from {mf_hits} to {graph_hits}.",
                f"Largest measured position change: {_movie(largest)} "
                f"(rating {largest['test_rating']}), "
                f"MF rank {largest['mf_rank']} to LightGCN rank {largest['lightgcn_rank']}.",
                "The positive-target positions determine the NDCG change through the shared",
                "log-discounted metric.",
                f"Eligible test dislikes for this user: {len(case['test_items']) - len(likes)}.",
                "Unobserved recommendations have no test rating and cannot be treated as dislikes.",
                "",
            ]
        )
    lines.extend(
        [
            "## Provisional legacy candidates",
            "",
            "Ranks below are among all 773 users (1 = strongest win/loss respectively).",
            "",
            "| User | MF mean NDCG@20 | LightGCN mean NDCG@20 | Difference | "
            "Win rank | Loss rank | Selected |",
            "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for row in result["legacy_candidates"]:
        mean = row["mean_ndcg20"]
        lines.append(
            f"| {row['user_id']} | {mean['mf_bpr']:.6f} | {mean['lightgcn_bpr']:.6f} | "
            f"{row['mean_difference']:+.6f} | {row['win_rank']} | {row['loss_rank']} | "
            f"{row['selected']} |"
        )
    lines.extend(
        [
            "",
            "## Audit and limitations",
            "",
            "[Machine-readable results](lightgcn-cases-analysis.json) include per-run counts,",
            "macro metrics, checksums, intervals, all case targets and legacy-candidate ranks.",
            "Per-user numerators, denominators, eligible dislike IDs and all 773 selection scores",
            f"are in `{result['details']['path']}`",
            f"(SHA-256 `{result['details']['sha256']}`). Values use full precision in these files.",
            "",
            "These four cases were selected after observing test outcomes and describe extremes,",
            "not typical users or independent evidence of general improvement. They have no",
            "eligible dislikes and illustrate positive-target ranking only; the aggregate",
            "dislike analysis uses the separate, fixed 580-user subset. Test dislikes measure only",
            "observed low ratings; unobserved movies are not presumed liked or disliked.",
            "",
            "Top-20 swaps identify membership and the displayed model's exact rank. The other",
            "model's rank is known only to exceed 20 for unobserved movies, because existing",
            "exports retain full ranks only for eligible test likes/dislikes. All such targets",
            "have exact positions above. No causal claim about genre, graph neighborhoods or",
            "individual preferences follows from these rankings. Bootstrap intervals condition",
            "on these fitted runs and users, with no multiple-comparison significance claim.",
            "",
            "Reproduce from the repository root without training:",
            "",
            "```bash",
            "uv run python -m scripts.analyze_lightgcn_cases",
            "```",
            "",
            "The default input is `runs/imported-issue6/provenance/verified-exports.json`.",
            "Use fresh `--output`, `--report` and `--details` paths to preserve existing outputs.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs",
        type=Path,
        default=ROOT / "runs/imported-issue6/provenance/verified-exports.json",
    )
    parser.add_argument("--output", type=Path, default=ROOT / "docs/lightgcn-cases-analysis.json")
    parser.add_argument("--report", type=Path, default=ROOT / "docs/lightgcn-cases.md")
    parser.add_argument("--details", type=Path, default=ROOT / "runs/issue7/per-user.jsonl")
    args = parser.parse_args()
    for path in (args.output, args.report, args.details):
        if path.exists():
            raise FileExistsError(path)
    result, per_user = analyze(args.inputs)
    args.details.parent.mkdir(parents=True, exist_ok=True)
    with args.details.open("x", encoding="utf-8", newline="\n") as handle:
        for row in per_user:
            handle.write(
                json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
            )
    result["details"] = {"path": _relative(args.details), "sha256": sha256(args.details)}
    for path, content in (
        (args.output, json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"),
        (args.report, render_report(result)),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
    print(
        json.dumps(
            {
                "aggregates": result["aggregates"],
                "comparisons": result["comparisons"],
                "selected_users": [case["user_id"] for case in result["cases"]],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
