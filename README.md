# recommender-from-scratch

From-scratch comparison of BPR matrix factorization, LightGCN and a LightGCN++
extension on MovieLens-1M, with a most-popular baseline and three target
explicit-negative proportions.

## Setup

```bash
uv sync
uv run pre-commit install
```

## Data preparation

Download the fixed MovieLens-1M release from GroupLens and extract it to
`data/ml-1m/`. Raw data, generated splits and run artifacts are not committed.

```bash
uv run python -m scripts.eda_movielens   # writes docs/data-audit.md
uv run python -m scripts.prepare_data    # writes data/processed/ml-1m and data/manifest.yaml
```

The temporal boundaries are fixed in `src/data/splitting.py`. The manifest records
the exact boundaries, period counts, catalog checksum, negative-pool audit and the
experiment grid. Rerun both scripts after changing the raw data or the protocol
constants; do not edit generated files by hand.


## Full reproducibility

  One command reproduces the main results from a fresh clone:

  ```bash
  uv run python -m scripts.run_all
  ```

  This command:                         
  1. Installs the locked environment (uv sync --frozen)
  2. Downloads and verifies the MovieLens-1M archive checksum
  3. Prepares the frozen split and manifest
  4. Runs Most Popular baseline, MF and LightGCN (0% and 50% explicit negatives,
     seeds 42–44)
  5. Evaluates each checkpoint exactly once
  6. Exports per-user rankings (top-20, full ranks, test dislikes)
  7. Runs statistical analysis and regenerates final tables

  Smoke test (1 epoch, 1 seed, ~2 min):
  uv run python -m scripts.run_all --smoke

  With LightGCN++ (exploratory, not included by default):
  uv run python -m scripts.run_all --with-lightgcnpp

 Note: All test comparisons in this project are preliminary. Models and hyperparameters were selected using validation NDCG@20 only. Test results are reported once per checkpoint and are not used for model selection.

  Results

  The controlled comparison is in results.md (docs/results.md); the separate equal-tuning-budget comparison is in tuning-results.md (docs/tuning-results.md), with its predeclared search space in tuning-spec.md (docs/tuning-spec.md). The exploratory LightGCN++ tuning search and its matched-budget comparison are in lightgcnpp-tuning-spec.md (docs/lightgcnpp-tuning-spec.md) and lightgcnpp-tuning-results.md (docs/lightgcnpp-tuning-results.md).
