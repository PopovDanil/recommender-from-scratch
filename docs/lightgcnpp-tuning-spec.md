# LightGCN++ exploratory tuning specification

This specification was fixed before the LightGCN++ tuning runs and before any new
test evaluation. It covers issue #10: whether LightGCN++ improves on corrected
LightGCN when both receive the same validation-only tuning budget. The result is
exploratory and is not part of the prespecified confirmatory family.

## Question

Corrected LightGCN was selected in the fair-tuning comparison with learning rate
`1e-3` and L2 `1e-3` (see [tuning-results.md](tuning-results.md)). LightGCN++ keeps
that optimization point and searches its three architecture parameters. The
ordinary corrected LightGCN arm reuses the same 18 validation runs that produced
its fair-tuning selection, so both models receive 18 validation trials.

## Fixed settings

| Setting | Value |
| --- | --- |
| Explicit negative proportion | 0.0 |
| Embedding dimension | 64 |
| LightGCN / LightGCN++ layers | 2 |
| Learning rate | `1e-3` |
| L2 coefficient | `1e-3` |
| L2 target | initial embeddings |
| Batch size | 8,192 |
| Epoch budget | 100 (no early stop before the budget) |
| Evaluation interval | 1 epoch |
| Checkpoint selection | validation NDCG@20 |
| Tuning seeds | 1001, 1002 |
| Final reported seeds | 42, 43, 44 |

Every trial uses the frozen split, catalog, candidate sets, masking, negative
sampler and BPR training loop used by the controlled comparison. The tuning runner
never calls the test evaluator and rejects any tuning artifact that contains test
metrics.

## Search space

Alpha, beta and gamma are searched with a balanced nine-point fractional
factorial: each level appears three times, and every pair of levels is crossed
exactly once. The nine points actually run are listed below; they match
`src/tuning.py`, the selection JSON and the published trial table. The paper
defaults `alpha=0.6`, `beta=-0.1`, `gamma=0.2` are **not** a point in this grid:
the `alpha=0.6`, `beta=-0.1` point uses `gamma=0.0`. Each default value occurs
individually, but their joint combination was not evaluated in this search.

The point `alpha=0.5`, `beta=0.5`, `gamma=0.0` uses LightGCN's symmetric degree
normalization, but is not vanilla LightGCN: it still unit-normalizes embeddings
before propagation and excludes the input layer from pooling.

| Alpha | Beta | Gamma |
| ---: | ---: | ---: |
| 0.5 | 0.5 | 0.0 |
| 0.5 | 0.0 | 0.2 |
| 0.5 | -0.1 | 0.5 |
| 0.6 | 0.5 | 0.2 |
| 0.6 | 0.0 | 0.5 |
| 0.6 | -0.1 | 0.0 |
| 0.75 | 0.5 | 0.5 |
| 0.75 | 0.0 | 0.0 |
| 0.75 | -0.1 | 0.2 |

The constants live in `src/tuning.py`. The grid is not extended after seeing
validation or test results.

## Trial count and budget

- LightGCN++: 9 candidates x 2 tuning seeds = 18 validation runs.
- Corrected LightGCN: the 18 validation runs already recorded for the fair-tuning
  search, whose selected configuration is locked in
  `docs/tuning-selection.json`.
- Every trial runs the full 100-epoch budget and keeps the best validation
  checkpoint. Both models use the same triplets per epoch, batch size and optimizer
  update count. LightGCN++ has a higher per-update propagation cost; budgets are
  comparable in trial count, seeds, epochs and updates, not identical in FLOPs.

## Selection rule

For each candidate, validation NDCG@20 is averaged over seeds 1001 and 1002 and the
sample standard deviation is reported. The selected candidate maximizes the mean.
Ties are broken by lower gamma (less input-layer pooling), then higher alpha, then
higher beta. Selection uses validation metrics only.

The selected point is written to `docs/lightgcnpp-tuning-selection.json` before any
final test run. All other candidates remain in the report as unsuccessful settings.

## Final comparison

After the selection is locked, LightGCN++ and corrected LightGCN are retrained for
seeds 42, 43 and 44 and evaluated on test exactly once. Both models use identical
datasets, users, candidate sets, masks, seeds and evaluator. The LightGCN arm is
retrained from its locked fair-tuning selection rather than copied from an earlier
run. Test metrics appear only after this explicit evaluation.

The report is labelled exploratory. If LightGCN++ still loses, the negative result
is reported without further test-guided tuning.

## Reproduction

```bash
uv run python -m scripts.tune --grid lightgcnpp --jobs 3 --device cuda
uv run python -m scripts.analyze_lightgcnpp_tuning
```

The analyzer writes `docs/lightgcnpp-tuning-selection.json` and
`docs/lightgcnpp-tuning-results.md`. Raw runs, checkpoints and logs stay under
`runs/` and are not tracked.
