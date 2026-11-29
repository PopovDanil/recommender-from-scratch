# Fair validation-tuning specification

The search space, seeds and selection rule were fixed before the tuning runs and
before any new test results. The protocol revision below was also made before any
test evaluation. This specification answers a different question from the strict
controlled comparison: what each model can reach when MF and corrected LightGCN
receive the same validation-tuning budget. The controlled comparison keeps every
hyperparameter identical across models and remains the basis for the graph-effect
claim.

## Protocol revision before test

Two validation-only pilots exposed early-stopping artifacts. With patience 10,
LightGCN on tuning seeds 1001 and 1002 peaked at epoch 2 and stopped at epoch 12
inside the initial plateau. Raising patience to 20 fixed the `1e-3` learning rate
but still stopped the `5e-4` LightGCN runs at epoch 23 before their slower
improvement began. The controlled seeds happened to clear the plateau, so the
pilot behaviour was an early-stopping artifact rather than a model property.

Both pilots were discarded before any test evaluation and are retained under
`runs/tuning_pilot_patience10` and `runs/tuning_pilot_patience20` (ignored). The
final protocol removes early stopping from the tuning budget: every trial runs
the full 100 epochs and the best validation checkpoint within that fixed budget is
selected. This gives MF and LightGCN identical epoch budgets and avoids a patience
threshold that penalizes slower-converging candidates. The pilots contained
validation metrics only.

## Search space

Both models search the same learning-rate and L2 grid at 0% explicit negatives:

| Dimension | Values |
| --- | --- |
| Learning rate | `1e-3`, `5e-4`, `1e-4` |
| L2 coefficient | `1e-5`, `1e-4`, `1e-3` |

Nine candidates per model. LightGCN uses two propagation layers in every trial;
layer count is not searched, so the trial count and update budget stay identical
to MF. This is a deliberate limitation, not an architecture comparison.

## Fixed settings

| Setting | Value |
| --- | --- |
| Explicit negative proportion | 0.0 |
| Embedding dimension | 64 |
| LightGCN layers | 2 |
| Batch size | 8,192 |
| Epoch budget | 100 (no early stop before the budget) |
| Evaluation interval | 1 epoch |
| L2 target | initial embeddings |
| Checkpoint selection | validation NDCG@20 |
| Tuning seeds | 1001, 1002 |
| Final reported seeds | 42, 43, 44 |

Every trial uses the frozen split, catalog, candidate sets, masking and negative
sampler. The tuning runner never calls the test evaluator and rejects any tuning
artifact that contains test metrics.

## Trial count and budget

- 9 candidates x 2 tuning seeds = 18 validation runs per model.
- 36 validation runs total; MF and LightGCN each receive the same 18 runs.
- Every trial runs the full 100-epoch budget and keeps the best validation
  checkpoint. The same triplets per epoch, batch size and optimizer update count
  apply to both models. LightGCN has a higher per-update propagation cost; the
  budgets are comparable in trial count, seeds, epochs and updates, not identical
  in FLOPs.

## Aggregation and selection

For each candidate, validation NDCG@20 is averaged over seeds 1001 and 1002 and
the sample standard deviation is reported. The selected candidate maximizes the
mean validation NDCG@20. Ties are broken by lower L2 coefficient, then lower
learning rate. The selection uses validation metrics only.

After selection is written to `docs/tuning-selection.json`, each selected
configuration is retrained for seeds 42, 43 and 44 and evaluated on test exactly
once. Tuning runs remain validation-only.

## Recording and reproduction

The runner writes a ledger under `runs/tuning/` containing every attempted
candidate, including failed or partial runs. The selector writes
`docs/tuning-results.md` and `docs/tuning-selection.json` with the complete
attempt table, candidate aggregates, selected configurations and the exact
commands needed to reproduce them. Raw runs and checkpoints stay under `runs/`
and are not tracked.

```bash
uv run python -m scripts.tune --jobs 4
uv run python -m scripts.analyze_tuning
```

## Relationship to the controlled comparison

The selector requires all 36 unique runs before publishing a choice. Each run's
CLI, fixed settings, data/checkpoint checksums, canonical validation users and
100 completed epochs must match the protocol and ledger. The best checkpoint
may precede epoch 100. Invalid completed attempts remain in place; the runner
uses a new `seed_<seed>_retry_<n>` directory and records the rejected attempts.
A directory without completed metrics is reported as partial without starting
a retry, because its training process may still be running. Inspect that attempt
before choosing a fresh output directory for a retry.

Final test results must match the selected configuration and the exact canonical
773-user cohort, including all six seeds across the two models. Validation
failures leave both output files unchanged. A completed test report is also
preserved when final runs are missing. For a new reproduction while retaining
published results, supply fresh `--selection-output` and `--report-output` paths.
Both outputs are staged before publication; if replacing the report fails, the
previous selection is restored (or the new selection removed if none existed).

The controlled comparison fixes learning rate and L2 at `1e-3` and `1e-5` for
both models and asks whether graph propagation helps under identical settings.
The fair-tuning comparison lets each model choose its own point from the same
predeclared grid and asks what each model reaches under an equal search budget.
The two results are reported separately and are not pooled. The exploratory
LightGCN++ matched-budget search is specified separately in
[lightgcnpp-tuning-spec.md](lightgcnpp-tuning-spec.md).

Controlled runs use patience 10, whereas fair tuning and its final runs use the
full 100-epoch budget. Their difference cannot be attributed to learning rate/L2
selection alone.
