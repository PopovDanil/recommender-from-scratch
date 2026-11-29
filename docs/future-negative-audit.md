# Future-positive negative-sampling audit

## Replay of corrected controlled runs

Seed 42, 50% explicit negatives. The unchanged train-only NegativeSampler is
called for the entire train set at every epoch before selecting audit pairs.
MF includes events through its actual best epoch 40; corrected LightGCN through
its best epoch 48. Full test ranks come from the prepared corrected exports.

| User / movie | Title | Test rating | MF epochs (count) | MF rank | LightGCN epochs (count) | LightGCN rank |
| --- | --- | ---: | --- | ---: | --- | ---: |
| 4079 / 3035 | Mister Roberts (1955) | 4 | [30] (1) | 7 | [30] (1) | 2 |
| 911 / 224 | Don Juan DeMarco (1995) | 4 | [13, 13, 19, 24] (4) | 139 | [13, 13, 19, 24, 47] (5) | 280 |
| 1285 / 3039 | Trading Places (1983) | 4 | [21, 23, 31, 35, 37] (5) | 2 | [21, 23, 31, 35, 37, 41] (6) | 25 |

[Compact replay](future-negative-replay.json) contains each selected occurrence's
epoch, positive-array index, original train CSV row, user/positive/negative IDs,
positive timestamp and batch position. It also records full-array hashes for
every raw negative vector and batch permutation, without storing all triplets.

The 4079/3035 collision occurs once: epoch 30, positive index 347171, train row 275496, positive movie 3654, batch 5 (offset 1180).

## One controlled post-hoc diagnostic

This intervention uses the future identity of movie 3035 and is not a valid
production sampling rule. The ordinary train-only protocol is unchanged.
The smallest train-unrated catalog ID except 3035 is selected without RNG draws:
**3035 -> 2** for user 4079 at the single replayed occurrence.

Both models are compared at fixed epoch **40**, chosen from the
original MF validation metadata before the intervention. No new checkpoint is
selected using validation or test. The diagnostic reuses the shared training loop,
initialization, Adam settings, positive ordering and batch-shuffle seed. Sampling
always completes normally before the selected negative is replaced; all other
negative entries and future sampler RNG draws remain unchanged.

| Current-environment MF p50/seed 42 | Full target rank at epoch 40 |
| --- | ---: |
| Ordinary control (reused: True) | 7 |
| One deterministic replacement | 7 |

The existing local control was produced on CPU; the corrected imported runs in
the replay table were produced on CUDA. Those environments give different fitted
parameters and can give different ranks. The intervention comparison uses only
the local CPU control and CPU intervention with the same frozen data and settings.

Before the first intervention, all epoch reports (including exact floating-point
loss, update count and realized explicit share) match the local control for epochs
1-29. Raw sampler arrays match the full-train replay on every epoch, including
after intervention. Replacement count and positive index match the replay exactly.
The historical control has no intermediate parameter hashes, so direct bitwise
comparison of its intermediate weight tensors is unavailable. Intervention weight
hashes and a pre-intervention checkpoint are retained under `runs/issue3/`.

## Interpretation and limits

Observed full rank: **7 -> 7**. Target score: 3.482511 -> 3.507311.

The future-positive collision is reproduced. Its occurrence alone does not show
that it harmed the eventual rank. The fixed-epoch rank comparison above measures
only this one user/movie pair, seed, deterministic replacement and CPU execution.
It does not estimate a general effect across movies, users, seeds or backends.
No experiment grid, retraining of the main results, or held-out-aware production
sampler was introduced. Existing checkpoints, metrics and exports were preserved.

[Diagnostic results](future-negative-counterfactual.json) record data/manifest
checksums, source artifacts, environment, exact replacements and target ranks.

## Commands

```bash
uv run python -m scripts.audit_future_negatives replay
uv run python -m scripts.audit_future_negatives diagnostic
```

Commands refuse to overwrite completed outputs or intervention directories.
Replay accepts `--output` for a fresh destination. Diagnostic training writes
progress/checkpoints to `runs/issue3/intervention/`; its process log is
`runs/issue3/diagnostic.log` when started as recorded in HANDOFF.
