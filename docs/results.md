# Stage 2 results: MF + BPR vs LightGCN + BPR

This report covers the six proposal configurations, the most-popular baseline, the
corrected-versus-legacy LightGCN L2 comparison, a three-configuration LightGCN++
extension and a separate exploratory matched-budget LightGCN++ tuning search. All
numbers are full-catalog ranking metrics on the frozen temporal split, averaged
equally over eligible users. Each configuration uses seeds 42, 43 and 44;
tables report mean ± sample standard deviation across seeds.

The LightGCN implementation is described in [lightgcn.md](lightgcn.md); LightGCN++
is implemented in `src/models/lightgcnpp.py`. Raw runs are written under `runs/`
(not tracked); the machine-readable aggregation, per-user statistics and bootstrap
results are in `analysis.json`. The LightGCN++ comparisons are exploratory and are
not part of the prespecified four-test family.

## Protocol and training setup

- Shared catalog: 3,492 movies with at least one positive training interaction.
- Validation starts 2001-01-01; test starts 2001-07-01 (UTC).
- 890 validation and 773 test users are eligible under the shared eligibility rules.
- Positive = rating 4–5; explicit negative = rating 1–2; rating 3 is neutral.
- BPR triplets: one negative per positive training interaction per epoch.
- Realized explicit-negative proportions are reported in the tables; fallback users
  lower them slightly relative to the target.
- The controlled comparison uses embedding dimension 64, learning rate 1e-3, L2
  penalty 1e-5, batch size 8,192, at most 100 epochs and early stopping with
  patience 10 for all models.
- The separate fair-tuning comparison uses the predeclared search in
  [tuning-spec.md](tuning-spec.md): 9 learning-rate/L2 candidates on tuning seeds
  1001 and 1002, a full 100-epoch budget per trial and validation-only selection.
- The corrected family applies L2 to the initial trainable embeddings. The legacy
  LightGCN ablation applies the same L2 coefficient to propagated embeddings and is
  reported separately.
- LightGCN uses two propagation layers. The checkpoint with the best validation
  NDCG@20 is selected before the test evaluation.
- LightGCN++ uses `D^-α A D^-β` normalization with `α=0.6`, `β=-0.1`,
  unit-normalized embeddings before each propagation step and `γ=0.2` pooling of
  the input layer against the mean propagated layer. These are the paper's
  recommended defaults and were not tuned on this dataset.

## Test metrics

| configuration | realized explicit | best epoch | Recall@10 | Recall@20 | NDCG@10 | NDCG@20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Popularity | — | — | 0.0612 | 0.1005 | 0.1758 | 0.1679 |
| MF + BPR, 0% | 0.000 | 38.3 | 0.0673 ± 0.0024 | 0.1149 ± 0.0012 | 0.1962 ± 0.0022 | 0.1902 ± 0.0006 |
| MF + BPR, 25% | 0.2447 ± 0.0001 | 34.7 | 0.0746 ± 0.0004 | 0.1204 ± 0.0016 | 0.1999 ± 0.0027 | 0.1927 ± 0.0009 |
| MF + BPR, 50% | 0.4893 ± 0.0001 | 37.7 | 0.0681 ± 0.0035 | 0.1110 ± 0.0034 | 0.1835 ± 0.0042 | 0.1778 ± 0.0038 |
| LightGCN + BPR, 0% | 0.000 | 71.0 | 0.0688 ± 0.0009 | 0.1191 ± 0.0010 | 0.2016 ± 0.0004 | 0.1951 ± 0.0003 |
| LightGCN + BPR, 25% | 0.2447 ± 0.0001 | 52.7 | 0.0791 ± 0.0019 | 0.1296 ± 0.0004 | 0.2099 ± 0.0029 | 0.2022 ± 0.0012 |
| LightGCN + BPR, 50% | 0.4893 ± 0.0000 | 49.7 | 0.0802 ± 0.0013 | 0.1307 ± 0.0017 | 0.2071 ± 0.0013 | 0.1995 ± 0.0013 |

Validation NDCG@20 at the selected checkpoints:

| configuration | validation NDCG@20 |
| --- | ---: |
| MF + BPR, 0% | 0.1748 ± 0.0008 |
| MF + BPR, 25% | 0.1683 ± 0.0017 |
| MF + BPR, 50% | 0.1524 ± 0.0015 |
| LightGCN + BPR, 0% | 0.1811 ± 0.0004 |
| LightGCN + BPR, 25% | 0.1805 ± 0.0005 |
| LightGCN + BPR, 50% | 0.1741 ± 0.0010 |

LightGCN beats the popularity baseline by a wide margin and beats MF + BPR at every
negative proportion. The margin is small at 0% and larger at 50%. LightGCN also
shows lower seed variance than MF on NDCG@20.

## Confirmatory paired comparisons

Comparisons use test NDCG@20. Each user's metric is averaged across the three seeds
within a configuration, and differences are paired on the 773 users eligible at test.
Confidence intervals are percentile intervals from 10,000 user-level bootstrap
resamples. The Wilcoxon signed-rank test is a complementary check; `Holm p` applies
the prespecified four-test family.

| comparison | mean difference | 95% paired bootstrap CI | Wilcoxon p | Holm p |
| --- | ---: | ---: | ---: | ---: |
| LightGCN − MF, 0% | +0.0049 | [+0.0016, +0.0084] | 0.0068 | 0.0137 |
| LightGCN − MF, 50% | +0.0217 | [+0.0163, +0.0272] | 4.6e-15 | 1.8e-14 |
| MF: 50% − 0% | −0.0124 | [−0.0185, −0.0066] | 0.00015 | 0.00044 |
| LightGCN: 50% − 0% | +0.0043 | [−0.0028, +0.0115] | 0.160 | 0.160 |

Positive differences favour the first configuration. Under this protocol:

- Graph propagation improves NDCG@20 at both 0% and 50% explicit negatives.
- Replacing half of the unrated negatives with explicit dislikes hurts MF.
- For LightGCN, the 50% condition is not significantly different from 0%; the 25%
  condition has the highest point estimate.

## Corrected versus legacy L2

The three-variant comparison required by the controlled experiment keeps the
architecture, data, candidates, negatives, seeds and optimizer fixed and changes
only where L2 is applied. Corrected LightGCN and MF regularize the initial trainable
embeddings; the legacy LightGCN ablation regularizes propagated embeddings. The
legacy family was rerun from the current revision with the same data fingerprints
and is reported separately.

| Variant | L2 target | 0% NDCG@20 | 25% NDCG@20 | 50% NDCG@20 |
| --- | --- | ---: | ---: | ---: |
| MF + BPR | initial | 0.1902 ± 0.0006 | 0.1927 ± 0.0009 | 0.1778 ± 0.0038 |
| Corrected LightGCN + BPR | initial | 0.1951 ± 0.0003 | 0.2022 ± 0.0012 | 0.1995 ± 0.0013 |
| Legacy LightGCN + BPR | propagated | 0.1949 ± 0.0003 | 0.2022 ± 0.0013 | 0.1992 ± 0.0010 |

Paired user-level differences on test NDCG@20 (same bootstrap and Wilcoxon
procedure; these diagnostics are not part of the prespecified Holm family):

| comparison | mean difference | 95% paired bootstrap CI | Wilcoxon p |
| --- | ---: | ---: | ---: |
| Legacy − corrected LightGCN, 0% | −0.0002 | [−0.0010, +0.0007] | 0.981 |
| Legacy − corrected LightGCN, 25% | +0.0000 | [−0.0001, +0.0002] | 0.945 |
| Legacy − corrected LightGCN, 50% | −0.0002 | [−0.0006, +0.0001] | 0.171 |
| Legacy LightGCN: 50% − 0% | +0.0043 | [−0.0027, +0.0113] | 0.183 |

The L2 target has no material effect: corrected and legacy LightGCN are
statistically indistinguishable at every negative proportion. The graph-effect
conclusion above therefore rests on the corrected initial-L2 comparison, not on the
legacy ablation.

## Fair-tuning comparison

The controlled comparison above fixes the same hyperparameters for both models. A
separate, predeclared search asks what each model reaches after its own validation
tuning. MF and LightGCN each receive 18 validation trials (9 learning-rate/L2
candidates on tuning seeds 1001 and 1002), the same full 100-epoch budget and
validation-only selection on NDCG@20. The specification and every attempted trial
are in [tuning-spec.md](tuning-spec.md) and [tuning-results.md](tuning-results.md).

Selected configurations:

| Model | Learning rate | L2 | Validation NDCG@20 |
| --- | ---: | ---: | ---: |
| MF + BPR | 5e-4 | 1e-3 | 0.1752 ± 0.0012 |
| LightGCN + BPR | 1e-3 | 1e-3 | 0.1834 ± 0.0002 |

The selected configurations were retrained for seeds 42, 43 and 44 and evaluated on
test once:

| Comparison | MF test NDCG@20 | LightGCN test NDCG@20 |
| --- | ---: | ---: |
| Controlled (LR 1e-3, L2 1e-5) | 0.1902 | 0.1951 |
| Fair tuning (selected per model) | 0.1926 ± 0.0015 | 0.1977 ± 0.0004 |

Paired tuned LightGCN minus tuned MF on test NDCG@20 is +0.0052, 95% paired
bootstrap CI [+0.0014, +0.0089], Wilcoxon p = 0.00019. Tuning raises both models by
roughly 0.002–0.003 NDCG@20 and leaves the ranking unchanged. This section answers
the equal-budget tuning question; the controlled comparison remains the basis for
attributing an effect to graph propagation.

## Sensitivity: 25% explicit negatives

The 25% conditions were prespecified as sensitivity analyses. LightGCN at 25% has the
highest NDCG@20 among all configurations (0.2022), while MF at 25% is slightly better
than MF at 0% (0.1927 vs 0.1902). These test-set differences are not part of the
confirmatory family, and the validation ranking for MF is in the opposite direction
(0.1683 at 25% vs 0.1748 at 0%). The discrepancy between validation and test ordering
is a reminder that checkpoint and configuration selection is validation-based while
the test period has a different user/item mix.

## Extension: LightGCN++

The LightGCN++ numbers below are exploratory and predate the corrected initial-L2
protocol; they were not rerun for the corrected comparison and should not be read as
part of the issue #6 result.

LightGCN++ replaces the fixed symmetric graph normalization with tunable degree
exponents, unit-normalizes embeddings before propagation and pools the input layer
against the mean propagated layer. With the paper defaults held fixed, test metrics
are:

| configuration | realized explicit | best epoch | Recall@10 | Recall@20 | NDCG@10 | NDCG@20 | validation NDCG@20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LightGCN++, 0% | 0.000 | 6.0 | 0.0705 ± 0.0012 | 0.1197 ± 0.0029 | 0.1963 ± 0.0003 | 0.1908 ± 0.0011 | 0.1796 ± 0.0021 |
| LightGCN++, 25% | 0.2447 ± 0.0001 | 11.3 | 0.0750 ± 0.0039 | 0.1247 ± 0.0059 | 0.1978 ± 0.0011 | 0.1926 ± 0.0011 | 0.1787 ± 0.0015 |
| LightGCN++, 50% | 0.4893 ± 0.0000 | 27.7 | 0.0771 ± 0.0016 | 0.1314 ± 0.0034 | 0.1964 ± 0.0024 | 0.1936 ± 0.0028 | 0.1757 ± 0.0012 |

Paired user-level differences on test NDCG@20 (same bootstrap and Wilcoxon
procedure; `p` is unadjusted because these tests are exploratory):

| comparison | mean difference | 95% paired bootstrap CI | Wilcoxon p |
| --- | ---: | ---: | ---: |
| LightGCN++ − LightGCN, 0% | −0.0041 | [−0.0086, +0.0002] | 0.219 |
| LightGCN++ − LightGCN, 25% | −0.0096 | [−0.0157, −0.0038] | 0.0125 |
| LightGCN++ − LightGCN, 50% | −0.0056 | [−0.0130, +0.0015] | 0.496 |
| LightGCN++: 50% − 0% | +0.0027 | [−0.0044, +0.0099] | 0.317 |

Under these fixed defaults, LightGCN++ did not improve on vanilla LightGCN. It is
significantly worse at 25% and statistically indistinguishable at 0% and 50%. This
does not rule out the architecture: `α`, `β` and `γ` are dataset-dependent and were
not tuned here. The result mainly shows that the paper's recommended defaults are
not automatically better under this temporal split and evaluation protocol.

### Exploratory matched-budget tuning

The defaults above were not tuned. The separate, predeclared search in
[lightgcnpp-tuning-spec.md](lightgcnpp-tuning-spec.md) gives LightGCN++ 18
validation trials over nine `α`/`β`/`γ` points (excluding the joint paper-default
combination) at the corrected LightGCN learning
rate `1e-3` and L2 `1e-3`. This matches the 18 validation trials that selected
corrected LightGCN in the fair-tuning comparison. The selected point is
`α=0.6`, `β=0.0`, `γ=0.5`, with validation NDCG@20 `0.1826 ± 0.0005` (LightGCN:
`0.1834 ± 0.0002`). All unsuccessful points and the full trial table are in
[lightgcnpp-tuning-results.md](lightgcnpp-tuning-results.md).

The locked configurations were retrained for seeds 42, 43 and 44:

| Model | Selected point | Test NDCG@20 |
| --- | --- | ---: |
| LightGCN + BPR | LR 1e-3, L2 1e-3 | 0.1977 ± 0.0004 |
| LightGCN++ tuned | `α=0.6`, `β=0.0`, `γ=0.5` | 0.1997 ± 0.0014 |

Paired LightGCN++ minus LightGCN on test NDCG@20 is `+0.0019`, 95% paired
bootstrap CI `[−0.0008, +0.0046]`, Wilcoxon p = 0.095. The point estimate is
slightly higher, but the interval includes zero and the models are not
statistically distinguishable under this budget. This exploratory result is not
part of the prespecified confirmatory family.

## Results by user activity

Groups are based on the number of positive training interactions of the 773 test
users, split at the terciles 61 and 157. Cells are test NDCG@20 averaged across seeds
and users; group sizes are 259 (low), 260 (medium) and 254 (high).

| configuration | low activity | medium activity | high activity |
| --- | ---: | ---: | ---: |
| MF + BPR, 0% | 0.2038 | 0.1896 | 0.1769 |
| MF + BPR, 25% | 0.2056 | 0.1874 | 0.1849 |
| MF + BPR, 50% | 0.1921 | 0.1710 | 0.1701 |
| LightGCN + BPR, 0% | 0.2079 | 0.1959 | 0.1812 |
| LightGCN + BPR, 25% | 0.2176 | 0.2006 | 0.1881 |
| LightGCN + BPR, 50% | 0.2155 | 0.1951 | 0.1875 |

LightGCN improves every activity group. All models score low-activity users higher
than high-activity users on this test period, consistent with high-activity users
having larger, harder target sets.

## Results by item popularity

The [popularity table](popularity-results.md) reports Exposure@20 and Recall@20
for Most Popular and all six controlled configurations, with mean and sample SD
over seeds 42, 43 and 44. The [machine-readable results](popularity-analysis.json)
contain per-seed and configuration aggregates. Groups use positive training
counts only: 1-9, 10-99, 100-999 and 1000+. Exposure averages over all 773 test
users; each group's recall averages over users having a positive target in that
group, so group recalls cannot be added to recover overall recall.

Most Popular assigns 89.3% of top-20 exposure to the 66 movies with at least
1,000 positive training ratings. The controlled models assign 43.1-48.7% to that
group and 51.0-56.6% to movies with 100-999 positives. Coverage of less popular
movies remains limited: movies with fewer than 100 positives receive less than
0.32% of exposure in every controlled configuration. In the 100-999 group,
LightGCN Recall@20 exceeds MF at each negative proportion: 0.0746 vs 0.0654 at
0%, 0.0799 vs 0.0710 at 25%, and 0.0827 vs 0.0656 at 50%. These are descriptive
subgroup results; no additional significance claim is made.

The imported corrected checkpoints and their data provenance were verified before
export. All 19 exports use identical users, candidates and test targets, and their
reconstructed ranking metrics agree with the saved test results. The six
controlled configuration means reproduce `analysis.json` to floating-point
precision. The ranking-export and popularity commands are documented in
[the experiment workflow](experiment-workflow.md#ranking-export-and-popularity).

## Interpretation and limitations

- LightGCN's gain is consistent with neighborhood smoothing: a user's representation
  borrows from co-rated items, which helps when the user-item interaction itself is
  sparse. This attribution uses the corrected initial-L2 comparison; the legacy
  propagated-L2 variant gives the same ranking and does not change the conclusion.
- Explicit dislikes are informative at 25%, but pushing to 50% trades away unrated
  coverage. MF degrades at 50%; LightGCN is more robust but still not significantly
  better than its 0% condition.
- Unrated still does not mean disliked. A film first rated during test can be sampled as an unrated negative during training. The test mask excludes films he user rated before the test period. A film first rated 4–5 during test remains an eligible target if it is in the training catalog, even if it was previously sampled as an unrated negative. The mask is audited in
    `docs/data-audit.md`.
- The fixed global split leaves 890 validation and 773 test eligible users out of
  6,040. Results describe this population, not all MovieLens users.
- Differences are small in absolute NDCG@20 even when statistically significant
  after Holm correction. Bootstrap intervals condition on the fitted runs; seed
  variability is reported separately in the metric tables.

## Reproduction

**Note:** All test comparisons in this project are preliminary. Models and hyperparameters were selected using validation NDCG@20 only. Test results are reported once per checkpoint and are not used for model selection.

```bash
for proportion in 0.0 0.5 0.25; do
  case "$proportion" in 0.0) percent=0;; 0.5) percent=50;; 0.25) percent=25;; esac
  for model in mf_bpr lightgcn_bpr; do
    for seed in 42 43 44; do
      uv run python -m scripts.train --model "$model" \
        --explicit-negative-proportion "$proportion" --seed "$seed" \
        --output-dir "runs/corrected/${model}_p${percent}/seed_${seed}"
    done
  done
done
for run in runs/corrected/lightgcn_bpr_*/seed_* runs/corrected/mf_bpr_*/seed_*; do
  uv run python -m scripts.evaluate_checkpoint --run-dir "$run"
done
uv run python -m scripts.run_popularity --output runs/corrected/popularity/metrics.json

for proportion in 0.0 0.5 0.25; do
  case "$proportion" in 0.0) percent=0;; 0.5) percent=50;; 0.25) percent=25;; esac
  for seed in 42 43 44; do
    uv run python -m scripts.train --model lightgcn_bpr \
      --regularization-on propagated \
      --explicit-negative-proportion "$proportion" --seed "$seed" \
      --output-dir "runs/issue6_legacy/lightgcn_bpr_legacy_p${percent}/seed_${seed}"
  done
done
for run in runs/issue6_legacy/lightgcn_bpr_legacy_p*/seed_*; do
  uv run python -m scripts.evaluate_checkpoint --run-dir "$run"
done

uv run python -m scripts.analyze_results --runs-dir runs/corrected \
  --include-legacy --output docs/analysis.json --table-output docs/final-tables.md
```
