# LightGCN++ validation-tuning results (exploratory)

This report is exploratory. It asks whether LightGCN++ improves on corrected
LightGCN when both receive the same validation-only tuning budget. Selection
uses validation NDCG@20 only; no tuning artifact contains test metrics.

## Specification

- Model: `lightgcnpp_bpr`.
- Tuning seeds: 1001, 1002.
- Nine alpha/beta/gamma points from a balanced fractional factorial grid.
- Fixed: learning rate 0.001, L2
  0.001 (the corrected LightGCN selection), 0% explicit
  negatives, 64 dimensions, 2 layers,
  batch 8192, full 100-epoch budget,
  initial-embedding L2.
- 9 candidates x 2 seeds = 18 validation runs, matching the 18 validation
  runs that selected corrected LightGCN in the fair-tuning comparison.
- Selection: highest mean validation NDCG@20; ties prefer lower gamma, then
  higher alpha, then higher beta.

## All attempted trials

| Alpha | Beta | Gamma | Seed | Status | Best epoch | Validation NDCG@20 |
| ---: | ---: | ---: | ---: | --- | ---: | ---: |
| 0.5 | -0.1 | 0.5 | 1001 | completed | 6 | 0.176002 |
| 0.5 | -0.1 | 0.5 | 1002 | completed | 3 | 0.180240 |
| 0.5 | 0 | 0.2 | 1001 | completed | 6 | 0.179123 |
| 0.5 | 0 | 0.2 | 1002 | completed | 3 | 0.183927 |
| 0.5 | 0.5 | 0 | 1001 | completed | 1 | 0.147469 |
| 0.5 | 0.5 | 0 | 1002 | completed | 1 | 0.146996 |
| 0.6 | -0.1 | 0 | 1001 | completed | 6 | 0.172951 |
| 0.6 | -0.1 | 0 | 1002 | completed | 2 | 0.178391 |
| 0.6 | 0 | 0.5 | 1001 | completed | 21 | 0.182881 |
| 0.6 | 0 | 0.5 | 1002 | completed | 21 | 0.182224 |
| 0.6 | 0.5 | 0.2 | 1001 | completed | 99 | 0.157317 |
| 0.6 | 0.5 | 0.2 | 1002 | completed | 100 | 0.158615 |
| 0.75 | -0.1 | 0.2 | 1001 | completed | 24 | 0.180379 |
| 0.75 | -0.1 | 0.2 | 1002 | completed | 15 | 0.180131 |
| 0.75 | 0 | 0 | 1001 | completed | 74 | 0.178275 |
| 0.75 | 0 | 0 | 1002 | completed | 65 | 0.178098 |
| 0.75 | 0.5 | 0.5 | 1001 | completed | 86 | 0.178105 |
| 0.75 | 0.5 | 0.5 | 1002 | completed | 90 | 0.178871 |

## Candidate aggregates

| Alpha | Beta | Gamma | Mean validation NDCG@20 | Sample SD |
| ---: | ---: | ---: | ---: | ---: |
| 0.6 | 0 | 0.5 | 0.182553 | 0.000465 |
| 0.5 | 0 | 0.2 | 0.181525 | 0.003397 |
| 0.75 | -0.1 | 0.2 | 0.180255 | 0.000175 |
| 0.75 | 0.5 | 0.5 | 0.178488 | 0.000541 |
| 0.75 | 0 | 0 | 0.178186 | 0.000125 |
| 0.5 | -0.1 | 0.5 | 0.178121 | 0.002997 |
| 0.6 | -0.1 | 0 | 0.175671 | 0.003847 |
| 0.6 | 0.5 | 0.2 | 0.157966 | 0.000918 |
| 0.5 | 0.5 | 0 | 0.147232 | 0.000334 |

## Selected configuration

| Alpha | Beta | Gamma | Learning rate | L2 | Mean validation NDCG@20 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.6 | 0 | 0.5 | 0.001 | 0.001 | 0.182553 |

All other points in the candidate table are reported as unsuccessful
settings. The selected point is locked before any test evaluation.

## Final test comparison

Both models use the same frozen split, catalog, negative sampler,
initial-embedding L2, training budget, seeds and evaluator. The
LightGCN arm is retrained from its locked fair-tuning selection.

| Model | Learning rate | L2 | Alpha | Beta | Gamma | Recall@10 | Recall@20 | NDCG@10 | NDCG@20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lightgcn_bpr | 0.001 | 0.001 | — | — | — | 0.0704 ± 0.0003 | 0.1217 ± 0.0004 | 0.2040 ± 0.0009 | 0.1977 ± 0.0004 |
| lightgcnpp_bpr | 0.001 | 0.001 | 0.6 | 0 | 0.5 | 0.0707 ± 0.0016 | 0.1229 ± 0.0006 | 0.2063 ± 0.0019 | 0.1997 ± 0.0014 |

Paired LightGCN++ minus corrected LightGCN on test NDCG@20:

| Difference | 95% paired bootstrap CI | Wilcoxon p |
| ---: | ---: | ---: |
| +0.0019 | [-0.0008, +0.0046] | 0.0948 |

LightGCN++ has the higher mean test NDCG@20 under this matched
budget, but the paired interval includes zero and the comparison is
not statistically distinguishable. It remains exploratory and is
not part of the prespecified confirmatory family.
