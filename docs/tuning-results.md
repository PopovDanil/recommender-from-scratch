# Fair validation-tuning results

This report answers the equal-tuning-budget question. It is separate from
the controlled comparison in `results.md`, which fixes the same
hyperparameters for both models. Selection here uses validation NDCG@20
only; test metrics are absent from every tuning artifact.

## Specification

- Models: mf_bpr, lightgcn_bpr.
- Learning rates: 0.001, 0.0005, 0.0001.
- L2 coefficients: 1e-05, 0.0001, 0.001.
- Tuning seeds: 1001, 1002.
- 9 candidates x 2 seeds = 18 validation runs per model, 36 total.
- Fixed: 0% explicit negatives, 64 dimensions, 2 layers, batch 8192,
  full 100-epoch budget, initial-embedding L2.
- Selection: highest mean validation NDCG@20; ties prefer lower L2,
  then lower learning rate.

## All attempted trials

| Model | Learning rate | L2 | Seed | Status | Best epoch | Validation NDCG@20 |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| lightgcn_bpr | 0.0001 | 1e-05 | 1001 | completed | 22 | 0.146039 |
| lightgcn_bpr | 0.0001 | 1e-05 | 1002 | completed | 20 | 0.144797 |
| lightgcn_bpr | 0.0001 | 0.0001 | 1001 | completed | 22 | 0.146041 |
| lightgcn_bpr | 0.0001 | 0.0001 | 1002 | completed | 20 | 0.144850 |
| lightgcn_bpr | 0.0001 | 0.001 | 1001 | completed | 21 | 0.146034 |
| lightgcn_bpr | 0.0001 | 0.001 | 1002 | completed | 19 | 0.144924 |
| lightgcn_bpr | 0.0005 | 1e-05 | 1001 | completed | 100 | 0.177134 |
| lightgcn_bpr | 0.0005 | 1e-05 | 1002 | completed | 99 | 0.176430 |
| lightgcn_bpr | 0.0005 | 0.0001 | 1001 | completed | 100 | 0.176551 |
| lightgcn_bpr | 0.0005 | 0.0001 | 1002 | completed | 100 | 0.176653 |
| lightgcn_bpr | 0.0005 | 0.001 | 1001 | completed | 100 | 0.176870 |
| lightgcn_bpr | 0.0005 | 0.001 | 1002 | completed | 99 | 0.177519 |
| lightgcn_bpr | 0.001 | 1e-05 | 1001 | completed | 63 | 0.181045 |
| lightgcn_bpr | 0.001 | 1e-05 | 1002 | completed | 68 | 0.180358 |
| lightgcn_bpr | 0.001 | 0.0001 | 1001 | completed | 63 | 0.181001 |
| lightgcn_bpr | 0.001 | 0.0001 | 1002 | completed | 68 | 0.180594 |
| lightgcn_bpr | 0.001 | 0.001 | 1001 | completed | 89 | 0.183287 |
| lightgcn_bpr | 0.001 | 0.001 | 1002 | completed | 90 | 0.183556 |
| mf_bpr | 0.0001 | 1e-05 | 1001 | completed | 99 | 0.140711 |
| mf_bpr | 0.0001 | 1e-05 | 1002 | completed | 100 | 0.142917 |
| mf_bpr | 0.0001 | 0.0001 | 1001 | completed | 99 | 0.140776 |
| mf_bpr | 0.0001 | 0.0001 | 1002 | completed | 99 | 0.142940 |
| mf_bpr | 0.0001 | 0.001 | 1001 | completed | 100 | 0.141309 |
| mf_bpr | 0.0001 | 0.001 | 1002 | completed | 100 | 0.143309 |
| mf_bpr | 0.0005 | 1e-05 | 1001 | completed | 76 | 0.174788 |
| mf_bpr | 0.0005 | 1e-05 | 1002 | completed | 90 | 0.173689 |
| mf_bpr | 0.0005 | 0.0001 | 1001 | completed | 76 | 0.175080 |
| mf_bpr | 0.0005 | 0.0001 | 1002 | completed | 90 | 0.173318 |
| mf_bpr | 0.0005 | 0.001 | 1001 | completed | 76 | 0.176059 |
| mf_bpr | 0.0005 | 0.001 | 1002 | completed | 63 | 0.174309 |
| mf_bpr | 0.001 | 1e-05 | 1001 | completed | 38 | 0.173426 |
| mf_bpr | 0.001 | 1e-05 | 1002 | completed | 45 | 0.172700 |
| mf_bpr | 0.001 | 0.0001 | 1001 | completed | 39 | 0.173352 |
| mf_bpr | 0.001 | 0.0001 | 1002 | completed | 45 | 0.172849 |
| mf_bpr | 0.001 | 0.001 | 1001 | completed | 30 | 0.174233 |
| mf_bpr | 0.001 | 0.001 | 1002 | completed | 45 | 0.173299 |

## Candidate aggregates

| Model | Learning rate | L2 | Mean validation NDCG@20 | Sample SD |
| --- | ---: | ---: | ---: | ---: |
| mf_bpr | 0.0005 | 0.001 | 0.175184 | 0.001238 |
| mf_bpr | 0.0005 | 1e-05 | 0.174238 | 0.000777 |
| mf_bpr | 0.0005 | 0.0001 | 0.174199 | 0.001246 |
| mf_bpr | 0.001 | 0.001 | 0.173766 | 0.000660 |
| mf_bpr | 0.001 | 0.0001 | 0.173101 | 0.000356 |
| mf_bpr | 0.001 | 1e-05 | 0.173063 | 0.000513 |
| mf_bpr | 0.0001 | 0.001 | 0.142309 | 0.001414 |
| mf_bpr | 0.0001 | 0.0001 | 0.141858 | 0.001530 |
| mf_bpr | 0.0001 | 1e-05 | 0.141814 | 0.001560 |
| lightgcn_bpr | 0.001 | 0.001 | 0.183421 | 0.000191 |
| lightgcn_bpr | 0.001 | 0.0001 | 0.180798 | 0.000288 |
| lightgcn_bpr | 0.001 | 1e-05 | 0.180701 | 0.000485 |
| lightgcn_bpr | 0.0005 | 0.001 | 0.177194 | 0.000459 |
| lightgcn_bpr | 0.0005 | 1e-05 | 0.176782 | 0.000498 |
| lightgcn_bpr | 0.0005 | 0.0001 | 0.176602 | 0.000072 |
| lightgcn_bpr | 0.0001 | 0.001 | 0.145479 | 0.000785 |
| lightgcn_bpr | 0.0001 | 0.0001 | 0.145445 | 0.000842 |
| lightgcn_bpr | 0.0001 | 1e-05 | 0.145418 | 0.000878 |

## Selected configurations

| Model | Learning rate | L2 | Mean validation NDCG@20 |
| --- | ---: | ---: | ---: |
| mf_bpr | 0.0005 | 0.001 | 0.175184 |
| lightgcn_bpr | 0.001 | 0.001 | 0.183421 |

## Fair-tuning test comparison

Each model uses its own selected hyperparameters. The controlled
comparison is shown for context but is a different question and is
not pooled with these numbers.

| Comparison | MF test NDCG@20 | LightGCN test NDCG@20 |
| --- | ---: | ---: |
| Controlled (LR 1e-3, L2 1e-5) | 0.1902 | 0.1951 |
| Fair tuning (selected per model) | 0.1926 | 0.1977 |

| Model | Selected LR | Selected L2 | Test NDCG@20 |
| --- | ---: | ---: | ---: |
| MF + BPR | 0.0005 | 0.001 | 0.1926 ± 0.0015 |
| LightGCN + BPR | 0.001 | 0.001 | 0.1977 ± 0.0004 |

Paired tuned LightGCN minus tuned MF on test NDCG@20:

| Difference | 95% paired bootstrap CI | Wilcoxon p |
| ---: | ---: | ---: |
| +0.0052 | [+0.0014, +0.0089] | 0.0001874 |

The fair-tuning comparison asks what each model reaches after its own
validation search. The controlled comparison remains the basis for
attributing an effect to graph propagation.
