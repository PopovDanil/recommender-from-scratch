# Generated test results

Mean ± sample SD across seeds; gains are absolute. The corrected family
regularizes initial embeddings; the legacy family applies L2 to propagated
embeddings and is reported separately.

| Configuration | Scope | L2 target | Recall@10 | Recall@20 | NDCG@10 | NDCG@20 | Gain NDCG@20 |
|---|---|---|---:|---:|---:|---:|---:|
| Most Popular | baseline | — | 0.0612 | 0.1005 | 0.1758 | 0.1679 | 0 |
| mf_bpr_p0 | primary | initial | 0.0673 ± 0.0024 | 0.1149 ± 0.0012 | 0.1962 ± 0.0022 | 0.1902 ± 0.0006 | +0.0223 |
| mf_bpr_p25 | sensitivity | initial | 0.0746 ± 0.0004 | 0.1204 ± 0.0016 | 0.1999 ± 0.0027 | 0.1927 ± 0.0009 | +0.0247 |
| mf_bpr_p50 | primary | initial | 0.0681 ± 0.0035 | 0.1110 ± 0.0034 | 0.1835 ± 0.0042 | 0.1778 ± 0.0038 | +0.0098 |
| lightgcn_bpr_p0 | primary | initial | 0.0688 ± 0.0009 | 0.1191 ± 0.0010 | 0.2016 ± 0.0004 | 0.1951 ± 0.0003 | +0.0272 |
| lightgcn_bpr_p25 | sensitivity | initial | 0.0791 ± 0.0019 | 0.1296 ± 0.0004 | 0.2099 ± 0.0029 | 0.2022 ± 0.0012 | +0.0343 |
| lightgcn_bpr_p50 | primary | initial | 0.0802 ± 0.0013 | 0.1307 ± 0.0017 | 0.2071 ± 0.0013 | 0.1995 ± 0.0013 | +0.0315 |
| lightgcn_bpr_legacy_p0 | legacy | propagated | 0.0691 ± 0.0003 | 0.1186 ± 0.0001 | 0.2014 ± 0.0007 | 0.1949 ± 0.0003 | +0.0270 |
| lightgcn_bpr_legacy_p25 | legacy | propagated | 0.0793 ± 0.0021 | 0.1296 ± 0.0003 | 0.2100 ± 0.0030 | 0.2022 ± 0.0013 | +0.0343 |
| lightgcn_bpr_legacy_p50 | legacy | propagated | 0.0803 ± 0.0013 | 0.1305 ± 0.0017 | 0.2072 ± 0.0013 | 0.1992 ± 0.0010 | +0.0313 |

| Primary comparison | Difference | 95% CI | Raw p | Holm p |
|---|---:|---:|---:|---:|
| lightgcn_vs_mf_p0 | +0.0049 | [+0.0016, +0.0084] | 0.006847 | 0.01369 |
| lightgcn_vs_mf_p50 | +0.0217 | [+0.0163, +0.0272] | 4.587e-15 | 1.835e-14 |
| mf_p50_vs_p0 | -0.0124 | [-0.0185, -0.0066] | 0.0001466 | 0.0004399 |
| lightgcn_p50_vs_p0 | +0.0043 | [-0.0028, +0.0115] | 0.1597 | 0.1597 |

| Legacy L2 diagnostic | Difference | 95% CI | Raw p |
|---|---:|---:|---:|
| legacy_vs_corrected_p0 | -0.0002 | [-0.0010, +0.0007] | 0.981 |
| legacy_vs_corrected_p25 | +0.0000 | [-0.0001, +0.0002] | 0.9452 |
| legacy_vs_corrected_p50 | -0.0002 | [-0.0006, +0.0001] | 0.1711 |
| legacy_p50_vs_p0 | +0.0043 | [-0.0027, +0.0113] | 0.1832 |
