# LightGCN wins/losses and test-dislike exposure

## Definition and inputs

An eligible dislike has test rating 1 or 2 and remains in the training-positive
catalog after masking every train- or validation-rated movie. Existing exports
come from the shared canonical evaluator; no model was trained or re-evaluated.
The same 773 primary users, candidate fingerprints and full eligible like/dislike
sets match across all 19 exports. Exactly 580 users have eligible dislikes,
totalling 8,427 user-movie pairs; their exact IDs and dislike sets match.

For each of these 580 users, divide the number of eligible dislikes at rank <=20
by all their eligible dislikes, then average users equally. Lower is better.
Most Popular has 173 hits and macro mean 0.034381; 173/8427 = 0.020529 is a
different, pair-weighted quantity. Main Recall/NDCG still use all 773 users.

## Dislike exposure

Learned models: mean +/- sample SD over seeds 42, 43, 44. Each seed uses
580 users and 8,427 pairs. Hit counts below follow that same seed order.

| Configuration | User-macro dislike exposure@20 | Top-20 hits by seed |
| --- | ---: | --- |
| popularity | 0.034381 | 173 |
| mf_bpr_p0 | 0.032373 +/- 0.001400 | 177, 188, 171 |
| mf_bpr_p25 | 0.019806 +/- 0.002724 | 114, 110, 105 |
| mf_bpr_p50 | 0.018132 +/- 0.001551 | 105, 107, 91 |
| lightgcn_bpr_p0 | 0.033979 +/- 0.001037 | 184, 179, 180 |
| lightgcn_bpr_p25 | 0.026269 +/- 0.000493 | 117, 121, 122 |
| lightgcn_bpr_p50 | 0.022577 +/- 0.000799 | 97, 100, 101 |

First average each user's metric across the three seeds, then jointly resample
the 580 users for both models: 10,000 percentile bootstrap samples,
fixed RNG seed 20241102. Intervals concern users, not newly trained seeds.

| LightGCN minus MF | Mean difference | 95% paired bootstrap CI |
| --- | ---: | --- |
| lightgcn_minus_mf_p0 | +0.001606 | [-0.004174, +0.007253] |
| lightgcn_minus_mf_p50 | +0.004445 | [-0.001575, +0.011351] |

Negative differences mean fewer known test dislikes retrieved by LightGCN.
Both observed differences are positive (higher macro dislike exposure for
LightGCN), and both intervals include zero. These intervals do not establish
a reduction or increase relative to MF at either negative proportion.

## Qualitative cases at 50% explicit negatives

Select two largest positive and two largest negative mean test NDCG@20
differences (corrected LightGCN minus MF) over seeds 42/43/44 across all 773
users. Ties use ascending user ID. All concrete movie ranks below use the
prespecified seed 42. Lower rank is better; positive rank gain means moving up.

### User 4079: win

Three-seed mean NDCG@20: MF 0.111111, LightGCN 0.587287, difference +0.476175.
Seed 42: MF 0.333333, LightGCN 0.630930, difference +0.297596.
Seed 42 agrees with the mean direction.

Top-20 membership changes (rank shown in the model retaining the movie):

| Change | Movie | Test rating | Rank |
| --- | --- | --- | ---: |
| Entered (LightGCN only) | 914: My Fair Lady (1964) | unobserved | 3 |
| Entered (LightGCN only) | 1287: Ben-Hur (1959) | unobserved | 4 |
| Entered (LightGCN only) | 1950: In the Heat of the Night (1967) | unobserved | 6 |
| Entered (LightGCN only) | 2565: King and I, The (1956) | unobserved | 9 |
| Entered (LightGCN only) | 1283: High Noon (1952) | unobserved | 10 |
| Entered (LightGCN only) | 3334: Key Largo (1948) | unobserved | 11 |
| Entered (LightGCN only) | 1207: To Kill a Mockingbird (1962) | unobserved | 12 |
| Entered (LightGCN only) | 3494: True Grit (1969) | unobserved | 14 |
| Entered (LightGCN only) | 3468: Hustler, The (1961) | unobserved | 15 |
| Entered (LightGCN only) | 905: It Happened One Night (1934) | unobserved | 16 |
| Entered (LightGCN only) | 1947: West Side Story (1961) | unobserved | 17 |
| Entered (LightGCN only) | 930: Notorious (1946) | unobserved | 18 |
| Entered (LightGCN only) | 1931: Mutiny on the Bounty (1935) | unobserved | 19 |
| Entered (LightGCN only) | 1247: Graduate, The (1967) | unobserved | 20 |
| Left (MF only) | 2406: Romancing the Stone (1984) | unobserved | 1 |
| Left (MF only) | 1278: Young Frankenstein (1974) | unobserved | 3 |
| Left (MF only) | 1226: Quiet Man, The (1952) | unobserved | 4 |
| Left (MF only) | 3039: Trading Places (1983) | unobserved | 5 |
| Left (MF only) | 1235: Harold and Maude (1971) | unobserved | 6 |
| Left (MF only) | 3066: Tora! Tora! Tora! (1970) | unobserved | 8 |
| Left (MF only) | 1201: Good, The Bad and The Ugly, The (1966) | unobserved | 9 |
| Left (MF only) | 1292: Being There (1979) | unobserved | 10 |
| Left (MF only) | 3037: Little Big Man (1970) | unobserved | 11 |
| Left (MF only) | 1233: Boat, The (Das Boot) (1981) | unobserved | 13 |
| Left (MF only) | 1099: Christmas Carol, A (1938) | unobserved | 15 |
| Left (MF only) | 3735: Serpico (1973) | unobserved | 16 |
| Left (MF only) | 610: Heavy Metal (1981) | unobserved | 17 |
| Left (MF only) | 1078: Bananas (1971) | unobserved | 20 |

Every eligible test like and dislike, including positions below 20:

| Movie | Test rating | Label | MF rank | LightGCN rank | Rank gain (MF - LightGCN) |
| --- | ---: | --- | ---: | ---: | ---: |
| 3035: Mister Roberts (1955) | 4 | positive | 7 | 2 | +5 |

At seed 42, eligible likes moving up/down: 1/0; top-20 like hits change from 1 to 1.
Largest measured position change: 3035: Mister Roberts (1955) (rating 4), MF rank 7 to LightGCN rank 2.
The positive-target positions determine the NDCG change through the shared
log-discounted metric.
Eligible test dislikes for this user: 0.
Unobserved recommendations have no test rating and cannot be treated as dislikes.

### User 5034: win

Three-seed mean NDCG@20: MF 0.292043, LightGCN 0.711021, difference +0.418978.
Seed 42: MF 0.207660, LightGCN 0.575667, difference +0.368007.
Seed 42 agrees with the mean direction.

Top-20 membership changes (rank shown in the model retaining the movie):

| Change | Movie | Test rating | Rank |
| --- | --- | --- | ---: |
| Entered (LightGCN only) | 1259: Stand by Me (1986) | unobserved | 3 |
| Entered (LightGCN only) | 1: Toy Story (1995) | 4 | 4 |
| Entered (LightGCN only) | 908: North by Northwest (1959) | 4 | 6 |
| Entered (LightGCN only) | 1234: Sting, The (1973) | 5 | 11 |
| Entered (LightGCN only) | 150: Apollo 13 (1995) | unobserved | 14 |
| Entered (LightGCN only) | 1250: Bridge on the River Kwai, The (1957) | unobserved | 15 |
| Entered (LightGCN only) | 2716: Ghostbusters (1984) | unobserved | 17 |
| Entered (LightGCN only) | 2194: Untouchables, The (1987) | unobserved | 18 |
| Entered (LightGCN only) | 1674: Witness (1985) | unobserved | 19 |
| Entered (LightGCN only) | 356: Forrest Gump (1994) | unobserved | 20 |
| Left (MF only) | 1079: Fish Called Wanda, A (1988) | unobserved | 2 |
| Left (MF only) | 2324: Life Is Beautiful (La Vita è bella) (1997) | unobserved | 5 |
| Left (MF only) | 1374: Star Trek: The Wrath of Khan (1982) | unobserved | 6 |
| Left (MF only) | 2947: Goldfinger (1964) | unobserved | 8 |
| Left (MF only) | 590: Dances with Wolves (1990) | unobserved | 12 |
| Left (MF only) | 1265: Groundhog Day (1993) | unobserved | 13 |
| Left (MF only) | 111: Taxi Driver (1976) | unobserved | 14 |
| Left (MF only) | 1258: Shining, The (1980) | unobserved | 15 |
| Left (MF only) | 3471: Close Encounters of the Third Kind (1977) | unobserved | 18 |
| Left (MF only) | 39: Clueless (1995) | unobserved | 20 |

Every eligible test like and dislike, including positions below 20:

| Movie | Test rating | Label | MF rank | LightGCN rank | Rank gain (MF - LightGCN) |
| --- | ---: | --- | ---: | ---: | ---: |
| 1: Toy Story (1995) | 4 | positive | 34 | 4 | +30 |
| 908: North by Northwest (1959) | 4 | positive | 41 | 6 | +35 |
| 912: Casablanca (1942) | 4 | positive | 11 | 5 | +6 |
| 1234: Sting, The (1973) | 5 | positive | 57 | 11 | +46 |
| 1307: When Harry Met Sally... (1989) | 4 | positive | 7 | 16 | -9 |

At seed 42, eligible likes moving up/down: 4/1; top-20 like hits change from 2 to 5.
Largest measured position change: 1234: Sting, The (1973) (rating 5), MF rank 57 to LightGCN rank 11.
The positive-target positions determine the NDCG change through the shared
log-discounted metric.
Eligible test dislikes for this user: 0.
Unobserved recommendations have no test rating and cannot be treated as dislikes.

### User 311: loss

Three-seed mean NDCG@20: MF 0.879459, LightGCN 0.531606, difference -0.347852.
Seed 42: MF 0.852928, LightGCN 0.528617, difference -0.324311.
Seed 42 agrees with the mean direction.

Top-20 membership changes (rank shown in the model retaining the movie):

| Change | Movie | Test rating | Rank |
| --- | --- | --- | ---: |
| Entered (LightGCN only) | 2858: American Beauty (1999) | unobserved | 9 |
| Entered (LightGCN only) | 3578: Gladiator (2000) | unobserved | 11 |
| Entered (LightGCN only) | 1: Toy Story (1995) | unobserved | 14 |
| Entered (LightGCN only) | 2396: Shakespeare in Love (1998) | unobserved | 15 |
| Entered (LightGCN only) | 150: Apollo 13 (1995) | unobserved | 18 |
| Entered (LightGCN only) | 2571: Matrix, The (1999) | unobserved | 20 |
| Left (MF only) | 2716: Ghostbusters (1984) | unobserved | 7 |
| Left (MF only) | 1036: Die Hard (1988) | unobserved | 11 |
| Left (MF only) | 2628: Star Wars: Episode I - The Phantom Menace (1999) | unobserved | 15 |
| Left (MF only) | 858: Godfather, The (1972) | unobserved | 16 |
| Left (MF only) | 1200: Aliens (1986) | unobserved | 17 |
| Left (MF only) | 1617: L.A. Confidential (1997) | unobserved | 20 |

Every eligible test like and dislike, including positions below 20:

| Movie | Test rating | Label | MF rank | LightGCN rank | Rank gain (MF - LightGCN) |
| --- | ---: | --- | ---: | ---: | ---: |
| 260: Star Wars: Episode IV - A New Hope (1977) | 5 | positive | 5 | 6 | -1 |
| 1196: Star Wars: Episode V - The Empire Strikes Back (1980) | 4 | positive | 4 | 12 | -8 |
| 1198: Raiders of the Lost Ark (1981) | 5 | positive | 1 | 3 | -2 |

At seed 42, eligible likes moving up/down: 0/3; top-20 like hits change from 3 to 3.
Largest measured position change: 1196: Star Wars: Episode V - The Empire Strikes Back (1980) (rating 4), MF rank 4 to LightGCN rank 12.
The positive-target positions determine the NDCG change through the shared
log-discounted metric.
Eligible test dislikes for this user: 0.
Unobserved recommendations have no test rating and cannot be treated as dislikes.

### User 3150: loss

Three-seed mean NDCG@20: MF 0.330560, LightGCN 0.000000, difference -0.330560.
Seed 42: MF 0.430677, LightGCN 0.000000, difference -0.430677.
Seed 42 agrees with the mean direction.

Top-20 membership changes (rank shown in the model retaining the movie):

| Change | Movie | Test rating | Rank |
| --- | --- | --- | ---: |
| Entered (LightGCN only) | 356: Forrest Gump (1994) | unobserved | 2 |
| Entered (LightGCN only) | 2028: Saving Private Ryan (1998) | unobserved | 3 |
| Entered (LightGCN only) | 457: Fugitive, The (1993) | unobserved | 5 |
| Entered (LightGCN only) | 1210: Star Wars: Episode VI - Return of the Jedi (1983) | unobserved | 7 |
| Entered (LightGCN only) | 2000: Lethal Weapon (1987) | unobserved | 11 |
| Entered (LightGCN only) | 150: Apollo 13 (1995) | unobserved | 15 |
| Entered (LightGCN only) | 3753: Patriot, The (2000) | unobserved | 18 |
| Entered (LightGCN only) | 3578: Gladiator (2000) | unobserved | 19 |
| Left (MF only) | 2916: Total Recall (1990) | unobserved | 2 |
| Left (MF only) | 1097: E.T. the Extra-Terrestrial (1982) | 4 | 4 |
| Left (MF only) | 587: Ghost (1990) | unobserved | 5 |
| Left (MF only) | 1374: Star Trek: The Wrath of Khan (1982) | unobserved | 9 |
| Left (MF only) | 454: Firm, The (1993) | unobserved | 11 |
| Left (MF only) | 1265: Groundhog Day (1993) | unobserved | 14 |
| Left (MF only) | 1408: Last of the Mohicans, The (1992) | unobserved | 18 |
| Left (MF only) | 1240: Terminator, The (1984) | unobserved | 20 |

Every eligible test like and dislike, including positions below 20:

| Movie | Test rating | Label | MF rank | LightGCN rank | Rank gain (MF - LightGCN) |
| --- | ---: | --- | ---: | ---: | ---: |
| 1097: E.T. the Extra-Terrestrial (1982) | 4 | positive | 4 | 31 | -27 |

At seed 42, eligible likes moving up/down: 0/1; top-20 like hits change from 1 to 0.
Largest measured position change: 1097: E.T. the Extra-Terrestrial (1982) (rating 4), MF rank 4 to LightGCN rank 31.
The positive-target positions determine the NDCG change through the shared
log-discounted metric.
Eligible test dislikes for this user: 0.
Unobserved recommendations have no test rating and cannot be treated as dislikes.

## Provisional legacy candidates

Ranks below are among all 773 users (1 = strongest win/loss respectively).

| User | MF mean NDCG@20 | LightGCN mean NDCG@20 | Difference | Win rank | Loss rank | Selected |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 911 | 0.084654 | 0.400953 | +0.316299 | 3 | 771 | False |
| 1285 | 0.270655 | 0.049013 | -0.221641 | 770 | 4 | False |

## Audit and limitations

[Machine-readable results](lightgcn-cases-analysis.json) include per-run counts,
macro metrics, checksums, intervals, all case targets and legacy-candidate ranks.
Per-user numerators, denominators, eligible dislike IDs and all 773 selection scores
are in `runs/issue7/per-user.jsonl`
(SHA-256 `b4c83c5b2a39abe83c74fa2e6eabcab452e945f7a457ef2078f2bf8283381ba5`). Values use full precision in these files.

These four cases were selected after observing test outcomes and describe extremes,
not typical users or independent evidence of general improvement. They have no
eligible dislikes and illustrate positive-target ranking only; the aggregate
dislike analysis uses the separate, fixed 580-user subset. Test dislikes measure only
observed low ratings; unobserved movies are not presumed liked or disliked.

Top-20 swaps identify membership and the displayed model's exact rank. The other
model's rank is known only to exceed 20 for unobserved movies, because existing
exports retain full ranks only for eligible test likes/dislikes. All such targets
have exact positions above. No causal claim about genre, graph neighborhoods or
individual preferences follows from these rankings. Bootstrap intervals condition
on these fitted runs and users, with no multiple-comparison significance claim.

Reproduce from the repository root without training:

```bash
uv run python -m scripts.analyze_lightgcn_cases
```

The default input is `runs/imported-issue6/provenance/verified-exports.json`.
Use fresh `--output`, `--report` and `--details` paths to preserve existing outputs.
