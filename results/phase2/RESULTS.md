# Phase 2 results (BatteryLife v12, Kaggle T4 x2)

Files: `round1_kaggle.log`, `round2_kaggle.log` (full Kaggle logs), `round*_runs.csv` (one row per run), `round*_summary.csv` (mean over 3 seeds, the notebook's final table).

## Main result: DQNet (light encoder, 5-init ensemble), round 2

Test MAPE, mean ± std over the 3 seeds/splits (15%-accuracy in brackets).

| Group | DQNet (v12) | Paper best (v4) | Our Phase 1 CPMLP (v4) |
|---|---|---|---|
| Li-ion | **0.157 ± 0.002** (0.679) | 0.179 (CPMLP) | 0.187 |
| Zn-ion | **0.327 ± 0.081** (0.477) | 0.515 (CPTransformer) | 0.387 |
| Na-ion | **0.224 ± 0.074** (0.400) | 0.255 (CPTransformer) | 0.303 |
| CALB | **0.119 ± 0.043** (0.728) | 0.140 (CPMLP) | 0.144 |

DQNet has the lowest MAPE on all four groups. The paper and Phase 1 used v4, so this table is indicative. The exact same-data comparison is below.

## Exact comparison on v12: DQNet vs CPMLP (authors' code and hyperparameters)

Notebook P2_03 ran the authors' CPMLP unchanged (Phase 1 code, K patches, `Selected_hyperparameters.md`) on the same v12 data, splits and seeds. Log: `cpmlp_v12_kaggle.log`. Per run: `cpmlp_v12_runs.csv`.

Test MAPE, mean ± std over 3 seeds (15%-accuracy in brackets):

| Group | DQNet (ours) | CPMLP on v12 | DQNet better on |
|---|---|---|---|
| Li-ion | **0.157 ± 0.002** (0.679) | 0.189 ± 0.010 (0.584) | 3 of 3 splits |
| Zn-ion | **0.327 ± 0.081** (0.477) | 1.121 ± 0.220 (0.042) | 3 of 3 splits |
| Na-ion | **0.224 ± 0.074** (0.400) | 0.303 ± 0.100 (0.353) | 2 of 3 splits |
| CALB | **0.119 ± 0.043** (0.728) | 0.146 ± 0.067 (0.682) | 3 of 3 splits |

Per split (test MAPE, DQNet / CPMLP):
- Li-ion: 0.155 / 0.180, 0.159 / 0.188, 0.157 / 0.199
- Zn-ion: 0.406 / 1.115, 0.244 / 1.343, 0.333 / 0.904
- Na-ion: 0.267 / 0.419, 0.265 / 0.244, 0.139 / 0.248
- CALB: 0.095 / 0.122, 0.169 / 0.222, 0.093 / 0.094

So DQNet is better on 11 of 12 splits, all with the same data, splits and seeds. Relative MAPE reduction: Li-ion 17%, Na-ion 26%, CALB 18%.

Notes for the report:
- **Sanity check.** Na-ion CPMLP on v12 gives exactly the Phase 1 v4 numbers (0.3034 MAPE, seen 0.2122, unseen 0.4402), because Na-ion data did not change between versions and the authors' code is deterministic. Li-ion (0.189 vs 0.187) and CALB (0.146 vs 0.144) move slightly with the v10/v11 label fixes.
- **Zn-ion: CPMLP breaks on v12** (MAPE 1.12, 15%-accuracy 4%). v10 removed Zn formation cycles and relabelled Zn-ion, and the authors' hyperparameters were tuned on v4. This is the authors' recipe as published, but report the Zn-ion margin with that caveat. The fair statement is that DQNet's 0.327 is also below the paper's v4 Zn-ion best (0.515).

## Ablations (round 2, all with the light encoder and 5-init ensemble)

| Variant | Li-ion | Zn-ion | Na-ion | CALB |
|---|---|---|---|---|
| DQNet (full) | 0.157 | 0.327 | 0.224 | 0.119 |
| no ΔQ | 0.162 | 0.399 | 0.239 | 0.156 |
| no attention pooling (mean) | 0.158 | 0.324 | 0.217 | 0.113 |
| Q(V) + ΔQ only (no time-resampled V/I/Q) | 0.170 | 0.333 | 0.220 | 0.116 |

- **ΔQ(V) helps on every group.** Removing it raises MAPE by 0.005 (Li), 0.072 (Zn), 0.015 (Na) and 0.037 (CALB). This is the main claim.
- **Attention pooling adds nothing measurable.** Mean pooling is equal or slightly better. Report it honestly. Its value is interpretability (the cycle attention weights).
- **Q(V) curves carry most of the signal.** Q(V) + ΔQ alone matches the full model on Zn, Na and CALB. The authors' time-resampled channels help only on Li-ion (0.170 → 0.157).

## Encoder choice (round 1, single model)

| Encoder | Li-ion | Zn-ion | Na-ion | CALB |
|---|---|---|---|---|
| 1D residual CNN | 0.169 | 0.446 | 0.199 | 0.146 |
| Flatten + MLP (light, chosen) | 0.156 | 0.309 | 0.249 | 0.139 |

The CNN was worse on 3 of 4 groups and about 8x slower, so round 2 uses the light encoder.

## Variance

- **Ensembling** (5 inits, averaged in log space) lowers MAPE compared with the average single model: Li 0.161 → 0.157, Zn 0.346 → 0.327, Na 0.227 → 0.224, CALB 0.127 → 0.119. Spread across inits is small (std 0.004–0.05).
- **The remaining ± comes from the splits, not the initialisation.** CALB and Na-ion have 5 test batteries per split. Na-ion 15%-accuracy is 0.20 on splits 2021 and 42 and 0.80 on 2024, which points to a consistent bias on the first two splits.

Runtime: round 2 took about 2.3 h for all 48 runs (240 model trainings). Round 1 took about 3.3 h.
