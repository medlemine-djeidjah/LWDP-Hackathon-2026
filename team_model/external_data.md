# External Data Sources — INRAE Leaf Wetness Duration Hackathon 2026

The current v4 `team_model/model.py` uses **one** official, public, no-API-key Météo-France reanalysis archive (`SIM2 / SAFRAN`, 14 files, ~1.6 GB), controlled by its dedicated boolean constructor parameter `use_sim2_reanalysis=True`. It degrades gracefully when `external_dir` is `None` or partially covers test years.

*(Source 2 below — Météo-France `BASE/HOR` — was evaluated in our Phase 3 pre-training benchmark `benchmark_pretrain.py` and is retained for full reproducibility, though not required by v4 `team_model/model.py`.)*

---

## Source 1 (Active in v4 `team_model/model.py`): Météo-France SIM2 / SAFRAN Daily Reanalysis (8×8 km Mainland France)

- **Boolean constructor flag**: `use_sim2_reanalysis=True` (`--params '{"use_sim2_reanalysis": false}'`)
- **Dataset page**: https://www.data.gouv.fr/datasets/donnees-changement-climatique-sim-quotidienne
- **Version / Download date**: Météo-France `REF_CC/SIM` operational daily archive (downloaded `2026-12-14`)
- **Leaf wetness columns**: None (zero leaf wetness measurements in dataset).
- **Zero-leakage & partial-coverage safety**: Inside `fit()`, only training station grid cells and training years present in `train_dir` are read (never 2024 or 2026). If `external_dir` is `None` or a date/file is missing at predict time, missing features degrade seamlessly without failing.

| Relative path in `external_dir` | Exact URL |
|---|---|
| `sim2/coordonnees_grille_safran_lambert-2-etendu.csv` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/REF_CC/SIM/coordonnees_grille_safran_lambert-2-etendu.csv |
| `sim2/QUOT_SIM2_2015.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/REF_CC/SIM/QUOT_SIM2_2015.csv.gz |
| `sim2/QUOT_SIM2_2016.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/REF_CC/SIM/QUOT_SIM2_2016.csv.gz |
| `sim2/QUOT_SIM2_2017.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/REF_CC/SIM/QUOT_SIM2_2017.csv.gz |
| `sim2/QUOT_SIM2_2018.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/REF_CC/SIM/QUOT_SIM2_2018.csv.gz |
| `sim2/QUOT_SIM2_2019.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/REF_CC/SIM/QUOT_SIM2_2019.csv.gz |
| `sim2/QUOT_SIM2_2020.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/REF_CC/SIM/QUOT_SIM2_2020.csv.gz |
| `sim2/QUOT_SIM2_2021.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/REF_CC/SIM/QUOT_SIM2_2021.csv.gz |
| `sim2/QUOT_SIM2_2022.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/REF_CC/SIM/QUOT_SIM2_2022.csv.gz |
| `sim2/QUOT_SIM2_2023.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/REF_CC/SIM/QUOT_SIM2_2023.csv.gz |
| `sim2/QUOT_SIM2_2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/REF_CC/SIM/QUOT_SIM2_2024.csv.gz |
| `sim2/QUOT_SIM2_2025.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/REF_CC/SIM/QUOT_SIM2_2025.csv.gz |
| `sim2/QUOT_SIM2_2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/REF_CC/SIM/QUOT_SIM2_2026.csv.gz |
| `sim2/QUOT_SIM2_latest.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/REF_CC/SIM/QUOT_SIM2_latest.csv.gz |

---

## Source 2 (Phase 3 Pre-Training Benchmark Only — Not Required by v4): Météo-France Hourly Basic Climatological Data (`BASE/HOR`, 94 Mainland Departments)

- **Benchmark script**: `benchmark_pretrain.py` (`team_model/meteofrance_pretrain.py`)
- **Dataset page**: https://www.data.gouv.fr/datasets/donnees-climatologiques-de-base-horaires
- **Version / Download date**: Météo-France `BASE/HOR` `previous-2020-2024` & `latest-2025-2026` archives (downloaded `2026-12-15`)
- **Strict meteorological whitelist (NO leaf wetness read)**: Only `['NUM_POSTE', 'LAT', 'LON', 'ALTI', 'AAAAMMJJHH', 'T', 'U', 'RR1', 'GLO', 'FF']` are parsed via pandas `usecols`. No humidity-duration / leaf-wetness column (`DHUMEC`) is ever read or used.
- **Strict spatial-temporal isolation**:
  - Every station whose `NUM_POSTE` matches any of the 14 test station IDs OR lies within **25 km** of any test station is excluded prior to processing.
  - Calendar years `2024` and `2026` are filtered out **before** any UTC alignment, interpolation, or physical simulation (only training years present in `train_dir`, i.e., `2020-2023` & `2025`, are used).
  - Used **only inside `fit()`** for physics-guided pre-training using a 14-parameter 3-quantile physical canopy water-balance ODE calibrated strictly on INRAE training stations; **never read in `predict()`**.
  - When `external_dir` is `None` or `meteofrance_hor/` is absent, pre-training falls back gracefully to INRAE training stations only.

| Relative path in `external_dir` | Exact URL |
|---|---|
| `meteofrance_hor/H_01_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_01_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_01_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_01_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_02_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_02_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_02_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_02_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_03_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_03_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_03_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_03_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_04_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_04_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_04_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_04_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_05_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_05_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_05_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_05_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_06_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_06_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_06_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_06_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_07_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_07_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_07_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_07_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_08_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_08_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_08_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_08_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_09_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_09_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_09_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_09_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_10_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_10_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_10_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_10_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_11_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_11_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_11_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_11_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_12_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_12_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_12_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_12_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_13_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_13_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_13_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_13_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_14_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_14_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_14_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_14_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_15_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_15_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_15_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_15_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_16_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_16_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_16_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_16_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_17_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_17_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_17_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_17_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_18_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_18_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_18_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_18_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_19_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_19_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_19_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_19_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_21_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_21_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_21_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_21_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_22_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_22_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_22_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_22_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_23_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_23_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_23_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_23_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_24_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_24_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_24_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_24_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_25_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_25_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_25_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_25_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_26_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_26_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_26_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_26_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_27_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_27_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_27_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_27_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_28_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_28_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_28_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_28_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_29_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_29_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_29_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_29_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_30_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_30_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_30_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_30_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_31_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_31_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_31_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_31_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_32_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_32_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_32_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_32_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_33_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_33_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_33_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_33_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_34_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_34_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_34_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_34_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_35_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_35_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_35_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_35_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_36_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_36_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_36_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_36_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_37_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_37_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_37_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_37_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_38_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_38_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_38_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_38_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_39_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_39_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_39_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_39_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_40_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_40_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_40_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_40_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_41_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_41_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_41_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_41_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_42_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_42_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_42_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_42_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_43_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_43_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_43_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_43_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_44_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_44_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_44_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_44_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_45_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_45_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_45_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_45_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_46_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_46_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_46_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_46_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_47_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_47_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_47_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_47_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_48_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_48_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_48_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_48_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_49_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_49_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_49_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_49_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_50_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_50_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_50_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_50_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_51_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_51_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_51_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_51_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_52_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_52_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_52_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_52_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_53_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_53_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_53_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_53_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_54_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_54_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_54_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_54_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_55_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_55_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_55_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_55_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_56_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_56_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_56_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_56_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_57_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_57_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_57_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_57_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_58_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_58_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_58_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_58_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_59_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_59_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_59_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_59_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_60_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_60_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_60_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_60_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_61_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_61_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_61_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_61_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_62_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_62_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_62_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_62_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_63_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_63_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_63_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_63_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_64_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_64_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_64_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_64_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_65_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_65_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_65_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_65_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_66_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_66_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_66_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_66_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_67_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_67_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_67_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_67_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_68_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_68_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_68_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_68_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_69_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_69_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_69_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_69_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_70_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_70_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_70_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_70_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_71_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_71_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_71_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_71_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_72_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_72_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_72_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_72_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_73_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_73_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_73_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_73_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_74_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_74_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_74_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_74_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_75_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_75_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_75_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_75_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_76_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_76_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_76_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_76_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_77_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_77_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_77_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_77_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_78_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_78_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_78_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_78_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_79_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_79_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_79_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_79_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_80_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_80_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_80_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_80_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_81_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_81_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_81_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_81_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_82_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_82_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_82_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_82_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_83_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_83_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_83_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_83_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_84_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_84_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_84_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_84_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_85_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_85_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_85_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_85_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_86_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_86_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_86_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_86_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_87_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_87_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_87_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_87_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_88_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_88_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_88_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_88_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_89_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_89_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_89_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_89_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_90_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_90_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_90_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_90_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_91_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_91_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_91_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_91_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_92_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_92_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_92_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_92_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_93_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_93_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_93_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_93_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_94_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_94_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_94_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_94_latest-2025-2026.csv.gz |
| `meteofrance_hor/H_95_previous-2020-2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_95_previous-2020-2024.csv.gz |
| `meteofrance_hor/H_95_latest-2025-2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_95_latest-2025-2026.csv.gz |
