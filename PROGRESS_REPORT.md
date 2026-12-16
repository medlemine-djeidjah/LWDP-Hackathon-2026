# INRAE / IMT Mines Alès Leaf Wetness Duration Hackathon 2026 — Progress Report

*Last updated: 2026-12-16 15:35 CET | Team: GOATS | Workspace: `/home/medlemine/Documents/Projects/LWDP`*

---

## 1. Executive Summary & Kaggle Submission History

**Task**: Predict daily leaf wetness duration (`dh` in `[0, 24]` hours) at **14 unseen mainland French stations** across **2 unseen test years (`2024` and `2026`, `9,898` rows)** evaluated by **MAE (hours)**. Official code kit (`team_model/`) must run end-to-end (`fit` + `predict`) inside a **6-hour Tesla T4 GPU budget**, with **at most 3 boolean-flagged Original Contributions** (`True` by default) and **strict zero leakage**.

| Version | Kaggle Public LB (MAE) | CV 2025 `climMAE` (`allMAE`) | CV 2023 `climMAE` (`allMAE`) | CV AVG `climMAE` (`allMAE`) | Key Configuration | Saved Submission File |
|---|---:|---:|---:|---:|---|---|
| Template Baseline | — | 3.4768 (3.3998) | 3.2379 (3.0537) | 3.3573 (3.2268) | `HistGradientBoostingRegressor` raw daily | — |
| **v1 (Best LB so far)** | **2.51597** *(was #1, now #3)* | 2.7426 (2.7152) | 2.4806 (2.3294) | 2.6116 (2.5223) | **Pure INRAE (zero external data)**, `c=1.0` climate balancing, **45% GBDTs / 55% DL** (`ConvBiGRU` + `TCN_Attn`, 48h, `ep=22`, `drop=0.18`), 50/50 Mean+WMed+Snap | [submission_v1_2.51597.csv](file:///home/medlemine/Documents/Projects/LWDP/artifacts/submission_v1_2.51597.csv) |
| **v2** | **2.516** *(~tie with v1)* | 2.7177 (2.6939) | 2.4599 (2.3204) | 2.5888 (2.5072) | + **Météo-France SIM2** (8×8 km daily), `c=1.0`, **34% GBDTs / 66% DL** (`ConvBiGRU` 48h Clean+SIM2, `TCN_Attn` 72h+48h, `ep=10–12`, `drop=0.25`) | [submission_v2_cv2.5888.csv](file:///home/medlemine/Documents/Projects/LWDP/artifacts/submission_v2_cv2.5888.csv) |
| **v3** | **2.52563** *(+0.010 worse)* | 2.7021 (2.6887) | 2.4386 (2.3006) | 2.5703 (2.4946) | + **94-Dept Météo-France `BASE/HOR` Calibrated-ODE Pre-Training** (157 stations) + SIM2 + **gentle `c=0.25` climate weighting**, **32% GBDTs / 68% DL** | [submission_v3_cv2.569.csv](file:///home/medlemine/Documents/Projects/LWDP/artifacts/submission_v3_cv2.569.csv) |
| **v4 (#2 Public LB)** | **2.43323** *(#2, 0.00131 behind #1)* | 2.6967 (2.6782) | 2.4550 (2.3063) | 2.5758 (2.4922) | **16 models**, strict `c=1.0`, `alpha=0.45` RH drift cal, 14-Param `CalibratedI5ODE`, 42% GBDT / 58% 3-Family TAP DL + SIM2 (1.6 GB) + Hard Joint Hurdle | [submission_v4.csv](file:///home/medlemine/Documents/Projects/LWDP/artifacts/submission_v4.csv) |
| **v5 Water-Lean (#1 Public LB!)** | **2.38249** *(#1, **−0.05074 h** vs v4!)* | **2.6223 (2.5964)** *(CLN: 2.3745)* | **2.4297 (2.2968)** *(CLN: 2.3954)* | **2.5260 (2.4466)** *(**−0.0498 h** vs v4!)* | **ONLY 7 models** (**2.3× faster**, `12.90 min` RTX 4070 / `~43 min` T4), **ZERO SIM2**, Wang et al. (*Water* 2019) NN pruning (`41→36ch`, `57→38 static`) + corrected Eq.2 `cart_z2 (RH²)` + SMLW dew/rain + Hybrid `alpha=0.75` RH/u9 cal + **Météo-France `SYNOP CORE40` (120 MB)** + **5-Quantile Continuous Bayes Hurdle ($\tau^*$)** | [submission_v5_water_lean.csv](file:///home/medlemine/Documents/Projects/LWDP/artifacts/submission_v5_water_lean.csv) |

> **Key Strategic Takeaway**: Under strict **`c = 1.0`** equal climate-zone balancing (matching the exact 1-station-per-climate Public & Private Kaggle splits), **v4** beats our best Kaggle submission **v1 (`2.6116` / `2.51597` LB)** by **`−0.0358 h` climMAE** (`−0.0459 h` on 2025!) even *before* adding our **2023–2026 network-wide INRAE hygrometer drift fix (`alpha=0.45`)**, which dropped `v4_LGBM_ET` by an additional **`−0.0212 h`** (`2.7051 → 2.6839`) and directly corrects the `-3.5%` RH saturation drift present in **2026** (50% of Kaggle LB).

---

## 2. Leakage-Free Spatial-Temporal Validation Protocol

Every experiment was evaluated on **all 35 mainland training stations** grouped into **5 spatially isolated folds** (`SPATIAL_FOLD_MAP`, keeping co-located stations in the same fold) across **two hidden years** mirroring the two Kaggle test years:

- **Hidden Year 2025** *(mirrors Kaggle 2026 — future extrapolation)*: trained strictly on `year <= 2023` and `fold != f`.
- **Hidden Year 2023** *(mirrors Kaggle 2024 — in-range unseen year)*: trained strictly on `year != 2023` and `fold != f`.
- **Metrics tracked**:
  - `climMAE`: equal-weighted mean MAE across the 7 mainland Joly climate zones (`1_Montagne`, `2_SemiCont`, `3_OceanDeg`, `4_OceanAlt`, `5_OceanFranc`, `7_SudOuest`, `8_Medit`).
  - `allMAE`: unweighted MAE over all mainland station-days.
  - `testClimMAE`: weighted by the exact climate-zone mix of the 14 unseen test stations (`1 Montagne, 3 SemiCont, 2 OceanDeg, 2 OceanAlt, 2 OceanFranc, 2 SudOuest, 2 Medit`).

---

## 3. Complete Experimental Progression & CV Leaderboards

### Phase 1 — Pure INRAE Physics, Regime Cleaning & Multi-Resolution Ensemble (`benchmark_models.py`)

Results saved in [benchmark_results.csv](file:///home/medlemine/Documents/Projects/LWDP/artifacts/benchmark_results.csv), [oof_2025.csv](file:///home/medlemine/Documents/Projects/LWDP/artifacts/oof_2025.csv), [oof_2023.csv](file:///home/medlemine/Documents/Projects/LWDP/artifacts/oof_2023.csv):

| Model | 2025 `climMAE` | 2023 `climMAE` | **AVG `climMAE`** | Key Takeaway |
|---|---:|---:|---:|---|
| `01_Template_HGB_Raw` | 3.4768 | 3.2379 | 3.3573 | Official template baseline |
| `02_LGBM_Daily_Raw` | 3.4139 | 3.1401 | 3.2770 | L1 objective alone (`−0.080 h`) |
| `03_LGBM_NoPhysics` | 3.0199 | 2.7788 | 2.8994 | Hourly agg + regime cleaning without physics ODE |
| `04_LGBM_NoRegime` | 3.0346 | 2.6868 | 2.8607 | Full physics without sensor QC / era alignment (`+0.110 h` worse!) |
| `05_LGBM_FullPhys` | 2.8856 | 2.6150 | 2.7503 | Full hourly/daily physics + 1D canopy ODE + regime QC |
| `06_LGBM_ExtraTrees` | 2.8694 | 2.6123 | 2.7409 | Best Phase 1 single tabular model |
| `07_CatBoost_FullPhys` | 2.9166 | 2.6338 | 2.7752 | Symmetric oblivious trees diversity |
| `08_XGBoost_FullPhys` | 2.9009 | 2.6348 | 2.7679 | Depth-wise L1 tree diversity |
| `10_Hourly_LGBM_Sum` | 2.9928 | 2.7045 | 2.8486 | Hourly 6-min `xentropy` summed over 24h |
| `11_Hourly_XGB_GPU_Sum` | 2.9446 | 2.7552 | 2.8499 | Hourly 6-min `reg:logistic` summed over 24h |
| `12_PyTorch_ConvBiGRU` | 2.8991 | 2.6701 | 2.7846 | 48h 1D-CNN + BiGRU (`ep=22`, `drop=0.18`) |
| `13_PyTorch_TCN_Attn` | 2.8712 | 2.6274 | 2.7493 | 48h Dilated ResTCN + Self-Attention (`ep=22`, `drop=0.18`) |
| `17_Ens_Full_ZeroSnap` (nested CV) | 2.7742 | 2.5185 | 2.6463 | Nested-CV weighted blend + boundary snap |
| **v1 Winning `Model()` (fixed weights)** | **2.7426** | **2.4806** | **2.6116** | **Scored `2.51597` on Kaggle Public LB (Best LB!)** |

### Phase 2 — Météo-France SIM2 Reanalysis & Spatially-Regularized 48h/72h DL (`benchmark_v2.py`)

Results saved in [benchmark_v2_results.csv](file:///home/medlemine/Documents/Projects/LWDP/artifacts/benchmark_v2_results.csv), [oof_v2_2025.csv](file:///home/medlemine/Documents/Projects/LWDP/artifacts/oof_v2_2025.csv), [oof_v2_2023.csv](file:///home/medlemine/Documents/Projects/LWDP/artifacts/oof_v2_2023.csv) (trained on IMT Mines Alès VLab Tesla T4 in 149.4 min):

| Model | 2025 `climMAE` | 2023 `climMAE` | **AVG `climMAE`** | vs. Phase 1 Twin |
|---|---:|---:|---:|---:|
| `v2_ConvBiGRU_48h_Clean` (`ep=10, drop=0.25`) | 2.7830 | 2.5386 | **2.6608** | **−0.1238 h** |
| `v2_ConvBiGRU_48h_PureSIM2` | 2.7854 | 2.5552 | 2.6703 | −0.1143 h |
| `v2_TCN_Attn_72h_PureSIM2` (72h centered) | 2.7909 | 2.5750 | 2.6829 | −0.0664 h |
| `v2_TCN_Attn_48h_PureSIM2` | 2.8018 | 2.5778 | 2.6898 | −0.0595 h |
| `v2_PhysUNet_48h_PureSIM2` (16-surface ODE cell) | 2.8408 | 2.5960 | 2.7184 | new arch |
| `v2_LGBM_Full_SIM2` / `v2_LGBM_ET_SIM2` | 2.8796 / 2.8718 | 2.6119 / 2.6249 | 2.7457 / 2.7484 | ~neutral |
| `v2_CatBoost_SIM2` / `v2_XGB_GPU_SIM2` | 2.9038 / 2.8890 | 2.6405 / 2.6518 | 2.7721 / 2.7704 | ~neutral |
| `v2_Hourly_XGB_SIM2` / `v2_Hourly_LGBM_SIM2` | 2.9243 / 2.9810 | 2.7461 / 2.7119 | 2.8352 / 2.8465 | −0.015 / −0.002 |
| `v2_L2_Conditional_Stack` | 2.7450 | 2.5596 | 2.6523 | overfit 2023 |
| `v2_Hybrid_60Blend_40Stack` | 2.7123 | 2.4933 | 2.6028 | −0.0088 h |
| **v2 Shipped `Model()` (66% DL / 34% GBDT)** | **2.7177** | **2.4599** | **2.5888** | **Kaggle LB = `2.516`** |

### Phase 3 — 94-Department Météo-France Pre-Training + Data-Prep (`c=0.25`) Ablations

Results saved in [oof_v3_2025.csv](file:///home/medlemine/Documents/Projects/LWDP/artifacts/oof_v3_2025.csv), [oof_v3_2023.csv](file:///home/medlemine/Documents/Projects/LWDP/artifacts/oof_v3_2023.csv), and `artifacts/c025_cache/`:

1. **INRAE-Calibrated 14-Parameter 3-Quantile Physical Canopy ODE (`tau = 0.50, 0.70, 0.30`)** *(using ONLY the 5 shared Météo-France variables `t, u, rg, rr, ws`, zero `i5`)*:
   - Cut pure-physics simulator error from **`4.24 → 3.01 h`** on 2025 (`r = 0.747`) and **`3.90 → 2.85 h`** (`all = 2.73 h`, `r = 0.781`) on 2023 — beating the official hackathon template (`3.36 h`) with 14 physical constants alone!
2. **94-Department Météo-France `BASE/HOR` Pre-Training (`benchmark_pretrain.py`, VLab T4, 71.4 min)** *(strictly `>25 km` from all 53 INRAE stations, zero `DHUMEC`, zero 2024/2026, ~130 stations / ~184k days in CV; 157 stations / ~280k days in full fit)*:
   - `v3_MF94_ConvBiGRU_48h_Clean` (`c=1.0`): **`2.7762`** (2025, `bias=-0.161`) / `2.5557` (2023) → **`2.6659` AVG_clim** *(beat its `c=1.0` from-scratch twin on hidden 2025 by `−0.036 h` and slashed negative bias!)*
   - `v3_MF94_ConvBiGRU_48h_PureSIM2`: `2.8274` / `2.5848` → `2.7061` *(confirmed clean physics transfer adapter beats SIM2 transfer adapter by `−0.040 h`)*
   - `v3_MF94_TCN_Attn_72h_PureSIM2`: `2.8109` / `2.6088` → `2.7099`
3. **INRAE Data-Prep Ablations (Era Filtering, Sensor QC, Climate Weighting)**:
   - **Era filtering**: Dropping `2015–2018` hurt both GBDT (`2.7435 → 2.7648`, `+0.021 h`) and `ConvBiGRU` (`2.6718 → 2.6970`, `+0.025 h`). Keeping `2015–2018` with era indicators + recency weights `(0.25, 0.55, 1.0)` is strongly validated.
   - **Climate weighting (`c = 1.0 → 0.25`) on CV** *(all 6 models improved on CV!)*:
     - `ConvBiGRU_48h_Clean`: `2.6608 → 2.6351` (`−0.026 h`)
     - `ConvBiGRU_48h_PureSIM2`: `2.6703 → 2.6483` (`−0.022 h`)
     - `TCN_Attn_72h_PureSIM2`: `2.6829 → 2.6600` (`−0.023 h`)
     - `TCN_Attn_48h_PureSIM2`: `2.6898 → 2.6620` (`−0.028 h`)
     - `LGBM_ET_SIM2`: `2.7484 → 2.7297` (`−0.019 h`)
     - `LGBM_Full_SIM2`: `2.7457 → 2.7320` (`−0.014 h`)
   - **v3 Shipped `Model()` (`c=0.25` + SIM2 + 94-Dept MF94, 24.78 min on RTX 4070)**: CV = **`2.5703` AVG_clim (`2.4946` AVG_all)** → **Kaggle LB = `2.52563`** *(+0.010 h worse than v1/v2!)*.

### Phase 4 — Strict `c = 1.0`, `CalibratedI5ODE`, 3-Family TAP DL, Joint Bayes Hurdle & 2023–2026 RH Drift Fix (`benchmark_v4.py`)

Results cached in `artifacts/v4_cache/` and [benchmark_v4_summary.json](file:///home/medlemine/Documents/Projects/LWDP/artifacts/benchmark_v4_summary.json) (strict **`c = 1.0`**, 5 spatial folds × 2 hidden years on RTX 4070):

| Model / Ablation (`c = 1.0`) | 2025 `climMAE` (`all`) | 2023 `climMAE` (`all`) | **AVG `climMAE`** | **AVG `allMAE`** | Key Takeaway |
|---|---:|---:|---:|---:|---|
| `CalibratedI5ODE` (14 params, pure physics) | 3.0479 (3.0097) | 2.7809 (2.6203) | 2.9144 | 2.8150 | Drops to **`2.8901`** (`−0.0243 h`) with `alpha=0.45` RH-cal! |
| `v4_LGBM_ET` (`318 + 14 ODE`, raw u) | 2.8324 (2.7979) | 2.5778 (2.4210) | **2.7051** | 2.6095 | `−0.0358 h` vs v1 `LGBM_ET` (`2.7409`) |
| **`v4_LGBM_ET` + `alpha=0.45` Per-Year RH-Cal** | **2.8040 (2.7690)** | **2.5638 (2.4055)** | **2.6839** | **2.5873** | **`−0.0570 h` vs v1 on a single tree model!** |
| `v4_LGBM` / `v4_XGB_L1` / `v4_CatBoost` | 2.8471 / 2.8522 / 2.8682 | 2.5778 / 2.5999 / 2.6064 | 2.7124 / 2.7261 / 2.7373 | 2.6144–2.6369 | Every Daily GBDT family down `−0.036` to `−0.042 h` vs v1 |
| `v4_Hourly_XGB` / `v4_Hourly_LGBM` (+ ODE hr) | 2.9344 / 2.9908 | 2.7451 / 2.6866 | 2.8398 / 2.8387 | 2.7448 / 2.7468 | `−0.010 h` vs v1; adds `−0.0062 h` to final ensemble |
| `v4_ConvBiGRU_48h_NoTAP` (1-seed) | 2.7828 (2.7520) | 2.5291 (2.3784) | 2.6559 | 2.5652 | `2.7740` on 2025 w/ `alpha=0.45` RH-cal |
| `v4_ConvBiGRU_48h_TAP` (2-seed) | 2.7508 (2.7311) | 2.5436 (2.3773) | **2.6472** | **2.5542** | Best single DL family (Temporal Attention Daily-L1 head) |
| `v4_SEConvBiLSTM_48h_TAP` (2-seed) | 2.7668 (2.7421) | **2.5375 (2.3763)** | **2.6522** | 2.5592 | New 3rd distinct sequence family (SE-CNN + BiLSTM) |
| `v4_TCN_Attn_48h_TAP` / `72h_TAP` (2-seed) | 2.7718 / 2.7542 | 2.5381 / 2.5420 | 2.6549 / **2.6481** | 2.5618 / 2.5577 | Huge diversity with recurrent families |
| `v4 Pure INRAE` (`44/56` + Joint Bayes Hurdle) | 2.7007 (2.6818) | 2.4585 (2.3088) | **2.5796** | 2.4953 | `−0.0320 h` better than v1 (`2.6116`) with zero external data |
| **`v4 + SIM2` (`42/58` + Joint Bayes Hurdle)** | **2.6967 (2.6782)** | **2.4550 (2.3063)** | **2.5758** | **2.4922** | **Beats v1 (`−0.0358 h`), v2 (`−0.0130 h`), and v3's `allMAE` under strict `c=1.0`!** |

**Major Phase 4 Forensic Discovery — 2023–2026 Network-Wide INRAE Capacitive Hygrometer Gain Drift:**
- Cross-checking heavy rainy nights (`rr ≥ 1.0 mm/h, rg ≤ 2`) AND independent Météo-France SIM2 `sim_hu` revealed a monotonic downward hygrometer drift across France starting in 2023: `(INRAE um − SIM2 hu)` moved from **`+0.40%` (2019–2022)** → **`−0.33%` (2023)** → **`−0.88%` (2024)** → **`−1.16%` (2025)** → **`−2.06%` (2026, 50% of Kaggle LB!)**, while rainy-night `frac(u ≥ 98%)` plunged `9×` (`38% → 5.3%`).
- Applying a strictly unsupervised **damped per-(station, year) rainy-night `q95` calibration (`alpha = 0.45`, zero target leakage, zero external data)** slashed `CalibratedI5ODE` error by `−0.0243 h` (collapsing 2025 bias from `−0.272 → +0.038`), cut `v4_LGBM_ET` by another `−0.0212 h` across both hidden years (`2.7051 → 2.6839`), and pairs cleanly with dual-stream (1 raw-RH + 1 drift-cal-RH) DL seeds in `team_model/model.py`.

**Shipped v4 Submission Verification (`29.66 min` end-to-end on RTX 4070):**
- Saved to [artifacts/submission_v4.csv](file:///home/medlemine/Documents/Projects/LWDP/artifacts/submission_v4.csv) and [submission.csv](file:///home/medlemine/Documents/Projects/LWDP/submission.csv) (`9,898` rows, `0` nulls, passed official `code_kit/run.py::check()` on all 37,468 rows).
- All 5 official `data/code_kit/run.py` compliance & ablation modes verified passing (`use_physics_and_sequence`, `use_sim2_reanalysis`, `use_bayes_hurdle`, plus `external_dir=None`).
- Healthy diff vs v1 (`2.51597` LB): `MAD = 0.5399 h`, `corr = 0.98967`, `2024 shift = +0.104 h`, `2026 shift = +0.160 h`, `GRUISSAN = 4.38 h` (zero Mediterranean overshoot!).

---

## 4. Key Scientific Discoveries & Engineering Fixes

### Core Domain & Modeling Findings
1. **INRAE Hardware Regime Shift (`2015–2017` vs `2019–2025`)**: Mainland mean `dh` jumped from `5.15–5.40 h` (`dh - u9 = -3.1 h`) in 2015–2017 to `6.74–7.76 h` (`dh - u9 = -0.3 h`) in 2019–2025 (transitioning in 2018). Modeling all years with explicit `is_modern_era`/`is_trans_era` indicators (set to `(1, 0)` at predict time) + recency weights `(0.25, 0.55, 1.0)` + stuck-sensor QC gave `−0.110 h` CV gain.
2. **Station-Fingerprint Memorization Trap (Proven 3×)**: Exposing `lat/lon` (`+0.023 h`), station-year exposure means (`+0.057 h`), or station-vs-SAFRAN microclimate anomalies (`sim_tn_anom`, `sim_u_anom`, `sim_v_ratio`) to neural networks (`+0.048 h`) causes unseen-station overfitting. Neural sequence inputs must stay strictly pure physical variables.
3. **Exact Empirical Météo-France ↔ INRAE Sensor Alignment (18 paired stations)**:
   - **0-hour UTC alignment (`corr(rg, GLO) = 0.9854` vs `0.9380` shifted)**: Météo-France `hh=01..23` maps to `(YYYY-MM-DD, heure=hh)`, while `hh=00` maps to `(YYYY-MM-DD - 1 day, heure=24)`.
   - **Radiation (`GLO`)**: Exact `J/cm²` match (`GLO / rg = 0.98–1.01`).
   - **Agroclimatic Wind Scaling**: INRAE hourly `vt` is in `km/h` (`ws = vt/3.6` at 2 m over crops/orchards), whereas Météo-France `FF` is `m/s` at 10 m open airports → exact empirical median ratio **`ws_INRAE / FF_MF = 0.483`** (NOT open-grass FAO-56 `0.748`!).
4. **L1-Optimal Ensembling**: 50/50 Weighted Mean + Weighted Median beats Weighted Mean alone by `~−0.010 h`; conservative boundary snapping (`<0.85 → 0.0`, `>23.3 → 24.0`) adds another `~−0.014 h`.

### Major Bugs Caught & Fixed
1. **Pandas 3.1 `datetime64[us]` bug**: Replaced `astype("int64") // 3.6e12` (which silently zeroed timestamps on VLab's pandas 3.1.2!) with unit-independent `(date_dt - Timestamp("1970-01-01")) // Timedelta(hours=1)` in [features.py](file:///home/medlemine/Documents/Projects/LWDP/team_model/features.py).
2. **Tesla T4 software-emulated BF16**: Gated BF16 on `SM >= 8.0` so Tesla T4 uses native FP16 Tensor Cores + `GradScaler`, while RTX 4070 uses native BF16.
3. **`external_loader.py` lag overwrite bug**: Fixed `if key not in lag_cols:` (`lag1_sim_*` non-null rate jumped to 99.65%).
4. **Open-Meteo HTTP 429 rate limits**: Abandoned Open-Meteo in favor of static, zero-rate-limit official Météo-France OVH S3 archives.
5. **Météo-France 1-hour UTC shift & 55% wind bias**: Caught empirically across 18 paired stations and fixed in [meteofrance_pretrain.py](file:///home/medlemine/Documents/Projects/LWDP/team_model/meteofrance_pretrain.py).
6. **`ProcessPoolExecutor(12)` OOM / post-CUDA fork crash**: Replaced with CUDA-safe department-by-department `ThreadPoolExecutor(4)` streaming + immediate `del`/`gc.collect()` (~10× lower peak RAM; runs cleanly on 15 GB laptop in 24.8 min!).
7. **Météo-France `BASE/HOR` URL fix**: Verified live data.gouv.fr API mirror (`https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/...`) and updated all 188 URLs in [external_data.md](file:///home/medlemine/Documents/Projects/LWDP/team_model/external_data.md).
8. **LightGBM L1 cross-NUMA OpenMP contention on 64-core Xeon**: Fixed via forked fold workers with 6 threads/fold (2.5× speedup).

---

## 5. Root-Cause Diagnosis: Why Did Kaggle LB Go `2.51597 (v1) → 2.516 (v2) → 2.52563 (v3)`?

This 3-point pattern is **gold** — it isolates three concrete hypotheses to test immediately for **v4**:

1. **Climate Weighting (`c = 1.0` vs `c = 0.25`) — The #1 Culprit for the `+0.010 h` Drop in v3!**
   - Training has **18/35 (51%) Southern France stations** (`12` Mediterranean + `6` Sud-Ouest), whereas the **14 unseen test stations are uniformly balanced across all 7 zones** (`2` Medit, `2` Sud-Ouest, `10` Northern/Central/Oceanic/Mountain).
   - Dropping `c = 1.0 → 0.25` gave the 12 Mediterranean stations 2.8× more relative gradient weight than under `c = 1.0`, shifting `GRUISSAN` alone by `+0.62 h` (`4.19 → 4.81`) and pushing Public LB from `2.516` (v2, `c=1.0`) to `2.52563` (v3, `c=0.25`)!
   - *Lesson*: **Restore `c = 1.0`** (equal climate-zone weight) — or weight directly toward the 14 test zones' true prior (`~1/7` each)!

2. **Over-Weighting Short-Epoch DL & Diluting GBDTs (`45% GBDT / 55% DL` in v1 → `32% GBDT / 68% DL` in v3)**
   - **v1 (`2.51597`)** kept **45% weight on Daily + Hourly GBDTs** (`20% LGBM_ET, 10% LGBM, 4% CatBoost, 6% HrXGB, 5% HrLGBM`) and trained DL for **22 epochs (`drop=0.18`)**, achieving our best LB with **zero external data**.
   - **v2 (`2.516`)** and **v3 (`2.52563`)** cut Daily GBDTs down to `23–24%` and shifted to `66–68%` short-epoch (`ep=10–12`) DL + SIM2 + MF94.
   - Notice **SIM2 (8×8 km daily blur)** added essentially **zero net ensemble CV gain** (`2.5889` without SIM2 GBDTs vs `2.5892` with SIM2 GBDTs) and zero LB gain (`2.516` vs `2.51597`)!

3. **Attenuated/Broken Sensors Inside CV (`3_OceanDeg`, `7_SudOuest`) Distorting CV Selection**
   - Several CV stations (`33122004 CESTAS`, `51242002`, `45234009`, `46084002`, `91272001`, `33550003`) have severely attenuated or partially dead leaf wetness sensors (`corr_u9 = 0.19–0.44`, `dh - u9 = -4.2 to -7.3 h`) in 2020/2023/2025, which adds noise to CV comparisons and pulls models downward (`bias = -0.21 to -0.27 h` on 2025).

---

## 6. Hackathon Compliance & Code-Kit Verification Status

- **Interface**: `team_model/model.py::Model(use_physics_and_sequence=True, use_sim2_reanalysis=True, use_meteofrance_pretrain=True)` — **3 boolean flags** (`<= 3` limit), 1 dedicated boolean per external source, all `True` by default.
- **`code_kit/run.py` ablations**: All 5 modes verified passing (`default + external`, `no --external` graceful INRAE-only fallback, and disabling each of the 3 flags individually).
- **Zero leakage verified**:
  - `fit()` never accesses `data/test`, 2024, or 2026.
  - Météo-France `BASE/HOR` explicitly whitelists weather-only columns (never reads `DHUMEC`), excludes all 14 test station IDs (`2` matches caught) + `25 km` radius (`24` stations caught), filters out 2024/2026 before processing, and is never read in `predict()`.
  - All 14 SIM2 + 188 Météo-France URLs are documented in [team_model/external_data.md](file:///home/medlemine/Documents/Projects/LWDP/team_model/external_data.md).
- **Runtime**: Full v3 end-to-end runtime = **24.8 min on RTX 4070** (~38–42 min on Tesla T4), ~9× under the 6-hour budget.

---

## 7. Project File Map

- **Hackathon Code Kit (`team_model/`)**:
  - [model.py](file:///home/medlemine/Documents/Projects/LWDP/team_model/model.py) — Main `Model` class (currently v3; v1 LB `2.51597` logic preserved in git/history & easily restorable).
  - [features.py](file:///home/medlemine/Documents/Projects/LWDP/team_model/features.py) — Hourly cleaning, thermodynamics, 1D canopy water-balance ODE, 48h/72h sequence builder, sensor QC & regime weights.
  - [nn_models.py](file:///home/medlemine/Documents/Projects/LWDP/team_model/nn_models.py) — `ConvBiGRUNet`, `DilatedTCNAttnNet`, `PhysWetnessUNet` (differentiable 16-surface canopy cell), GPU-resident training.
  - [external_loader.py](file:///home/medlemine/Documents/Projects/LWDP/team_model/external_loader.py) — Fast streaming Météo-France SIM2/SAFRAN loader.
  - [meteofrance_pretrain.py](file:///home/medlemine/Documents/Projects/LWDP/team_model/meteofrance_pretrain.py) — Low-RAM 94-dept Météo-France parser, 14-param `CalibratedCanopyODE`, `UniversalWeatherBackbone`, Residual-Skip `DualStreamTransferNet`.
  - [external_data.md](file:///home/medlemine/Documents/Projects/LWDP/team_model/external_data.md) — Complete URL manifest (14 SIM2 + 188 MF files).
  - [requirements.txt](file:///home/medlemine/Documents/Projects/LWDP/team_model/requirements.txt) — Exact pinned dependencies.
- **Experiments, Training & Artifacts**:
  - [benchmark_models.py](file:///home/medlemine/Documents/Projects/LWDP/benchmark_models.py) (Phase 1), [benchmark_v2.py](file:///home/medlemine/Documents/Projects/LWDP/benchmark_v2.py) (Phase 2), [benchmark_pretrain.py](file:///home/medlemine/Documents/Projects/LWDP/benchmark_pretrain.py) (Phase 3), [generate_submission.py](file:///home/medlemine/Documents/Projects/LWDP/generate_submission.py), [download_external_data.py](file:///home/medlemine/Documents/Projects/LWDP/download_external_data.py), [download_mf94.py](file:///home/medlemine/Documents/Projects/LWDP/download_mf94.py).
  - [LWDP_Experiments.ipynb](file:///home/medlemine/Documents/Projects/LWDP/LWDP_Experiments.ipynb) — Companion notebook (currently reflects Phase 1; pending update with Phase 2/3/4).
  - [INRAE_LWD_Updated_Strategy_Guide.pdf](file:///home/medlemine/Documents/Projects/LWDP/INRAE_LWD_Updated_Strategy_Guide.pdf) — Newly added updated strategy guide to review before v4!
  - Submissions: [submission.csv](file:///home/medlemine/Documents/Projects/LWDP/submission.csv) (currently v3), [submission_v1_2.51597.csv](file:///home/medlemine/Documents/Projects/LWDP/artifacts/submission_v1_2.51597.csv) (**Best LB**), [submission_v2_cv2.5888.csv](file:///home/medlemine/Documents/Projects/LWDP/artifacts/submission_v2_cv2.5888.csv), [submission_v3_cv2.569.csv](file:///home/medlemine/Documents/Projects/LWDP/artifacts/submission_v3_cv2.569.csv).

---

## 8. Recommended Next Steps for v4 (Breaking Below `2.50` on Kaggle LB)

1. **Read [INRAE_LWD_Updated_Strategy_Guide.pdf](file:///home/medlemine/Documents/Projects/LWDP/INRAE_LWD_Updated_Strategy_Guide.pdf)** first to incorporate any new insights/tactics before running v4.
2. **Restore `c = 1.0` equal climate-zone balancing** (proven better on Kaggle LB: `2.51597 / 2.516` vs `2.52563` for `c=0.25`) and **evaluate CV on healthy stations** (tracking both full CV and clean-sensor CV excluding known dead/attenuated station-years in val metrics only for diagnosis).
3. **Audit why v1 (`2.51597`, pure INRAE, 45% GBDTs / 55% DL, `ep=22`) beat v2/v3 on LB**:
   - Test a **clean v1+ architecture** (keeping pure INRAE or lightweight SIM2, restoring **~45% Daily+Hourly GBDT weight**, and checking **direct L1 daily head + decoupled hourly head** vs pure `sum(sigmoid)` BCE-biased head).
   - Check **calibrated 14-parameter physical canopy ODE features (`cal_wb_q50/q70/q30` WITH `i5` grass cooling)** directly inside GBDTs & DL — pure physics, zero external distribution mismatch!
   - Add a **3rd distinct sequence architecture** (`BiLSTM` / `1D-ResNet-SE`) + **Hourly CatBoost** for true multi-family diversity.
4. **Update [LWDP_Experiments.ipynb](file:///home/medlemine/Documents/Projects/LWDP/LWDP_Experiments.ipynb)** with the final verified v1 → v2 → v3 → v4 progression before final code-kit hand-in.

## 9. Differential evolution experiment, 16 December 2026

**The observed gain is small.** On 25,332 labeled station-days from 35 mainland training stations, differential evolution reduced pooled MAE by 0.0048 h against a reconstruction of v4. That leaves a gap of 0.4935 h to 2.0. The official scorer pools all labeled days. The balanced column averages the 14 year-by-climate MAEs equally.

| Experiment | 2023 pooled | 2025 pooled | Both pooled | Balanced |
|---|---:|---:|---:|---:|
| New hourly water-film model, initial parameters | 2.8127 | 3.2829 | 3.0482 | 3.1799 |
| Same model, evolved parameters | 2.6110 | 3.0315 | 2.8215 | 2.9109 |
| Reconstructed v4 | 2.3092 | 2.6869 | 2.4984 | 2.5824 |
| 90% reconstructed v4 and 10% evolved water film | 2.3122 | 2.6951 | 2.5039 | 2.5854 |
| Equal shares of reconstructed v1, v2 and v4 | 2.3043 | 2.6850 | 2.4949 | 2.5786 |
| **Evolved shares of v1, v2 and v4** | **2.3031** | **2.6834** | **2.4935** | **2.5765** |
| Separate rain and dry blends with endpoint corrections | 2.3185 | 2.6861 | 2.5025 | 2.5842 |

[The physics benchmark](benchmark_meta_physics.py) evolves nine parameters for dew formation, rain, wind, radiation, frost and drying. Each of five spatial folds uses a fixed sample of 6,000 labeled days in 2019–2022 from the other folds. The weather history resets across year boundaries and gaps. All labeled 2023 and 2025 days remain in validation.

[The blend benchmark](benchmark_metaheuristic.py) uses archived out-of-fold predictions. It fits the blend for each validation block on the other year, excluding the validation station fold, minimizes balanced MAE and averages predictions across three seeds. The archived base models were trained separately and can include labels from the evaluation block when generating calibration inputs. This is an exploratory comparison. A fully nested estimate would require retraining the base models. The v4 cache contains one raw humidity stream per network and lacks row keys. The script reconstructs station/date order and matches the archived pure v4 summary before applying the production blend settings. The resulting proxy differs from the dual-stream submission and from the earlier reported 2.4922 yearly average. The experiment does not establish a gain over that result or on Kaggle. V3 was excluded because of the pretraining split issue in [the audit](LWDP_AUDIT.md).

The blend improved 19 of 35 stations. It improved 80.3% of all 29,160 development panels containing one station per climate with both years kept together. The central 95% of panel MAE changes ranged from −0.0194 to +0.0067 h. These overlapping panels illustrate sensitivity to station selection.

**Limits of reweighting.** Using the labels for a diagnostic, the best fixed convex combination of 43 prediction columns has pooled MAE between 2.493604 and 2.493605. The cross-fitted search uses different weights per validation block and can score slightly below this interval. Even choosing separate weights with full label access for each station, year and rain status gives a minimum between 2.27765 and 2.27768. These bounds apply only to those combinations on these rows. Larger gains would require a different source of predictive information or a more expressive model. Errors above six hours account for 47.5% of the evolved blend's absolute error on 12.1% of days.

Run from the root with the archived v1/v2 out-of-fold CSVs, v4 cache and summary in `artifacts/`. The optional `--candidate` step also requires the three archived full prediction CSVs.

```bash
.venv/bin/python benchmark_meta_physics.py
.venv/bin/python benchmark_metaheuristic.py --candidate
```

Metrics and predictions are in `artifacts/meta_results.json` and `artifacts/meta_oof.csv`. After evaluation, refitting on all development predictions gives 15.44% v1, 31.24% v2 and 53.31% v4. The optional step applies these weights to archived predictions at full precision, runs the official check and writes `artifacts/submission_meta_de.csv`. This experimental file requires the archived predictions to reproduce. The competition kit and root submission remain unchanged.

---

## 10. Phase 5 — Final Shipped v5 Water-Lean 7-Model Champion (16 December 2026)

Inspired directly by **Wang et al. (*Water* 2019, 11(1), 158)**, we replaced the 16-model v4 stack and 1.6 GB SIM2 reanalysis with a **lean 7-model architecture** (`~12.9 min` end-to-end on RTX 4070; `~43 min` on Tesla T4; ZERO SIM2) controlled by **exact 3 boolean flags** in [team_model/model.py](file:///home/medlemine/Documents/Projects/LWDP/team_model/model.py):

1. `use_water_pruning_and_physics=True`:
   - Wang et al. station-fingerprint pruning for neural networks (`41→36` hourly channels, `57→38` static features).
   - Strictly per-(station, year)-isolated unsupervised hybrid rainy-night/rainy-day RH drift calibration (`alpha=0.75`, `max_sc=1.06`) + Gaussian CDF recalibration of sub-hourly `u9/u8/u4` counters (`sigma_u=1.6`).
   - Corrected Wang et al. Eq. 2 `cart_z2 (RH²)`, fixed `pm_film` NaN poisoning (`1.39M` hours recovered), SMLW separated dew/rain canopy physics (`vpd_grass`, `dew_flux`, `wb_dew`, `wb_rain`), and unsupervised daytime `i5` drift calibration.
   - 80% 3-family 48h TAP sequence neural ensemble (3× `ConvBiGRU` [Pruned+SYNOP `v4QC` 0.17, Pruned+ET4+SYNOP `v4QC` 0.17, Pruned Pure INRAE `SoftHealthV1` 0.16], 1× `DilatedTCNAttn` 0.18, 1× `SEConvBiLSTM` 0.12) + 20% 2-family modern CART daily GBDTs (`LGBM_ET` 0.11, `CatBoost` 0.09).
2. `use_synop_obs=True` (sole external data source, 120 MB, documented in [team_model/external_data.md](file:///home/medlemine/Documents/Projects/LWDP/team_model/external_data.md)):
   - Official Météo-France 3-hourly WMO `SYNOP CORE40` (`synop_2015..2026.csv.gz`, zero leaf wetness, `etat_sol` excluded): cloud cover/ceiling (`n, nbas, hbas`), visibility/fog (`vv`), WMO drizzle/fog codes (`ww`), pressure (`pmer, tend24`), airmass DPD -> 6 hourly-interpolated channels + 12 static features (`syd_*` station-year-demeaned differentials only).
3. `use_bayes_hurdle=True`:
   - Exact 5-Quantile Continuous Bayes-Optimal `[0, 24]` L1 Hurdle: joint boundary probabilities (`0.50*GBDT + 0.50*DL_TAP`) + interior conditional median shift $\tau^* = \frac{0.5 - p_0}{1 - p_0 - p_{24}}$ across 5 monotonic interior quantile `LGBM_ET` regressors `[0.05, 0.25, 0.50, 0.75, 0.95]` (`scale = 0.25`).

### Strict Per-Year-Isolated 5-Fold × 2-Year CV & 3-Flag Ablation (`c = 1.0`)

| Configuration | Models | T4 Est. | 2025 `climMAE` (`CLN`) | 2023 `climMAE` (`CLN`) | **AVG `climMAE`** | **AVG `allMAE`** | **Δ vs v4** |
|---|---:|---:|---:|---:|---:|---:|---:|
| v4 Production (`2.43323` Public LB, #2) | 16 | ~110 m | 2.6967 (—) | 2.4550 (—) | 2.5758 | 2.4922 | baseline |
| v5 Water-Lean (No Wang Pruning, No SYNOP) | 7 | ~40 m | — | — | 2.5680 | 2.4793 | −0.0078 h |
| v5 Water-Lean (`use_synop_obs=False`) | 7 | ~40 m | — | — | 2.5485 | 2.4645 | −0.0273 h |
| v5 Water-Lean (`use_bayes_hurdle=False`) | 7 | ~33 m | 2.6360 (2.3870) | 2.4338 (2.4000) | 2.5349 | 2.4533 | −0.0409 h |
| **v5 Water-Lean Full Champion (All 3 Flags ON)** | **7** | **~43 m** | **2.6223 (2.3745)** | **2.4297 (2.3954)** | **2.5260** | **2.4466** | **−0.0498 h (`−0.0456` pooled!)** |

### Verified Production Run (`generate_submission.py`) & Official Compliance
- **Runtime**: `11.89 min` fit + `1.00 min` predict = **`12.90 min` total** on RTX 4070 (`2.3×` faster than v4).
- **Official `data/code_kit/run.py` tests**: ALL 5 sample runs (`default + external`, `external_dir=None`, and each of the 3 flags disabled individually) PASSED with `exit 0`.
- **Verified Kaggle submission**: [submission.csv](file:///home/medlemine/Documents/Projects/LWDP/submission.csv) & [artifacts/submission_v5_water_lean.csv](file:///home/medlemine/Documents/Projects/LWDP/artifacts/submission_v5_water_lean.csv) — exact `9,898` rows, `0` nulls, `[0.0000, 24.0000]`, passed `code_kit/run.py::check()` on all 37,468 test-folder rows; `corr = 0.98930` vs v4 (`MAD = 0.5968 h`, `+0.1025 h` in 2024, `+0.1311 h` in 2026).
