# INRAE / IMT Mines Alès Leaf Wetness Duration Hackathon 2026 — Progress Report

*Last updated: 2026-12-15 18:35 CET | Team: GOATS | Workspace: `/home/medlemine/Documents/Projects/LWDP`*

---

## 1. Executive Summary & Kaggle Submission History

**Task**: Predict daily leaf wetness duration (`dh` in `[0, 24]` hours) at **14 unseen mainland French stations** across **2 unseen test years (`2024` and `2026`, `9,898` rows)** evaluated by **MAE (hours)**. Official code kit (`team_model/`) must run end-to-end (`fit` + `predict`) inside a **6-hour Tesla T4 GPU budget**, with **at most 3 boolean-flagged Original Contributions** (`True` by default) and **strict zero leakage**.

| Version | Kaggle Public LB (MAE) | CV 2025 `climMAE` (`allMAE`) | CV 2023 `climMAE` (`allMAE`) | CV AVG `climMAE` (`allMAE`) | Key Configuration | Saved Submission File |
|---|---:|---:|---:|---:|---|---|
| Template Baseline | — | 3.4768 (3.3998) | 3.2379 (3.0537) | 3.3573 (3.2268) | `HistGradientBoostingRegressor` raw daily | — |
| **v1 (Best LB so far)** | **2.51597** *(was #1, now #3)* | 2.7426 (2.7152) | 2.4806 (2.3294) | 2.6116 (2.5223) | **Pure INRAE (zero external data)**, `c=1.0` climate balancing, **45% GBDTs / 55% DL** (`ConvBiGRU` + `TCN_Attn`, 48h, `ep=22`, `drop=0.18`), 50/50 Mean+WMed+Snap | [submission_v1_2.51597.csv](file:///home/medlemine/Documents/Projects/LWDP/artifacts/submission_v1_2.51597.csv) |
| **v2** | **2.516** *(~tie with v1)* | 2.7177 (2.6939) | 2.4599 (2.3204) | 2.5888 (2.5072) | + **Météo-France SIM2** (8×8 km daily), `c=1.0`, **34% GBDTs / 66% DL** (`ConvBiGRU` 48h Clean+SIM2, `TCN_Attn` 72h+48h, `ep=10–12`, `drop=0.25`) | [submission_v2_cv2.5888.csv](file:///home/medlemine/Documents/Projects/LWDP/artifacts/submission_v2_cv2.5888.csv) |
| **v3** | **2.52563** *(+0.010 worse)* | 2.7021 (2.6887) | 2.4386 (2.3006) | 2.5703 (2.4946) | + **94-Dept Météo-France `BASE/HOR` Calibrated-ODE Pre-Training** (157 stations) + SIM2 + **gentle `c=0.25` climate weighting**, **32% GBDTs / 68% DL** | [submission_v3_cv2.569.csv](file:///home/medlemine/Documents/Projects/LWDP/artifacts/submission_v3_cv2.569.csv) |

> **Key Strategic Takeaway**: We have a clear, repeatable **CV-vs-Public-LB divergence** across `v1 (2.51597) → v2 (2.516) → v3 (2.52563)` despite CV dropping monotonically `2.6116 → 2.5888 → 2.5703`. Diagnosing this exact divergence (Section 5 below) is the #1 lever to push below `2.45–2.48` in **v4**.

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
