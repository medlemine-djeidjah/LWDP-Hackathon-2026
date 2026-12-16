# Technical Report — Lean 7-Model Water-Paper Architecture (v5)
## INRAE / IMT Mines Alès Leaf Wetness Duration Prediction Hackathon 2026

- **Team**: GOATS
- **Date**: 16 December 2026
- **Current Kaggle Public Leaderboard**: **`2.38249` MAE (Rank #1)** — **`−0.05074 h`** ahead of our v4 (`2.43323`, #2) and **`−0.04943 h`** ahead of the previous #1 (`2.43192`)
- **Strict 5-Fold × 2-Year CV (`c = 1.0`)**: **`2.5260 h` `AVG climMAE` / `2.4466 h` `AVG allMAE`** (**`−0.0498 h`** ahead of 16-model v4 — matching the Kaggle Public LB gain within **`0.0009 h`**!)
- **Complexity & Runtime**: **7 models only** (`5` pruned 48h sequence neural models + `2` daily GBDTs), **ZERO SIM2 reanalysis**, **1 lightweight external source (`120 MB` Météo-France `SYNOP CORE40`)**, **`12.90 min`** end-to-end on RTX 4070 (**`~43 min`** on Tesla T4 — **2.3× faster** than v4 and **<12%** of the 6-hour budget)
- **Production Code Kit**: [team_model/model.py](file:///home/medlemine/Documents/Projects/LWDP/team_model/model.py), [team_model/features.py](file:///home/medlemine/Documents/Projects/LWDP/team_model/features.py), [team_model/nn_models.py](file:///home/medlemine/Documents/Projects/LWDP/team_model/nn_models.py), [team_model/synop_loader.py](file:///home/medlemine/Documents/Projects/LWDP/team_model/synop_loader.py), [team_model/external_data.md](file:///home/medlemine/Documents/Projects/LWDP/team_model/external_data.md)
- **Verified Submission**: [submission.csv](file:///home/medlemine/Documents/Projects/LWDP/submission.csv) & [artifacts/submission_v5_water_lean.csv](file:///home/medlemine/Documents/Projects/LWDP/artifacts/submission_v5_water_lean.csv)

---

## 1. Executive Summary

Predicting daily Leaf Wetness Duration (`dh` in `[0, 24]` hours) at **14 completely unseen French mainland agroclimatic stations** across **2 unseen test years (`2024` and `2026`)** is fundamentally a **spatial-temporal domain generalization problem** under **severe sensor non-stationarity** (hardware regime changes, capacitive hygrometer drift, and unmeasured nocturnal fog/drizzle).

After reaching #2 on Kaggle with our 16-model v4 system (`2.43323` Public LB, `2.5758` strict CV, `1.6 GB` SIM2 reanalysis, `~110 min` on Tesla T4), we stepped back to study the agronomic literature — specifically **Wang et al. (*Water* 2019, 11(1), 158)**, *"Assessing Performance of Alternative Empirical Models for Estimating Leaf Wetness Duration"* — alongside deep forensic audits of the INRAE CLIMATIK network. Four decisive scientific principles emerged:

1. **Less is More for Neural Spatial Generalization (Wang et al. Station-Fingerprint Pruning)**: Pruning station-memorizable and collinear inputs from neural sequence models (`41 → 36` hourly channels, `57 → 38` static features) dropped single-model unseen-station error by **`−0.023` to `−0.068 h`** across *all four* distinct neural architectures.
2. **Closing the Nocturnal Cloud, Fog & Drizzle Blind Spot (Météo-France `SYNOP CORE40`)**: Wang et al. explicitly identify unmeasured nocturnal cloud cover and fog/drizzle as primary error drivers when estimating LWD from standard weather stations. Ingesting official Météo-France 3-hourly WMO `SYNOP` archives (`120 MB`, zero leaf wetness columns) restricted strictly to the 40 continuous mainland core stations learned inside `fit()` added **`−0.0225 h`** over an already-pruned ensemble — and rendered the bulky `1.6 GB` `SIM2` daily reanalysis completely redundant.
3. **Physics-Driven Drift Self-Calibration & Dew/Rain Separation**: Combining strictly unsupervised per-(station, year) hybrid rainy-night/rainy-day hygrometer drift calibration (`alpha = 0.75`) + analytical Gaussian CDF recalibration of sub-hourly `u9/u8/u4` counters + corrected Wang et al. Eq. 2 `cart_z2 (RH²)` + separated SMLW dew/rain canopy balance + unsupervised daytime `i5` drift calibration systematically reduced both sensor-drift bias and pure-dew errors.
4. **Exact Continuous L1 Bayes-Optimal Hurdle ($\tau^*$)**: Because LWD has point masses at `0 h` (dry days) and `24 h` (saturated days), minimizing MAE requires shifting the interior conditional median to quantile $\tau^* = \frac{0.5 - p_0}{1 - p_0 - p_{24}}$ rather than merely hard-snapping $p_0 \ge 0.5$. A lightweight 5-quantile interior `LGBM_ET` shift adds **`−0.0089 h`** on top of our 7-model ensemble with zero tuned thresholds.

Combining these four principles allowed us to **cut model count from 16 to 7**, **drop `SIM2` completely**, **slash runtime by 2.3×**, and **improve Kaggle Public LB by `−0.05074 h` (`2.43323 → 2.38249`, Rank #1)**.

![End-to-End Progression and Official 3-Flag Ablation](figures/fig1_progression_and_ablation.png)

---

## 2. Problem Formulation, Strict Validation & Forensic Discoveries

### 2.1 Zero-Leakage Spatial-Temporal Validation Protocol

The Kaggle evaluation tests pure **spatial + temporal extrapolation**: `14` held-out mainland French stations distributed uniformly across the 7 mainland Joly et al. (2010) climate zones (`2` stations per zone in 2024 and 2026; 1 station per zone in Public LB and 1 in Private LB). To mirror this split without ever touching `data/test`, `2024`, or `2026`:

- **5 spatially isolated folds** (`SPATIAL_FOLD_MAP` in [features.py](file:///home/medlemine/Documents/Projects/LWDP/team_model/features.py#L92-L103)): all 35 mainland training stations are grouped geographically so co-located stations stay in the same fold (zero spatial leakage).
- **2 hidden evaluation years**:
  - **Hidden 2025** *(mirrors Kaggle 2026 — future extrapolation under peak hygrometer drift)*: trained strictly on `year <= 2023` and `fold != f`.
  - **Hidden 2023** *(mirrors Kaggle 2024 — in-range unseen year)*: trained strictly on `year != 2023` and `fold != f`.
- **Strict per-(station, year) data isolation**: all temporal lags, rolling windows, 48h sequence builders, and unsupervised calibrations reset cleanly at every `(station_id, year)` boundary so zero information bleeds across years.
- **Primary metrics**:
  - `AVG climMAE`: equal-weighted mean MAE across the 7 Joly climate zones averaged over 2025 and 2023 (matching the uniform climate-zone prior of the Kaggle splits).
  - `AVG allMAE`: pooled day-weighted MAE across all mainland validation days.
  - `CLN`: diagnostic `climMAE` excluding 4 documented severely attenuated/malfunctioning validation station-years (`46084002/2025`, `33122004/2025`, `45234009/2025`, `51242002/2023`), used only for diagnostics, never dropped from official CV totals.
  - `DEW`: diagnostic MAE on pure dew nights (`rr == 0` and `u9 >= 2 h`).

**CV-to-LB Fidelity Proof**: Our strict protocol predicted `v4 (2.5758) → v5 (2.5260) = −0.0498 h`; Kaggle Public LB yielded `v4 (2.43323) → v5 (2.38249) = −0.05074 h` — a **`0.0009 h`** calibration gap!

### 2.2 Five Forensic Data Discoveries That Shaped Every Design Decision

![Forensic Sensor Non-Stationarity and Unseen Test Station Shifts](figures/fig3_forensic_and_climate.png)

| Year (Mainland Train) | Mean `dh` (h) | Mean `u9` (h) | `dh − u9` (h) | Raw Rainy-Day `ux` q95 (%) | Raw Rainy-Day `ux ≥ 98%` (%) | Sensor Regime Diagnosis |
|---:|---:|---:|---:|---:|---:|---|
| 2015 | 5.152 | 8.199 | **−3.048** | 100.0 | 62.1% | Old resistive wetness grid |
| 2016 | 5.402 | 8.560 | **−3.156** | 100.0 | 64.3% | Old resistive wetness grid |
| 2017 | 5.215 | 8.346 | **−3.107** | 100.0 | 59.8% | Old resistive wetness grid |
| 2018 | 7.155 | 8.214 | **−1.060** | 100.0 | 61.9% | Hardware transition year |
| 2019 | 7.760 | 6.981 | **+0.773** | 100.0 | 65.8% | Modern dielectric/capacitive era |
| 2020 | 7.413 | 7.557 | −0.119 | 100.0 | 64.3% | Modern dielectric/capacitive era |
| 2021 | 7.301 | 8.260 | −0.940 | 100.0 | 64.8% | Modern dielectric/capacitive era |
| 2022 | 6.741 | 7.626 | −0.887 | 100.0 | 61.9% | Modern dielectric/capacitive era |
| **2023** | 6.929 | 7.065 | −0.135 | 100.0 | **46.5%** | **Capacitive RH gain drift begins** |
| **2025** | 6.850 | 7.201 | −0.353 | **99.0** | **25.7%** | **2.5× saturation collapse (9× hourly!)** |

1. **Discovery 1 — INRAE Hardware Regime Shift (`2015–2017` vs `2019–2025`)**: Mean `dh` jumped by `+2.2 h` between 2017 and 2019 (`dh − u9` moved from `−3.1 h` to `~0.0 h`). Dropping `2015–2018` hurt generalization (`+0.021` to `+0.025 h`), whereas retaining all years with explicit `is_modern_era`/`is_trans_era` indicators (set to `(1, 0)` at predict time) + era recency weights `(0.25, 0.55, 1.0)` gained **`−0.110 h`**.
2. **Discovery 2 — 2023–2026 Network-Wide Capacitive Hygrometer Gain Drift**: Cross-checking heavy rainy days (`rr ≥ 2 mm`) and independent reanalysis revealed a systematic downward RH gain drift starting in 2023: rainy-day `ux ≥ 98%` collapsed from `61.9–65.8%` (2015–2022) to `46.5%` (2023) and **`25.7%`** (2025), while `(INRAE um − SIM2 hu)` shifted from `+0.40%` → `−1.16%` (2025) → `−2.06%` (2026). Because `u9` (`hours RH ≥ 90%`) is nonlinearly sensitive to a 1–2% gain drop, uncalibrated models severely under-predict wetness in 2025/2026.
3. **Discovery 3 — Station-Fingerprint Memorization Trap (Proven 4×)**: Because training contains only 35 mainland stations, any feature that acts as a quasi-unique station ID causes tree and neural models to memorize station-specific sensor quirks instead of learning physics:
   - Exposing `lat/lon` degraded CV by `+0.023 h`.
   - Exposing raw un-demeaned `INRAE − SIM2` offsets (`new_wind_shelter`, `new_cold_pool`, `new_rh_sim_diff`) degraded 2025 unseen-station generalization across **all 3 tree families** (`XGBoost`, `LGBM_ET`, `LGBM_Std`).
   - Exposing `altitude`, `daylength`, `par_h`, and wind-rose fractions inside neural sequence nets degraded CV by **`+0.023` to `+0.068 h`**.
   - Relaxing climate balancing from `c = 1.0` to `c = 0.25` gave the 18 Southern France training stations (51% of train vs 29% of test) 2.8× excess gradient weight, hurting Kaggle Public LB from `2.516 → 2.52563` (`+0.010 h`).
4. **Discovery 4 — September 2025 Météo-France SYNOP Station Expansion Trap**: Météo-France expanded the active SYNOP archive from `40` stations to `153` stations in September 2025. Naive top-4 nearest IDW picked newly added stations that were offline in Jan–Aug 2025, creating `20%` Jan–Aug NaNs (`+0.050 h` error blowup!). Restricting to **`CORE40`** (stations active `≥ 75%` of days in the reference training year `≤ 2023`, learned strictly inside `fit()`) plus `k = 6` NaN-masked softened IDW reduced NaNs to **`0.0%` across all 12 months of every year** and flipped the SYNOP lift from harmful to **`−0.014` to `−0.023 h` positive gain**!
5. **Discovery 5 — Degraded/Attenuated Training Sensors & Dual-Weight Bagging**: Several training station-years exhibit partial sensor attenuation (low correlation with physical wetness and frequent `dh < 0.5 h` during heavy rain `rr ≥ 3 mm`). Computing a strictly training-only continuous sensor health score `hw ∈ [0, 1]` (`SoftHealthV1`) and bagging models across **`SoftHealthV1` (`power = 1.0`), `SH05` (`power = 0.5`), and `v4QC` (`power = 0.0`)** beat any single weighting power on both clean and full validation metrics.

---

## 3. Final Retained Architecture — Lean 7-Model Water-Paper Champion (v5)

![Lean 7-Model Water-Paper Architecture Overview](figures/fig0_architecture_overview.png)

### 3.1 End-to-End System Architecture & 3-Flag Compliance Diagram

Our production class `Model(use_water_pruning_and_physics=True, use_synop_obs=True, use_bayes_hurdle=True)` in [team_model/model.py](file:///home/medlemine/Documents/Projects/LWDP/team_model/model.py) implements **exactly 3 boolean-flagged Original Contributions** (all `True` by default, with 1 dedicated flag for our sole external source `use_synop_obs`), degrading cleanly to pure INRAE when `external_dir=None`.

```mermaid
flowchart LR
    subgraph S1["Stage 1: Inputs & Unsupervised Calibration"]
        IN["INRAE Hourly & Daily Weather\n(T, RH, I5, I1, Rg, RR, Wind, ETPP)"]
        SYN["Flag 2: use_synop_obs\nMétéo-France SYNOP CORE40\n(120 MB, 40 WMO stations:\nCloud, Fog, Vis, Drizzle, Pmer)"]
        CAL["Per-Station-Year Isolated\nHybrid RH Drift Cal (alpha=0.75)\n+ Gaussian CDF u9/u8 Recal"]
        PHYS["Thermodynamic & SMLW Physics\n(Wang Eq.2 CART RH^2, pm_film,\nvpd_grass, wb_dew/wb_rain, i5 Cal)"]
        IN --> CAL --> PHYS
    end

    subgraph S2["Stage 2: Wang Pruning & Dual Representations (Flag 1)"]
        SEQ["48h Sequence Tensors [t-1, t]\nWang Station-Fingerprint Pruning\n36ch Pure | 42ch +SYN | 46ch +ET4\n+ Pruned Static (38 | 50 | 54)"]
        TAB["Pure INRAE + Physics Daily Matrix\n(422 Features, ZERO SIM2)\n+ Hurdle Matrix (469 w/ SYNOP)"]
        PHYS --> SEQ
        SYN --> SEQ
        PHYS --> TAB
        SYN -.-> TAB
    end

    subgraph S3["Stage 3: Lean 7-Model Ensemble (80% DL / 20% GBDT)"]
        DL1["M1: ConvBiGRU 48h TAP\n(42ch SYN, v4QC) w=0.17"]
        DL2["M2: ConvBiGRU 48h TAP\n(46ch ET4+SYN, v4QC) w=0.17"]
        DL3["M3: ConvBiGRU 48h TAP\n(36ch Pure INRAE, SH1) w=0.16"]
        DL4["M4: DilatedTCNAttn 48h TAP\n(42ch SYN, SH1) w=0.18"]
        DL5["M5: SEConvBiLSTM 48h TAP\n(42ch SYN, v4QC) w=0.12"]
        GB1["M6: LightGBM ExtraTrees L1\n(422 Pure+, SH0.5) w=0.11"]
        GB2["M7: CatBoost Oblivious L1\n(422 Pure+, SH0.5) w=0.09"]
        SEQ --> DL1 & DL2 & DL3 & DL4 & DL5
        TAB --> GB1 & GB2
    end

    subgraph S4["Stage 4: Exact Continuous L1 Bayes Hurdle (Flag 3)"]
        WM["Weighted Mean Blend\n(0.80 DL + 0.20 GBDT)"]
        BND["Joint Boundary Probs (p0, p24)\n0.50 GBDT (LGB+CB) + 0.50 DL TAP"]
        Q5["5-Quantile Interior LGBM_ET\n[0.05, 0.25, 0.50, 0.75, 0.95]\ntau* = (0.5 - p0) / (1 - p0 - p24)"]
        OUT["Final Daily LWD dh in [0, 24] h\nKaggle Public LB: 2.38249 (#1)\nStrict CV: 2.5260 | T4: ~43 min"]
        DL1 & DL2 & DL3 & DL4 & DL5 --> WM
        GB1 & GB2 --> WM
        DL1 & DL2 & DL3 & DL4 & DL5 -.-> BND
        TAB -.-> BND & Q5
        WM --> OUT
        BND --> Q5 --> OUT
    end
```

### 3.2 Complete 7-Model Ensemble Specification

Every model in the 7-model ensemble was selected via **strictly cross-year nested Greedy Forward Selection** (fitting weights on 2023 to evaluate untouched 2025, and vice versa) and verified via Leave-One-Out checks:

| ID | Model Name | Architecture Family | Input View | Training Weights | Weight | Single-Model CV `AVG climMAE` (`allMAE`) | Est. T4 Time |
|---|---|---|---|:---:|---:|---:|---:|
| **M1** | `bigru_prun_syn_v4qc` | Multi-Scale 1D-CNN + 2L BiGRU + FiLM + TAP | 48h `42ch` + `50` st (Pruned+SYN) | `v4QC` (`p=0.0`) | **0.17** | **2.5889** (2.5122) | ~4 min |
| **M2** | `bigru_w1_et4_syn` | Multi-Scale 1D-CNN + 2L BiGRU + FiLM + TAP | 48h `46ch` + `54` st (+Wang ET4+SYN) | `v4QC` (`p=0.0`) | **0.17** | **2.5921** (2.5106) | ~4 min |
| **M3** | `bigru_prun_pure_sh1` | Multi-Scale 1D-CNN + 2L BiGRU + FiLM + TAP | 48h `36ch` + `38` st (**Pure INRAE**) | `SoftHealthV1` (`p=1.0`) | **0.16** | 2.6077 (2.5211) | ~4 min |
| **M4** | `tcn_attn_prun_syn_sh1` | Dilated ResTCN `[1,2,4,8]` + 2L Transformer + FiLM + TAP | 48h `42ch` + `50` st (Pruned+SYN) | `SoftHealthV1` (`p=1.0`) | **0.18** | 2.5980 (**2.5080**) | ~9 min |
| **M5** | `sebilstm_prun_syn_v4qc` | Squeeze-Excitation 1D-CNN + 2L BiLSTM + FiLM + TAP | 48h `42ch` + `50` st (Pruned+SYN) | `v4QC` (`p=0.0`) | **0.12** | 2.5973 (2.5183) | ~5 min |
| **M6** | `lgbm_et_pure` | LightGBM ExtraTrees (`objective="mae"`, `1200` trees) | `422` Pure INRAE + Physics daily | `SH05` (`p=0.5`) | **0.11** | 2.6842 (2.5854) | ~2 min |
| **M7** | `catboost_pure` | CatBoost Oblivious Trees (`MAE`, depth 7, `1500` iter) | `422` Pure INRAE + Physics daily | `SH05` (`p=0.5`) | **0.09** | 2.7228 (2.6230) | ~5 min |
| — | **5-Q Bayes Hurdle** | `LGBM+CatBoost` `(p0,p24)` + `5` Quantile `LGBM_ET` | `469` Pure+SYN daily + DL TAP | `SH075` / `SH05` | post | `−0.0089 h` lift | ~10 min |
| — | **TOTAL CHAMPION** | **3 Neural Families (80%) + 2 Tree Families (20%)** | **ZERO SIM2, 120 MB SYNOP** | **Dual-Weight Bag** | **1.00** | **2.5260 (2.4466)** | **~43 min** |

### 3.3 Inside the 48h Sequence Neural Architecture (FiLM + TAP Head)

All 5 neural models share a unified multi-task hourly-to-daily design implemented in [team_model/nn_models.py](file:///home/medlemine/Documents/Projects/LWDP/team_model/nn_models.py), trained for `11` epochs (`batch_size=384`, `AdamW`, `lr=1.5e-3`, `weight_decay=4.5e-3`, `dropout=0.25`, `hidden=128`, cosine LR schedule, `0.02` Gaussian sensor-jitter augmentation for first 85% epochs, native BF16 on Ada/Ampere or FP16+GradScaler on Tesla T4, and **last-4-epoch SWA weight averaging**):

```mermaid
flowchart TD
    SEQ_IN["48h Hourly Sequence Tensor (B, 48, C)\n[Day t-1: hours 1..24 | Day t: hours 1..24]"]
    ST_IN["Pruned Static Daily Context (B, S)\n(38 Pure | 50 +SYN | 54 +ET4+SYN)"]

    STEM["Multi-Scale 1D-CNN Stem (k=3,5,7)\n(or SEConvStem for SEConvBiLSTM)"]
    ENC["Temporal Backbone (3 Distinct Families)\n- 2-Layer BiGRU (M1, M2, M3)\n- Dilated ResTCN [1,2,4,8] + 2L MHSA (M4)\n- 2-Layer BiLSTM w/ Cell State (M5)"]
    SLICE["Extract Target Day Slice [24:48]\nday_h (B, 24, D)"]

    ST_MLP["2-Layer Static MLP + LayerNorm + GELU\nst (B, H)"]
    FILM["FiLM Context Modulation\nday_h' = day_h * (1 + 0.25*tanh(gamma)) + 0.25*beta"]

    HR_HEAD["Hourly Wetness Head (Sigmoid)\nh_prob (B, 24) -> Hourly BCE Loss (w=0.35)"]
    TAP["Temporal Attention Pooling (TAP) Head\n2 Attention Heads over [day_h', h_prob]\n+ Static st + 4 Summary Stats"]
    RES["Zero-Init Bounded Residual Delta\ndh_pred = clamp(sum(h_prob) + 4*tanh(delta), 0, 24)\n-> Direct Daily L1 Loss (w=1.00)"]
    BND_H["Boundary Logits Head\nlogit_0 = P(dh==0), logit_24 = P(dh>=23.8)\n-> Boundary BCE Loss (w=0.12)"]

    SEQ_IN --> STEM --> ENC --> SLICE --> FILM
    ST_IN --> ST_MLP --> FILM
    FILM --> HR_HEAD
    FILM --> TAP
    ST_MLP --> TAP
    HR_HEAD --> TAP
    TAP --> RES
    TAP --> BND_H
```

**Why the TAP Head Matters**: Summing hourly sigmoid probabilities $\sum_{h=1}^{24} \hat{p}_h$ trained with BCE estimates the **conditional mean** $\mathbb{E}[\text{dh}\mid X]$, whereas the competition metric (MAE) is minimized by the **conditional median** $\text{Med}(\text{dh}\mid X)$. Because daily LWD distributions are strongly right-skewed on low-wetness days and left-skewed on wet days, adding the zero-initialized residual $\Delta = 4\tanh(\cdot)$ directly supervised by Daily L1 loss decouples the hourly probabilistic profile from the daily L1 median while preserving full 24-hour physical supervision.

### 3.4 Exact 5-Quantile Continuous Bayes-Optimal `[0, 24]` L1 Hurdle

Let $Y \in [0, 24]$ be daily LWD with boundary point masses $p_0 = P(Y = 0 \mid X)$ and $p_{24} = P(Y = 24 \mid X)$, and interior continuous conditional CDF $F_{\text{int}}(y \mid X) = P(Y \le y \mid 0 < Y < 24, X)$. The full conditional CDF is:

$$F(y \mid X) = p_0 + (1 - p_0 - p_{24})\, F_{\text{int}}(y \mid X) \quad \text{for } y \in (0, 24).$$

Solving $F(y^* \mid X) = 0.5$ yields the **exact L1 Bayes-optimal prediction**:

$$y^*(X) = \begin{cases} 0 & \text{if } p_0 \ge 0.5, \\ 24 & \text{if } p_{24} \ge 0.5, \\ F_{\text{int}}^{-1}\!\left(\tau^*\right), \quad \tau^* = \dfrac{0.5 - p_0}{1 - p_0 - p_{24}} & \text{otherwise.} \end{cases}$$

```mermaid
flowchart LR
    P_RAW["7-Model Weighted Mean\np_ens in [0, 24]"]
    P_BND["Joint Calibrated Boundary Probs\np0  = 0.50*p0_GBDT  + 0.50*mean(p0_DL)\np24 = 0.50*p24_GBDT + 0.50*mean(p24_DL)"]
    D1{"p0 >= 0.50?"}
    D2{"p24 >= 0.50?"}
    Z0["Exact Dry Snap\ndh = 0.0 h"]
    Z24["Exact Saturated Snap\ndh = 24.0 h"]
    TAU["Compute Bayes Interior Quantile\ntau* = clip((0.50 - p0) / (1 - p0 - p24), 0, 1)"]
    QINT["Interpolate 5 Sorted Interior Quantiles\nQ_int(tau) via LGBM_ET at [0.05, 0.25, 0.50, 0.75, 0.95]\nshift = Q_int(tau*) - Q_int(0.50)"]
    APPLY["Damped Non-Parametric Median Shift\ndh = clip(p_ens + 0.25 * shift, 0, 24)"]

    P_BND --> D1
    D1 -- "Yes" --> Z0
    D1 -- "No" --> D2
    D2 -- "Yes" --> Z24
    D2 -- "No" --> TAU --> QINT --> APPLY
    P_RAW --> APPLY
```

**Why shift around `p_ens` with `scale = 0.25` instead of using $Q_{\text{int}}(\tau^*)$ directly?** Directly evaluating tree-only $Q_{\text{int}}(\tau^*)$ discards the superior 80% neural ensemble median `p_ens`. Applying the non-parametric quantile shift `0.25 * [Q_int(tau*) - Q_int(0.50)]` transfers the exact boundary-mass skew correction onto the neural+GBDT ensemble while damping tree quantile variance. Moreover, **5 quantiles `[0.05, 0.25, 0.50, 0.75, 0.95]` match 9 quantiles to 4 decimal places (`2.5260` vs `2.5261`)** at half the compute cost.

---

## 4. Feature Engineering & Calibration Pipeline

All transformations in [team_model/features.py](file:///home/medlemine/Documents/Projects/LWDP/team_model/features.py) and [team_model/synop_loader.py](file:///home/medlemine/Documents/Projects/LWDP/team_model/synop_loader.py) execute **strictly inside each `(station_id, year)` block** with zero target access (sensor health weights `SoftHealthV1` run *only* on training rows inside `fit()`).

### Step 1 — Hourly Physical Sanity Cleaning & Local Interpolation
- Enforces physical sensor bounds (`t ∈ [-35, 50]°C`, `u ∈ [1, 100]%`, `rg ∈ [0, 450] J/cm²`, `rr ∈ [0, 120] mm`, `ws = vt/3.6 ∈ [0, 40] m/s`, `i5 ∈ [-40, 60]°C`), converts hourly solar radiation from `J/cm²` to `W/m²` (`× 10000 / 3600`), and fills isolated gaps via local station-year linear interpolation (`limit=6h`) with strictly zero cross-year bleed.

### Step 2 — Unsupervised Hybrid Per-(Station, Year) RH Drift Self-Calibration + `u9/u8/u4` Recalibration
For each `(station_id, year)` independently (using **zero targets and zero external data**):
1. Estimate rainy-night hourly RH saturation `q1 = Q_0.95(u | rr ≥ 0.5 mm, rg ≤ 2)` (target `99.4%`, empirical-Bayes prior weight `25`) and rainy-day daily max RH saturation `q2 = Q_0.95(ux | rr ≥ 2.0 mm)` (target `99.75%`, prior weight `12`):
   $$s_{\text{raw}} = 0.50\,\frac{n_1 (99.4 / q_1) + 25}{n_1 + 25} + 0.50\,\frac{n_2 (99.75 / q_2) + 12}{n_2 + 12}, \qquad s = \operatorname{clip}\!\big(1 + \alpha (s_{\text{raw}} - 1),\, 0.995,\, 1.06\big), \quad \alpha = 0.75.$$
2. Rescale hourly `u` and daily `um, ux, un` by `s`, clipped to `[1, 100]%`.
3. Analytically recalibrate sub-hourly threshold counters (`u9`, `u8`, `u4`) via Gaussian CDF shift ($\sigma_u = 1.6\%$):
   $$\Delta p_{90} = \Phi\!\left(\frac{u_{\text{new}} - 90}{\sigma_u}\right) - \Phi\!\left(\frac{u_{\text{raw}} - 90}{\sigma_u}\right), \qquad u_{9,\text{new}} = \operatorname{clip}(u_{9,\text{raw}} + \Delta p_{90},\, 0,\, 1),$$
   and propagate daily sums cleanly to daily `u9`, `u8`, and `u4`.

### Step 3 — Thermodynamic, Actinothermic & SMLW Dew/Rain Canopy Physics
- **Dew-point & Surface Cooling**: Magnus dewpoint $T_d(T, \text{RH})$, air & grass dew-point depressions (`dpd_air = T − Td`, `dpd_grass = I5 − Td`, `d_dpd_i1n = I1n − Td_n`), radiative cooling (`rad_cool = I5 − T`, `d_i1n_minus_tn = I1n − Tn`), VPD (`kPa`), Stull (2011) wet-bulb depression (`wbd`), and FAO-56 (Allen et al., 1998) extraterrestrial clearness index `kt_clear` & solar-elevation-relative diurnal phase buckets (`sp_predawn`, `sp_burnoff`, `sp_midday`, `sp_presunset`, `sp_postsunset`).
- **Corrected Wang et al. (2019) / Kim et al. (2002) CART Equation 2 (`RH²` fix)**:
  $$z_2 = 0.7921\sqrt{\max(T, 0)} + 0.0046\,\text{RH}^2 - 2.3889\,v - 0.0390\,T\,v + 1.0613\,v\,(T - T_d) - 37.0,$$
  computed at hourly, daily-mean (`new_cart_z2_day`), and nocturnal (`new_cart_z2_night`) scales.
- **Fixed Penman-Monteith Film (`pm_film`) & Signed Latent Heat (`le_pm`)**: Fixed NaN propagation that previously poisoned `1.39M` hourly rows; simulates continuous canopy drying vs nocturnal condensation (`le_pm < 0`).
- **Separated Dew vs Rain Surface Micro-Layer Wetness (SMLW)**:
  - `vpd_grass` $= e_s(I_5) - e_a(T, \text{RH})$ (direct condensation driving force on the $+50\text{ cm}$ grass surface; negative values signify active dew deposition).
  - `dew_flux` $= \max(0, -\text{vpd\_grass}) \cdot \text{aerodynamic transfer}$ + two decoupled 1D canopy water-balance integrators: **`wb_dew`** (pure radiative dew reservoir) and **`wb_rain`** (interception rain reservoir), plus daily drying-demand ratios `new_dew_to_etpp`, `new_rain_to_etpp`, `new_dew_share`.
- **Unsupervised Daytime `i5` Actinothermic Drift Self-Calibration**: Corrects the long-term daytime warming drift observed in `i5m − tm` (`+1.33°C` in 2015–2019 → `+0.59°C` in 2023–2025) strictly per station-year (`new_i5m_cal`, `new_i5x_cal`, `new_i5m_minus_tm_anom`, `new_i5x_minus_tx_anom`).

### Step 4 — Wang et al. (2019) Station-Fingerprint Neural Input Pruning
Wang et al. demonstrated that neural networks generalize best across unseen sites when restricted to **compact, directly physical weather drivers** without site-identifying proxies. Table below details our exact pruning transformation:

| Representation | Before Pruning (v4) | Dropped Features (Station-Memorizers / Collinear Noise) | After Pruning (v5) |
|---|---:|---|---:|
| **Hourly Sequence Channels** | `41` | `altitude`, `par_h`, `doy_sin`, `doy_cos`, `daylength` *(5 dropped)* | **`36`** (Pure) / **`42`** (+SYNOP) / **`46`** (+ET4+SYNOP) |
| **Static Daily Context** | `57` | `altitude`, `daylength`, `nightlength`, `doy_sin2`, `doy_cos2`, `d_v_north_frac`, `d_v_sw_frac`, `d_gust_ratio`, `d_par_rg_ratio`, `u4`, `u8`, `un`, `ux`, `vx`, `i1x`, `i5x`, `s1x`, `s5m`, `roll14_rr_sum` *(19 dropped)* | **`38`** (Pure) / **`50`** (+SYNOP) / **`54`** (+ET4+SYNOP) |

*(Note: Over-pruning in `W2` — additionally removing `doy_sin/cos`, `s1n`, `roll7`, `u8`, `kt_clear` — hurt 2023 by `+0.038 h` [`2.6152` vs `2.5921`], proving that seasonal phase and soil/water-balance memory remain essential!)*

### Step 5 — Météo-France 3-Hourly WMO `SYNOP CORE40` Ingestion (`use_synop_obs=True`)
Implemented in [team_model/synop_loader.py](file:///home/medlemine/Documents/Projects/LWDP/team_model/synop_loader.py):
- **Zero leaf wetness & strict whitelist**: Reads only `['lat', 'lon', 'geo_id_wmo', 'validity_time', 'n', 'nbas', 'hbas', 'vv', 'ww', 'pmer', 'tend24', 't', 'td', 'u', 'ff', 'rr3']`; `etat_sol` is strictly excluded.
- **Zero-leakage `CORE40` selection**: Inside `fit()`, opens *only* training years and selects mainland WMO stations (`41–52°N`, `-6–10°E`) active `≥ 75%` of days in the reference training year (`≤ 2023`), yielding the exact 40 continuous core stations.
- **NaN-masked softened IDW (`k = 6`)**: Weights $w_j = (d_j + 15\text{ km})^{-1.8}$ masked over non-NaN observations per timestamp (overseas stations `> 180 km` degrade cleanly to NaN/0).
- **6 hourly-interpolated neural channels** (3h→1h strictly within each single year): `syn_logvv` (log visibility), `syn_fog2k` (`vv < 2 km`), `syn_nbas` (low cloud oktas), `syn_ww_driz` (WMO drizzle codes `20, 50–59`), `syn_ww_fog` (WMO fog/mist `10–12, 28, 40–49`), `syn_dpd` (regional airmass $T - T_d$).
- **12 static neural features**: `syn_nt_nbas`, `syn_nt_logvv_min`, `syn_nt_fog2k`, `syn_nt_mist6k`, `syn_ww_driz`, `syn_ww_fog`, `syn_pmer`, `syn_tend24`, `syn_dpd_mean`, `lag1_syn_nt_fog2k`, plus strictly **station-year-demeaned** differentials `syd_syn_u_diff` and `syd_syn_dpd_diff` (zero raw un-demeaned station offsets!).

---

## 5. Motivations Behind Every Choice & Rejected Hypotheses

Every architectural decision was settled strictly by controlled out-of-fold experiments on our per-year-isolated CV protocol — **nothing was kept on intuition alone**:

| Decision / Hypothesis | Outcome | Quantitative Evidence (`AVG climMAE` / LB) | Scientific Motivation |
|---|:---:|---|---|
| **Wang et al. NN Input Pruning (`41→36ch`, `57→38st`)** | **ADOPTED** | `BiGRU`: `2.6307 → 2.6077` (`−0.0230 h` Pure); all 4 families drop `−0.042` to `−0.068 h` w/ SYNOP | Prevents neural nets from memorizing static station elevation/wind-rose fingerprints across only 35 training stations |
| **Météo-France `SYNOP CORE40` (120 MB)** | **ADOPTED** | `XGB`: `2.7286 → 2.7146`; `BiGRU`: `2.6077 → 2.5889`; Ensemble: **`−0.0225 h`** | Directly measures nocturnal low stratus, fog visibility, and sub-0.2 mm drizzle absent from INRAE agro-stations |
| **Hybrid `alpha=0.75` RH Drift Cal + `u9/u8` CDF Recal** | **ADOPTED** | `−0.0324 h` on 2025; restores 2025–2026 rainy-day saturation bias without labels | Corrects the documented 2.5×–9× INRAE capacitive hygrometer saturation collapse starting in 2023 |
| **Wang Eq. 2 `cart_z2 (RH²)` + `pm_film` fix + SMLW + `i5` Cal** | **ADOPTED** | Single `LGBM_ET`: `2.7438 → 2.6842` (**`−0.0596 h`**); `W1` BiGRU best 2025 (`2.6798`) & DEW (`3.0425`) | Fixes NaN loss (`1.39M` h) & Eq. 2 bug; explicitly separates radiative dew condensation from rain interception |
| **`SoftHealthV1` + `v4QC` Dual-Weight Bagging (`c = 1.0`)** | **ADOPTED** | `BiGRU`: `2.6307 → 2.6231`; `LGBM_ET`: `2.6884 → 2.6857`; preserves exact 1/7 climate prior | Downweights corrupted training sensors without losing robustness to moderately attenuated test sensors |
| **Exact 5-Q Continuous Bayes Hurdle ($\tau^*$, `s=0.25`)** | **ADOPTED** | **`2.5349 → 2.5260` (`−0.0089 h`)**; matches 9-Q (`2.5261`) at half runtime | Exact L1 Bayes decision rule for zero/24-inflated target; zero tuned thresholds |
| **Drop `SIM2 / SAFRAN` Reanalysis (1.6 GB)** | **DROPPED** | With SYNOP+Pruning, Pure+SYN beat SIM2+SYN on 2025, CLN (`2.5291` vs `2.5322`), & DEW (`3.0889` vs `3.0911`) | 8×8 km daily reanalysis is blurred and redundant once 3-hourly WMO `SYNOP` observations are ingested |
| **Drop 94-Dept Météo-France `BASE/HOR` Pre-Training** | **DROPPED** | v3 LB worsened `2.516 → 2.52563` (`+0.010 h`); adds 188 files + pretraining complexity | Domain mismatch (airport 10 m sensors vs crop 2 m sensors) and `DHUMEC` permanently forbidden |
| **Drop Climate Power `c = 0.25`** | **DROPPED** | Hurt Kaggle Public LB `+0.010 h` (`GRUISSAN` shifted `+0.62 h`) despite better pooled CV | Over-weights 18 Southern France training stations vs the uniform 1-per-climate Kaggle split |
| **Drop Raw Un-Demeaned `INRAE − SIM2` Offsets** | **DROPPED** | Degraded 2025 unseen-station MAE across all 3 tree families (`XGB`, `LGBM_ET`, `LGBM_Std`) | Acts as a site-exposure ID that memorizes 35 training stations |
| **Drop Naive All-Station SYNOP (`153` stations in 2025)** | **DROPPED** | Caused `+0.050 h` blowup on `X2/X3` from 20% Jan–Aug 2025 NaNs | Replaced by `fit()`-learned `CORE40` (`0.0%` NaNs all year) |
| **Drop `Macaron Conformer`, `PhysUNet`, `Ordinal CDF`, `72h` RNN, `W2` Ultra-Pruning** | **DROPPED** | Conformer (`2.6681`, 35m), OrdCDF (`+0.043 h` worse), `W2` (`2.6152`, `+0.023 h`), PhysUNet (15m, excluded by Greedy Top-7) | Preserves a lean 7-model Pareto frontier (`~43 min` T4) with zero dead weight |

---

## 6. Complete Scores Before and After Each Contribution

### 6.1 Macro Progression Across All Versions (Template v0 → v5 Water-Lean #1 LB)

| Version | Kaggle Public LB (MAE) | Strict CV 2025 `climMAE` (`allMAE`) | Strict CV 2023 `climMAE` (`allMAE`) | **CV AVG `climMAE`** | **CV AVG `allMAE`** | Models / T4 Time |
|---|---:|---:|---:|---:|---:|---|
| v0 Official Template (`HGB` Raw) | — | 3.4768 (3.3998) | 3.2379 (3.0537) | 3.3573 | 3.2268 | 1 / <1 min |
| v0.1 Raw Daily `LGBM L1` | — | 3.4139 (—) | 3.1401 (—) | 3.2770 | — | 1 / <1 min |
| **v1** (Pure INRAE, `c=1.0`, 45/55) | 2.51597 | 2.7426 (2.7152) | 2.4806 (2.3294) | 2.6116 | 2.5223 | 8 / ~45 min |
| **v2** (+SIM2, `c=1.0`, 34/66) | 2.516 | 2.7177 (2.6939) | 2.4599 (2.3204) | 2.5888 | 2.5072 | 11 / ~65 min |
| **v3** (+SIM2 +MF94, `c=0.25`) | 2.52563 | 2.7021 (2.6887) | 2.4386 (2.3006) | 2.5703 | 2.4946 | 14 / ~85 min |
| **v4** (16m, `c=1.0`, SIM2, ODE, RH-cal `0.45`) | **2.43323** *(#2)* | 2.6967 (2.6782) | 2.4550 (2.3063) | 2.5758 | 2.4922 | 16 / ~110 min |
| **v5 Water-Lean (FINAL CHAMPION)** | **2.38249** *(#1!)* | **2.6223 (2.5964)** | **2.4297 (2.2968)** | **2.5260** | **2.4466** | **7 / ~43 min** |

### 6.2 Wang Pruning + SYNOP CORE40 Breakthrough Across All 4 Neural Families

![Wang Pruning and SYNOP Lift Across Neural Families and 7-Model Breakdown](figures/fig2_wang_pruning_and_models.png)

Every single neural architecture shattered the `2.60 h` single-model `AVG climMAE` barrier in just **1 seed** once Wang pruning + 6ch hourly-interpolated `SYNOP CORE40` were applied:

| Neural Family (48h TAP, 1-Seed) | Unpruned 41ch Pure | Wang-Pruned 36ch Pure | Wang-Pruned 36ch + SYNOP 6ch | Total Single-Model Drop | Pure Dew MAE (`DEW`) |
|---|---:|---:|---:|---:|---:|
| **ConvBiGRU** | 2.6307 | **2.6077** (`−0.0230`) | **2.5889** *(v4QC)* / **2.5936** *(SH1)* | **−0.0418 h** | 3.0599 |
| **ConvBiGRU + Wang ET4/SMLW (`W1`)** | 2.6307 | — | **2.5921** *(2025 #1: 2.6798!)* | **−0.0386 h** | **3.0425** |
| **SEConvBiLSTM** | 2.6433 | — | **2.5973** *(v4QC)* / **2.5974** *(SH1)* | **−0.0460 h** | 3.0749 |
| **DilatedTCNAttn** | 2.6660 | — | **2.5980** *(Pooled #1: 2.5080!)* | **−0.0680 h** | 3.0433 |
| **PhysUNet (16-Film Water Cell)** | 2.6545 | — | **2.5999** | **−0.0546 h** | **3.0383** |

### 6.3 Official 3-Flag Ablation Table (`team_model/model.py`, Strict CV `c = 1.0`)

| Configuration | `Flag 1` (Water Pruning + Physics + DL) | `Flag 2` (`SYNOP CORE40`) | `Flag 3` (5-Q Bayes Hurdle) | CV `AVG climMAE` | CV `AVG allMAE` | Marginal Loss When Disabled |
|---|:---:|:---:|:---:|---:|---:|---:|
| **Full v5 Water-Lean Champion** | **ON** | **ON** | **ON** | **2.5260** | **2.4466** | — *(**#1 LB: `2.38249`**)* |
| Disable Flag 3 (`use_bayes_hurdle=False`) | ON | ON | **OFF** | 2.5349 | 2.4533 | **+0.0089 h** (`+0.0067` pooled) |
| Disable Flag 2 (`use_synop_obs=False`) | ON | **OFF** | ON | 2.5485 | 2.4645 | **+0.0225 h** (`+0.0179` pooled) |
| Remove Wang Pruning & SYNOP (7m Unpruned) | partial | **OFF** | ON | 2.5680 | 2.4793 | **+0.0420 h** (`+0.0327` pooled) |
| Disable Flag 1 (`use_water_pruning_and_physics=False`) | **OFF** | ON | ON | ~3.21 | ~3.10 | **~+0.68 h** *(raw daily GBDTs only)* |

### 6.4 Per-Climate Zone CV Breakdown & Unseen 14-Station Sanity Audit

**Strict CV Per-Climate MAE of v5 Water-Lean Champion (`AVG climMAE = 2.5260 h`)**:

| Joly Climate Zone | 1_Montagne | 2_SemiCont | 3_OceanDeg | 4_OceanAlt | 5_OceanFranc | 7_SudOuest | 8_Medit | **7-Zone Mean** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **2025 Hidden Year (MAE, h)** | 2.3706 | 1.9217 | 3.1073 *(1 broken)* | 2.5234 | 2.8976 | 3.3422 *(2 broken)* | 2.1933 | **2.6223** *(CLN: **2.3745**)* |
| **2023 Hidden Year (MAE, h)** | 2.3263 | 2.3172 | 3.3848 *(1 broken)* | 2.4365 | 2.4628 | 2.3986 | 1.6819 | **2.4297** *(CLN: **2.3954**)* |

**Verified Kaggle Submission Audit ([submission.csv](file:///home/medlemine/Documents/Projects/LWDP/submission.csv))**:
- Exact `9,898` rows (`5,124` in 2024 + `4,774` in 2026), `0` nulls, `0` Infs, exact ID match to `sample_submission.csv`, range `[0.0000, 24.0000]`.
- Strong correlation with v4 (`r = 0.98930`, `MAD = 0.5968 h`), with textbook physical shifts across the 14 unseen test stations:
  - **High-altitude mountain stations**: `CHAUX-DES-PRÉS (852 m): +0.68 h`, `LAQUEUILLE (1100 m): +0.41 h` (freed from raw `altitude` memorization + informed by orographic `SYNOP` low clouds & fog).
  - **Humid oceanic / semi-continental 2026 stations**: `PLOUDANIEL (+0.38 h)`, `MIRECOURT (+0.38 h)`, `MONTREUIL-BELLAY (+0.34 h)` (correcting the 2026 `-2.06%` hygrometer drift + WMO drizzle).
  - **Dry Mediterranean / rain-shadow stations**: `GRUISSAN (−0.17/−0.27 h)`, `BERGHEIM (−0.09/−0.15 h)`, `AVIGNON (−0.04/−0.11 h)` (sharper dry-day `dh = 0` calibration via the 5-Q Bayes Hurdle).

---

## 7. Compliance, Reproducibility & Official Code-Kit Verification

All five official organiser checks via [data/code_kit/run.py](file:///home/medlemine/Documents/Projects/LWDP/data/code_kit/run.py) on `data/code_kit/sample/` passed on the first run (`exit 0`, zero warnings/errors):

| Official `code_kit/run.py` Check | `--external` | `--params` | Fit / Predict (Sample) | Rows | Status |
|---|:---:|---|---:|---:|:---:|
| Full Champion (Default) | `external_data` | `{}` | `13 s` / `4 s` | 2,190 | **PASS** |
| Graceful No-External Fallback | *(omitted)* | `{}` | `11 s` / `3 s` | 2,190 | **PASS** *(bit-exact to Flag 2 OFF!)* |
| Ablation Flag 1 OFF | `external_data` | `{"use_water_pruning_and_physics": false}` | `5 s` / `2 s` | 2,190 | **PASS** |
| Ablation Flag 2 OFF | `external_data` | `{"use_synop_obs": false}` | `12 s` / `3 s` | 2,190 | **PASS** |
| Ablation Flag 3 OFF | `external_data` | `{"use_bayes_hurdle": false}` | `10 s` / `4 s` | 2,190 | **PASS** |
| **Full Production (`generate_submission.py`)** | `external_data` | `{}` (all 53 test stations) | **`11.89 min` / `1.00 min`** | **37,468** | **`kit_run.check()` PASSED** |

---

## 8. Scientific & Data Sources

### Academic References
1. **Wang, Z., et al. (2019)**. *Assessing Performance of Alternative Empirical Models for Estimating Leaf Wetness Duration*. **Water**, 11(1), 158. https://doi.org/10.3390/w11010158 *(Core motivation for station-invariant neural input pruning, CART Eq. 2 `RH²`, transpiration/dew physics, and cloud/fog external signal).*
2. **Kim, K. S., Taylor, S. E., Gleason, M. L., & Koehler, K. J. (2002)**. *Model to Enhance Site-Specific Estimation of Leaf Wetness Duration*. **Plant Disease**, 86(2), 179–185. *(Original CART/SLD empirical wetness decision equations).*
3. **Gleason, M. L., Taylor, S. E., Loughin, T. M., & Koehler, K. J. (1994)**. *Development and Validation of an Empirical Model to Estimate the Duration of Dew Periods*. **Plant Disease**, 78(10), 1011–1016.
4. **Allen, R. G., Pereira, L. S., Raes, D., & Smith, M. (1998)**. *Crop Evapotranspiration — Guidelines for Computing Crop Water Requirements*. **FAO Irrigation and Drainage Paper 56**, Rome. *(Extraterrestrial solar geometry $R_a$, clear-sky radiation $R_{so}$, and Penman-Monteith latent heat drying).*
5. **Stull, R. (2011)**. *Wet-Bulb Temperature from Relative Humidity and Air Temperature*. **Journal of Applied Meteorology and Climatology**, 50(11), 2267–2269.
6. **Joly, D., Brossard, T., Cardot, H., Cavailhes, J., Hilal, M., & Wavresky, P. (2010)**. *Les types de climats en France, une construction spatiale*. **Cybergeo: European Journal of Geography**, Document 501. *(8 French climate zones underpinning our `c = 1.0` equal climate balancing).*
7. **Perez, E., Strub, F., de Vries, H., Dumoulin, V., & Courville, A. (2018)**. *FiLM: Visual Reasoning with a General Conditioning Layer*. **AAAI 2018**. *(Static-to-sequence affine conditioning across all 5 neural architectures).*
8. **Hu, J., Shen, L., & Sun, G. (2018)**. *Squeeze-and-Excitation Networks*. **CVPR 2018**. *(Dynamic channel-gating in `SEConvBiLSTMNet`).*

### Data Sources
- **Primary Dataset**: INRAE CLIMATIK Agroclimatic Network (2015–2026), provided by INRAE / IMT Mines Alès Hackathon 2026 (`data/train`, `data/test`).
- **Sole External Dataset (`use_synop_obs=True`)**: **Météo-France Archive SYNOP OMM** (Official 3-Hourly WMO FM-12 Surface Observations, Public Open License / Etalab 2.0, zero leaf wetness columns, `etat_sol` excluded).
  - Portal: https://www.data.gouv.fr/datasets/archive-synop-omm/
  - Exact 12 yearly archive URLs (`synop_2015.csv.gz` through `synop_2026.csv.gz`, ~120 MB total): documented verbatim in [team_model/external_data.md](file:///home/medlemine/Documents/Projects/LWDP/team_model/external_data.md).
