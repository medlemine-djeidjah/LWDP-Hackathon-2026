<div align="center">

# 🌿 Groupe 10 — Leaf Wetness Duration Prediction

### Dual-Era Physics-Informed 3-Paradigm Architecture
**Hackathon 2026 · IMT Mines Alès (3A 2IA) × INRAE AgroClim**

[![Team](https://img.shields.io/badge/Team-Groupe%2010-1b5e20?style=for-the-badge&logo=github)](.)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](./requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6.0-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](./nn_models.py)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.7.0-2E7D32?style=for-the-badge)](./pipeline.py)
[![15-Fold CV](https://img.shields.io/badge/15--Fold%20CV%20MAE-2.5248%20h-0277BD?style=for-the-badge)](#-4-ablation-study--validation)
[![Fit Budget](https://img.shields.io/badge/Fit%20Time-~6.3%20min%20(T4%20~12.5m)-6A1B9A?style=for-the-badge)](#-6-examiner-reproduction-guide)

*Predicting daily Leaf Wetness Duration (`dh` ∈ [0, 24] h) across unseen French agroclimatic stations and unseen years (2024 & 2026).*

[Overview](#-1-at-a-glance) · [Architecture](#-2-system-architecture) · [Contributions](#-3-three-original-contributions) · [Ablation](#-4-ablation-study--validation) · [Package](#-5-package-structure) · [Reproduce](#-6-examiner-reproduction-guide) · [Compliance](#-7-zero-leakage--compliance-checklist)

</div>

---

## ⚡ 1. At a Glance

> [!IMPORTANT]
> **Built for reproducibility & parsimony:** Strictly **3 complementary models** (`ConvBiGRU` + `DilatedTCNAttn` + `LightGBM ExtraTrees L1`), **1 lightweight public external archive** (Météo-France 3-hourly WMO SYNOP, ~110 MB, zero leaf wetness columns), **zero station/year leakage**, and **< 3.5% of the 6-hour container training budget**.

| Metric / Property | Specification |
|---|---|
| 🏷️ **Team** | **Groupe 10** — IMT Mines Alès (3A 2IA) |
| 🎯 **Target & Loss** | Daily Leaf Wetness Duration `dh` ∈ `[0, 24]` h · Exact **MAE (L1)** optimization |
| 🧩 **Ensemble (3 Paradigms)** | `0.45` **ConvBiGRU Dual-Era** + `0.30` **DilatedTCNAttn Dual-Era** + `0.25` **LightGBM ExtraTrees L1** |
| 🎯 **Post-Processing** | Exact **Bayes-Optimal L1 Boundary Snap** at `{0, 24}` h (`0.50` Neural TAP + `0.50` LGBM binary heads) |
| 🔬 **Validation Protocol** | Strict **15-Fold** (5 spatial blocks × 3 paired-year blocks) across all 6 modern years (`75,314` mainland days) |
| 📉 **15-Fold CV MAE** | **`2.5248 h`** unweighted (`A6`) · **`2.3742 h`** climate-balanced (`C6`) · **`2.3974 h`** high-altitude (`≥ 400 m`) |
| ⏱️ **Runtime & Hardware** | **~6.3 min** fit + **50 s** predict (RTX 4070) · **~12.5 min** fit (Tesla T4, auto FP16/BF16/CPU) · `< 2.4 GB` VRAM |

---

## 🏗️ 2. System Architecture

### End-to-End Physics-to-Ensemble Pipeline

<p align="center">
  <img src="./assets/arch_pipeline.png" alt="Groupe 10 End-to-End Physics-Informed 3-Paradigm Architecture" width="96%"/>
</p>

### Multi-Task Dual-Era Regime Transfer (`DualEraSeqNet`)

Exploratory audit of `data/train` across the 34 mainland stations active in both periods revealed a sharp, network-wide **spring-2018 measurement regime break**: even though humid hours (`u9`) slightly decreased, measured `dh / u9` jumped **+52.6%** on **33/34 stations** (from `0.63` in `2015–2017`, ramping across March–May `2018`, to `0.96` in `2019–2025`, while `r(dh, u9)` jumped from `0.49` to `0.70`). Instead of discarding 40% of historical weather diversity or forcing a single head to average two incompatible calibration regimes, `DualEraSeqNet` shares one physical encoder across all years and separates the final readout heads:

<p align="center">
  <img src="./assets/dual_era_transfer.png" alt="Multi-Task Dual-Era Sensor Regime Transfer Architecture" width="100%"/>
</p>

---

## 🧪 3. Three Original Contributions

Every original contribution (including our single external data source) is wired to an independent boolean constructor flag in [`Model.__init__`](./model.py), defaulting to `True` for direct examiner ablation via `--params`:

```python
Model(
    use_sensor_physics_and_coast: bool = True,  # Contribution 1
    use_dual_era_and_hygiene: bool = True,      # Contribution 2
    use_synop_obs: bool = True,                 # Contribution 3 (External Data)
)
```

| # | Boolean Flag | Core Scientific Mechanisms | Key Literature & Justification |
|---|---|---|---|
| **1** | `use_sensor_physics_and_coast` | 💧 **Hybrid Unsupervised RH Calibration**: per-`(station, year)` rainy-night + rainy-day empirical-Bayes drift correction ($\alpha=0.75$) + analytical Gaussian CDF shift of `u9`/`u8`/`u4`.<br/>❄️ **Dielectric Freeze/Thaw Physics**: captures the empirically observed ~60% drop in hourly wetness below $0\,^\circ\text{C}$ at $\text{RH}\ge 90\%$ (liquid $\varepsilon_r \approx 80$ vs ice $\varepsilon_r \approx 3.2$) via smooth freeze gates (`frz_i5`, `frz_t`), liquid-only `liq_u9`, frost-point depression over ice (`dpd_frost`), and exact `00–24h` rain (`d_rr_00_24`).<br/>🌊 **Coastal Sea-Salt Deliquescence**: $\exp(-d_{\text{coast}}/100\text{ km})$, onshore marine wind index, dry $\text{RH}>75\%$ exposure (`coast.py`, zero external files).<br/>✂️ **Station-Fingerprint Pruning**: strips `altitude`, `par_h`, and raw calendar harmonics from sequence inputs. | METER Group LWS / PHYTOS-31 Dielectric Physics; Burkhardt (2010) & Gustafsson & Franzén (2000) ($\text{DRH}_{\text{NaCl}}=75\%$); Alduchov & Eskridge (1996); Wang et al. (*Water*, 2019). |
| **2** | `use_dual_era_and_hygiene` | 🔀 **Multi-Task Dual-Era Regime Transfer**: shared 48h encoder + dedicated historical (`2015–2017`) vs modern (`2019+`) heads (`1.0 / 0.75 / 0.50` era weights, `0.5/0.5` soft blend in `2018`); strictly modern head evaluated at test time.<br/>🧹 **Training-Only Rolling Sensor Hygiene**: drops flatlined runs, dead/attenuated 30-day rolling windows (preserving healthy months), 45-day rainy-zero anomalies on `00–24h` rain, applies smooth `dh / wb` annual gain weights, and uses uniform mainland weighting (`clim_power=0.0`).<br/>🎯 **Bayes-Optimal L1 Boundary Snap**: blends `0.50` DL TAP + `0.50` LGBM binary classifiers to snap at the exact L1 median threshold $P \ge 0.50$. | Exact decision-theoretic property of conditional L1 median for zero- and 24-inflated target distributions; empirical spring-2018 regime shift across 33/34 mainland INRAE stations. |
| **3** | `use_synop_obs` | ☁️ **Météo-France 3-Hourly WMO SYNOP**: brings low-cloud cover (`nbas`, `hbas`), horizontal visibility/fog (`vv`), WMO present-weather drizzle/fog (`ww`), and pressure tendency (`pmer`, `tend24`) unavailable on INRAE stations.<br/>🔒 **Leakage-Free `CORE40` & IDW**: continuous mainland WMO station set learned strictly in `fit()`; softened NaN-masked IDW ($k=6$, $w \propto (d+15)^{-1.8}$) produces 6 hourly channels & station-year-demeaned daily differentials with full graceful fallback. | Official Météo-France Open Data (`archive-synop-omm`), zero leaf wetness measurements, `etat_sol` excluded. |

<details>
<summary>📐 <strong>Expand Physical Equations & Feature Summary</strong></summary>

- **Signed Penman–Monteith Latent Heat Flux** (Sentelhas et al., 2006/2008): models both daytime evaporative drying ($R_n > 0$) and nocturnal radiative dew condensation ($R_n < 0$) via clear-sky/radiative-cooling cloud modulation.
- **Three Fixed-Parameter 1D Canopy Water-Balance ODEs** (`wb_std`, `wb_sens`, `wb_cons`) + **Separated Dew/Rain Films** (`wb_dew`, `wb_rain`) + **Stateful Onset/Cessation Hysteresis** (`hyst_grs`, `hyst_air`, `hyst_rh`), reset cleanly across contiguous time gaps.
- **PHYTOS-31 Freeze Gate**: $\text{frz}_{i5} = \sigma(-i_5 / 0.8\,^\circ\text{C})$, liquid-only high-RH counter $\text{liq}_{u9} = u_9 \cdot (1 - \text{frz}_{i5})$, and Buck / Alduchov–Eskridge ice frost-point depression $\text{dpd}_{\text{frost}}$.
- **Coastal Deliquescence Proxy**: $m_{\text{coast}} = \exp(-d_{\text{coast}} / 100\text{ km})$, $\text{salt\_rh} = \frac{\max(\text{RH} - 75, 0)}{25} \cdot m_{\text{coast}}$.
- **Daily Tabular Feature Space (`472` features)**: raw daily variables, diurnal sub-period summaries (pre-dawn / morning / afternoon / evening), astronomical solar-elevation phase buckets, causal multi-day lags (`lag1`, `lag2`, 3d/7d/14d water balance), dielectric freeze & coast descriptors, and SYNOP atmospheric differentials.

</details>

---

## 📊 4. Ablation Study & Validation

Evaluated on a strict **15-fold** simultaneously out-of-station (5 spatially clustered blocks) and out-of-year (3 paired-year blocks) cross-validation spanning **all 6 modern-regime years (2019–2023 & 2025; `75,314` mainland station-days)**:

<p align="center">
  <img src="./assets/ablation_chart.png" alt="15-Fold 6-Year Leave-One-Out Ablation Results" width="90%"/>
</p>

| Configuration | Flag Setting | Unweighted 6-Yr MAE (`A6`) | Climate-Balanced (`C6`) | High-Alt (`≥ 400 m`) | Impact ($\Delta$ `A6`) |
|---|---|---:|---:|---:|---:|
| 🏆 **Full Groupe 10 Architecture** | **All `True` (default)** | **`2.5248 h`** | **`2.3742 h`** | **`2.3974 h`** | *Baseline* |
| ❌ Disable Contribution 1 (Physics & Coast) | `use_sensor_physics_and_coast=False` | `2.5822 h` | `2.4291 h` | `2.4550 h` | **`+0.0573 h`** |
| ❌ Disable Contribution 2 (Dual-Era, Hygiene & Snap) | `use_dual_era_and_hygiene=False` | `2.5574 h` | `2.4123 h` | `2.4462 h` | **`+0.0326 h`** |
| ❌ Disable Contribution 3 (WMO SYNOP Obs) | `use_synop_obs=False` | `2.5472 h` | `2.3949 h` | `2.4284 h` | **`+0.0223 h`** |

> [!TIP]
> Every single contribution improves all three metrics simultaneously (`A6`, `C6`, and `High-Altitude MAE ≥ 400 m`), and disabling the Bayes L1 boundary snap alone adds `+0.0055 h` (`2.5304 h` vs `2.5248 h`) across `6/6` evaluation years.

---

## 📦 5. Package Structure

```text
groupe_10/
├── 🧠 model.py           # Concise Code-Kit entry point: class Model (fit, predict, 3 boolean flags)
├── ⚙️ pipeline.py        # Feature registries (Wang et al. pruning), LGBM/NN builders & Bayes L1 snap
├── 🔬 features.py        # Leakage-free RH drift calibration, Penman-Monteith/ODEs, freeze/coast & hygiene
├── 🔁 nn_models.py       # DualEraSeqNet (ConvBiGRU & DilatedTCNAttn), FiLM, TAPHead, SWA & AMP loop
├── ☁️ synop_loader.py    # Strictly isolated Météo-France 3h WMO SYNOP CORE40 loader & IDW interpolator
├── 🌊 coast.py           # Self-contained WGS84 French coastline polyline distance & azimuth calculator
├── 📌 requirements.txt   # Exact pinned Python package versions
├── 🌍 external_data.md   # Exact URLs, download date (2026-12-16) & relative paths for external_dir
├── 📘 README.md          # Full documentation with rendered visual diagrams & reproduction guide
└── 🖼️ assets/            # Rendered high-resolution architecture, Dual-Era, and ablation diagrams
    ├── arch_pipeline.png
    ├── dual_era_transfer.png
    └── ablation_chart.png
```

---

## 🚀 6. Examiner Reproduction Guide

### 1️⃣ Environment Setup

Tested on Linux x86_64 with **Python 3.10+** (NVIDIA CUDA GPU recommended; runs seamlessly on Tesla T4, Ampere/Ada GPUs, and CPU):

```bash
python3 -m venv env
env/bin/pip install --upgrade pip
env/bin/pip install -r groupe_10/requirements.txt
```

### 2️⃣ External Data (`external_dir/synop/`)

Download the 12 official raw Météo-France SYNOP archives (~110 MB total, ~15 s, no API key required — full manifest in [`external_data.md`](./external_data.md)):

```bash
mkdir -p external_data/synop
for y in $(seq 2015 2026); do
  curl -fLsS "https://meteofrance.s3.sbg.io.cloud.ovh.net/data/OBS/SYNOP/synop_${y}.csv.gz" \
       -o "external_data/synop/synop_${y}.csv.gz"
done
```

### 3️⃣ Fast Code-Kit Sanity Checks (`sample/`, ~8 s each)

```bash
# Full model with external data
env/bin/python data/code_kit/run.py \
  --team groupe_10 --train data/code_kit/sample/train --test data/code_kit/sample/test \
  --external external_data --out sample_full.csv

# Full model without external data (verifies graceful fallback)
env/bin/python data/code_kit/run.py \
  --team groupe_10 --train data/code_kit/sample/train --test data/code_kit/sample/test \
  --out sample_no_ext.csv

# Individual boolean ablations
env/bin/python data/code_kit/run.py --team groupe_10 --train data/code_kit/sample/train --test data/code_kit/sample/test --external external_data --params '{"use_sensor_physics_and_coast": false}'
env/bin/python data/code_kit/run.py --team groupe_10 --train data/code_kit/sample/train --test data/code_kit/sample/test --external external_data --params '{"use_dual_era_and_hygiene": false}'
env/bin/python data/code_kit/run.py --team groupe_10 --train data/code_kit/sample/train --test data/code_kit/sample/test --external external_data --params '{"use_synop_obs": false}'
```

### 4️⃣ Full Training & Official Ablations (~6–13 min per run)

```bash
# 🏆 Full Groupe 10 Model
env/bin/python data/code_kit/run.py \
  --team groupe_10 --train data/train --test data/test \
  --external external_data --out predictions_full.csv

# 🧪 Official Leave-One-Out Ablations
env/bin/python data/code_kit/run.py --team groupe_10 --train data/train --test data/test --external external_data --params '{"use_sensor_physics_and_coast": false}' --out predictions_no_c1.csv
env/bin/python data/code_kit/run.py --team groupe_10 --train data/train --test data/test --external external_data --params '{"use_dual_era_and_hygiene": false}'     --out predictions_no_c2.csv
env/bin/python data/code_kit/run.py --team groupe_10 --train data/train --test data/test --external external_data --params '{"use_synop_obs": false}'                --out predictions_no_c3.csv
```

### 5️⃣ Extract the 9,898-Row Kaggle `submission.csv`

```bash
env/bin/python -c '
import pandas as pd
tmpl = pd.read_csv("data/sample_submission.csv")
pred = pd.read_csv("predictions_full.csv", dtype={"station_id": str})
pred["id"] = pred["station_id"].astype(str) + "_" + pred["date"].astype(str)
sub = tmpl[["id"]].merge(pred[["id", "dh"]], on="id", how="left")
assert len(sub) == len(tmpl) and sub["dh"].notna().all()
sub["dh"] = sub["dh"].round(4)
sub.to_csv("submission.csv", index=False)
print(f"Wrote submission.csv: {len(sub)} rows | mean dh = {sub[\"dh\"].mean():.4f} h")
'
```

---

## 🛡️ 7. Zero-Leakage & Compliance Checklist

- [x] **No test stations or test years in `fit()`**: `fit()` reads strictly `train_dir` and only the matching training calendar years of `external_dir/synop/`.
- [x] **Per-`(station, year)` isolated preprocessing**: hygrometer self-calibration, hourly gap interpolation, ODEs, and rolling features never cross year or station boundaries.
- [x] **No leaf wetness in external data**: WMO FM-12 SYNOP contains zero leaf wetness columns (`etat_sol` is also excluded via an explicit `usecols` whitelist).
- [x] **Graceful missing-data fallback**: verified with `external_dir=None` and with 50% of test-year SYNOP dates removed.
- [x] **Strict budget compliance**: ~6.3 min on RTX 4070 / ~12.5 min on Tesla T4 (under 3.5% of the 6-hour budget).
- [x] **Clean hand-in archive**: no raw data files, no cached binaries, exact pinned `requirements.txt`, and `True`-by-default boolean flags for all 3 contributions.

---

## 📚 8. Scientific References

1. **Sentelhas, P. C., Gillespie, T. J., et al. (2006, 2008).** *Operational Penman–Monteith energy balance and empirical RH models for leaf wetness duration.* Agricultural and Forest Meteorology.
2. **Wang, H., Sanchez-Molina, J. A., Li, M., & Berenguel, M. (2019).** *Leaf Wetness Duration Modeling using machine learning and station-invariant meteorological inputs.* Water, 11(1), 158.
3. **METER Group.** *PHYTOS-31 Dielectric Leaf Wetness Sensor Manual* ($\varepsilon_r \approx 80$ liquid water vs $\varepsilon_r \approx 3.2$ ice).
4. **Burkhardt, J. (2010); Gustafsson, M. E. R., & Franzén, L. G. (2000).** *Hygroscopic deliquescence of sea-salt aerosols ($\text{DRH}_{\text{NaCl}} \approx 75\%$) on leaf surfaces and inland marine aerosol decay.* New Phytologist / Atmospheric Environment.
5. **Kim, K. S., Taylor, S. E., & Gleason, M. L. (2002); Gleason, M. L., et al. (1994).** *Empirical CART discriminant models for dew and rain wetness.* Plant Disease.
6. **Alduchov, O. A., & Eskridge, R. E. (1996); Stull, R. (2011).** *Magnus saturation vapor pressure over water/ice and wet-bulb temperature equations.* Journal of Applied Meteorology and Climatology.
7. **Joly, D., Brossard, T., Cardot, H., Cavailhes, J., Hilal, M., & Wavresky, P. (2010).** *Les types de climats en France, une construction spatiale.* Cybergeo: European Journal of Geography.
