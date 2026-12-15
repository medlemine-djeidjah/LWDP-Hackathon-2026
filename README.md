# INRAE Leaf Wetness Duration Prediction (LWDP) — Hackathon 2026

Predicting daily leaf wetness duration (`dh` in `[0, 24]` hours) at **14 completely unseen mainland French weather stations** across **2 unseen test years (`2024` and `2026`, 9,898 predictions)** for the **IMT Mines Alès / INRAE AgroClim Hackathon 2026**, evaluated by **Mean Absolute Error (MAE, hours/day)** with equal climate-zone weighting across the 7 mainland French climates (Joly et al., 2010).

> **Highlights**:
> - **Best Kaggle Public LB**: **`2.51597` MAE** (`v1` pure-INRAE physics + multi-resolution hourly/daily GBDT & 48h GPU sequence ensemble — `-0.75 h` / `-22%` better than the official template baseline `3.3573` CV).
> - **Leakage-Free Spatial-Temporal CV**: 5 spatially grouped folds × 2 hidden years (`2025` trained strictly on `≤2023`, `2023` trained on `≠2023`), zero `station_id` or `lat/lon` leakage.
> - **Official `code_kit/run.py` Compliant**: Drop-in `team_model/` folder with `<= 3` boolean-flagged Original Contributions (`True` by default), graceful `external_dir=None` fallbacks, and `< 40 min` full end-to-end runtime (well within the 6-hour Tesla T4 GPU budget).

---

## 1. Datasets & Exact Links

Raw datasets are **not committed** to this repository (per hackathon rules and repository cleanliness). Place them locally as follows:

| Dataset | Role | Exact Public URL | Local Path |
|---|---|---|---|
| **INRAE AgroClim Hackathon Data** *(competition archive)* | Primary training (`39` stations, `2015–2023, 2025`) & test (`53` stations, `2024, 2026`, `dh`/`h` empty) + official `code_kit/` | Provided via IMT Mines Alès / Kaggle competition page (`hackathon-2-ia-2026.zip`) | `data/train/`, `data/test/`, `data/code_kit/`, `data/sample_submission.csv` |
| **Météo-France SIM2 / SAFRAN Daily Reanalysis** *(8×8 km mainland France, optional)* | Downward longwave IR (`DLI`), Soil Wetness Index (`SWI`), real vs. potential ET (`EVAP`/`ETP`), snowpack, specific humidity (`zero` leaf wetness columns) | Dataset page: https://www.data.gouv.fr/datasets/donnees-changement-climatique-sim-quotidienne <br> OVH S3 mirror: `https://meteofrance.s3.sbg.io.cloud.ovh.net/data/REF_CC/SIM/` | `external_data/sim2/` *(14 files, 1.6 GB)* |
| **Météo-France `BASE/HOR` Hourly Climatological Data** *(94 mainland departments, optional)* | Physics-guided cross-France pre-training on ~157 clean radiation stations (`>25 km` from all 14 test stations, strictly reading weather whitelist only — **never** `DHUMEC`, **never** `2024`/`2026`, **never** read in `predict()`) | Dataset page: https://www.data.gouv.fr/datasets/donnees-climatologiques-de-base-horaires <br> OVH S3 mirror: `https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/` | `external_data/meteofrance_hor/` *(188 files, 3.27 GB)* |

Full per-file URL manifest (all 14 SIM2 files + all 188 Météo-France department files) is documented in [`team_model/external_data.md`](team_model/external_data.md).

---

## 2. Repository Structure

```text
LWDP/
├── team_model/                     # Official hackathon submission kit (plug-and-play with code_kit/run.py)
│   ├── model.py                    # Main Model(**params) class (fit / predict, <=3 boolean flags)
│   ├── features.py                 # Hourly sensor cleaning, thermodynamics, hysteresis DPD, signed PM LE,
│   │                               #   1D canopy water-balance ODE, solar-phase features, regime QC (c=1.0)
│   ├── physics_ode.py              # INRAE-calibrated 14-parameter 3-quantile Physical Canopy ODE (with i5)
│   ├── nn_models.py                # PyTorch GPU sequence models (ConvBiGRUNet, DilatedTCNAttnNet, PhysWetnessUNet)
│   ├── external_loader.py          # Byte-prefix streaming Météo-France SIM2/SAFRAN loader
│   ├── meteofrance_pretrain.py     # Low-RAM 94-dept Météo-France streaming, ODE pre-training & transfer net
│   ├── external_data.md            # Complete URL & version manifest for organizers' automated re-download
│   └── requirements.txt            # Exact pinned Python dependencies
├── benchmark_models.py             # Phase 1: 13-model + ensemble Spatial-Temporal CV benchmark (pure INRAE)
├── benchmark_v2.py                 # Phase 2: Resumable SIM2 + spatially-regularized 48h/72h DL + L2 stack CV
├── benchmark_pretrain.py           # Phase 3: 94-dept Météo-France calibrated-ODE pre-training -> INRAE fine-tuning CV
├── generate_submission.py          # End-to-end full training (latest v3+), check(), and submission.csv generation
├── reproduce_v1.py                 # Standalone exact reproduction of v1 (2.51597 LB, pure INRAE, no external data)
├── download_external_data.py       # Downloads all 14 Météo-France SIM2/SAFRAN files into external_data/sim2/
├── download_mf94.py                # Parallel downloader for all 188 Météo-France BASE/HOR files (94 depts)
├── LWDP_Experiments.ipynb          # Companion experimentation & analysis notebook
└── PROGRESS_REPORT.md              # Full experimental log, CV/LB leaderboards, ablations & v4 roadmap
```

---

## 3. Environment Setup

Requires **Python 3.10–3.12** and an NVIDIA GPU (CUDA 12.x/13.x; tested on both Tesla T4 16 GB and RTX 4070 Laptop 8 GB).

```bash
# 1. Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install pinned dependencies
pip install --upgrade pip
pip install -r team_model/requirements.txt

# 3. Extract the official competition data archive into data/
unzip hackathon-2-ia-2026.zip -d data/

# 4. (Optional) Download external Météo-France datasets
python download_external_data.py   # SIM2/SAFRAN daily reanalysis (~1.6 GB)
python download_mf94.py            # BASE/HOR 94 mainland departments (~3.3 GB, ~65 s)
```

---

## 4. How to Verify, Benchmark & Train

### A. Official Hackathon Kit & Ablation Verification (`code_kit/run.py`)
Test the full pipeline and every boolean contribution flag on the official `sample/` dataset before full training:

```bash
# Full model with external data
python data/code_kit/run.py \
  --team team_model \
  --train data/code_kit/sample/train \
  --test data/code_kit/sample/test \
  --external external_data \
  --out /tmp/pred_full.csv

# Graceful fallback without external_dir
python data/code_kit/run.py \
  --team team_model \
  --train data/code_kit/sample/train \
  --test data/code_kit/sample/test \
  --out /tmp/pred_noext.csv

# Individual contribution ablations
python data/code_kit/run.py --team team_model --train data/code_kit/sample/train --test data/code_kit/sample/test --external external_data --params '{"use_physics_and_sequence": false}'
python data/code_kit/run.py --team team_model --train data/code_kit/sample/train --test data/code_kit/sample/test --external external_data --params '{"use_sim2_reanalysis": false}'
python data/code_kit/run.py --team team_model --train data/code_kit/sample/train --test data/code_kit/sample/test --external external_data --params '{"use_bayes_hurdle": false}'
```

### B. Run Spatial-Temporal Cross-Validation Benchmarks
All benchmarks evaluate on **5 spatially isolated folds × 2 hidden years (`2025` & `2023`)** across all 35 mainland training stations:

```bash
# Phase 1: Pure INRAE physics + multi-resolution GBDTs & 48h DL
python benchmark_models.py

# Phase 2: Resumable SIM2 + spatially-regularized 48h/72h DL + L2 stacking
python benchmark_v2.py

# Phase 3: 94-department Météo-France calibrated-physics pre-training -> INRAE transfer
python benchmark_pretrain.py

# Phase 4 (Latest v4): Strict c=1.0 + CalibratedI5ODE + 3-family TAP DL + Joint Bayes Hurdle
python benchmark_v4.py
```

### C. Reproduce **v1 Only** (`2.51597` Best Kaggle LB — Pure INRAE, Zero External Data!)
If you want to reproduce **just our best-scoring v1 submission (`2.51597` Public LB)** without downloading SIM2 or Météo-France `BASE/HOR`, run the dedicated standalone script:

```bash
# Requires ONLY data/ extracted from hackathon-2-ia-2026.zip (zero external downloads!)
python reproduce_v1.py
```

This runs the exact v1 configuration (`c = 1.0` equal climate balancing, Phase 1 41-channel hourly/daily physics, 45% GBDTs / 55% 48h `ConvBiGRU` + `DilatedTCNAttn` at 22 epochs, 50/50 Mean+WMed+Snap), validates via `code_kit/run.py::check()`, and writes `submission_v1.csv` (**~12–15 min** on RTX 4070 / **~18–22 min** on Tesla T4).

You can also run the current `team_model/` kit in pure-INRAE mode (no external data) via the official runner:

```bash
python data/code_kit/run.py \
  --team team_model \
  --train data/train \
  --test data/test \
  --params '{"use_sim2_reanalysis": false}' \
  --out predictions_pure_inrae.csv
```

### D. Train Latest Full Model (`generate_submission.py`) & Generate `submission.csv`
Trains the latest v4 `team_model/model.py::Model` on 100% of training data (`2015–2023, 2025`) with optional SIM2 reanalysis, predicts on all 53 test-folder stations, verifies via official `code_kit/run.py::check()`, and writes the verified 9,898-row submission to both `artifacts/submission_v4.csv` and `submission.csv`:

```bash
python generate_submission.py
```

*(Runtime: **~29.7 min** on RTX 4070 Laptop GPU / **~42–48 min** on Tesla T4 — ~8× inside the 6-hour budget.)*

---

## 5. Results Summary (CV & Kaggle Public LB)

| Version | Kaggle Public LB | CV 2025 `climMAE` | CV 2023 `climMAE` | CV AVG `climMAE` | Highlights |
|---|---:|---:|---:|---:|---|
| Template Baseline (`HGB`) | — | 3.4768 | 3.2379 | 3.3573 | Raw daily baseline |
| **v1 (Best Kaggle LB)** | **2.51597** | 2.7426 | 2.4806 | 2.6116 | Pure INRAE physics + regime QC (`c=1.0`) + 45% GBDTs / 55% 48h DL + L1 Mean/WMed+Snap |
| **v2** | **2.516** | 2.7177 | 2.4599 | 2.5888 | + SIM2 reanalysis + spatially-regularized 48h/72h DL (`c=1.0`) |
| **v3** | **2.52563** | 2.7021 | 2.4386 | 2.5703 | + 94-dept MF calibrated-ODE pre-training + `c=0.25` *(isolated `c=1.0` as critical for equal-climate LB!)* |
| **v4 (Latest — Ready!)** | *pending* | **2.6967** | **2.4550** | **2.5758** | **Strict `c=1.0`** + `alpha=0.45` per-(station,year) RH drift cal + `CalibratedI5ODE` + 42% GBDT / 58% 3-family TAP DL (`ConvBiGRU`, `SEConvBiLSTM`, `TCN_Attn` 48h/72h) + SIM2 + Joint `(GBDT+DL)` Bayes Hurdle (`P ≥ 0.50`) |

See [`PROGRESS_REPORT.md`](PROGRESS_REPORT.md) for complete per-model tables, error analysis, the **2023–2026 INRAE hygrometer drift discovery**, and empirical Météo-France sensor alignment (`0h` UTC / `0.483× FF` wind scaling).
