"""Comprehensive Spatial-Temporal CV Benchmark of 13+ Models on Hidden Years 2025 & 2023.

Evaluation Protocol (Zero Spatial & Zero Temporal Leakage):
- 5 spatial folds across the 35 mainland training stations (co-located stations grouped).
- Primary Hidden Year: 2025 (each fold trains ONLY on fold != f AND year <= 2023,
  predicting unseen stations in 2025 -> mirrors Kaggle 2026 future extrapolation).
- Secondary Hidden Year: 2023 (each fold trains ONLY on fold != f AND year != 2023,
  predicting unseen stations in 2023 -> mirrors Kaggle 2024 interpolated test year).
- Primary Metric: Climate-Balanced MAE (mean MAE across the 7 French climate zones,
  exact mirror of Kaggle's equal-weight-per-climate-zone Public & Private LB).
- Secondary Metric: Overall Mainland MAE across all unseen station-days.
- Zero validation peeking: fixed schedules / cosine annealing + tail averaging.

Outputs saved to `artifacts/`:
- `oof_2025.parquet`, `oof_2023.parquet`
- `benchmark_results.csv`, `benchmark_results.json`
"""
import gc
import json
import os
import sys
import time
import warnings
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from catboost import CatBoostRegressor
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "team_model"))

import features as F
import nn_models as NN

DATA_TRAIN = os.path.join(ROOT, "data", "train")
ART_DIR = os.path.join(ROOT, "artifacts")
os.makedirs(ART_DIR, exist_ok=True)

VAL_YEARS = [2025, 2023]
TEMPLATE_DAILY_INPUTS = ["tm", "tn", "tx", "um", "un", "ux", "u8", "u9", "rr", "rg", "v", "vx"]

# Compact static features fused into 48h sequence NNs and hourly GBDTs
STATIC_CONTEXT_COLS = [
    "altitude", "daylength", "nightlength", "doy_sin", "doy_cos", "doy_sin2", "doy_cos2",
    "i1n", "i1x", "i5n", "i5x", "s1n", "s1x", "s5m", "etpp",
    "d_kt_clear", "d_par_rg_ratio", "d_i1n_minus_tn", "d_dpd_i1n", "d_tm_minus_s1",
    "d_rr_etpp_diff", "d_v_north_frac", "d_v_sw_frac", "d_gust_ratio",
    "u4", "u8", "u9", "um", "un", "ux", "rr", "rg", "v", "vx",
    "h_wb_std_sum", "h_wb_sens_sum", "h_wb_cons_sum", "h_hrs_dew_or_rain",
    "h_morn_burnoff_hr", "h_wb_dryout_hr", "h_eve_onset_hr",
    "lag1_rr", "lag1_u9", "lag1_um", "lag1_etpp", "lag1_eod_wb", "lag1_eod_dpdg",
    "roll3_rr_sum", "roll7_rr_sum", "roll14_rr_sum", "roll7_water_bal", "roll14_water_bal",
    "tm_anom_7d", "um_anom_7d", "carryover_wet",
    "is_modern_era", "is_trans_era",
]

HOURLY_MERGE_DAILY_COLS = [
    "i1n", "i1x", "s1n", "s1x", "s5m", "etpp",
    "d_kt_clear", "d_i1n_minus_tn", "d_dpd_i1n", "d_tm_minus_s1",
    "d_v_north_frac", "d_v_sw_frac",
    "lag1_rr", "lag1_eod_wb", "roll7_rr_sum", "roll7_water_bal",
    "is_modern_era", "is_trans_era",
]


def eval_oof(df_meta: pd.DataFrame, preds: np.ndarray) -> Tuple[float, float, Dict[str, float]]:
    ae = np.abs(df_meta["dh"].values - np.clip(preds, 0.0, 24.0))
    overall = float(ae.mean())
    tmp = pd.DataFrame({"climate": df_meta["climate"].values, "ae": ae})
    by_clim = tmp.groupby("climate")["ae"].mean().to_dict()
    clim_bal = float(np.mean(list(by_clim.values())))
    return clim_bal, overall, {k: round(float(v), 4) for k, v in sorted(by_clim.items())}


def get_split_masks(dy: pd.DataFrame, val_year: int, fold: int) -> Tuple[np.ndarray, np.ndarray]:
    """Strict spatial-temporal split:
    - For val_year == 2025: train strictly on year <= 2023 & fold != fold (future extrapolation!)
    - For val_year == 2023: train strictly on year != 2023 & fold != fold (interpolated year!)
    """
    if val_year == 2025:
        tr_base = (dy["fold"].values != fold) & (dy["year"].values <= 2023)
    else:
        tr_base = (dy["fold"].values != fold) & (dy["year"].values != val_year)
    va_mask = (dy["fold"].values == fold) & (dy["year"].values == val_year) & (~dy["is_overseas"].values) & dy["dh"].notna().values
    return tr_base, va_mask


def optimize_l1_weights(pred_matrix: np.ndarray, y_true: np.ndarray, sample_w: np.ndarray) -> np.ndarray:
    """Simplex-constrained L1-optimal convex combination weights via Nelder-Mead / SLSQP."""
    m = pred_matrix.shape[1]
    w_norm = sample_w / (sample_w.sum() + 1e-12)

    def loss_fn(raw_w: np.ndarray) -> float:
        w = np.maximum(raw_w, 0.0)
        s = w.sum()
        if s <= 1e-12:
            return 1e9
        w = w / s
        p = pred_matrix @ w
        return float(np.sum(w_norm * np.abs(y_true - p)))

    best_w = np.ones(m) / m
    best_l = loss_fn(best_w)
    # Multi-start: uniform + each single model + top-3 equal
    starts = [np.ones(m) / m]
    indiv = [float(np.sum(w_norm * np.abs(y_true - pred_matrix[:, i]))) for i in range(m)]
    top_idx = np.argsort(indiv)[:min(4, m)]
    top_w = np.zeros(m)
    top_w[top_idx] = 1.0 / len(top_idx)
    starts.append(top_w)
    for i in top_idx[:2]:
        e = np.full(m, 0.02)
        e[i] = 1.0
        starts.append(e / e.sum())

    bounds = [(0.0, 1.0)] * m
    cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    for w0 in starts:
        res = minimize(loss_fn, w0, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 400, "ftol": 1e-7})
        if res.fun < best_l:
            best_l = res.fun
            best_w = np.maximum(res.x, 0.0)
            best_w /= best_w.sum()
    return best_w


def nested_cv_blend(
    oof_df: pd.DataFrame,
    model_cols: List[str],
    snap_zero: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Nested 5-fold spatial CV for blend weights -> ZERO overfitting of ensemble weights!"""
    preds = np.zeros(len(oof_df), dtype=np.float32)
    fold_weights = []
    # Climate-balanced sample weights for optimizing blend weights
    c_counts = oof_df.groupby("climate")["station_id"].transform("count").values.astype(np.float64)
    row_w = 1.0 / np.maximum(c_counts, 1.0)

    P = oof_df[model_cols].values.astype(np.float64)
    y = oof_df["dh"].values.astype(np.float64)
    folds = oof_df["fold"].values

    for f in range(5):
        tr_m = folds != f
        va_m = folds == f
        w = optimize_l1_weights(P[tr_m], y[tr_m], row_w[tr_m])
        fold_weights.append(w)
        p_va = np.clip(P[va_m] @ w, 0.0, 24.0)
        if snap_zero:
            # Tune tiny zero-snapping threshold strictly on tr_m
            p_tr = P[tr_m] @ w
            best_tau, best_l = 0.0, float(np.sum(row_w[tr_m] * np.abs(y[tr_m] - p_tr)))
            for tau in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40]:
                pt = np.where(p_tr < tau, 0.0, p_tr)
                l = float(np.sum(row_w[tr_m] * np.abs(y[tr_m] - pt)))
                if l < best_l:
                    best_l, best_tau = l, tau
            p_va = np.where(p_va < best_tau, 0.0, p_va)
        preds[va_m] = p_va.astype(np.float32)
    return preds, np.mean(fold_weights, axis=0)


def main():
    t_global = time.time()
    print("=" * 95)
    print("INRAE LEAF WETNESS DURATION HACKATHON 2026 — SPATIAL-TEMPORAL MODEL BUCKET BENCHMARK")
    print(f"GPU available: {torch.cuda.is_available()} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print("=" * 95)

    # 1. Load full physics dataset (daily + hourly + 48h sequences)
    t0 = time.time()
    print("\n[1/3] Loading & engineering FULL PHYSICS dataset (daily + hourly + 48h sequences)...")
    ds_phys = F.load_dataset(DATA_TRAIN, use_physics=True, return_hourly=True, return_sequences=True)
    dy_phys = ds_phys["daily"]
    hr_phys = ds_phys["hourly"]
    seq_x = ds_phys["seq_x"]
    seq_yh = ds_phys["seq_y_h"]
    seq_channels = ds_phys["seq_channels"]
    dy_phys["dh"] = dy_phys["dh"].clip(0.0, 24.0)
    print(f"      Done in {time.time() - t0:.1f}s | daily={dy_phys.shape} | hourly={hr_phys.shape} | seq={seq_x.shape}")

    # Load no-physics dataset for explicit Contribution 1 ablation
    t0 = time.time()
    print("[2/3] Loading NO-PHYSICS dataset (for ablation comparison)...")
    ds_nophys = F.load_dataset(DATA_TRAIN, use_physics=False, return_hourly=False, return_sequences=False)
    dy_nophys = ds_nophys["daily"]
    dy_nophys["dh"] = dy_nophys["dh"].clip(0.0, 24.0)
    # Also attach lat/lon for raw template baseline comparison
    st_df = F._read_stations(DATA_TRAIN)[["station_id", "longitude", "latitude"]]
    dy_nophys = dy_nophys.merge(st_df, on="station_id", how="left")
    dy_phys_latlon = dy_phys.merge(st_df, on="station_id", how="left")
    print(f"      Done in {time.time() - t0:.1f}s | daily_nophys={dy_nophys.shape}")

    # Prepare validation OOF containers for 2025 and 2023 (aligned row indices of dy_phys!)
    val_indices: Dict[int, np.ndarray] = {}
    oof_tables: Dict[int, pd.DataFrame] = {}
    for vy in VAL_YEARS:
        vm = (dy_phys["year"].values == vy) & (~dy_phys["is_overseas"].values) & dy_phys["dh"].notna().values
        val_indices[vy] = np.flatnonzero(vm)
        oof_tables[vy] = dy_phys.iloc[val_indices[vy]][["station_id", "date_j", "year", "climate", "fold", "dh"]].reset_index(drop=True)
        print(f"      Hidden Year {vy} validation set: {len(oof_tables[vy])} station-days across {oof_tables[vy]['station_id'].nunique()} unseen mainland stations")

    # Feature sets
    phys_feats_no_era = F.get_daily_feature_columns(dy_phys, include_era=False)
    phys_feats_era = F.get_daily_feature_columns(dy_phys, include_era=True)
    nophys_feats_era = F.get_daily_feature_columns(dy_nophys, include_era=True)
    raw_daily_feats = [c for c in F.DAILY_RAW_NUMERIC if c in dy_nophys.columns] + ["altitude", "longitude", "latitude", "doy_sin", "doy_cos"]
    template_feats = TEMPLATE_DAILY_INPUTS + ["altitude", "longitude", "latitude", "doy_sin", "doy_cos"]
    static_cols = [c for c in STATIC_CONTEXT_COLS if c in dy_phys.columns or c in ("is_modern_era", "is_trans_era")]

    # Pre-merge compact daily context onto hourly table for hourly GBDTs
    print("[3/3] Preparing hourly GBDT table with daily/regime context...")
    dy_for_hr = F.add_era_columns(dy_phys, is_predict=False)
    hr_daily_cols = ["station_id", "date_j", "year", "fold", "is_overseas"] + [c for c in HOURLY_MERGE_DAILY_COLS if c in dy_for_hr.columns]
    hr_full = hr_phys.merge(dy_for_hr[hr_daily_cols], on=["station_id", "date_j"], how="left")
    hr_feat_cols = [c for c in seq_channels if c in hr_full.columns] + [c for c in HOURLY_MERGE_DAILY_COLS if c in hr_full.columns]
    hr_feat_cols = list(dict.fromkeys(hr_feat_cols))
    # Map (station_id, date_j) -> daily row index for fast weight/keep lookup
    dy_key = pd.MultiIndex.from_arrays([dy_phys["station_id"].values, dy_phys["date_j"].values])
    hr_key = pd.MultiIndex.from_arrays([hr_full["station_id"].values, hr_full["date_j"].values])
    hr_to_dy_idx = dy_key.get_indexer(hr_key)
    print(f"      Hourly GBDT features: {len(hr_feat_cols)} | Daily full physics features: {len(phys_feats_era)}")

    results: List[dict] = []

    def record_model(name: str, preds_by_yr: Dict[int, np.ndarray], elapsed: float, notes: str = ""):
        row = {"model": name, "time_s": round(elapsed, 1), "notes": notes}
        clims = []
        for vy in VAL_YEARS:
            p = np.clip(preds_by_yr[vy], 0.0, 24.0)
            oof_tables[vy][name] = p.astype(np.float32)
            cm, om, by_c = eval_oof(oof_tables[vy], p)
            row[f"climMAE_{vy}"] = round(cm, 4)
            row[f"allMAE_{vy}"] = round(om, 4)
            row[f"byClim_{vy}"] = by_c
            clims.append(cm)
        row["avg_climMAE"] = round(float(np.mean(clims)), 4)
        results.append(row)
        print(
            f"  >> {name:28s} | 2025 climMAE={row['climMAE_2025']:.4f} (all={row['allMAE_2025']:.4f}) "
            f"| 2023 climMAE={row['climMAE_2023']:.4f} (all={row['allMAE_2023']:.4f}) "
            f"| AVG={row['avg_climMAE']:.4f} | {elapsed:5.1f}s",
            flush=True,
        )

    print("\n" + "-" * 95)
    print("RUNNING 13-MODEL BUCKET ON 5-FOLD SPATIAL-TEMPORAL CV (HIDDEN YEARS 2025 & 2023)")
    print("-" * 95, flush=True)

    # Helper to run tabular models cleanly
    def run_tabular_cv(
        name: str,
        df_src: pd.DataFrame,
        feat_cols: List[str],
        fit_predict_fn,
        use_regime: bool = True,
        use_era: bool = True,
        notes: str = "",
    ):
        t0 = time.time()
        preds_by_yr = {}
        for vy in VAL_YEARS:
            full_pred = np.zeros(len(df_src), dtype=np.float32)
            for f in range(5):
                tr_base, va_mask = get_split_masks(df_src, vy, f)
                df_tr_cand = df_src.loc[tr_base]
                keep_rel, w_tr = F.compute_regime_weights_and_mask(df_tr_cand, use_regime_cleaning=use_regime)
                tr_df = df_tr_cand.loc[keep_rel]
                va_df = df_src.loc[va_mask]
                if use_era:
                    tr_df = F.add_era_columns(tr_df, is_predict=False)
                    va_df = F.add_era_columns(va_df, is_predict=True)
                p = fit_predict_fn(tr_df[feat_cols], tr_df["dh"].values, w_tr, va_df[feat_cols], f)
                full_pred[va_mask] = np.clip(p, 0.0, 24.0)
            preds_by_yr[vy] = full_pred[val_indices[vy]]
        record_model(name, preds_by_yr, time.time() - t0, notes)

    # 1. Template HGB Raw (Exact Kaggle Template Baseline)
    run_tabular_cv(
        "01_Template_HGB_Raw",
        dy_nophys,
        template_feats,
        lambda Xtr, ytr, wtr, Xva, f: HistGradientBoostingRegressor(
            loss="absolute_error", random_state=42 + f
        ).fit(Xtr, ytr).predict(Xva),
        use_regime=False,
        use_era=False,
        notes="Kaggle template baseline (12 daily inputs + calendar, raw data)",
    )

    # 2. Daily LGBM Raw (Strategy Guide Step 3 Fast Baseline)
    run_tabular_cv(
        "02_LGBM_Daily_Raw",
        dy_nophys,
        raw_daily_feats,
        lambda Xtr, ytr, wtr, Xva, f: lgb.LGBMRegressor(
            objective="mae", n_estimators=600, learning_rate=0.04, num_leaves=31,
            colsample_bytree=0.8, subsample=0.8, subsample_freq=1, min_child_samples=40,
            random_state=42 + f, n_jobs=8, verbose=-1
        ).fit(Xtr, ytr).predict(Xva),
        use_regime=False,
        use_era=False,
        notes="Strategy Guide daily L1 LightGBM (raw all years + overseas)",
    )

    # 3. LGBM Basic Hourly + Regime Cleaning, NO Physics (Ablation: use_physics=False)
    run_tabular_cv(
        "03_LGBM_NoPhysics",
        dy_nophys,
        nophys_feats_era,
        lambda Xtr, ytr, wtr, Xva, f: lgb.LGBMRegressor(
            objective="mae", n_estimators=900, learning_rate=0.03, num_leaves=63,
            colsample_bytree=0.7, subsample=0.8, subsample_freq=1, min_child_samples=50,
            reg_alpha=1.0, reg_lambda=2.0, random_state=42 + f, n_jobs=8, verbose=-1
        ).fit(Xtr, ytr, sample_weight=wtr).predict(Xva),
        use_regime=True,
        use_era=True,
        notes="Ablation: use_physics_features=False (cleaned daily+hourly+regime)",
    )

    # 4. LGBM Full Physics, NO Regime Cleaning (Ablation: use_regime_cleaning=False)
    run_tabular_cv(
        "04_LGBM_NoRegime",
        dy_phys_latlon,
        phys_feats_no_era + ["latitude", "longitude"],
        lambda Xtr, ytr, wtr, Xva, f: lgb.LGBMRegressor(
            objective="mae", n_estimators=900, learning_rate=0.03, num_leaves=63,
            colsample_bytree=0.65, subsample=0.8, subsample_freq=1, min_child_samples=50,
            reg_alpha=1.0, reg_lambda=2.0, random_state=42 + f, n_jobs=8, verbose=-1
        ).fit(Xtr, ytr).predict(Xva),
        use_regime=False,
        use_era=False,
        notes="Ablation: use_regime_cleaning=False (full physics, raw years+overseas+latlon)",
    )

    # 5. LGBM Full Physics + Regime Cleaning (Tuned L1 LightGBM)
    run_tabular_cv(
        "05_LGBM_FullPhys",
        dy_phys,
        phys_feats_era,
        lambda Xtr, ytr, wtr, Xva, f: lgb.LGBMRegressor(
            objective="mae", n_estimators=1100, learning_rate=0.025, num_leaves=63,
            colsample_bytree=0.60, subsample=0.8, subsample_freq=1, min_child_samples=50,
            reg_alpha=1.5, reg_lambda=3.0, random_state=42 + f, n_jobs=8, verbose=-1
        ).fit(Xtr, ytr, sample_weight=wtr).predict(Xva),
        use_regime=True,
        use_era=True,
        notes="Tuned L1 LightGBM + full physics + 1D canopy ODE + regime cleaning",
    )

    # 6. LGBM Extra-Trees (Randomized thresholds -> lower spatial variance on unseen stations)
    run_tabular_cv(
        "06_LGBM_ExtraTrees",
        dy_phys,
        phys_feats_era,
        lambda Xtr, ytr, wtr, Xva, f: lgb.LGBMRegressor(
            objective="mae", extra_trees=True, n_estimators=1300, learning_rate=0.025, num_leaves=95,
            colsample_bytree=0.60, subsample=0.8, subsample_freq=1, min_child_samples=40,
            reg_alpha=1.0, reg_lambda=3.0, random_state=142 + f, n_jobs=8, verbose=-1
        ).fit(Xtr, ytr, sample_weight=wtr).predict(Xva),
        use_regime=True,
        use_era=True,
        notes="LightGBM Extra-Trees (randomized split thresholds, L1)",
    )

    # 7. CatBoost Full Physics (Symmetric Oblivious Trees, MAE)
    run_tabular_cv(
        "07_CatBoost_FullPhys",
        dy_phys,
        phys_feats_era,
        lambda Xtr, ytr, wtr, Xva, f: CatBoostRegressor(
            loss_function="MAE", iterations=2200, learning_rate=0.035, depth=7,
            l2_leaf_reg=6.0, random_strength=1.5, subsample=0.8, rsm=0.65,
            random_seed=42 + f, thread_count=12, verbose=0
        ).fit(Xtr, ytr, sample_weight=wtr).predict(Xva),
        use_regime=True,
        use_era=True,
        notes="CatBoost symmetric oblivious trees (depth=7, MAE)",
    )

    # 8. XGBoost Full Physics (GPU Hist, L1 / reg:absoluteerror)
    run_tabular_cv(
        "08_XGBoost_FullPhys",
        dy_phys,
        phys_feats_era,
        lambda Xtr, ytr, wtr, Xva, f: xgb.XGBRegressor(
            objective="reg:absoluteerror", tree_method="hist",
            device="cuda" if torch.cuda.is_available() else "cpu",
            n_estimators=1300, learning_rate=0.025, max_depth=7, min_child_weight=35,
            subsample=0.8, colsample_bytree=0.55, reg_alpha=1.5, reg_lambda=4.0,
            random_state=42 + f, n_jobs=8
        ).fit(Xtr, ytr, sample_weight=wtr).predict(Xva),
        use_regime=True,
        use_era=True,
        notes="XGBoost GPU hist (max_depth=7, reg:absoluteerror)",
    )

    # 9. Scikit-Learn HistGBM Full Physics (L1)
    run_tabular_cv(
        "09_HistGBM_FullPhys",
        dy_phys,
        phys_feats_era,
        lambda Xtr, ytr, wtr, Xva, f: HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=600, learning_rate=0.03, max_leaf_nodes=63,
            min_samples_leaf=40, l2_regularization=3.0, max_features=0.65, random_state=42 + f
        ).fit(Xtr, ytr, sample_weight=wtr).predict(Xva),
        use_regime=True,
        use_era=True,
        notes="Scikit-Learn HistGBM (loss=absolute_error)",
    )

    # 10. Hourly 6-min Wetness LightGBM (xentropy on hourly h -> sum 24h -> daily dh!)
    t0 = time.time()
    preds_hr_lgb = {}
    hr_valid_h = hr_full["h"].notna().values
    hr_X_all = hr_full[hr_feat_cols].values.astype(np.float32)
    hr_y_all = np.clip(hr_full["h"].fillna(0.0).values.astype(np.float32), 0.0, 1.0)
    # Index of era columns inside hr_feat_cols so we set them to modern (1, 0) at predict time!
    era_mod_i = hr_feat_cols.index("is_modern_era")
    era_trn_i = hr_feat_cols.index("is_trans_era")

    for vy in VAL_YEARS:
        full_pred = np.zeros(len(dy_phys), dtype=np.float32)
        for f in range(5):
            tr_base, va_mask = get_split_masks(dy_phys, vy, f)
            df_tr_cand = dy_phys.loc[tr_base]
            keep_rel, w_tr = F.compute_regime_weights_and_mask(df_tr_cand, use_regime_cleaning=True)

            # Build full-length daily keep & weight lookup arrays
            dy_keep = np.zeros(len(dy_phys), dtype=bool)
            dy_w = np.zeros(len(dy_phys), dtype=np.float32)
            kept_dy_idx = df_tr_cand.index[keep_rel].values
            dy_keep[kept_dy_idx] = True
            dy_w[kept_dy_idx] = w_tr

            hr_tr_mask = (hr_to_dy_idx >= 0) & hr_valid_h & dy_keep[np.maximum(hr_to_dy_idx, 0)]
            hr_va_mask = (hr_to_dy_idx >= 0) & va_mask[np.maximum(hr_to_dy_idx, 0)]
            hr_w_tr = dy_w[hr_to_dy_idx[hr_tr_mask]]

            X_tr_h = hr_X_all[hr_tr_mask]
            y_tr_h = hr_y_all[hr_tr_mask]
            X_va_h = hr_X_all[hr_va_mask].copy()
            X_va_h[:, era_mod_i] = 1.0
            X_va_h[:, era_trn_i] = 0.0

            model_h = lgb.LGBMRegressor(
                objective="xentropy", n_estimators=700, learning_rate=0.05, num_leaves=63,
                colsample_bytree=0.75, subsample=0.8, subsample_freq=1, min_child_samples=150,
                reg_alpha=1.0, reg_lambda=3.0, random_state=42 + f, n_jobs=8, verbose=-1
            )
            model_h.fit(X_tr_h, y_tr_h, sample_weight=hr_w_tr)
            p_h = np.clip(model_h.predict(X_va_h), 0.0, 1.0)
            # Sum predicted hourly wetness per daily index (with scaling if <24h present)
            va_dy_idx = hr_to_dy_idx[hr_va_mask]
            s_df = pd.DataFrame({"dy_idx": va_dy_idx, "p": p_h}).groupby("dy_idx")["p"].agg(["sum", "count"])
            dh_sum = np.clip(s_df["sum"].values * (24.0 / np.maximum(s_df["count"].values, 1.0)), 0.0, 24.0)
            full_pred[s_df.index.values] = dh_sum.astype(np.float32)
        preds_hr_lgb[vy] = full_pred[val_indices[vy]]
    record_model("10_Hourly_LGBM_Sum", preds_hr_lgb, time.time() - t0, "Hourly 6-min LGBM (xentropy on 2.5M hrs) summed to daily")

    # 11. Hourly 6-min Wetness XGBoost GPU (reg:logistic on hourly h -> sum 24h -> daily dh!)
    t0 = time.time()
    preds_hr_xgb = {}
    for vy in VAL_YEARS:
        full_pred = np.zeros(len(dy_phys), dtype=np.float32)
        for f in range(5):
            tr_base, va_mask = get_split_masks(dy_phys, vy, f)
            df_tr_cand = dy_phys.loc[tr_base]
            keep_rel, w_tr = F.compute_regime_weights_and_mask(df_tr_cand, use_regime_cleaning=True)

            dy_keep = np.zeros(len(dy_phys), dtype=bool)
            dy_w = np.zeros(len(dy_phys), dtype=np.float32)
            kept_dy_idx = df_tr_cand.index[keep_rel].values
            dy_keep[kept_dy_idx] = True
            dy_w[kept_dy_idx] = w_tr

            hr_tr_mask = (hr_to_dy_idx >= 0) & hr_valid_h & dy_keep[np.maximum(hr_to_dy_idx, 0)]
            hr_va_mask = (hr_to_dy_idx >= 0) & va_mask[np.maximum(hr_to_dy_idx, 0)]
            hr_w_tr = dy_w[hr_to_dy_idx[hr_tr_mask]]

            X_tr_h = hr_X_all[hr_tr_mask]
            y_tr_h = hr_y_all[hr_tr_mask]
            X_va_h = hr_X_all[hr_va_mask].copy()
            X_va_h[:, era_mod_i] = 1.0
            X_va_h[:, era_trn_i] = 0.0

            model_h = xgb.XGBRegressor(
                objective="reg:logistic", tree_method="hist",
                device="cuda" if torch.cuda.is_available() else "cpu",
                n_estimators=750, learning_rate=0.045, max_depth=7, min_child_weight=100,
                subsample=0.8, colsample_bytree=0.75, reg_alpha=1.0, reg_lambda=4.0,
                random_state=42 + f, n_jobs=8
            )
            model_h.fit(X_tr_h, y_tr_h, sample_weight=hr_w_tr)
            p_h = np.clip(model_h.predict(X_va_h), 0.0, 1.0)
            va_dy_idx = hr_to_dy_idx[hr_va_mask]
            s_df = pd.DataFrame({"dy_idx": va_dy_idx, "p": p_h}).groupby("dy_idx")["p"].agg(["sum", "count"])
            dh_sum = np.clip(s_df["sum"].values * (24.0 / np.maximum(s_df["count"].values, 1.0)), 0.0, 24.0)
            full_pred[s_df.index.values] = dh_sum.astype(np.float32)
        preds_hr_xgb[vy] = full_pred[val_indices[vy]]
    record_model("11_Hourly_XGB_GPU_Sum", preds_hr_xgb, time.time() - t0, "Hourly 6-min XGBoost GPU (reg:logistic) summed to daily")

    # Free hourly matrix to keep RAM super lean for PyTorch GPU sequence models
    del hr_full, hr_X_all, hr_y_all, hr_phys, ds_phys
    gc.collect()

    # Prepare static context matrices for sequence DL models
    dy_era_tr = F.add_era_columns(dy_phys, is_predict=False)
    dy_era_va = F.add_era_columns(dy_phys, is_predict=True)
    st_mat_tr = dy_era_tr[static_cols].values.astype(np.float32)
    st_mat_va = dy_era_va[static_cols].values.astype(np.float32)

    # 12. PyTorch 48h Multi-Scale 1D-CNN + BiGRU (Joint Daily-L1 + Hourly-BCE Loss, ZERO val peek!)
    t0 = time.time()
    preds_bigru = {}
    for vy in VAL_YEARS:
        full_pred = np.zeros(len(dy_phys), dtype=np.float32)
        for f in range(5):
            tr_base, va_mask = get_split_masks(dy_phys, vy, f)
            df_tr_cand = dy_phys.loc[tr_base]
            keep_rel, w_tr = F.compute_regime_weights_and_mask(df_tr_cand, use_regime_cleaning=True)
            tr_idx = df_tr_cand.index[keep_rel].values
            va_idx = np.flatnonzero(va_mask)

            model, scaler, _ = NN.train_sequence_model(
                arch="conv_bigru",
                seq_tr=seq_x[tr_idx],
                st_tr=st_mat_tr[tr_idx],
                y_dh_tr=dy_phys["dh"].values[tr_idx],
                y_h_tr=seq_yh[tr_idx],
                w_tr=w_tr,
                epochs=22,
                batch_size=256,
                lr=1.5e-3,
                weight_decay=1.5e-3,
                hidden=128,
                dropout=0.18,
                hourly_loss_weight=0.35,
                seed=42 + f,
            )
            full_pred[va_idx] = NN.predict_sequence_model(model, scaler, seq_x[va_idx], st_mat_va[va_idx])
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        preds_bigru[vy] = full_pred[val_indices[vy]]
    record_model("12_PyTorch_ConvBiGRU", preds_bigru, time.time() - t0, "48h 1D-CNN+BiGRU (Joint Daily-L1 + Hourly-BCE, Tail-3 avg)")

    # 13. PyTorch 48h Dilated ResTCN + Multi-Head Self-Attention (Joint Daily-L1 + Hourly-BCE Loss)
    t0 = time.time()
    preds_tcn = {}
    for vy in VAL_YEARS:
        full_pred = np.zeros(len(dy_phys), dtype=np.float32)
        for f in range(5):
            tr_base, va_mask = get_split_masks(dy_phys, vy, f)
            df_tr_cand = dy_phys.loc[tr_base]
            keep_rel, w_tr = F.compute_regime_weights_and_mask(df_tr_cand, use_regime_cleaning=True)
            tr_idx = df_tr_cand.index[keep_rel].values
            va_idx = np.flatnonzero(va_mask)

            model, scaler, _ = NN.train_sequence_model(
                arch="tcn_attn",
                seq_tr=seq_x[tr_idx],
                st_tr=st_mat_tr[tr_idx],
                y_dh_tr=dy_phys["dh"].values[tr_idx],
                y_h_tr=seq_yh[tr_idx],
                w_tr=w_tr,
                epochs=22,
                batch_size=256,
                lr=1.2e-3,
                weight_decay=2.0e-3,
                hidden=128,
                dropout=0.18,
                hourly_loss_weight=0.35,
                seed=142 + f,
            )
            full_pred[va_idx] = NN.predict_sequence_model(model, scaler, seq_x[va_idx], st_mat_va[va_idx])
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        preds_tcn[vy] = full_pred[val_indices[vy]]
    record_model("13_PyTorch_TCN_Attn", preds_tcn, time.time() - t0, "48h Dilated ResTCN+SelfAttn (Joint Daily-L1 + Hourly-BCE)")

    # --- ENSEMBLE BENCHMARKS (STRICTLY NESTED 5-FOLD SPATIAL CV FOR WEIGHTS) ---
    print("\n" + "-" * 95)
    print("EVALUATING NESTED-CV L1 ENSEMBLES (ZERO WEIGHT LEAKAGE)")
    print("-" * 95, flush=True)

    gbdt_daily_cols = ["05_LGBM_FullPhys", "06_LGBM_ExtraTrees", "07_CatBoost_FullPhys", "08_XGBoost_FullPhys", "09_HistGBM_FullPhys"]
    dl_cols = ["12_PyTorch_ConvBiGRU", "13_PyTorch_TCN_Attn"]
    hourly_gbdt_cols = ["10_Hourly_LGBM_Sum", "11_Hourly_XGB_GPU_Sum"]
    all_diverse_cols = gbdt_daily_cols + hourly_gbdt_cols + dl_cols

    # 14. Daily GBDT Ensemble Only (Ablation: use_sequence_ensemble=False)
    t0 = time.time()
    p_gbdt, w_gbdt = {}, {}
    for vy in VAL_YEARS:
        p_gbdt[vy], w_gbdt[vy] = nested_cv_blend(oof_tables[vy], gbdt_daily_cols, snap_zero=False)
    record_model("14_Ens_DailyGBDT_Only", p_gbdt, time.time() - t0, "Nested-CV L1 blend of 5 daily GBDTs (ablation: no seq/hourly)")

    # 15. Sequence DL Ensemble Only
    t0 = time.time()
    p_dl, w_dl = {}, {}
    for vy in VAL_YEARS:
        p_dl[vy], w_dl[vy] = nested_cv_blend(oof_tables[vy], dl_cols, snap_zero=False)
    record_model("15_Ens_DL_Sequence_Only", p_dl, time.time() - t0, "Nested-CV L1 blend of ConvBiGRU + DilatedTCNAttn")

    # 16. Full Multi-Resolution Ensemble (Daily GBDTs + Hourly GBDTs + 48h Sequence DLs)
    t0 = time.time()
    p_full, w_full = {}, {}
    for vy in VAL_YEARS:
        p_full[vy], w_full[vy] = nested_cv_blend(oof_tables[vy], all_diverse_cols, snap_zero=False)
    record_model("16_Ens_Full_MultiRes", p_full, time.time() - t0, "Nested-CV L1 blend: Daily GBDTs + Hourly GBDTs + 48h Sequence DLs")

    # 17. Full Multi-Resolution Ensemble + Nested-CV Zero-Snapping Post-Processing
    t0 = time.time()
    p_full_snap = {}
    for vy in VAL_YEARS:
        p_full_snap[vy], _ = nested_cv_blend(oof_tables[vy], all_diverse_cols, snap_zero=True)
    record_model("17_Ens_Full_ZeroSnap", p_full_snap, time.time() - t0, "Full MultiRes ensemble + nested-CV zero-snapping")

    # Print learned blend weights for Full MultiRes Ensemble
    print("\nLearned Nested-CV Average Blend Weights (16_Ens_Full_MultiRes):")
    for col, w25, w23 in zip(all_diverse_cols, w_full[2025], w_full[2023]):
        print(f"  {col:26s}: 2025_w={w25:.3f} | 2023_w={w23:.3f} | avg_w={0.5*(w25+w23):.3f}")

    # Save OOF tables and benchmark summary
    for vy in VAL_YEARS:
        oof_tables[vy].to_csv(os.path.join(ART_DIR, f"oof_{vy}.csv"), index=False)

    res_df = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("byClim_")} for r in results])
    res_df = res_df.sort_values("avg_climMAE").reset_index(drop=True)
    res_df.to_csv(os.path.join(ART_DIR, "benchmark_results.csv"), index=False)
    with open(os.path.join(ART_DIR, "benchmark_results.json"), "w") as fp:
        json.dump({
            "results": results,
            "blend_weights_2025": {c: round(float(w), 4) for c, w in zip(all_diverse_cols, w_full[2025])},
            "blend_weights_2023": {c: round(float(w), 4) for c, w in zip(all_diverse_cols, w_full[2023])},
            "blend_weights_avg": {c: round(float(0.5 * (w1 + w2)), 4) for c, w1, w2 in zip(all_diverse_cols, w_full[2025], w_full[2023])},
        }, fp, indent=2)

    print("\n" + "=" * 95)
    print("FINAL LEADERBOARD (SORTED BY AVG CLIMATE-BALANCED MAE ACROSS HIDDEN YEARS 2025 & 2023)")
    print("=" * 95)
    print(res_df[["model", "climMAE_2025", "allMAE_2025", "climMAE_2023", "allMAE_2023", "avg_climMAE", "time_s"]].to_string(index=False))

    # Print per-climate-zone breakdown for Template vs Best Single vs Full MultiRes Ensemble
    print("\n=== PER-CLIMATE-ZONE MAE ON HIDDEN YEAR 2025 (UNSEEN STATIONS) ===")
    res_map = {r["model"]: r for r in results}
    for mname in ["01_Template_HGB_Raw", "05_LGBM_FullPhys", "07_CatBoost_FullPhys", "10_Hourly_LGBM_Sum", "12_PyTorch_ConvBiGRU", "16_Ens_Full_MultiRes"]:
        if mname in res_map:
            bc = res_map[mname]["byClim_2025"]
            s = " | ".join(f"{k[2:]}={v:.3f}" for k, v in bc.items())
            print(f"  {mname:24s}: {s}  [MEAN={res_map[mname]['climMAE_2025']:.4f}]")

    print(f"\nTotal benchmark runtime: {(time.time() - t_global) / 60.0:.1f} min")


if __name__ == "__main__":
    main()
