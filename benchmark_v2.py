"""Phase 2 Benchmark (v2-final): Resumable, per-model-checkpointed Spatial-Temporal CV
across Hidden Years 2025 & 2023 combining:
  - Météo-France SIM2 / SAFRAN external reanalysis (DLI/net_lw, sky_emissivity, SWI, EVAP, snow, Q)
  - Spatially-regularized PyTorch GPU Sequence DL (ep=10-12, drop=0.26, wd=4.5e-3, ZERO station anomalies):
      * v2_TCN_Attn_72h_PureSIM2   (72h centered Dilated ResTCN + Self-Attention + Pure SIM2)
      * v2_TCN_Attn_48h_PureSIM2   (48h causal   Dilated ResTCN + Self-Attention + Pure SIM2)
      * v2_ConvBiGRU_48h_Clean     (48h causal   1D-CNN + BiGRU, pure station hourly physics)
      * v2_ConvBiGRU_48h_PureSIM2  (48h causal   1D-CNN + BiGRU + Pure SIM2)
      * v2_PhysUNet_48h_PureSIM2   (48h causal   Differentiable 16-Surface Canopy Water-Balance Cell + ResUNet)
  - SIM2-enriched Daily & Hourly 6-min GBDTs (LGBM_ET, LGBM, XGB_GPU, CatBoost, Hourly_XGB, Hourly_LGBM)
  - Nested-CV L1 Blending (50/50 Mean+WMed + Boundary Snapping) & Level-2 Conditional L1 Stacking.

Every model saves its OOF arrays to `artifacts/v2_cache/` immediately after completion so any
interruption resumes cleanly with zero lost work.
"""
import gc
import json
import multiprocessing as mp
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

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "team_model"))

import features as F
import nn_models as NN

DATA_TRAIN = os.path.join(ROOT, "data", "train")
EXT_DIR = os.path.join(ROOT, "external_data")
ART_DIR = os.path.join(ROOT, "artifacts")
CACHE_DIR = os.path.join(ART_DIR, "v2_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

VAL_YEARS = [2025, 2023]
CPU_CNT = os.cpu_count() or 8
# Avoid cross-NUMA OpenMP lock thrashing on 64-core servers: run 5 folds in parallel with 6 threads each!
FOLD_WORKERS = 5 if CPU_CNT >= 24 else 1
PER_FOLD_THREADS = 6 if FOLD_WORKERS > 1 else min(CPU_CNT, 8)

# Clean v1 static features (zero station-identifying anomalies!)
STATIC_CLEAN_BASE = [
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

# Pure physical SIM2 variables ONLY (NO station-vs-SAFRAN anomalies for neural nets!)
STATIC_PURE_SIM2 = [
    "sim_net_lw_mean", "sim_sky_emissivity", "sim_swi", "sim_sswi_10j",
    "sim_evap_frac", "sim_snow_precip_frac", "sim_hteurneige", "sim_q",
    "lag1_sim_net_lw_mean", "lag1_sim_swi",
]

HOURLY_MERGE_DAILY_V2 = [
    "i1n", "i1x", "s1n", "s1x", "s5m", "etpp",
    "d_kt_clear", "d_i1n_minus_tn", "d_dpd_i1n", "d_tm_minus_s1",
    "d_v_north_frac", "d_v_sw_frac",
    "lag1_rr", "lag1_eod_wb", "roll7_rr_sum", "roll7_water_bal",
    "lead1_p1_night_u_mean", "lead1_p1_night_rr_sum",
    "sim_net_lw_mean", "sim_sky_emissivity", "sim_swi", "sim_sswi_10j",
    "sim_evap_frac", "sim_snow_precip_frac", "sim_hteurneige", "sim_q",
    "sim_tn_anom", "sim_u_anom", "sim_v_ratio", "lag1_sim_swi", "lag1_sim_net_lw_mean",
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
    if val_year == 2025:
        tr_base = (dy["fold"].values != fold) & (dy["year"].values <= 2023)
    else:
        tr_base = (dy["fold"].values != fold) & (dy["year"].values != val_year)
    va_mask = (dy["fold"].values == fold) & (dy["year"].values == val_year) & (~dy["is_overseas"].values) & dy["dh"].notna().values
    return tr_base, va_mask


def weighted_median_rows(mat: np.ndarray, weights: np.ndarray) -> np.ndarray:
    w = np.asarray(weights, dtype=np.float64)
    w = w / (w.sum() + 1e-12)
    out = np.empty(len(mat), dtype=np.float64)
    for i in range(len(mat)):
        row = mat[i]
        idx = np.argsort(row)
        cw = np.cumsum(w[idx])
        pos = min(int(np.searchsorted(cw, 0.5)), len(idx) - 1)
        out[i] = row[idx[pos]]
    return out


def optimize_l1_weights(pred_matrix: np.ndarray, y_true: np.ndarray, sample_w: np.ndarray) -> np.ndarray:
    m = pred_matrix.shape[1]
    w_norm = sample_w / (sample_w.sum() + 1e-12)

    def loss_fn(raw_w: np.ndarray) -> float:
        w = np.maximum(raw_w, 0.0)
        s = w.sum()
        if s <= 1e-12:
            return 1e9
        w = w / s
        return float(np.sum(w_norm * np.abs(y_true - pred_matrix @ w)))

    best_w = np.ones(m) / m
    best_l = loss_fn(best_w)
    indiv = [float(np.sum(w_norm * np.abs(y_true - pred_matrix[:, i]))) for i in range(m)]
    top_idx = np.argsort(indiv)[:min(4, m)]
    starts = [np.ones(m) / m]
    tw = np.zeros(m); tw[top_idx] = 1.0 / len(top_idx); starts.append(tw)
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
    wmed_alpha: float = 0.5,
    snap_lo: float = 0.85,
    snap_hi: float = 23.3,
) -> Tuple[np.ndarray, np.ndarray]:
    preds = np.zeros(len(oof_df), dtype=np.float32)
    fold_weights = []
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
        p_mean = P[va_m] @ w
        p_va = (1.0 - wmed_alpha) * p_mean + wmed_alpha * weighted_median_rows(P[va_m], w) if wmed_alpha > 0 else p_mean
        p_va = np.clip(p_va, 0.0, 24.0)
        if snap_lo > 0.0:
            p_va = np.where(p_va < snap_lo, 0.0, p_va)
        if snap_hi < 24.0:
            p_va = np.where(p_va > snap_hi, 24.0, p_va)
        preds[va_m] = p_va.astype(np.float32)
    return preds, np.mean(fold_weights, axis=0)


def nested_cv_l2_stacker(oof_df: pd.DataFrame, dy_context: pd.DataFrame, model_cols: List[str], prof_cols: List[str]) -> np.ndarray:
    ctx_cols = ["rr", "u9", "um", "doy_sin", "doy_cos", "sim_swi", "sim_net_lw_mean", "sim_sky_emissivity", "sim_has_snow", "altitude"]
    ctx_cols = [c for c in ctx_cols if c in dy_context.columns]
    merged = oof_df.merge(dy_context[["station_id", "date_j"] + ctx_cols], on=["station_id", "date_j"], how="left")

    P = merged[model_cols].values.astype(np.float32)
    meta = pd.DataFrame(index=merged.index)
    for c in model_cols:
        meta[c] = merged[c].values.astype(np.float32)
    for c in prof_cols:
        if c in merged.columns:
            meta[c] = merged[c].values.astype(np.float32)
    meta["ens_mean"] = P.mean(axis=1)
    meta["ens_med"] = np.median(P, axis=1)
    meta["ens_std"] = P.std(axis=1)
    meta["ens_iqr"] = np.percentile(P, 75, axis=1) - np.percentile(P, 25, axis=1)
    dl_idx = [i for i, c in enumerate(model_cols) if any(k in c for k in ("TCN", "BiGRU", "PhysUNet"))]
    gb_idx = [i for i in range(len(model_cols)) if i not in dl_idx]
    if dl_idx and gb_idx:
        meta["dl_mean"] = P[:, dl_idx].mean(axis=1)
        meta["gb_mean"] = P[:, gb_idx].mean(axis=1)
        meta["dl_minus_gb"] = meta["dl_mean"] - meta["gb_mean"]
    for c in ctx_cols:
        meta[c] = merged[c].values.astype(np.float32)

    c_counts = merged.groupby("climate")["station_id"].transform("count").values.astype(np.float64)
    row_w = 1.0 / np.maximum(c_counts, 1.0)
    row_w *= len(row_w) / row_w.sum()

    preds = np.zeros(len(merged), dtype=np.float32)
    y = merged["dh"].values.astype(np.float32)
    folds = merged["fold"].values
    for f in range(5):
        tr_m = folds != f
        va_m = folds == f
        m = lgb.LGBMRegressor(
            objective="mae", n_estimators=220, learning_rate=0.025, num_leaves=12, max_depth=4,
            min_child_samples=120, subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
            reg_alpha=5.0, reg_lambda=15.0, random_state=42 + f, n_jobs=8, verbose=-1
        )
        m.fit(meta.iloc[tr_m], y[tr_m], sample_weight=row_w[tr_m])
        p_va = np.clip(m.predict(meta.iloc[va_m]), 0.0, 24.0)
        p_va = np.where(p_va > 23.3, 24.0, np.where(p_va < 0.85, 0.0, p_va))
        preds[va_m] = p_va.astype(np.float32)
    return preds


def summarize_hourly_profile(h_prob: np.ndarray, prefix: str) -> Dict[str, np.ndarray]:
    return {
        f"{prefix}_night": h_prob[:, 0:6].sum(axis=1).astype(np.float32),
        f"{prefix}_morn": h_prob[:, 6:11].sum(axis=1).astype(np.float32),
        f"{prefix}_aft": h_prob[:, 11:17].sum(axis=1).astype(np.float32),
        f"{prefix}_eve": h_prob[:, 17:24].sum(axis=1).astype(np.float32),
        f"{prefix}_max": h_prob.max(axis=1).astype(np.float32),
        f"{prefix}_gt05": (h_prob >= 0.5).sum(axis=1).astype(np.float32),
    }


def cache_path(name: str, yr: int, suffix: str = "") -> str:
    return os.path.join(CACHE_DIR, f"{name}_{yr}{suffix}.npy")


def is_cached(name: str) -> bool:
    return all(os.path.exists(cache_path(name, vy)) for vy in VAL_YEARS)


def load_cached(name: str) -> Dict[int, np.ndarray]:
    return {vy: np.load(cache_path(name, vy)) for vy in VAL_YEARS}


def save_cache(name: str, preds_by_yr: Dict[int, np.ndarray]) -> None:
    for vy, arr in preds_by_yr.items():
        np.save(cache_path(name, vy), arr.astype(np.float32))


_FORK_CTX: Dict[str, object] = {}


def _fork_tab_worker(task):
    vy, f = task
    dy = _FORK_CTX["dy"]
    dy_era_tr = _FORK_CTX["dy_era_tr"]
    dy_era_va = _FORK_CTX["dy_era_va"]
    daily_feats = _FORK_CTX["daily_feats"]
    kind = _FORK_CTX["kind"]

    tr_base, va_mask = get_split_masks(dy, vy, f)
    cand = dy.loc[tr_base]
    keep_rel, w_tr = F.compute_regime_weights_and_mask(cand, use_regime_cleaning=True)
    tr_df = dy_era_tr.loc[cand.index[keep_rel]]
    va_df = dy_era_va.loc[va_mask]
    Xtr, ytr, Xva = tr_df[daily_feats], tr_df["dh"].values, va_df[daily_feats]

    if kind == "lgbm_et":
        m = lgb.LGBMRegressor(
            objective="mae", extra_trees=True, n_estimators=1400, learning_rate=0.025, num_leaves=95,
            colsample_bytree=0.55, subsample=0.80, subsample_freq=1, min_child_samples=40,
            reg_alpha=1.2, reg_lambda=3.5, random_state=142 + f, n_jobs=PER_FOLD_THREADS, verbose=-1
        )
    elif kind == "lgbm_full":
        m = lgb.LGBMRegressor(
            objective="mae", n_estimators=1200, learning_rate=0.025, num_leaves=63,
            colsample_bytree=0.55, subsample=0.80, subsample_freq=1, min_child_samples=50,
            reg_alpha=1.5, reg_lambda=4.0, random_state=42 + f, n_jobs=PER_FOLD_THREADS, verbose=-1
        )
    elif kind == "catboost":
        m = CatBoostRegressor(
            loss_function="MAE", iterations=2200, learning_rate=0.035, depth=7,
            l2_leaf_reg=6.0, random_strength=1.5, subsample=0.80, rsm=0.60,
            random_seed=42 + f, thread_count=PER_FOLD_THREADS, verbose=0
        )
    elif kind == "xgb_gpu":
        m = xgb.XGBRegressor(
            objective="reg:absoluteerror", tree_method="hist",
            device="cuda" if torch.cuda.is_available() else "cpu",
            n_estimators=1400, learning_rate=0.025, max_depth=7, min_child_weight=35,
            subsample=0.80, colsample_bytree=0.50, reg_alpha=1.5, reg_lambda=4.5,
            random_state=42 + f, n_jobs=8
        )
    else:
        raise ValueError(kind)

    m.fit(Xtr, ytr, sample_weight=w_tr)
    p = np.clip(m.predict(Xva), 0.0, 24.0).astype(np.float32)
    return vy, va_mask, p


def main():
    t_global = time.time()
    print("=" * 100)
    print("PHASE 2 (v2-FINAL) RESUMABLE BENCHMARK: SIM2 + SPATIALLY-REGULARIZED MULTI-ARCH DL + STACKING")
    print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print("=" * 100, flush=True)

    t0 = time.time()
    print("\n[1/2] Loading v2 dataset (Physics + Curated SIM2 + Hourly + 72h Pure-SIM2 Sequences)...", flush=True)
    ds = F.load_dataset(
        DATA_TRAIN,
        use_physics=True,
        return_hourly=True,
        return_sequences=True,
        external_dir=EXT_DIR,
        use_external_data=True,
        seq_window=72,
    )
    dy = ds["daily"]
    hr = ds["hourly"]
    seq72 = ds["seq_x"]      # (N, 72, 48): first 41 = hourly phys, last 7 = PURE SIM2 phys (NO anomalies!)
    seq_yh = ds["seq_y_h"]
    seq_channels = ds["seq_channels"]
    dy["dh"] = dy["dh"].clip(0.0, 24.0)
    print(f"      Done in {time.time() - t0:.1f}s | daily={dy.shape} | seq={seq72.shape} | channels={len(seq_channels)}", flush=True)

    val_indices: Dict[int, np.ndarray] = {}
    oof_tables: Dict[int, pd.DataFrame] = {}
    for vy in VAL_YEARS:
        vm = (dy["year"].values == vy) & (~dy["is_overseas"].values) & dy["dh"].notna().values
        val_indices[vy] = np.flatnonzero(vm)
        oof_tables[vy] = dy.iloc[val_indices[vy]][["station_id", "date_j", "year", "climate", "fold", "dh"]].reset_index(drop=True)

    daily_feats = F.get_daily_feature_columns(dy, include_era=True)
    dy_era_tr = F.add_era_columns(dy, is_predict=False)
    dy_era_va = F.add_era_columns(dy, is_predict=True)

    results: List[dict] = []

    def record_model(name: str, preds_by_yr: Dict[int, np.ndarray], elapsed: float, notes: str = "", cached: bool = False):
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
        tag = "[CACHED]" if cached else f"{elapsed:6.1f}s"
        print(
            f"  >> {name:28s} | 2025 clim={row['climMAE_2025']:.4f} (all={row['allMAE_2025']:.4f}) "
            f"| 2023 clim={row['climMAE_2023']:.4f} (all={row['allMAE_2023']:.4f}) "
            f"| AVG={row['avg_climMAE']:.4f} | {tag}",
            flush=True,
        )

    def run_tabular(name: str, kind: str, notes: str = "", parallel_folds: bool = True):
        if is_cached(name):
            record_model(name, load_cached(name), 0.0, notes, cached=True)
            return
        t0 = time.time()
        _FORK_CTX["dy"] = dy
        _FORK_CTX["dy_era_tr"] = dy_era_tr
        _FORK_CTX["dy_era_va"] = dy_era_va
        _FORK_CTX["daily_feats"] = daily_feats
        _FORK_CTX["kind"] = kind

        tasks = [(vy, f) for vy in VAL_YEARS for f in range(5)]
        if parallel_folds and FOLD_WORKERS > 1:
            n_proc = min(10, max(1, CPU_CNT // PER_FOLD_THREADS))
            ctx = mp.get_context("fork")
            with ctx.Pool(processes=n_proc) as pool:
                outs = pool.map(_fork_tab_worker, tasks)
        else:
            outs = [_fork_tab_worker(t) for t in tasks]

        full_preds = {vy: np.zeros(len(dy), dtype=np.float32) for vy in VAL_YEARS}
        for vy, va_mask, p in outs:
            full_preds[vy][va_mask] = p
        preds_by_yr = {vy: full_preds[vy][val_indices[vy]] for vy in VAL_YEARS}
        save_cache(name, preds_by_yr)
        record_model(name, preds_by_yr, time.time() - t0, notes)

    print("\n" + "-" * 100)
    print(f"STEP A: 4 DAILY SIM2 GBDTs + 2 HOURLY 6-MIN SIM2 GBDTs (CPU={CPU_CNT}, fold_workers={min(10, max(1, CPU_CNT // PER_FOLD_THREADS))}, threads/fold={PER_FOLD_THREADS})")
    print("-" * 100, flush=True)

    run_tabular("v2_LGBM_ET_SIM2", "lgbm_et", "LightGBM ExtraTrees L1 + curated SIM2", parallel_folds=True)
    run_tabular("v2_LGBM_Full_SIM2", "lgbm_full", "LightGBM L1 + curated SIM2", parallel_folds=True)
    run_tabular("v2_XGB_GPU_SIM2", "xgb_gpu", "XGBoost GPU L1 + curated SIM2", parallel_folds=False)
    run_tabular("v2_CatBoost_SIM2", "catboost", "CatBoost MAE oblivious trees + curated SIM2", parallel_folds=True)

    # Hourly 6-min GBDTs (skip merge work if both cached!)
    if not (is_cached("v2_Hourly_XGB_SIM2") and is_cached("v2_Hourly_LGBM_SIM2")):
        hr_merge_cols = [c for c in HOURLY_MERGE_DAILY_V2 if c in dy_era_tr.columns]
        hr_full = hr.merge(dy_era_tr[["station_id", "date_j"] + hr_merge_cols], on=["station_id", "date_j"], how="left")
        hr_base_ch = [c for c in seq_channels if c in hr.columns]
        hr_feat_cols = list(dict.fromkeys(hr_base_ch + hr_merge_cols))
        dy_key = pd.MultiIndex.from_arrays([dy["station_id"].values, dy["date_j"].values])
        hr_key = pd.MultiIndex.from_arrays([hr_full["station_id"].values, hr_full["date_j"].values])
        hr_to_dy_idx = dy_key.get_indexer(hr_key)
        hr_valid_h = hr_full["h"].notna().values
        hr_X_all = hr_full[hr_feat_cols].values.astype(np.float32)
        hr_y_all = np.clip(hr_full["h"].fillna(0.0).values.astype(np.float32), 0.0, 1.0)
        era_mod_i = hr_feat_cols.index("is_modern_era")
        era_trn_i = hr_feat_cols.index("is_trans_era")

        for hname, is_xgb in [("v2_Hourly_XGB_SIM2", True), ("v2_Hourly_LGBM_SIM2", False)]:
            if is_cached(hname):
                record_model(hname, load_cached(hname), 0.0, "Hourly 6-min GBDT + SIM2", cached=True)
                continue
            t0 = time.time()
            preds_h = {}
            for vy in VAL_YEARS:
                full_pred = np.zeros(len(dy), dtype=np.float32)
                for f in range(5):
                    tr_base, va_mask = get_split_masks(dy, vy, f)
                    cand = dy.loc[tr_base]
                    keep_rel, w_tr = F.compute_regime_weights_and_mask(cand, use_regime_cleaning=True)
                    dy_keep = np.zeros(len(dy), dtype=bool)
                    dy_w = np.zeros(len(dy), dtype=np.float32)
                    k_idx = cand.index[keep_rel].values
                    dy_keep[k_idx] = True
                    dy_w[k_idx] = w_tr

                    hr_tr_m = (hr_to_dy_idx >= 0) & hr_valid_h & dy_keep[np.maximum(hr_to_dy_idx, 0)]
                    hr_va_m = (hr_to_dy_idx >= 0) & va_mask[np.maximum(hr_to_dy_idx, 0)]
                    hr_w_tr = dy_w[hr_to_dy_idx[hr_tr_m]]

                    X_tr_h = hr_X_all[hr_tr_m]
                    y_tr_h = hr_y_all[hr_tr_m]
                    X_va_h = hr_X_all[hr_va_m].copy()
                    X_va_h[:, era_mod_i] = 1.0
                    X_va_h[:, era_trn_i] = 0.0

                    if is_xgb:
                        mh = xgb.XGBRegressor(
                            objective="reg:logistic", tree_method="hist",
                            device="cuda" if torch.cuda.is_available() else "cpu",
                            n_estimators=800, learning_rate=0.045, max_depth=7, min_child_weight=100,
                            subsample=0.80, colsample_bytree=0.75, reg_alpha=1.0, reg_lambda=4.0,
                            random_state=42 + f, n_jobs=8
                        )
                    else:
                        mh = lgb.LGBMRegressor(
                            objective="xentropy", n_estimators=750, learning_rate=0.05, num_leaves=63,
                            colsample_bytree=0.75, subsample=0.80, subsample_freq=1, min_child_samples=150,
                            reg_alpha=1.0, reg_lambda=3.0, random_state=42 + f, n_jobs=8, verbose=-1
                        )
                    mh.fit(X_tr_h, y_tr_h, sample_weight=hr_w_tr)
                    p_h = np.clip(mh.predict(X_va_h), 0.0, 1.0)
                    va_dy_idx = hr_to_dy_idx[hr_va_m]
                    s_df = pd.DataFrame({"dy_idx": va_dy_idx, "p": p_h}).groupby("dy_idx")["p"].agg(["sum", "count"])
                    full_pred[s_df.index.values] = np.clip(s_df["sum"].values * (24.0 / np.maximum(s_df["count"].values, 1.0)), 0.0, 24.0)
                preds_h[vy] = full_pred[val_indices[vy]]
            save_cache(hname, preds_h)
            record_model(hname, preds_h, time.time() - t0, "Hourly 6-min GBDT + SIM2")
        del hr_full, hr_X_all, hr_y_all
    else:
        for hname in ("v2_Hourly_XGB_SIM2", "v2_Hourly_LGBM_SIM2"):
            record_model(hname, load_cached(hname), 0.0, "Hourly 6-min GBDT + SIM2", cached=True)

    del hr, ds
    gc.collect()

    print("\n" + "-" * 100)
    print("STEP B: 5 SPATIALLY-REGULARIZED PYTORCH GPU SEQUENCE MODELS (ZERO STATION ANOMALIES!)")
    print("-" * 100, flush=True)

    st_clean_cols = [c for c in STATIC_CLEAN_BASE if c in dy_era_tr.columns]
    st_sim2_cols = st_clean_cols + [c for c in STATIC_PURE_SIM2 if c in dy_era_tr.columns]

    st_clean_tr = dy_era_tr[st_clean_cols].values.astype(np.float32)
    st_clean_va = dy_era_va[st_clean_cols].values.astype(np.float32)
    st_sim2_tr = dy_era_tr[st_sim2_cols].values.astype(np.float32)
    st_sim2_va = dy_era_va[st_sim2_cols].values.astype(np.float32)

    # Optimal proven specs from 10-way controlled DL ablation!
    # Format: (name, arch, window, use_sim2_seq_st, epochs, hidden, dropout, wd, lr, seed_base, note)
    dl_specs = [
        ("v2_TCN_Attn_72h_PureSIM2",  "tcn_attn",   72, True,  12, 128, 0.25, 4.5e-3, 1.4e-3, 142, "72h Dilated ResTCN+SelfAttn + Pure SIM2 (ep=12, drop=0.25)"),
        ("v2_TCN_Attn_48h_PureSIM2",  "tcn_attn",   48, True,  12, 128, 0.25, 4.5e-3, 1.4e-3, 242, "48h Dilated ResTCN+SelfAttn + Pure SIM2 (ep=12, drop=0.25)"),
        ("v2_ConvBiGRU_48h_Clean",    "conv_bigru", 48, False, 10, 128, 0.25, 4.5e-3, 1.5e-3,  42, "48h 1D-CNN+BiGRU Clean Hourly Phys (ep=10, drop=0.25)"),
        ("v2_ConvBiGRU_48h_PureSIM2", "conv_bigru", 48, True,  10, 128, 0.25, 4.5e-3, 1.5e-3, 342, "48h 1D-CNN+BiGRU + Pure SIM2 (ep=10, drop=0.25)"),
        ("v2_PhysUNet_48h_PureSIM2",  "phys_unet",  48, True,  12, 128, 0.25, 4.5e-3, 1.4e-3, 442, "48h Differentiable 16-Surface Canopy Water-Balance Cell + ResUNet + Pure SIM2"),
    ]
    prof_cols: List[str] = []

    for mname, arch, win, use_s2, ep, hid, drop, wd, lr_v, seed_base, note in dl_specs:
        prof_cached = all(os.path.exists(cache_path(mname, vy, "_prof")) for vy in VAL_YEARS)
        if is_cached(mname) and prof_cached:
            preds_dl = load_cached(mname)
            for vy in VAL_YEARS:
                hp = np.load(cache_path(mname, vy, "_prof"))
                prof = summarize_hourly_profile(hp, mname)
                for pk, pv in prof.items():
                    oof_tables[vy][pk] = pv
                    if pk not in prof_cols:
                        prof_cols.append(pk)
            record_model(mname, preds_dl, 0.0, note, cached=True)
            continue

        t0 = time.time()
        seq_src = seq72[:, :win, :] if use_s2 else seq72[:, :win, :41]
        st_tr_src = st_sim2_tr if use_s2 else st_clean_tr
        st_va_src = st_sim2_va if use_s2 else st_clean_va

        preds_dl = {}
        for vy in VAL_YEARS:
            full_dh = np.zeros(len(dy), dtype=np.float32)
            full_hp = np.zeros((len(dy), 24), dtype=np.float32)
            for f in range(5):
                tr_base, va_mask = get_split_masks(dy, vy, f)
                cand = dy.loc[tr_base]
                keep_rel, w_tr = F.compute_regime_weights_and_mask(cand, use_regime_cleaning=True)
                tr_idx = cand.index[keep_rel].values
                va_idx = np.flatnonzero(va_mask)

                net, scaler, _ = NN.train_sequence_model(
                    arch=arch,
                    seq_tr=seq_src[tr_idx],
                    st_tr=st_tr_src[tr_idx],
                    y_dh_tr=dy["dh"].values[tr_idx],
                    y_h_tr=seq_yh[tr_idx],
                    w_tr=w_tr,
                    epochs=ep,
                    batch_size=256,
                    lr=lr_v,
                    weight_decay=wd,
                    hidden=hid,
                    dropout=drop,
                    hourly_loss_weight=0.35,
                    noise_std=0.0,
                    seed=seed_base + f,
                )
                p_dh, p_h = NN.predict_sequence_hourly(net, scaler, seq_src[va_idx], st_va_src[va_idx])
                full_dh[va_idx] = p_dh
                full_hp[va_idx] = p_h
                del net
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            preds_dl[vy] = full_dh[val_indices[vy]]
            hp_va = full_hp[val_indices[vy]]
            np.save(cache_path(mname, vy, "_prof"), hp_va.astype(np.float32))
            prof = summarize_hourly_profile(hp_va, mname)
            for pk, pv in prof.items():
                oof_tables[vy][pk] = pv
                if pk not in prof_cols:
                    prof_cols.append(pk)
        save_cache(mname, preds_dl)
        record_model(mname, preds_dl, time.time() - t0, note)

    # --- STEP C: ENSEMBLES & LEVEL-2 STACKING (STRICT NESTED 5-FOLD SPATIAL CV) ---
    print("\n" + "-" * 100)
    print("STEP C: NESTED-CV ENSEMBLES & LEVEL-2 STACKING (COMPARE TO v1 WINNING = 2.6116 AVG)")
    print("-" * 100, flush=True)

    dl_cols = [s[0] for s in dl_specs]
    gbdt_cols = ["v2_LGBM_ET_SIM2", "v2_LGBM_Full_SIM2", "v2_XGB_GPU_SIM2", "v2_CatBoost_SIM2"]
    hr_cols = ["v2_Hourly_XGB_SIM2", "v2_Hourly_LGBM_SIM2"]
    all_cols = gbdt_cols + hr_cols + dl_cols

    t0 = time.time()
    p_dl, w_dl = {}, {}
    for vy in VAL_YEARS:
        p_dl[vy], w_dl[vy] = nested_cv_blend(oof_tables[vy], dl_cols, wmed_alpha=0.5, snap_lo=0.85, snap_hi=23.3)
    record_model("v2_Ens_5DL_Only_Snap", p_dl, time.time() - t0, "Nested-CV 50/50 Mean+WMed + Snap of 5 sequence DL models")

    t0 = time.time()
    p_wm, w_wm = {}, {}
    for vy in VAL_YEARS:
        p_wm[vy], w_wm[vy] = nested_cv_blend(oof_tables[vy], all_cols, wmed_alpha=0.0, snap_lo=0.0, snap_hi=24.0)
    record_model("v2_Ens_Full_WMean", p_wm, time.time() - t0, "Nested-CV Weighted Mean of all 11 v2 models")

    t0 = time.time()
    p_ms, w_ms = {}, {}
    for vy in VAL_YEARS:
        p_ms[vy], w_ms[vy] = nested_cv_blend(oof_tables[vy], all_cols, wmed_alpha=0.5, snap_lo=0.85, snap_hi=23.3)
    record_model("v2_Ens_Full_MeanWMedSnap", p_ms, time.time() - t0, "Nested-CV 50/50 Mean+WMed + Snap of all 11 v2 models")

    t0 = time.time()
    p_l2 = {vy: nested_cv_l2_stacker(oof_tables[vy], dy, all_cols, prof_cols) for vy in VAL_YEARS}
    record_model("v2_L2_Conditional_Stack", p_l2, time.time() - t0, "Nested-CV Level-2 Conditional L1 LGBM Stacker + hourly profiles")

    t0 = time.time()
    p_hyb = {vy: np.clip(0.6 * p_ms[vy] + 0.4 * p_l2[vy], 0.0, 24.0) for vy in VAL_YEARS}
    record_model("v2_Hybrid_60Blend_40Stack", p_hyb, time.time() - t0, "60/40 Hybrid of Mean+WMed+Snap Blend + L2 Conditional Stack")

    print("\nLearned Nested-CV Average Blend Weights (v2_Ens_Full_MeanWMedSnap):")
    for col, w25, w23 in zip(all_cols, w_ms[2025], w_ms[2023]):
        print(f"  {col:28s}: 2025_w={w25:.3f} | 2023_w={w23:.3f} | avg_w={0.5*(w25+w23):.3f}")

    for vy in VAL_YEARS:
        oof_tables[vy].to_csv(os.path.join(ART_DIR, f"oof_v2_{vy}.csv"), index=False)

    res_df = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("byClim_")} for r in results])
    res_df = res_df.sort_values("avg_climMAE").reset_index(drop=True)
    res_df.to_csv(os.path.join(ART_DIR, "benchmark_v2_results.csv"), index=False)
    with open(os.path.join(ART_DIR, "benchmark_v2_results.json"), "w") as fp:
        json.dump({
            "results": results,
            "blend_weights_2025": {c: round(float(w), 4) for c, w in zip(all_cols, w_ms[2025])},
            "blend_weights_2023": {c: round(float(w), 4) for c, w in zip(all_cols, w_ms[2023])},
            "blend_weights_avg": {c: round(float(0.5 * (w1 + w2)), 4) for c, w1, w2 in zip(all_cols, w_ms[2025], w_ms[2023])},
        }, fp, indent=2)

    print("\n" + "=" * 100)
    print("PHASE 2 (v2-FINAL) LEADERBOARD (COMPARE TO v1 WINNING: 2025=2.7426 | 2023=2.4806 | AVG=2.6116)")
    print("=" * 100)
    print(res_df[["model", "climMAE_2025", "allMAE_2025", "climMAE_2023", "allMAE_2023", "avg_climMAE", "time_s"]].to_string(index=False))

    print("\n=== PER-CLIMATE-ZONE MAE ON HIDDEN YEAR 2025 (v2 WINNER vs v1) ===")
    res_map = {r["model"]: r for r in results}
    for mname in ["v2_LGBM_ET_SIM2", "v2_TCN_Attn_72h_PureSIM2", "v2_ConvBiGRU_48h_Clean", "v2_PhysUNet_48h_PureSIM2", "v2_Ens_Full_MeanWMedSnap", "v2_Hybrid_60Blend_40Stack"]:
        if mname in res_map:
            bc = res_map[mname]["byClim_2025"]
            s = " | ".join(f"{k[2:]}={v:.3f}" for k, v in bc.items())
            print(f"  {mname:26s}: {s}  [MEAN={res_map[mname]['climMAE_2025']:.4f}]")

    print(f"\nTotal Phase 2 benchmark runtime: {(time.time() - t_global) / 60.0:.1f} min")


if __name__ == "__main__":
    main()
