"""Exact reproduction script for the v1 submission (Kaggle Public LB = 2.51597).

Pure INRAE data ONLY (zero external downloads required — no SIM2, no Météo-France BASE/HOR):
  - Equal climate-zone weighting (c = 1.0) + 2015-2018 vs 2019+ sensor-era alignment + stuck-sensor QC
  - Exact Phase 1 v1 daily & 41-channel 48h hourly physics features (no v4/SIM2 extras)
  - 45% Multi-Resolution GBDTs (2-seed LGBM_ET [0.20], LGBM [0.10], CatBoost [0.04],
    Hourly XGB GPU [0.06], Hourly LGBM [0.05]) +
    55% 48h PyTorch GPU Sequence Models (2-seed ConvBiGRU [0.26] + 2-seed DilatedTCNAttn [0.29],
    epochs=22, hidden=128, dropout=0.18, Joint Daily-L1 + Hourly-BCE Loss + Tail-4 averaging)
  - L1-robust 50/50 Weighted Mean + Weighted Median + conservative boundary snapping (<0.85->0, >23.3->24)

Outputs:
  - `submission_v1.csv` (verified 9,898-row Kaggle submission matching sample_submission.csv)
  - `artifacts/predictions_all_53stations_v1.csv` (validated via official code_kit/run.py::check())
"""
import gc
import os
import sys
import time
import warnings
from typing import Dict, List

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from catboost import CatBoostRegressor

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "team_model"))
sys.path.insert(0, os.path.join(ROOT, "data", "code_kit"))

import features as F
import nn_models as NN
import run as kit_run

DATA_TRAIN = os.path.join(ROOT, "data", "train")
DATA_TEST = os.path.join(ROOT, "data", "test")
SAMPLE_SUB = os.path.join(ROOT, "data", "sample_submission.csv")
OUT_ALL = os.path.join(ROOT, "artifacts", "predictions_all_53stations_v1.csv")
OUT_SUB = os.path.join(ROOT, "submission_v1.csv")

# Exact Phase 1 (v1) 41 hourly sequence channels (pure INRAE, zero v4/SIM2 channels)
V1_SEQ_CHANNELS = [
    "t", "u", "rg", "par_h", "rr", "ws", "vx", "i5", "u8", "u9", "u_ge80",
    "td", "dpd_air", "dpd_grass", "rad_cool", "vpd", "wbd",
    "vpd_wind", "pm_dry", "kt_clear", "par_rg_ratio",
    "wb_std", "wb_sens", "wb_cons",
    "dt_1h", "du_1h", "di5_1h", "ddpd_1h",
    "rr_3h", "rr_6h", "rr_12h", "u_mean_3h", "dpd_g_min_3h", "pm_sum_3h",
    "hr_sin", "hr_cos", "doy_sin", "doy_cos", "is_night", "daylength", "altitude",
]

V1_STATIC_COLS = [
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

V1_HR_MERGE_COLS = [
    "i1n", "i1x", "s1n", "s1x", "s5m", "etpp",
    "d_kt_clear", "d_i1n_minus_tn", "d_dpd_i1n", "d_tm_minus_s1",
    "d_v_north_frac", "d_v_sw_frac",
    "lag1_rr", "lag1_eod_wb", "roll7_rr_sum", "roll7_water_bal",
    "is_modern_era", "is_trans_era",
]

# Tokens belonging strictly to post-v1 feature upgrades (excluded for exact v1 reproduction)
_POST_V1_TOKENS = (
    "sim_", "lag1_sim_", "lead1_",
    "hyst_", "le_pm", "pm_film", "cart_", "rain_decay", "hrs_since_rain",
    "rad_dew_rate", "frost_wet", "u_cal", "ucal", "dpd_air_cal", "dpd_grass_cal", "dpdgc",
    "sp_predawn", "sp_burnoff", "sp_midday", "sp_presunset", "sp_postsunset",
    "hrs_wet_after_sunrise", "hrs_wet_before_sunset", "hrs_pure_dew_hyst", "hrs_le_cond",
    "d_i1n_minus_i5n", "d_i1x_minus_i5x", "d_dew_dominant", "d_rain_share_night", "hrs_since_sunrise",
)


def _weighted_median_rows(mat: np.ndarray, weights: np.ndarray) -> np.ndarray:
    w = np.asarray(weights, dtype=np.float64)
    w /= w.sum() + 1e-12
    out = np.empty(len(mat), dtype=np.float64)
    for i in range(len(mat)):
        idx = np.argsort(mat[i])
        pos = min(int(np.searchsorted(np.cumsum(w[idx]), 0.5)), len(idx) - 1)
        out[i] = mat[i, idx[pos]]
    return out


def main():
    os.makedirs(os.path.dirname(OUT_ALL), exist_ok=True)
    t0 = time.time()
    print("=" * 96)
    print("REPRODUCING v1 MODEL KIT (KAGGLE PUBLIC LB = 2.51597 | PURE INRAE, c=1.0, ZERO EXTERNAL DATA)")
    print("=" * 96, flush=True)

    ds_tr = F.load_dataset(
        DATA_TRAIN, use_physics=True, return_hourly=True, return_sequences=True,
        external_dir=None, use_external_data=False, seq_window=48,
    )
    dy_raw = ds_tr["daily"]
    dy_raw["dh"] = dy_raw["dh"].clip(0.0, 24.0)
    all_seq_ch = list(ds_tr["seq_channels"])
    v1_seq_idx = [all_seq_ch.index(c) for c in V1_SEQ_CHANNELS]

    keep_mask, w_tr = F.compute_regime_weights_and_mask(dy_raw, use_regime_cleaning=True, clim_power=1.0)
    dy_tr = F.add_era_columns(dy_raw, is_predict=False)
    daily_feats = [
        c for c in F.get_daily_feature_columns(dy_tr, include_era=True)
        if not any(tok in c for tok in _POST_V1_TOKENS)
    ]
    tr_idx = np.flatnonzero(keep_mask.values)
    X_tr = dy_tr.iloc[tr_idx][daily_feats]
    y_tr = dy_tr.iloc[tr_idx]["dh"].values.astype(np.float32)
    print(f"[1/4] Loaded train in {time.time()-t0:.1f}s | rows={len(tr_idx):,} | daily_feats={len(daily_feats)} | seq_ch={len(v1_seq_idx)}", flush=True)

    # 1. Daily L1 GBDTs (45% family: LGBM_ET 2-seed, LGBM, CatBoost)
    daily_models: Dict[str, List[object]] = {"lgbm_et": [], "lgbm": [], "catboost": []}
    for sd in [42, 1042]:
        m = lgb.LGBMRegressor(
            objective="mae", extra_trees=True, n_estimators=1400, learning_rate=0.025, num_leaves=95,
            colsample_bytree=0.60, subsample=0.80, subsample_freq=1, min_child_samples=45,
            reg_alpha=1.0, reg_lambda=3.0, random_state=sd, n_jobs=8, verbose=-1,
        )
        m.fit(X_tr, y_tr, sample_weight=w_tr)
        daily_models["lgbm_et"].append(m)

    m_lgb = lgb.LGBMRegressor(
        objective="mae", n_estimators=1200, learning_rate=0.025, num_leaves=63,
        colsample_bytree=0.60, subsample=0.80, subsample_freq=1, min_child_samples=45,
        reg_alpha=1.5, reg_lambda=3.0, random_state=42, n_jobs=8, verbose=-1,
    )
    m_lgb.fit(X_tr, y_tr, sample_weight=w_tr)
    daily_models["lgbm"].append(m_lgb)

    m_cb = CatBoostRegressor(
        loss_function="MAE", iterations=2200, learning_rate=0.035, depth=7,
        l2_leaf_reg=6.0, random_strength=1.5, subsample=0.80, rsm=0.65,
        random_seed=42, thread_count=8, verbose=0,
    )
    m_cb.fit(X_tr, y_tr, sample_weight=w_tr)
    daily_models["catboost"].append(m_cb)
    print(f"[2/4] Daily GBDTs trained ({time.time()-t0:.1f}s elapsed)", flush=True)

    # 2. Hourly 6-min GBDTs (LGBM xentropy + XGBoost GPU logistic)
    hr_df = ds_tr["hourly"]
    hr_merge_cols = [c for c in V1_HR_MERGE_COLS if c in dy_tr.columns]
    hr_full = hr_df.merge(dy_tr[["station_id", "date_j"] + hr_merge_cols], on=["station_id", "date_j"], how="left")
    hr_feat_cols = list(dict.fromkeys([c for c in V1_SEQ_CHANNELS if c in hr_full.columns] + hr_merge_cols))

    dy_key = pd.MultiIndex.from_arrays([dy_raw["station_id"].values, dy_raw["date_j"].values])
    hr_key = pd.MultiIndex.from_arrays([hr_full["station_id"].values, hr_full["date_j"].values])
    hr_to_dy = dy_key.get_indexer(hr_key)
    dy_keep = np.zeros(len(dy_raw), dtype=bool); dy_keep[tr_idx] = True
    dy_w = np.zeros(len(dy_raw), dtype=np.float32); dy_w[tr_idx] = w_tr
    hr_tr_m = (hr_to_dy >= 0) & hr_full["h"].notna().values & dy_keep[np.maximum(hr_to_dy, 0)]

    X_hr = hr_full.loc[hr_tr_m, hr_feat_cols].values.astype(np.float32)
    y_hr = np.clip(hr_full.loc[hr_tr_m, "h"].values.astype(np.float32), 0.0, 1.0)
    w_hr = dy_w[hr_to_dy[hr_tr_m]]

    m_hr_lgb = lgb.LGBMRegressor(
        objective="xentropy", n_estimators=750, learning_rate=0.05, num_leaves=63,
        colsample_bytree=0.75, subsample=0.80, subsample_freq=1, min_child_samples=150,
        reg_alpha=1.0, reg_lambda=3.0, random_state=42, n_jobs=8, verbose=-1,
    )
    m_hr_lgb.fit(X_hr, y_hr, sample_weight=w_hr)

    m_hr_xgb = xgb.XGBRegressor(
        objective="reg:logistic", tree_method="hist",
        device="cuda" if torch.cuda.is_available() else "cpu",
        n_estimators=800, learning_rate=0.045, max_depth=7, min_child_weight=100,
        subsample=0.80, colsample_bytree=0.75, reg_alpha=1.0, reg_lambda=4.0,
        random_state=42, n_jobs=8,
    )
    m_hr_xgb.fit(X_hr, y_hr, sample_weight=w_hr)
    del hr_full, hr_df, X_hr, y_hr, w_hr
    gc.collect()
    print(f"[3/4] Hourly 6-min GBDTs trained ({time.time()-t0:.1f}s elapsed)", flush=True)

    # 3. 48h PyTorch GPU Sequence Models (exact v1: ep=22, hidden=128, drop=0.18, 2 seeds each)
    static_cols = [c for c in V1_STATIC_COLS if c in dy_tr.columns]
    sx_tr = ds_tr["seq_x"][tr_idx][:, :, v1_seq_idx]
    syh_tr = ds_tr["seq_y_h"][tr_idx]
    st_tr = dy_tr.iloc[tr_idx][static_cols].values.astype(np.float32)
    del ds_tr, dy_tr, dy_raw, X_tr
    gc.collect()

    seq_models = []
    for arch, lr_v, wd_v in [("conv_bigru", 1.5e-3, 1.5e-3), ("tcn_attn", 1.2e-3, 2.0e-3)]:
        for sd in [42, 2026]:
            net, scaler, _ = NN.train_sequence_model(
                arch=arch, seq_tr=sx_tr, st_tr=st_tr, y_dh_tr=y_tr, y_h_tr=syh_tr, w_tr=w_tr,
                epochs=22, batch_size=256, lr=lr_v, weight_decay=wd_v,
                hidden=128, dropout=0.18, hourly_loss_weight=0.35, seed=sd,
            )
            seq_models.append({"arch": arch, "model": net.cpu(), "scaler": scaler})
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    del sx_tr, syh_tr, st_tr
    gc.collect()
    print(f"[4/4] All v1 models trained in {(time.time()-t0)/60.0:.2f} min — predicting on test...", flush=True)

    # 4. Predict on test folder & verify with official code_kit/run.py::check()
    ds_te = F.load_dataset(
        DATA_TEST, use_physics=True, return_hourly=True, return_sequences=True,
        external_dir=None, use_external_data=False, seq_window=48,
    )
    dy_te_raw = ds_te["daily"]
    dy_te = F.add_era_columns(dy_te_raw, is_predict=True)
    X_te = dy_te[daily_feats]

    comp_preds: Dict[str, np.ndarray] = {}
    for name, mlist in daily_models.items():
        comp_preds[name] = np.mean([np.clip(m.predict(X_te), 0.0, 24.0) for m in mlist], axis=0).astype(np.float64)
    fallback_p = 0.5 * comp_preds["lgbm_et"] + 0.3 * comp_preds["lgbm"] + 0.2 * comp_preds["catboost"]

    hr_te = ds_te["hourly"].merge(dy_te[["station_id", "date_j"] + hr_merge_cols], on=["station_id", "date_j"], how="left")
    X_hr_te = hr_te[hr_feat_cols].values.astype(np.float32)
    dy_k_te = pd.MultiIndex.from_arrays([dy_te_raw["station_id"].values, dy_te_raw["date_j"].values])
    hr_k_te = pd.MultiIndex.from_arrays([hr_te["station_id"].values, hr_te["date_j"].values])
    h2d_te = dy_k_te.get_indexer(hr_k_te)
    valid_hr = h2d_te >= 0
    for name, mh in [("hr_lgbm", m_hr_lgb), ("hr_xgb", m_hr_xgb)]:
        p_day = fallback_p.copy()
        p_h = np.clip(mh.predict(X_hr_te[valid_hr]), 0.0, 1.0)
        s_df = pd.DataFrame({"dy_idx": h2d_te[valid_hr], "p": p_h}).groupby("dy_idx")["p"].agg(["sum", "count"])
        p_day[s_df.index.values] = np.clip(s_df["sum"].values * (24.0 / np.maximum(s_df["count"].values, 1.0)), 0.0, 24.0)
        comp_preds[name] = p_day

    te_seq_ch = list(ds_te["seq_channels"])
    te_v1_idx = [te_seq_ch.index(c) for c in V1_SEQ_CHANNELS]
    sx_te = ds_te["seq_x"][:, :, te_v1_idx]
    st_te = dy_te[static_cols].values.astype(np.float32)
    arch_p: Dict[str, List[np.ndarray]] = {}
    for entry in seq_models:
        arch_p.setdefault(entry["arch"], []).append(
            NN.predict_sequence_model(entry["model"], entry["scaler"], sx_te, st_te)
        )
        entry["model"] = entry["model"].cpu()
    for arch, plist in arch_p.items():
        comp_preds[arch] = np.mean(plist, axis=0).astype(np.float64)

    # Exact v1 winning ensemble weights (45% GBDTs / 55% DL) + 50/50 Mean+WMed + Snap
    weight_spec = {
        "lgbm": 0.10, "lgbm_et": 0.20, "catboost": 0.04,
        "hr_lgbm": 0.05, "hr_xgb": 0.06,
        "conv_bigru": 0.26, "tcn_attn": 0.29,
    }
    names = list(weight_spec.keys())
    W = np.array([weight_spec[k] for k in names], dtype=np.float64)
    W /= W.sum()
    mat = np.column_stack([comp_preds[k] for k in names])
    p_final = 0.5 * (mat @ W + _weighted_median_rows(mat, W))
    p_final = np.clip(np.nan_to_num(p_final, nan=float(np.nanmedian(fallback_p))), 0.0, 24.0)
    p_final = np.where(p_final > 23.3, 24.0, np.where(p_final < 0.85, 0.0, p_final))

    pred_df = pd.DataFrame({
        "station_id": dy_te_raw["station_id"].astype(str).values,
        "date": dy_te_raw["date_j"].astype(str).values,
        "dh": p_final.astype(np.float64),
    })
    pred_checked = kit_run.check(pred_df, DATA_TEST)
    pred_checked.to_csv(OUT_ALL, index=False)

    sub_tmpl = pd.read_csv(SAMPLE_SUB)
    pred_checked["id"] = pred_checked["station_id"].astype(str) + "_" + pred_checked["date"].astype(str)
    sub = sub_tmpl[["id"]].merge(pred_checked[["id", "dh"]], on="id", how="left")
    assert len(sub) == len(sub_tmpl) and (sub["id"].values == sub_tmpl["id"].values).all()
    assert sub["dh"].notna().all() and np.isfinite(sub["dh"].values).all()
    sub["dh"] = sub["dh"].round(4)
    sub.to_csv(OUT_SUB, index=False)
    print(f"\n[SUCCESS] Verified v1 submission written to {OUT_SUB} ({len(sub)} rows) in {(time.time()-t0)/60.0:.2f} min!")


if __name__ == "__main__":
    main()
