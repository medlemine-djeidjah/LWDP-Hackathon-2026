"""Phase 4 Benchmark (v4): Resumable, per-model-checkpointed Spatial-Temporal CV
under STRICT c=1.0 Equal Climate-Zone Balancing across Hidden Years 2025 & 2023.

Key v4 innovations (all validated strictly OOF across 5 spatial folds x 2 hidden years):
  1. Strict c=1.0 equal climate-zone weighting (matching the 1-station-per-climate Public & Private LB).
  2. Fold-calibrated 14-parameter 3-Quantile Physical Canopy ODE with measured grass i5 cooling,
     station-intrinsic rainy-night hygrometer ceiling self-calibration (u_cal), and signed
     Penman-Monteith latent heat flux (le_pm) -> fed cleanly to Daily & Hourly GBDTs (zero DL leakage).
  3. Multi-Resolution GBDT Suite (Daily L1: LGBM_ET, LGBM, CatBoost, XGB_L1_GPU;
     Hourly 6-min + ODE trajectories: Hourly_XGB_GPU, Hourly_LGBM, Hourly_CatBoost_GPU).
  4. Three Distinct Spatially-Regularized PyTorch GPU Sequence Families on clean 41ch physics:
     - ConvBiGRUNet (48h NoTAP + 48h TAP)
     - SEConvBiLSTMNet (48h TAP: Squeeze-and-Excitation Multi-Scale CNN + BiLSTM)
     - DilatedTCNAttnNet (48h TAP + 72h centered TAP + controlled 72h Pure-SIM2 test)
     with Temporal Attention Pooling Daily-L1 Residual + Boundary Probability Heads.
  5. Threshold-Free Joint (LGBM + CatBoost + Sequence-DL) Bayes-Optimal [0, 24] Hurdle Calibration
     (exact L1 conditional median theorem: snap to 0 iff P(dh==0)>=0.50, to 24 iff P(dh>=23.8)>=0.50).
"""
import gc
import json
import os
import sys
import time
import warnings
from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from catboost import CatBoost, CatBoostClassifier, CatBoostRegressor
from scipy.optimize import minimize

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "team_model"))

import features as F
import nn_models as NN
import physics_ode as ODE

DATA_TRAIN = os.path.join(ROOT, "data", "train")
EXT_DIR = os.path.join(ROOT, "external_data")
ART_DIR = os.path.join(ROOT, "artifacts")
CACHE_DIR = os.path.join(ART_DIR, "v4_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

VAL_YEARS = [2025, 2023]
N_THREADS = min(os.cpu_count() or 8, 12)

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
    "tm_anom_7d", "um_anom_7d", "carryover_wet", "is_modern_era", "is_trans_era",
]

STATIC_PURE_SIM2 = [
    "sim_net_lw_mean", "sim_sky_emissivity", "sim_swi", "sim_sswi_10j",
    "sim_evap_frac", "sim_snow_precip_frac", "sim_hteurneige", "sim_q",
    "lag1_sim_net_lw_mean", "lag1_sim_swi",
]

V1_HR_MERGE_COLS = [
    "i1n", "i1x", "s1n", "s1x", "s5m", "etpp",
    "d_kt_clear", "d_i1n_minus_tn", "d_dpd_i1n", "d_tm_minus_s1",
    "d_v_north_frac", "d_v_sw_frac",
    "lag1_rr", "lag1_eod_wb", "roll7_rr_sum", "roll7_water_bal",
    "is_modern_era", "is_trans_era",
]

ODE_DAILY_COLS = [
    "cal_ode_q50_sum", "cal_ode_q70_sum", "cal_ode_q30_sum", "cal_ode_iqr",
    "cal_ode_q50_night", "cal_ode_q50_morn", "cal_ode_q50_aft", "cal_ode_q50_eve",
    "cal_ode_q50_max", "cal_ode_q50_min", "cal_ode_q50_gt05",
    "cal_ode_burnoff_hr", "cal_ode_onset_hr", "cal_ode_eod",
]

POST_V1_TOKENS = (
    "sim_", "lag1_sim_", "lead1_",
    "hyst_", "le_pm", "pm_film", "cart_", "rain_decay", "hrs_since_rain",
    "rad_dew_rate", "frost_wet", "u_cal", "ucal", "dpd_air_cal", "dpd_grass_cal", "dpdgc",
    "sp_predawn", "sp_burnoff", "sp_midday", "sp_presunset", "sp_postsunset",
    "hrs_wet_after_sunrise", "hrs_wet_before_sunset", "hrs_pure_dew_hyst", "hrs_le_cond",
    "d_i1n_minus_i5n", "d_i1x_minus_i5x", "d_dew_dominant", "d_rain_share_night", "hrs_since_sunrise",
)


def eval_oof(df_meta: pd.DataFrame, preds: np.ndarray) -> Tuple[float, float, float, Dict[str, float]]:
    p = np.clip(preds, 0.0, 24.0)
    ae = np.abs(df_meta["dh"].values - p)
    overall = float(ae.mean())
    bias = float((p - df_meta["dh"].values).mean())
    by_c = pd.DataFrame({"c": df_meta["climate"].values, "ae": ae}).groupby("c")["ae"].mean().to_dict()
    clim = float(np.mean(list(by_c.values())))
    return clim, overall, bias, {k: round(float(v), 4) for k, v in sorted(by_c.items())}


def weighted_median_rows(mat: np.ndarray, weights: np.ndarray) -> np.ndarray:
    w = np.asarray(weights, dtype=np.float64)
    w = w / (w.sum() + 1e-12)
    out = np.empty(len(mat), dtype=np.float64)
    for i in range(len(mat)):
        row = mat[i]
        idx = np.argsort(row)
        pos = min(int(np.searchsorted(np.cumsum(w[idx]), 0.5)), len(idx) - 1)
        out[i] = row[idx[pos]]
    return out


def optimize_l1_weights(pred_matrix: np.ndarray, y_true: np.ndarray, sample_w: np.ndarray) -> np.ndarray:
    m = pred_matrix.shape[1]
    w0 = np.ones(m, dtype=np.float64) / m
    sw = sample_w / (sample_w.sum() + 1e-12)

    def obj(w):
        p = np.clip(pred_matrix @ w, 0.0, 24.0)
        return float(np.sum(sw * np.abs(y_true - p))) + 0.002 * float(np.sum(w ** 2))

    res = minimize(
        obj, w0, method="SLSQP",
        bounds=[(0.0, 1.0)] * m,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
        options={"maxiter": 250, "ftol": 1e-7},
    )
    w = np.maximum(res.x, 0.0)
    return w / (w.sum() + 1e-12)


def cache_path(name: str) -> str:
    return os.path.join(CACHE_DIR, f"{name}.npz")


def load_cached(name: str) -> Optional[Dict[str, np.ndarray]]:
    p = cache_path(name)
    if os.path.exists(p):
        d = np.load(p)
        return {k: d[k] for k in d.files}
    return None


def save_cached(name: str, payload: Dict[str, np.ndarray]) -> None:
    np.savez_compressed(cache_path(name), **payload)


def print_row(name: str, dy: pd.DataFrame, vm_map: Dict[int, np.ndarray], preds_by_yr: Dict[int, np.ndarray], sec: float = 0.0, tag: str = ""):
    c25, a25, b25, _ = eval_oof(dy.loc[vm_map[2025]], preds_by_yr[2025])
    c23, a23, b23, _ = eval_oof(dy.loc[vm_map[2023]], preds_by_yr[2023])
    avg_c = 0.5 * (c25 + c23)
    avg_a = 0.5 * (a25 + a23)
    t_str = f" | {sec:4.0f}s" if sec > 0 else " | cache"
    print(
        f"  {name:28s} | 2025: c={c25:.4f} a={a25:.4f} b={b25:+.3f} "
        f"| 2023: c={c23:.4f} a={a23:.4f} b={b23:+.3f} "
        f"| AVG_c={avg_c:.4f} AVG_a={avg_a:.4f}{t_str} {tag}",
        flush=True,
    )
    return avg_c, avg_a


def main():
    t0 = time.time()
    print("=" * 116)
    print("PHASE 4 BENCHMARK (v4): STRICT c=1.0 + CalibratedI5ODE + 3-FAMILY TAP DL + HOURLY CATBOOST + JOINT BAYES HURDLE")
    print("=" * 116, flush=True)

    has_ext = os.path.isdir(EXT_DIR) and os.path.exists(os.path.join(EXT_DIR, "sim2"))
    ds = F.load_dataset(
        DATA_TRAIN, use_physics=True, return_hourly=True, return_sequences=True,
        external_dir=EXT_DIR if has_ext else None, use_external_data=has_ext, seq_window=72,
    )
    dy = ds["daily"]
    dy["dh"] = dy["dh"].clip(0.0, 24.0)
    seq72 = ds["seq_x"]
    seq48 = seq72[:, :48, :]
    seq_yh = ds["seq_y_h"]
    seq_ch = list(ds["seq_channels"])
    hr_df = ds["hourly"]
    has_sim2 = bool(ds.get("has_sim2", False))
    print(f"[LOAD] {time.time()-t0:.1f}s | daily={dy.shape} | seq72={seq72.shape} | hourly={hr_df.shape} | has_sim2={has_sim2}", flush=True)

    dy_tr = F.add_era_columns(dy, is_predict=False)
    dy_va = F.add_era_columns(dy, is_predict=True)

    all_daily_feats = F.get_daily_feature_columns(dy_tr, include_era=True)
    feats_v1_pure = [c for c in all_daily_feats if not any(tok in c for tok in POST_V1_TOKENS)]
    sim2_daily_cols = [c for c in all_daily_feats if c.startswith(("sim_", "lag1_sim_"))]
    feats_v1_plus_sim2 = feats_v1_pure + sim2_daily_cols
    print(f"[FEATS] pure_v1={len(feats_v1_pure)} (+14 Cal_i5_ODE = {len(feats_v1_pure)+14}) | +SIM2={len(feats_v1_plus_sim2)+14}", flush=True)

    # Precompute strict spatial-temporal fold splits under exact c=1.0
    vm_map: Dict[int, np.ndarray] = {}
    fold_idx: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for vy in VAL_YEARS:
        vm = (dy["year"].values == vy) & (~dy["is_overseas"].values) & dy["dh"].notna().values
        vm_map[vy] = vm
        for f in range(5):
            tr_m = (dy["fold"].values != f) & (dy["year"].values <= 2023 if vy == 2025 else dy["year"].values != vy)
            va_m = (dy["fold"].values == f) & vm
            cand = dy.loc[tr_m]
            keep, w = F.compute_regime_weights_and_mask(cand, use_regime_cleaning=True, clim_power=1.0)
            fold_idx[(vy, f)] = (cand.index[keep].values, np.flatnonzero(va_m), w)

    # =========================================================================
    # STEP 1: Fit/cache 14-Param CalibratedI5CanopyODE per (vy, fold)
    # =========================================================================
    ode_state_path = os.path.join(CACHE_DIR, "ode_states.pt")
    t1 = time.time()
    ode_cache: Dict[Tuple[int, int], ODE.CalibratedI5CanopyODE] = {}
    if os.path.exists(ode_state_path):
        st_dict = torch.load(ode_state_path, map_location="cpu", weights_only=True)
        for k_str, sd in st_dict.items():
            vy_s, f_s = k_str.split("_")
            m = ODE.CalibratedI5CanopyODE(3)
            m.load_state_dict(sd)
            m.eval()
            ode_cache[(int(vy_s), int(f_s))] = m
        print(f"[ODE] Loaded 10 cached CalibratedI5ODE models from {ode_state_path}", flush=True)
    else:
        st_dict = {}
        for vy in VAL_YEARS:
            for f in range(5):
                ti, _, w = fold_idx[(vy, f)]
                mod = dy.iloc[ti]["year"].values >= 2019
                ode = ODE.fit_inrae_i5_ode(seq48[ti[mod]], seq_ch, seq_yh[ti[mod]], w[mod], epochs=45, seed=42 + f)
                ode_cache[(vy, f)] = ode
                st_dict[f"{vy}_{f}"] = ode.state_dict()
        torch.save(st_dict, ode_state_path)
        print(f"[ODE] Fitted & cached 10 CalibratedI5ODE models in {time.time()-t1:.1f}s", flush=True)

    # Precompute daily ODE dicts per fold (super fast ~0.4s per fold on GPU!) so all GBDTs share them
    ode_pred_cache: Dict[Tuple[int, int], Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]] = {}
    ode_oof: Dict[int, np.ndarray] = {}
    for vy in VAL_YEARS:
        fp = np.zeros(len(dy), dtype=np.float32)
        for f in range(5):
            ti, vi, _ = fold_idx[(vy, f)]
            od_tr = ODE.predict_inrae_i5_ode(ode_cache[(vy, f)], seq48[ti], seq_ch)
            od_va = ODE.predict_inrae_i5_ode(ode_cache[(vy, f)], seq48[vi], seq_ch)
            ode_pred_cache[(vy, f)] = (od_tr, od_va)
            fp[vi] = od_va["cal_ode_q50_sum"]
        ode_oof[vy] = fp[vm_map[vy]]
    print("\n--- PURE PHYSICS BENCHMARK (14-Param CalibratedI5ODE, 100% OOF, c=1.0) ---", flush=True)
    print_row("CalibratedI5ODE_PurePhys", dy, vm_map, ode_oof)

    all_oof: Dict[str, Dict[int, np.ndarray]] = {}
    hurdle_p0: Dict[str, Dict[int, np.ndarray]] = {}
    hurdle_p24: Dict[str, Dict[int, np.ndarray]] = {}

    # =========================================================================
    # STEP 2: Daily L1 GBDTs (v1_324 + 14 Cal_i5_ODE) + Controlled SIM2 Test
    # =========================================================================
    print("\n--- DAILY L1 GBDTs (v1_324 + 14 CalibratedI5ODE, STRICT c=1.0) ---", flush=True)

    def run_daily_gbdt(name: str, builder_fn, feat_list: List[str]):
        c = load_cached(name)
        if c is not None:
            all_oof[name] = {2025: c["p2025"], 2023: c["p2023"]}
            print_row(name, dy, vm_map, all_oof[name])
            return
        ts = time.time()
        res_yr = {}
        for vy in VAL_YEARS:
            fp = np.zeros(len(dy), dtype=np.float32)
            if "v4_LGBM_ET" in all_oof:
                fp[vm_map[vy]] = all_oof["v4_LGBM_ET"][vy]
            for f in range(5):
                ti, vi, w = fold_idx[(vy, f)]
                od_tr, od_va = ode_pred_cache[(vy, f)]
                Xtr = dy_tr.iloc[ti][feat_list].copy()
                Xva = dy_va.iloc[vi][feat_list].copy()
                for oc in ODE_DAILY_COLS:
                    Xtr[oc] = od_tr[oc]
                    Xva[oc] = od_va[oc]
                ytr = dy["dh"].values[ti]
                fp[vi] = np.clip(builder_fn(f, Xtr, ytr, w, Xva), 0.0, 24.0)
            res_yr[vy] = fp[vm_map[vy]]
        save_cached(name, {"p2025": res_yr[2025], "p2023": res_yr[2023]})
        all_oof[name] = res_yr
        print_row(name, dy, vm_map, res_yr, sec=time.time() - ts)

    def _fit_lgbm_et(f, Xtr, ytr, w, Xva):
        m = lgb.LGBMRegressor(
            objective="mae", extra_trees=True, n_estimators=1400, learning_rate=0.025, num_leaves=95,
            colsample_bytree=0.55, subsample=0.80, subsample_freq=1, min_child_samples=40,
            reg_alpha=1.2, reg_lambda=3.5, random_state=142 + f, n_jobs=N_THREADS, verbose=-1,
        )
        m.fit(Xtr, ytr, sample_weight=w)
        return m.predict(Xva)

    def _fit_lgbm(f, Xtr, ytr, w, Xva):
        m = lgb.LGBMRegressor(
            objective="mae", n_estimators=1200, learning_rate=0.025, num_leaves=63,
            colsample_bytree=0.55, subsample=0.80, subsample_freq=1, min_child_samples=45,
            reg_alpha=1.5, reg_lambda=4.0, random_state=42 + f, n_jobs=N_THREADS, verbose=-1,
        )
        m.fit(Xtr, ytr, sample_weight=w)
        return m.predict(Xva)

    def _fit_catboost(f, Xtr, ytr, w, Xva):
        m = CatBoostRegressor(
            loss_function="MAE", iterations=2200, learning_rate=0.035, depth=7,
            l2_leaf_reg=6.0, random_strength=1.5, subsample=0.80, rsm=0.60,
            random_seed=42 + f, thread_count=N_THREADS, verbose=0,
        )
        m.fit(Xtr, ytr, sample_weight=w)
        return m.predict(Xva)

    def _fit_xgb_l1(f, Xtr, ytr, w, Xva):
        m = xgb.XGBRegressor(
            objective="reg:absoluteerror", tree_method="hist",
            device="cuda" if torch.cuda.is_available() else "cpu",
            n_estimators=1400, learning_rate=0.025, max_depth=7, min_child_weight=50,
            subsample=0.80, colsample_bytree=0.55, reg_alpha=1.5, reg_lambda=4.0,
            random_state=42 + f, n_jobs=N_THREADS,
        )
        m.fit(Xtr.values.astype(np.float32), ytr, sample_weight=w)
        return m.predict(Xva.values.astype(np.float32))

    run_daily_gbdt("v4_LGBM_ET", _fit_lgbm_et, feats_v1_pure)
    run_daily_gbdt("v4_LGBM", _fit_lgbm, feats_v1_pure)
    run_daily_gbdt("v4_CatBoost", _fit_catboost, feats_v1_pure)
    run_daily_gbdt("v4_XGB_L1", _fit_xgb_l1, feats_v1_pure)
    if has_sim2:
        run_daily_gbdt("v4_LGBM_ET_SIM2", _fit_lgbm_et, feats_v1_plus_sim2)

    # =========================================================================
    # STEP 3: Bayes-Optimal [0, 24] Hurdle Classifiers (LGBM + CatBoost GPU)
    # =========================================================================
    print("\n--- BAYES-OPTIMAL [0, 24] HURDLE CLASSIFIERS (LGBM + CATBOOST, c=1.0) ---", flush=True)
    for hname, kind in [("v4_Hurdle_LGBM", "lgb"), ("v4_Hurdle_CatBoost", "cb")]:
        c = load_cached(hname)
        if c is not None:
            hurdle_p0[hname] = {2025: c["p0_2025"], 2023: c["p0_2023"]}
            hurdle_p24[hname] = {2025: c["p24_2025"], 2023: c["p24_2023"]}
            print(f"  {hname:28s} | loaded from cache", flush=True)
            continue
        ts = time.time()
        p0_yr, p24_yr = {}, {}
        for vy in VAL_YEARS:
            fp0 = np.zeros(len(dy), dtype=np.float32)
            fp24 = np.zeros(len(dy), dtype=np.float32)
            for f in range(5):
                ti, vi, w = fold_idx[(vy, f)]
                od_tr, od_va = ode_pred_cache[(vy, f)]
                Xtr = dy_tr.iloc[ti][feats_v1_pure].copy()
                Xva = dy_va.iloc[vi][feats_v1_pure].copy()
                for oc in ODE_DAILY_COLS:
                    Xtr[oc] = od_tr[oc]
                    Xva[oc] = od_va[oc]
                ytr = dy["dh"].values[ti]
                y0 = (ytr <= 1e-4).astype(int)
                y24 = (ytr >= 23.8).astype(int)
                if kind == "lgb":
                    c0 = lgb.LGBMClassifier(
                        objective="binary", n_estimators=550, learning_rate=0.03, num_leaves=47,
                        colsample_bytree=0.55, subsample=0.80, subsample_freq=1, min_child_samples=60,
                        reg_alpha=1.5, reg_lambda=4.0, random_state=42 + f, n_jobs=N_THREADS, verbose=-1,
                    )
                    c0.fit(Xtr, y0, sample_weight=w)
                    fp0[vi] = c0.predict_proba(Xva)[:, 1]
                    c24 = lgb.LGBMClassifier(
                        objective="binary", n_estimators=400, learning_rate=0.03, num_leaves=31,
                        colsample_bytree=0.55, subsample=0.80, subsample_freq=1, min_child_samples=60,
                        reg_alpha=1.5, reg_lambda=4.0, random_state=142 + f, n_jobs=N_THREADS, verbose=-1,
                    )
                    c24.fit(Xtr, y24, sample_weight=w)
                    fp24[vi] = c24.predict_proba(Xva)[:, 1]
                else:
                    Xtr_f = Xtr.values.astype(np.float32)
                    Xva_f = Xva.values.astype(np.float32)
                    c0 = CatBoostClassifier(
                        loss_function="Logloss", task_type="GPU" if torch.cuda.is_available() else "CPU",
                        iterations=1200, learning_rate=0.035, depth=6, l2_leaf_reg=6.0,
                        random_seed=42 + f, verbose=0,
                    )
                    c0.fit(Xtr_f, y0, sample_weight=w)
                    fp0[vi] = c0.predict_proba(Xva_f)[:, 1]
                    c24 = CatBoostClassifier(
                        loss_function="Logloss", task_type="GPU" if torch.cuda.is_available() else "CPU",
                        iterations=900, learning_rate=0.035, depth=6, l2_leaf_reg=6.0,
                        random_seed=142 + f, verbose=0,
                    )
                    c24.fit(Xtr_f, y24, sample_weight=w)
                    fp24[vi] = c24.predict_proba(Xva_f)[:, 1]
            p0_yr[vy] = fp0[vm_map[vy]]
            p24_yr[vy] = fp24[vm_map[vy]]
        save_cached(hname, {"p0_2025": p0_yr[2025], "p0_2023": p0_yr[2023], "p24_2025": p24_yr[2025], "p24_2023": p24_yr[2023]})
        hurdle_p0[hname] = p0_yr
        hurdle_p24[hname] = p24_yr
        # Check quick AUC/Brier accuracy on 2025
        y0_25 = (dy.loc[vm_map[2025], "dh"].values <= 1e-4).astype(float)
        brier = float(np.mean((p0_yr[2025] - y0_25) ** 2))
        print(f"  {hname:28s} | 2025 P(dh==0) Brier={brier:.4f} | mean(P0)={p0_yr[2025].mean():.3f} vs true={y0_25.mean():.3f} | {time.time()-ts:.0f}s", flush=True)

    # =========================================================================
    # STEP 4: Hourly 6-Minute GBDTs (+ Hourly CalibratedI5ODE Trajectories!)
    # =========================================================================
    print("\n--- HOURLY 6-MIN GBDTs (+ CalibratedI5ODE HOURLY TRAJECTORIES, c=1.0) ---", flush=True)
    need_hr_run = any(load_cached(n) is None for n in ["v4_Hourly_XGB", "v4_Hourly_LGBM", "v4_Hourly_CatBoost"])
    if need_hr_run:
        hr_merge_cols = [c for c in V1_HR_MERGE_COLS if c in dy_tr.columns]
        # Build hourly matrix aligned to daily row indices (hr_to_dy) and hour index (0..23)
        hr_tr_full = hr_df.merge(dy_tr[["station_id", "date_j"] + hr_merge_cols], on=["station_id", "date_j"], how="left")
        hr_va_full = hr_df.merge(dy_va[["station_id", "date_j"] + hr_merge_cols], on=["station_id", "date_j"], how="left")
        hr_base_cols = list(dict.fromkeys([c for c in V1_SEQ_CHANNELS if c in hr_tr_full.columns] + hr_merge_cols))
        X_hr_tr_base = hr_tr_full[hr_base_cols].values.astype(np.float32)
        X_hr_va_base = hr_va_full[hr_base_cols].values.astype(np.float32)
        y_hr_all = np.clip(hr_df["h"].values.astype(np.float32), 0.0, 1.0)
        hr_valid_y = hr_df["h"].notna().values
        hr_hour_idx = np.clip(hr_df["heure"].values.astype(np.int32) - 1, 0, 23)

        dy_key = pd.MultiIndex.from_arrays([dy["station_id"].values, dy["date_j"].values])
        hr_key = pd.MultiIndex.from_arrays([hr_df["station_id"].values, hr_df["date_j"].values])
        hr_to_dy = dy_key.get_indexer(hr_key)
        del hr_tr_full, hr_va_full
        gc.collect()

    for hname, hkind in [("v4_Hourly_XGB", "xgb"), ("v4_Hourly_LGBM", "lgb"), ("v4_Hourly_CatBoost", "cb")]:
        c = load_cached(hname)
        if c is not None:
            all_oof[hname] = {2025: c["p2025"], 2023: c["p2023"]}
            print_row(hname, dy, vm_map, all_oof[hname])
            continue
        ts = time.time()
        res_yr = {}
        for vy in VAL_YEARS:
            fp = np.zeros(len(dy), dtype=np.float32)
            if "v4_LGBM_ET" in all_oof:
                fp[vm_map[vy]] = all_oof["v4_LGBM_ET"][vy]
            for f in range(5):
                ti, vi, w = fold_idx[(vy, f)]
                od_tr, od_va = ode_pred_cache[(vy, f)]

                # Map fold daily rows -> position in ti/vi so we can attach exact hourly ODE q50/q70/q30!
                tr_pos = np.full(len(dy), -1, dtype=np.int32)
                tr_pos[ti] = np.arange(len(ti), dtype=np.int32)
                va_pos = np.full(len(dy), -1, dtype=np.int32)
                va_pos[vi] = np.arange(len(vi), dtype=np.int32)

                safe_h2d = np.maximum(hr_to_dy, 0)
                m_tr = (hr_to_dy >= 0) & hr_valid_y & (tr_pos[safe_h2d] >= 0)
                m_va = (hr_to_dy >= 0) & (va_pos[safe_h2d] >= 0)

                p_tr = tr_pos[hr_to_dy[m_tr]]
                h_tr = hr_hour_idx[m_tr]
                ode_h_tr = np.column_stack([
                    od_tr["hourly_q50"][p_tr, h_tr],
                    od_tr["hourly_q70"][p_tr, h_tr],
                    od_tr["hourly_q30"][p_tr, h_tr],
                ]).astype(np.float32)

                p_va = va_pos[hr_to_dy[m_va]]
                h_va = hr_hour_idx[m_va]
                ode_h_va = np.column_stack([
                    od_va["hourly_q50"][p_va, h_va],
                    od_va["hourly_q70"][p_va, h_va],
                    od_va["hourly_q30"][p_va, h_va],
                ]).astype(np.float32)

                Xtr_h = np.hstack([X_hr_tr_base[m_tr], ode_h_tr])
                Xva_h = np.hstack([X_hr_va_base[m_va], ode_h_va])
                ytr_h = y_hr_all[m_tr]
                wtr_h = w[p_tr]

                if hkind == "xgb":
                    mh = xgb.XGBRegressor(
                        objective="reg:logistic", tree_method="hist",
                        device="cuda" if torch.cuda.is_available() else "cpu",
                        n_estimators=850, learning_rate=0.045, max_depth=7, min_child_weight=100,
                        subsample=0.80, colsample_bytree=0.75, reg_alpha=1.0, reg_lambda=4.0,
                        random_state=42 + f, n_jobs=N_THREADS,
                    )
                    mh.fit(Xtr_h, ytr_h, sample_weight=wtr_h)
                    p_h = np.clip(mh.predict(Xva_h), 0.0, 1.0)
                elif hkind == "lgb":
                    mh = lgb.LGBMRegressor(
                        objective="xentropy", n_estimators=750, learning_rate=0.05, num_leaves=63,
                        colsample_bytree=0.75, subsample=0.80, subsample_freq=1, min_child_samples=150,
                        reg_alpha=1.0, reg_lambda=3.0, random_state=42 + f, n_jobs=N_THREADS, verbose=-1,
                    )
                    mh.fit(Xtr_h, ytr_h, sample_weight=wtr_h)
                    p_h = np.clip(mh.predict(Xva_h), 0.0, 1.0)
                else:
                    mh = CatBoost({
                        "loss_function": "CrossEntropy",
                        "task_type": "GPU" if torch.cuda.is_available() else "CPU",
                        "iterations": 1500, "learning_rate": 0.05, "depth": 7,
                        "l2_leaf_reg": 6.0, "random_seed": 42 + f, "verbose": 0,
                    })
                    mh.fit(Xtr_h, ytr_h, sample_weight=wtr_h)
                    p_h = np.clip(mh.predict(Xva_h, prediction_type="Probability")[:, 1], 0.0, 1.0)

                s_df = pd.DataFrame({"dy_idx": hr_to_dy[m_va], "p": p_h}).groupby("dy_idx")["p"].agg(["sum", "count"])
                fp[s_df.index.values] = np.clip(s_df["sum"].values * (24.0 / np.maximum(s_df["count"].values, 1.0)), 0.0, 24.0)
                del Xtr_h, Xva_h
            res_yr[vy] = fp[vm_map[vy]]
        save_cached(hname, {"p2025": res_yr[2025], "p2023": res_yr[2023]})
        all_oof[hname] = res_yr
        print_row(hname, dy, vm_map, res_yr, sec=time.time() - ts)

    # Free hourly DataFrame before PyTorch GPU training
    del hr_df
    if need_hr_run:
        del X_hr_tr_base, X_hr_va_base, y_hr_all
    gc.collect()

    # =========================================================================
    # STEP 5: 3-Family Spatially-Regularized Sequence DL (Strict c=1.0)
    # =========================================================================
    print("\n--- 3-FAMILY SEQUENCE DL (CLEAN 41ch + TAP + SEConvBiLSTM + 72h, STRICT c=1.0) ---", flush=True)
    v1_ch_idx = [seq_ch.index(c) for c in V1_SEQ_CHANNELS]
    sim2_b_idx = [seq_ch.index(c) for c in F.SIM2_SEQ_BROADCAST_COLS if c in seq_ch]
    st_v1_cols = [c for c in V1_STATIC_COLS if c in dy_tr.columns]
    st_s2_cols = st_v1_cols + [c for c in STATIC_PURE_SIM2 if c in dy_tr.columns]

    st_tr_v1 = dy_tr[st_v1_cols].values.astype(np.float32)
    st_va_v1 = dy_va[st_v1_cols].values.astype(np.float32)
    st_tr_s2 = dy_tr[st_s2_cols].values.astype(np.float32)
    st_va_s2 = dy_va[st_s2_cols].values.astype(np.float32)

    dl_specs = [
        # (name, arch, win, use_sim2, use_tap, epochs, lr, wd, hidden, drop, seed_base)
        ("v4_ConvBiGRU_48h_NoTAP",   "conv_bigru",     48, False, False, 10, 1.5e-3, 4.5e-3, 128, 0.25, 42),
        ("v4_ConvBiGRU_48h_TAP",     "conv_bigru",     48, False, True,  11, 1.4e-3, 4.5e-3, 128, 0.25, 142),
        ("v4_SEConvBiLSTM_48h_TAP",  "se_conv_bilstm", 48, False, True,  11, 1.4e-3, 4.5e-3, 128, 0.25, 242),
        ("v4_TCN_Attn_48h_TAP",      "tcn_attn",       48, False, True,  13, 1.2e-3, 4.0e-3, 128, 0.23, 342),
        ("v4_TCN_Attn_72h_TAP",      "tcn_attn",       72, False, True,  12, 1.2e-3, 4.0e-3, 128, 0.24, 442),
    ]
    if has_sim2 and sim2_b_idx:
        dl_specs.append(
            ("v4_TCN_Attn_72h_TAP_SIM2", "tcn_attn",   72, True,  True,  12, 1.2e-3, 4.0e-3, 128, 0.24, 542)
        )

    for dname, arch, win, use_s2, use_tap, ep, lr_v, wd_v, hid, dr, sbase in dl_specs:
        c = load_cached(dname)
        if c is not None:
            all_oof[dname] = {2025: c["p2025"], 2023: c["p2023"]}
            if "p0_2025" in c:
                hurdle_p0[dname] = {2025: c["p0_2025"], 2023: c["p0_2023"]}
                hurdle_p24[dname] = {2025: c["p24_2025"], 2023: c["p24_2023"]}
            print_row(dname, dy, vm_map, all_oof[dname])
            continue

        ts = time.time()
        ch_idx = v1_ch_idx + sim2_b_idx if use_s2 else v1_ch_idx
        sx_all = seq72[:, :win, ch_idx]
        st_tr_m = st_tr_s2 if use_s2 else st_tr_v1
        st_va_m = st_va_s2 if use_s2 else st_va_v1

        res_yr, p0_yr, p24_yr = {}, {}, {}
        for vy in VAL_YEARS:
            fp = np.zeros(len(dy), dtype=np.float32)
            fp0 = np.zeros(len(dy), dtype=np.float32)
            fp24 = np.zeros(len(dy), dtype=np.float32)
            for f in range(5):
                ti, vi, w = fold_idx[(vy, f)]
                net, scaler, _ = NN.train_sequence_model(
                    arch=arch, seq_tr=sx_all[ti], st_tr=st_tr_m[ti], y_dh_tr=dy["dh"].values[ti],
                    y_h_tr=seq_yh[ti], w_tr=w, epochs=ep, batch_size=256, lr=lr_v,
                    weight_decay=wd_v, hidden=hid, dropout=dr, hourly_loss_weight=0.35,
                    noise_std=0.02, use_tap_head=use_tap, boundary_loss_weight=0.12 if use_tap else 0.0,
                    seed=sbase + f,
                )
                dh_p, _, bp0, bp24 = NN.predict_sequence_with_boundary(net, scaler, sx_all[vi], st_va_m[vi])
                fp[vi] = dh_p
                if bp0 is not None:
                    fp0[vi] = bp0
                    fp24[vi] = bp24
                del net
                torch.cuda.empty_cache()
            res_yr[vy] = fp[vm_map[vy]]
            if use_tap:
                p0_yr[vy] = fp0[vm_map[vy]]
                p24_yr[vy] = fp24[vm_map[vy]]

        payload = {"p2025": res_yr[2025], "p2023": res_yr[2023]}
        if use_tap:
            payload.update({"p0_2025": p0_yr[2025], "p0_2023": p0_yr[2023], "p24_2025": p24_yr[2025], "p24_2023": p24_yr[2023]})
            hurdle_p0[dname] = p0_yr
            hurdle_p24[dname] = p24_yr
        save_cached(dname, payload)
        all_oof[dname] = res_yr
        print_row(dname, dy, vm_map, res_yr, sec=time.time() - ts)

    # =========================================================================
    # STEP 6: Full Ensemble & Joint Bayes-Optimal Hurdle Analysis (Zero Leakage)
    # =========================================================================
    print("\n" + "=" * 116)
    print("ENSEMBLE & JOINT BAYES-OPTIMAL [0, 24] HURDLE EVALUATION (STRICT c=1.0)")
    print("=" * 116, flush=True)

    # Pure INRAE v4 balanced ensemble (~44% Multi-Res GBDTs / ~56% 3-Family Sequence DL)
    pure_spec = {
        "v4_LGBM_ET": 0.13,
        "v4_LGBM": 0.08,
        "v4_CatBoost": 0.06,
        "v4_XGB_L1": 0.05,
        "v4_Hourly_XGB": 0.04,
        "v4_Hourly_LGBM": 0.04,
        "v4_Hourly_CatBoost": 0.04,
        "v4_ConvBiGRU_48h_NoTAP": 0.10,
        "v4_ConvBiGRU_48h_TAP": 0.10,
        "v4_SEConvBiLSTM_48h_TAP": 0.10,
        "v4_TCN_Attn_48h_TAP": 0.13,
        "v4_TCN_Attn_72h_TAP": 0.13,
    }
    sim2_spec = dict(pure_spec)
    if "v4_TCN_Attn_72h_TAP_SIM2" in all_oof:
        sim2_spec["v4_TCN_Attn_72h_TAP"] = 0.07
        sim2_spec["v4_TCN_Attn_72h_TAP_SIM2"] = 0.06
    if "v4_LGBM_ET_SIM2" in all_oof:
        sim2_spec["v4_LGBM_ET"] = 0.07
        sim2_spec["v4_LGBM_ET_SIM2"] = 0.06

    def eval_spec(label: str, spec: Dict[str, float], dl_hurdle_keys: List[str]):
        active = [k for k in spec if k in all_oof]
        W = np.array([spec[k] for k in active], dtype=np.float64)
        W /= W.sum()
        p_mean_yr, p_mw_yr, p_snap_yr, p_hurd_yr = {}, {}, {}, {}
        for vy in VAL_YEARS:
            mat = np.column_stack([all_oof[k][vy] for k in active])
            pm = mat @ W
            pmw = 0.5 * (pm + weighted_median_rows(mat, W))
            psnap = np.where(pmw > 23.3, 24.0, np.where(pmw < 0.85, 0.0, pmw))

            g_p0 = 0.5 * hurdle_p0["v4_Hurdle_LGBM"][vy] + 0.5 * hurdle_p0["v4_Hurdle_CatBoost"][vy]
            g_p24 = 0.5 * hurdle_p24["v4_Hurdle_LGBM"][vy] + 0.5 * hurdle_p24["v4_Hurdle_CatBoost"][vy]
            d_p0 = np.mean([hurdle_p0[k][vy] for k in dl_hurdle_keys if k in hurdle_p0], axis=0)
            d_p24 = np.mean([hurdle_p24[k][vy] for k in dl_hurdle_keys if k in hurdle_p24], axis=0)
            j_p0 = 0.55 * g_p0 + 0.45 * d_p0
            j_p24 = 0.55 * g_p24 + 0.45 * d_p24
            phurd = np.where(j_p24 >= 0.50, 24.0, np.where(j_p0 >= 0.50, 0.0, pmw))

            p_mean_yr[vy] = pm
            p_mw_yr[vy] = pmw
            p_snap_yr[vy] = psnap
            p_hurd_yr[vy] = phurd
        print(f"\n[{label}] (GBDT={sum(W[i] for i,k in enumerate(active) if 'GRU' not in k and 'LSTM' not in k and 'TCN' not in k):.0%} / DL={sum(W[i] for i,k in enumerate(active) if 'GRU' in k or 'LSTM' in k or 'TCN' in k):.0%})")
        print_row("  Weighted Mean", dy, vm_map, p_mean_yr)
        print_row("  50/50 Mean + WMed", dy, vm_map, p_mw_yr)
        print_row("  + FixedSnap (<0.85,>23.3)", dy, vm_map, p_snap_yr)
        print_row("  + Joint Bayes Hurdle", dy, vm_map, p_hurd_yr, tag="<-- EXACT L1 (P>=0.50)")
        return p_hurd_yr

    dl_h_pure = ["v4_ConvBiGRU_48h_TAP", "v4_SEConvBiLSTM_48h_TAP", "v4_TCN_Attn_48h_TAP", "v4_TCN_Attn_72h_TAP"]
    best_pure = eval_spec("V4 PURE INRAE (44% GBDT / 56% DL)", pure_spec, dl_h_pure)
    if has_sim2:
        eval_spec("V4 + SIM2 TEST (44% GBDT / 56% DL)", sim2_spec, dl_h_pure + ["v4_TCN_Attn_72h_TAP_SIM2"])

    # Nested-CV out-of-fold L1 weight optimization across the 12 Pure-INRAE models (fit weights on fold!=f, eval fold==f)
    pure_keys = [k for k in pure_spec if k in all_oof]
    nest_yr, nest_hurd_yr = {}, {}
    learned_ws = []
    for vy in VAL_YEARS:
        meta = dy.loc[vm_map[vy]]
        y_v = meta["dh"].values
        folds_v = meta["fold"].values
        clim_cnt = meta.groupby("climate")["station_id"].transform("nunique").values
        sw_v = 1.0 / np.maximum(clim_cnt, 1.0)
        mat = np.column_stack([all_oof[k][vy] for k in pure_keys])
        p_o = np.zeros(len(meta), dtype=np.float64)
        for f in range(5):
            w_f = optimize_l1_weights(mat[folds_v != f], y_v[folds_v != f], sw_v[folds_v != f])
            learned_ws.append(w_f)
            sub_m = mat[folds_v == f]
            p_o[folds_v == f] = 0.5 * (sub_m @ w_f + weighted_median_rows(sub_m, w_f))
        g_p0 = 0.5 * hurdle_p0["v4_Hurdle_LGBM"][vy] + 0.5 * hurdle_p0["v4_Hurdle_CatBoost"][vy]
        g_p24 = 0.5 * hurdle_p24["v4_Hurdle_LGBM"][vy] + 0.5 * hurdle_p24["v4_Hurdle_CatBoost"][vy]
        d_p0 = np.mean([hurdle_p0[k][vy] for k in dl_h_pure], axis=0)
        d_p24 = np.mean([hurdle_p24[k][vy] for k in dl_h_pure], axis=0)
        nest_yr[vy] = p_o
        nest_hurd_yr[vy] = np.where(0.55 * g_p24 + 0.45 * d_p24 >= 0.50, 24.0, np.where(0.55 * g_p0 + 0.45 * d_p0 >= 0.50, 0.0, p_o))
    avg_w = np.mean(learned_ws, axis=0)
    print("\n[NESTED-CV L1-OPTIMIZED PURE INRAE WEIGHTS]")
    for k, wv in sorted(zip(pure_keys, avg_w), key=lambda x: -x[1]):
        print(f"    {k:28s}: {wv:.3f}")
    print_row("  Nested-CV Mean+WMed", dy, vm_map, nest_yr)
    print_row("  Nested-CV + Bayes Hurdle", dy, vm_map, nest_hurd_yr, tag="<-- NESTED-CV BEST")

    # Per-climate-zone diagnostic for V4 Pure INRAE + Joint Bayes Hurdle
    _, _, _, c25_map = eval_oof(dy.loc[vm_map[2025]], best_pure[2025])
    _, _, _, c23_map = eval_oof(dy.loc[vm_map[2023]], best_pure[2023])
    print("\n[PER-CLIMATE-ZONE MAE: V4 PURE INRAE (44/56) + JOINT BAYES HURDLE]")
    for cname in sorted(c25_map):
        print(f"  {cname:22s} | 2025={c25_map[cname]:.4f} | 2023={c23_map[cname]:.4f} | AVG={0.5*(c25_map[cname]+c23_map[cname]):.4f}")

    # Save summary JSON
    summary = {
        "pure_keys": pure_keys,
        "nested_avg_weights": {k: round(float(v), 4) for k, v in zip(pure_keys, avg_w)},
        "v4_pure_hurdle_2025_clim": eval_oof(dy.loc[vm_map[2025]], best_pure[2025])[0],
        "v4_pure_hurdle_2023_clim": eval_oof(dy.loc[vm_map[2023]], best_pure[2023])[0],
        "v4_pure_hurdle_2025_all": eval_oof(dy.loc[vm_map[2025]], best_pure[2025])[1],
        "v4_pure_hurdle_2023_all": eval_oof(dy.loc[vm_map[2023]], best_pure[2023])[1],
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }
    with open(os.path.join(ART_DIR, "benchmark_v4_summary.json"), "w") as fp:
        json.dump(summary, fp, indent=2)
    print(f"\n[DONE] Total benchmark_v4.py elapsed: {(time.time()-t0)/60.0:.2f} min", flush=True)


if __name__ == "__main__":
    main()
