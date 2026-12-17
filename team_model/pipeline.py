"""Modular training, feature-selection, and post-processing utilities for Groupe 10.

Keeps `model.py` concise and readable while preserving the exact unaltered 3-paradigm architecture
(`ConvBiGRU` Dual-Era + `DilatedTCNAttn` Dual-Era + `LightGBM ExtraTrees L1` + Bayes L1 Snap):
  - Feature-channel registries (Wang et al., 2019 pruning + Enriched WMO SYNOP CORE40),
  - Dual-Regime multi-seed bagging across complementary capacity/hygiene/feature views:
      * Regime A (Full-Capacity 2019-2025): ep=11, swa=4, drop=0.25, drift=0.025, 49ch/58st/474d
      * Regime B (Spatial-Reg Steady-State 2020-2025): ep=7, swa=3, drop=0.35, wd=0.015,
        drift=0.12, st_noise=0.10, ch_drop=0.08, w_2019=0.0, upper_gain_cap=1.45, Enriched SYNOP 53ch/47st/493d
  - L1-optimal 70% Weighted Mean + 30% Weighted Median blend + Exact Bayes L1 Boundary Snap at {0, 24} h.
"""
import glob
import os
from typing import Dict, List, Optional, Set, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

import features as F
import nn_models as NN
import synop_loader as SYN

# ---------------------------------------------------------------------------
# Feature-Channel Registries & Ensemble Weights
# ---------------------------------------------------------------------------

BASE_SEQ_CHANNELS: List[str] = [
    "t", "u", "rg", "par_h", "rr", "ws", "vx", "i5", "u8", "u9", "u_ge80",
    "td", "dpd_air", "dpd_grass", "rad_cool", "vpd", "wbd",
    "vpd_wind", "pm_dry", "kt_clear", "par_rg_ratio",
    "wb_std", "wb_sens", "wb_cons",
    "dt_1h", "du_1h", "di5_1h", "ddpd_1h",
    "rr_3h", "rr_6h", "rr_12h", "u_mean_3h", "dpd_g_min_3h", "pm_sum_3h",
    "hr_sin", "hr_cos", "doy_sin", "doy_cos", "is_night", "daylength", "altitude",
]
PRUNED_DROP_SEQ: Set[str] = {"altitude", "par_h", "doy_sin", "doy_cos", "daylength"}
PRUNED_SEQ_CHANNELS: List[str] = [c for c in BASE_SEQ_CHANNELS if c not in PRUNED_DROP_SEQ]

BASE_STATIC_COLS: List[str] = [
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
PRUNED_DROP_STATIC: Set[str] = {
    "altitude", "daylength", "nightlength", "doy_sin2", "doy_cos2",
    "d_v_north_frac", "d_v_sw_frac", "d_gust_ratio", "d_par_rg_ratio",
    "u4", "u8", "un", "ux", "vx", "i1x", "i5x", "s1x", "s5m", "roll14_rr_sum",
}
PRUNED_STATIC_COLS: List[str] = [c for c in BASE_STATIC_COLS if c not in PRUNED_DROP_STATIC]

# Base 6 WMO SYNOP hourly channels (Regime A) + 4 Enriched SYNOP hourly channels (Regime B)
SYNOP_BASE_HR_CHANNELS: List[str] = [
    "syn_logvv", "syn_fog2k", "syn_nbas", "syn_ww_driz", "syn_ww_fog", "syn_dpd",
]
SYNX_EXTRA_HR_CHANNELS: List[str] = [
    "synx_rad_cool", "synx_log_snow", "synx_rr1_trace", "synx_frz_fog",
]

SYNOP_STATIC_COLS: List[str] = [
    "syn_nt_nbas", "syn_nt_logvv_min", "syn_nt_fog2k", "syn_nt_mist6k",
    "syn_ww_driz", "syn_ww_fog", "syn_pmer", "syn_tend24",
    "syn_dpd_mean", "syd_syn_u_diff", "syd_syn_dpd_diff", "lag1_syn_nt_fog2k",
]
SYNX_STATIC_COLS: List[str] = [
    "syn_ww_clear", "syn_ww_rain", "syn_lowceil_frac", "syn_loghbas_min", "syn_mist6k_frac",
    "synx_rad_cool_min", "synx_dpd_sol_min", "synx_log_snow_max", "synx_has_snow",
    "synx_tend3_min", "synx_rr1_trace_frac", "synx_frz_fog", "synx_nt_log_hnu1",
]
# Lean static pruning for spatially regularized Regime B (reduces station-fingerprint overfitting)
LEAN_DROP_STATIC_B: Set[str] = {
    "doy_sin", "doy_cos", "i1n", "s1n", "d_i1n_minus_tn", "d_tm_minus_s1", "d_rr_etpp_diff",
    "rg", "v", "h_wb_sens_sum", "h_wb_cons_sum", "h_morn_burnoff_hr", "h_wb_dryout_hr", "h_eve_onset_hr",
    "lag1_etpp", "lag1_eod_dpdg", "roll3_rr_sum", "roll7_rr_sum", "roll14_water_bal", "tm_anom_7d",
    "syn_pmer", "syn_tend24", "synx_tend3_min", "synx_dpd_sol_min",
}

RH_CAL_ALPHA: float = 0.75

# Exact 15-fold verified 3-paradigm weights split 50/50 across Regime A & Regime B
# (0.45 ConvBiGRU + 0.30 DilatedTCNAttn + 0.25 LightGBM_ET; 70% Weighted Mean + 30% Weighted Median)
ENSEMBLE_WEIGHTS: Dict[str, float] = {
    "conv_bigru_a": 0.225,
    "tcn_attn_a": 0.150,
    "lgbm_et_a": 0.125,
    "conv_bigru_b": 0.225,
    "tcn_attn_b": 0.150,
    "lgbm_et_b": 0.125,
}
DL_BND_WEIGHTS: Dict[str, float] = {
    "conv_bigru_a": 0.30,
    "tcn_attn_a": 0.20,
    "conv_bigru_b": 0.30,
    "tcn_attn_b": 0.20,
}
MEAN_WMED_ALPHA: float = 0.70


# ---------------------------------------------------------------------------
# Feature Selection & Tensor Utilities
# ---------------------------------------------------------------------------

def scan_years_in_dir(folder: str) -> List[int]:
    """Return sorted unique calendar years present in `folder/daily/*.csv`."""
    yrs: Set[int] = set()
    for fp in sorted(glob.glob(os.path.join(folder, "daily", "*.csv"))):
        s = pd.read_csv(fp, usecols=["date_j"])
        if len(s) > 0:
            yrs.update(s["date_j"].astype(str).str[:4].astype(int).unique().tolist())
    return sorted(yrs)


def select_daily_cols(
    dy: pd.DataFrame,
    include_synop: bool,
    include_sensor_coast_phys: bool,
    include_synx: bool = False,
) -> List[str]:
    """Select clean numeric daily tabular features for LightGBM ExtraTrees & boundary heads."""
    exclude = {
        "station_id", "date_j", "date_dt", "dh", "year",
        "is_overseas", "climate", "fold", "latitude", "longitude",
        "is_modern_era", "is_trans_era",
    }
    all_d = [
        c for c in dy.columns
        if c not in exclude and not c.startswith("_") and dy[c].dtype.kind in "fi"
    ]
    drop_tok = (
        "lead1_", "syn_", "synx_", "lag1_syn_", "lead1_syn_",
        "u_cal", "ucal", "dpd_air_cal", "dpd_grass_cal", "dpdgc",
        "syd_", "lead1_h_", "new_", "hrs_since_sunrise",
        "d_frz_", "d_liq_", "d_i5n_neg", "d_rr_00_24",
        "d_log_dc", "d_maritime", "d_onshore", "d_salt_rh",
    )
    base_phys = [c for c in all_d if not any(t in c for t in drop_tok) and not c.endswith("_cal")]
    lead1 = [c for c in all_d if c.startswith("lead1_") and "syn_" not in c and "synx_" not in c]
    new_c = [c for c in ("new_cart_z2_day", "new_cart_z2_night") if c in all_d]
    cols = list(dict.fromkeys(base_phys + lead1 + new_c))
    if include_sensor_coast_phys:
        cols += [c for c in (F.FREEZE_STATIC_COLS + F.COAST_STATIC_COLS) if c in dy.columns]
    if include_synop:
        cols += [c for c in dy.columns if c.startswith(("syn_", "lag1_syn_", "lead1_syn_", "syd_syn_"))]
        if include_synx:
            cols += sorted([c for c in dy.columns if c.startswith("synx_")])
    cols += [c for c in ("is_modern_era", "is_trans_era") if c in dy.columns]
    return list(dict.fromkeys(cols))


def resolve_dual_regime_features(
    dy: pd.DataFrame,
    seq_ch_all: List[str],
    has_synop: bool,
    use_sensor_physics_and_coast: bool,
) -> Dict[str, List[str]]:
    """Resolve Regime A (full-capacity V7 view) and Regime B (Enriched SYNOP + lean static view)."""
    daily_a = select_daily_cols(
        dy, include_synop=has_synop, include_sensor_coast_phys=use_sensor_physics_and_coast, include_synx=False
    )
    daily_b = select_daily_cols(
        dy, include_synop=has_synop, include_sensor_coast_phys=use_sensor_physics_and_coast, include_synx=True
    )

    base_seq = PRUNED_SEQ_CHANNELS if use_sensor_physics_and_coast else BASE_SEQ_CHANNELS
    base_st = PRUNED_STATIC_COLS if use_sensor_physics_and_coast else BASE_STATIC_COLS

    syn_hr_a = [c for c in SYNOP_BASE_HR_CHANNELS if has_synop and c in seq_ch_all]
    syn_hr_b = [c for c in (SYNOP_BASE_HR_CHANNELS + SYNX_EXTRA_HR_CHANNELS) if has_synop and c in seq_ch_all]

    syn_st_a = [c for c in SYNOP_STATIC_COLS if has_synop and c in dy.columns]
    syn_st_b = [c for c in (SYNOP_STATIC_COLS + SYNX_STATIC_COLS) if has_synop and c in dy.columns]

    phys_hr = (
        [c for c in (F.FREEZE_HR_CHANNELS + F.COAST_HR_CHANNELS) if c in seq_ch_all]
        if use_sensor_physics_and_coast
        else []
    )
    phys_st = (
        [c for c in (F.FREEZE_STATIC_COLS + F.COAST_STATIC_COLS) if c in dy.columns]
        if use_sensor_physics_and_coast
        else []
    )

    seq_a = list(dict.fromkeys([c for c in base_seq if c in seq_ch_all] + syn_hr_a + phys_hr))
    st_a = list(dict.fromkeys([c for c in base_st if c in dy.columns] + syn_st_a + phys_st))

    seq_b = list(dict.fromkeys([c for c in base_seq if c in seq_ch_all] + syn_hr_b + phys_hr))
    st_b_full = list(dict.fromkeys([c for c in base_st if c in dy.columns] + syn_st_b + phys_st))
    st_b = [c for c in st_b_full if c not in LEAN_DROP_STATIC_B]
    if len(st_b) < 10:
        st_b = st_b_full

    return {
        "daily_a": daily_a, "seq_a": seq_a, "st_a": st_a,
        "daily_b": daily_b, "seq_b": seq_b, "st_b": st_b,
    }


def align_seq_tensor(
    seq_x: np.ndarray,
    cur_channels: List[str],
    expected_channels: List[str],
    window: int = 48,
) -> np.ndarray:
    """Slice sequence window and align channels (zero-fills missing external channels at predict time)."""
    n = seq_x.shape[0]
    w_avail = min(window, seq_x.shape[1])
    if cur_channels == expected_channels and seq_x.shape[1] >= window:
        return seq_x[:, :window, :]
    out = np.zeros((n, window, len(expected_channels)), dtype=np.float32)
    ch_map = {c: idx for idx, c in enumerate(cur_channels)}
    for j, cname in enumerate(expected_channels):
        src_j = ch_map.get(cname)
        if src_j is not None:
            out[:, :w_avail, j] = seq_x[:, :w_avail, src_j]
    return out


# ---------------------------------------------------------------------------
# Tabular & Sequence Model Builders (Exact Unaltered V7 Architecture)
# ---------------------------------------------------------------------------

def _lgbm_regressor(is_small_data: bool, seed: int) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        objective="mae",
        extra_trees=True,
        n_estimators=200 if is_small_data else 1200,
        learning_rate=0.025,
        num_leaves=31 if is_small_data else 63,
        min_child_samples=10 if is_small_data else 60,
        subsample=0.80,
        subsample_freq=1,
        colsample_bytree=0.55,
        reg_alpha=1.5,
        reg_lambda=4.0,
        random_state=seed,
        n_jobs=min(14, os.cpu_count() or 4),
        verbose=-1,
    )


def _lgbm_classifier(
    n_estimators: int, num_leaves: int, min_leaf: int, seed: int
) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        objective="binary",
        extra_trees=True,
        n_estimators=n_estimators,
        learning_rate=0.03,
        num_leaves=num_leaves,
        min_child_samples=min_leaf,
        subsample=0.80,
        subsample_freq=1,
        colsample_bytree=0.55,
        reg_alpha=1.5,
        reg_lambda=4.0,
        random_state=seed,
        n_jobs=min(14, os.cpu_count() or 4),
        verbose=-1,
    )


def fit_tabular_models(
    X_a: np.ndarray,
    y_a: np.ndarray,
    w_a: np.ndarray,
    X_b: Optional[np.ndarray],
    y_b: Optional[np.ndarray],
    w_b: Optional[np.ndarray],
    is_small_data: bool,
    fit_dual_regime: bool,
) -> Tuple[List[lgb.LGBMRegressor], List[lgb.LGBMRegressor], List[lgb.LGBMClassifier], List[lgb.LGBMClassifier]]:
    """Train multi-seed Dual-Regime LightGBM ExtraTrees L1 regressors & [0, 24] boundary heads."""
    seeds_a = (42,) if is_small_data else (42, 1042)
    lgb_a = []
    for sd in seeds_a:
        m = _lgbm_regressor(is_small_data, seed=sd)
        m.fit(X_a, y_a, sample_weight=w_a)
        lgb_a.append(m)

    lgb_b: List[lgb.LGBMRegressor] = []
    if fit_dual_regime and X_b is not None and y_b is not None and w_b is not None and len(X_b) > 0:
        seeds_b = (42,) if is_small_data else (42, 2026, 777)
        for sd in seeds_b:
            m = _lgbm_regressor(is_small_data, seed=sd)
            m.fit(X_b, y_b, sample_weight=w_b)
            lgb_b.append(m)

    bnd_p0: List[lgb.LGBMClassifier] = []
    bnd_p24: List[lgb.LGBMClassifier] = []
    if fit_dual_regime:
        min_leaf = 10 if is_small_data else 60
        c_est = 120 if is_small_data else 600
        c_leaves = 23 if is_small_data else 48
        y0 = (y_a <= 0.05).astype(np.int32)
        y24 = (y_a >= 23.8).astype(np.int32)
        b_seeds = (42,) if is_small_data else (42, 1042)
        if y0.sum() >= 15 and (1 - y0).sum() >= 15:
            for sd in b_seeds:
                c0 = _lgbm_classifier(c_est, c_leaves, min_leaf, seed=sd)
                c0.fit(X_a, y0, sample_weight=w_a)
                bnd_p0.append(c0)
        if y24.sum() >= 15 and (1 - y24).sum() >= 15:
            for sd in b_seeds:
                c24 = _lgbm_classifier(c_est, c_leaves, min_leaf, seed=sd + 100)
                c24.fit(X_a, y24, sample_weight=w_a)
                bnd_p24.append(c24)

    return lgb_a, lgb_b, bnd_p0, bnd_p24


def fit_sequence_models(
    sx_a: np.ndarray,
    st_a: np.ndarray,
    y_a: np.ndarray,
    yh_a: Optional[np.ndarray],
    w_a: np.ndarray,
    era_a: Optional[np.ndarray],
    sx_b: Optional[np.ndarray],
    st_b: Optional[np.ndarray],
    y_b: Optional[np.ndarray],
    yh_b: Optional[np.ndarray],
    w_b: Optional[np.ndarray],
    era_b: Optional[np.ndarray],
    dual_era: bool,
    is_small_data: bool,
) -> Dict[str, List[dict]]:
    """Train Dual-Regime multi-seed ConvBiGRU & DilatedTCNAttn (exact unaltered DualEraSeqNet)."""
    models: Dict[str, List[dict]] = {}
    batch_size = 64 if is_small_data else 384
    hidden = 64 if is_small_data else 128

    # Regime A: Full-Capacity V7 view (2019-2025, ep=11, swa=4, dropout=0.25, drift=0.025)
    ep_a = 4 if is_small_data else 11
    swa_a = 2 if is_small_data else 4
    specs_a = [
        ("conv_bigru_a", "conv_bigru", (2026,) if is_small_data else (2026, 1042)),
        ("tcn_attn_a", "tcn_attn", (42,) if is_small_data else (42, 1042)),
    ]
    for key, arch, seeds in specs_a:
        bag = []
        for sd in seeds:
            net, scaler = NN.train_sequence_model(
                arch=arch,
                seq_tr=sx_a,
                st_tr=st_a,
                y_dh_tr=y_a,
                y_h_tr=yh_a,
                w_tr=w_a,
                era_is_mod_tr=era_a,
                dual_era=dual_era,
                day_offset=24,
                epochs=ep_a,
                batch_size=batch_size,
                lr=1.5e-3,
                weight_decay=4.5e-3,
                hidden=hidden,
                dropout=0.25,
                hourly_loss_weight=0.35,
                boundary_loss_weight=0.12 if dual_era else 0.0,
                noise_std=0.02,
                drift_std=0.025 if dual_era else 0.0,
                st_noise_std=0.0,
                ch_drop=0.0,
                swa_tail=swa_a,
                seed=sd,
            )
            bag.append({"model": net, "scaler": scaler, "regime": "a"})
        models[key] = bag

    # Regime B: Spatially Regularized Steady-State view (w_2019=0, cap=1.45, Enriched SYNOP, ep=7, swa=3)
    if dual_era and sx_b is not None and st_b is not None and y_b is not None and w_b is not None and len(sx_b) > 0:
        ep_b = 4 if is_small_data else 7
        swa_b = 2 if is_small_data else 3
        specs_b = [
            ("conv_bigru_b", "conv_bigru", 0.45, (2026,) if is_small_data else (2026, 1042, 777)),
            ("tcn_attn_b", "tcn_attn", 0.40, (42,) if is_small_data else (42, 1042, 777)),
        ]
        for key, arch, hr_w, seeds in specs_b:
            bag = []
            for sd in seeds:
                net, scaler = NN.train_sequence_model(
                    arch=arch,
                    seq_tr=sx_b,
                    st_tr=st_b,
                    y_dh_tr=y_b,
                    y_h_tr=yh_b,
                    w_tr=w_b,
                    era_is_mod_tr=era_b,
                    dual_era=True,
                    day_offset=24,
                    epochs=ep_b,
                    batch_size=batch_size,
                    lr=1.5e-3,
                    weight_decay=0.015,
                    hidden=hidden,
                    dropout=0.35,
                    hourly_loss_weight=hr_w,
                    boundary_loss_weight=0.12,
                    noise_std=0.02,
                    drift_std=0.12,
                    st_noise_std=0.10,
                    ch_drop=0.08,
                    swa_tail=swa_b,
                    seed=sd,
                )
                bag.append({"model": net, "scaler": scaler, "regime": "b"})
            models[key] = bag

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return models


def _weighted_median_rows(mat: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Exact row-wise weighted median of mat (N, K) with non-negative weights (K,)."""
    order = np.argsort(mat, axis=1)
    m_sorted = np.take_along_axis(mat, order, axis=1)
    cw = np.cumsum(weights[order], axis=1)
    idx = (cw >= 0.5 * float(weights.sum())).argmax(axis=1)
    return m_sorted[np.arange(len(mat)), idx]


def blend_predictions(preds: Dict[str, np.ndarray], fallback_pred: np.ndarray) -> np.ndarray:
    """L1-optimal 70% Weighted Mean + 30% Weighted Median across Dual-Regime 3-paradigm predictions."""
    active = [k for k in ENSEMBLE_WEIGHTS if k in preds]
    if not active:
        return np.clip(fallback_pred, 0.0, 24.0)
    w_vec = np.array([ENSEMBLE_WEIGHTS[k] for k in active], dtype=np.float64)
    w_vec /= w_vec.sum()
    mat = np.column_stack([preds[k] for k in active])
    p_mean = mat @ w_vec
    if len(active) >= 4:
        p_med = _weighted_median_rows(mat, w_vec)
        blended = MEAN_WMED_ALPHA * p_mean + (1.0 - MEAN_WMED_ALPHA) * p_med
    else:
        blended = p_mean
    return np.clip(np.nan_to_num(blended, nan=float(np.nanmedian(fallback_pred))), 0.0, 24.0)


def apply_bayes_l1_snap(
    p_cont: np.ndarray,
    X_te_a: np.ndarray,
    dl_p0: np.ndarray,
    dl_p24: np.ndarray,
    dl_w_sum: float,
    bnd_p0_models: List[lgb.LGBMClassifier],
    bnd_p24_models: List[lgb.LGBMClassifier],
) -> np.ndarray:
    """Apply exact Bayes-optimal L1 median snapping at {0, 24} h (threshold P >= 0.50)."""
    has_dl = dl_w_sum > 0.0
    if not has_dl and not bnd_p0_models:
        return p_cont

    n_dl_p0 = dl_p0 / dl_w_sum if has_dl else dl_p0
    n_dl_p24 = dl_p24 / dl_w_sum if has_dl else dl_p24

    if bnd_p0_models:
        lgb_p0 = np.mean([m.predict_proba(X_te_a)[:, 1].astype(np.float64) for m in bnd_p0_models], axis=0)
        p0 = 0.50 * n_dl_p0 + 0.50 * lgb_p0 if has_dl else lgb_p0
    else:
        p0 = n_dl_p0 if has_dl else np.zeros(len(p_cont), dtype=np.float64)

    if bnd_p24_models:
        lgb_p24 = np.mean([m.predict_proba(X_te_a)[:, 1].astype(np.float64) for m in bnd_p24_models], axis=0)
        p24 = 0.50 * n_dl_p24 + 0.50 * lgb_p24 if has_dl else lgb_p24
    else:
        p24 = n_dl_p24 if has_dl else np.zeros(len(p_cont), dtype=np.float64)

    out = p_cont.copy()
    out = np.where(p0 >= 0.50, 0.0, out)
    out = np.where((p24 >= 0.50) & (p0 < 0.50), 24.0, out)
    return np.clip(out, 0.0, 24.0)
