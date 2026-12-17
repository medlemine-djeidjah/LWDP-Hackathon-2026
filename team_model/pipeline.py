"""Modular training, feature-selection, and post-processing utilities for Groupe 10.

Keeps `model.py` concise and readable by encapsulating:
  - Feature-channel registries (including Wang et al., 2019 station-fingerprint pruning),
  - Tabular LightGBM ExtraTrees L1 regressor & binary [0, 24] boundary classifiers,
  - Dual-Era sequence network orchestration (`ConvBiGRU` & `DilatedTCNAttn`),
  - Exact Bayes-optimal L1 boundary snapping at {0, 24} h.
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

# Base 41 hourly sequence channels prior to Wang et al. (2019) station-fingerprint pruning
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

# Base 57 static daily context columns prior to Wang et al. (2019) pruning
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

SYNOP_STATIC_COLS: List[str] = [
    "syn_nt_nbas", "syn_nt_logvv_min", "syn_nt_fog2k", "syn_nt_mist6k",
    "syn_ww_driz", "syn_ww_fog", "syn_pmer", "syn_tend24",
    "syn_dpd_mean", "syd_syn_u_diff", "syd_syn_dpd_diff", "lag1_syn_nt_fog2k",
]

RH_CAL_ALPHA: float = 0.75
ENSEMBLE_WEIGHTS: Dict[str, float] = {
    "conv_bigru": 0.45,
    "tcn_attn": 0.30,
    "lgbm_et": 0.25,
}
DL_BND_WEIGHTS: Dict[str, float] = {"conv_bigru": 0.60, "tcn_attn": 0.40}
SEQ_SPECS: List[Tuple[str, int]] = [("conv_bigru", 2026), ("tcn_attn", 42)]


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
    dy: pd.DataFrame, include_synop: bool, include_sensor_coast_phys: bool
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
        "lead1_", "syn_", "lag1_syn_", "lead1_syn_",
        "u_cal", "ucal", "dpd_air_cal", "dpd_grass_cal", "dpdgc",
        "syd_", "lead1_h_", "new_", "hrs_since_sunrise",
        "d_frz_", "d_liq_", "d_i5n_neg", "d_rr_00_24",
        "d_log_dc", "d_maritime", "d_onshore", "d_salt_rh",
    )
    base_phys = [c for c in all_d if not any(t in c for t in drop_tok) and not c.endswith("_cal")]
    lead1 = [c for c in all_d if c.startswith("lead1_") and "syn_" not in c]
    new_c = [c for c in ("new_cart_z2_day", "new_cart_z2_night") if c in all_d]
    cols = list(dict.fromkeys(base_phys + lead1 + new_c))
    if include_sensor_coast_phys:
        cols += [c for c in (F.FREEZE_STATIC_COLS + F.COAST_STATIC_COLS) if c in dy.columns]
    if include_synop:
        cols += [c for c in dy.columns if c.startswith(("syn_", "lag1_syn_", "lead1_syn_", "syd_syn_"))]
    cols += [c for c in ("is_modern_era", "is_trans_era") if c in dy.columns]
    return list(dict.fromkeys(cols))


def resolve_feature_sets(
    dy: pd.DataFrame,
    seq_ch_all: List[str],
    has_synop: bool,
    use_sensor_physics_and_coast: bool,
) -> Tuple[List[str], List[str], List[str]]:
    """Resolve daily, 48h sequence, and static feature lists based on active contribution flags."""
    daily_cols = select_daily_cols(
        dy, include_synop=has_synop, include_sensor_coast_phys=use_sensor_physics_and_coast
    )
    base_seq = PRUNED_SEQ_CHANNELS if use_sensor_physics_and_coast else BASE_SEQ_CHANNELS
    base_st = PRUNED_STATIC_COLS if use_sensor_physics_and_coast else BASE_STATIC_COLS

    syn_hr = [c for c in SYN.SYNOP_HOURLY_CHANNELS if has_synop and c in seq_ch_all]
    syn_st = [c for c in SYNOP_STATIC_COLS if has_synop and c in dy.columns]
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

    seq_channels = list(dict.fromkeys([c for c in base_seq if c in seq_ch_all] + syn_hr + phys_hr))
    static_cols = list(dict.fromkeys([c for c in base_st if c in dy.columns] + syn_st + phys_st))
    return daily_cols, seq_channels, static_cols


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
# Tabular & Sequence Model Builders
# ---------------------------------------------------------------------------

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
    X_lgb: np.ndarray,
    y_lgb: np.ndarray,
    w_lgb: np.ndarray,
    is_small_data: bool,
    fit_boundary_heads: bool,
) -> Tuple[lgb.LGBMRegressor, Optional[lgb.LGBMClassifier], Optional[lgb.LGBMClassifier]]:
    """Train daily LightGBM ExtraTrees L1 regressor and optional [0, 24] boundary classifiers."""
    min_leaf = 10 if is_small_data else 60
    reg = lgb.LGBMRegressor(
        objective="mae",
        extra_trees=True,
        n_estimators=200 if is_small_data else 1200,
        learning_rate=0.025,
        num_leaves=31 if is_small_data else 63,
        min_child_samples=min_leaf,
        subsample=0.80,
        subsample_freq=1,
        colsample_bytree=0.55,
        reg_alpha=1.5,
        reg_lambda=4.0,
        random_state=42,
        n_jobs=min(14, os.cpu_count() or 4),
        verbose=-1,
    )
    reg.fit(X_lgb, y_lgb, sample_weight=w_lgb)

    bnd_p0: Optional[lgb.LGBMClassifier] = None
    bnd_p24: Optional[lgb.LGBMClassifier] = None
    if fit_boundary_heads:
        c_est = 120 if is_small_data else 600
        c_leaves = 23 if is_small_data else 48
        y0 = (y_lgb <= 0.05).astype(np.int32)
        y24 = (y_lgb >= 23.8).astype(np.int32)
        if y0.sum() >= 15 and (1 - y0).sum() >= 15:
            bnd_p0 = _lgbm_classifier(c_est, c_leaves, min_leaf, seed=42)
            bnd_p0.fit(X_lgb, y0, sample_weight=w_lgb)
        if y24.sum() >= 15 and (1 - y24).sum() >= 15:
            bnd_p24 = _lgbm_classifier(c_est, c_leaves, min_leaf, seed=142)
            bnd_p24.fit(X_lgb, y24, sample_weight=w_lgb)

    return reg, bnd_p0, bnd_p24


def fit_sequence_models(
    sx_tr: np.ndarray,
    st_tr: np.ndarray,
    y_dh_tr: np.ndarray,
    y_h_tr: Optional[np.ndarray],
    w_tr: np.ndarray,
    era_tr: Optional[np.ndarray],
    dual_era: bool,
    is_small_data: bool,
) -> Dict[str, dict]:
    """Train ConvBiGRU and DilatedTCNAttn Dual-Era 48h sequence models with tail-SWA."""
    models: Dict[str, dict] = {}
    epochs = 4 if is_small_data else 11
    batch_size = 64 if is_small_data else 384
    hidden = 64 if is_small_data else 128

    for arch, seed in SEQ_SPECS:
        net, scaler = NN.train_sequence_model(
            arch=arch,
            seq_tr=sx_tr,
            st_tr=st_tr,
            y_dh_tr=y_dh_tr,
            y_h_tr=y_h_tr,
            w_tr=w_tr,
            era_is_mod_tr=era_tr,
            dual_era=dual_era,
            day_offset=24,
            epochs=epochs,
            batch_size=batch_size,
            lr=1.5e-3,
            weight_decay=4.5e-3,
            hidden=hidden,
            dropout=0.25,
            hourly_loss_weight=0.35,
            boundary_loss_weight=0.12 if dual_era else 0.0,
            noise_std=0.02,
            swa_tail=4,
            seed=seed,
        )
        models[arch] = {"model": net, "scaler": scaler}

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return models


def blend_predictions(preds: Dict[str, np.ndarray], fallback_pred: np.ndarray) -> np.ndarray:
    """Compute the 3-paradigm weighted average (0.45 ConvBiGRU + 0.30 DilatedTCNAttn + 0.25 LGBM)."""
    active = [k for k in ENSEMBLE_WEIGHTS if k in preds]
    w_vec = np.array([ENSEMBLE_WEIGHTS[k] for k in active], dtype=np.float64)
    w_vec /= w_vec.sum()
    blended = np.column_stack([preds[k] for k in active]) @ w_vec
    return np.clip(np.nan_to_num(blended, nan=float(np.nanmedian(fallback_pred))), 0.0, 24.0)


def apply_bayes_l1_snap(
    p_cont: np.ndarray,
    X_te: np.ndarray,
    dl_p0: np.ndarray,
    dl_p24: np.ndarray,
    dl_w_sum: float,
    bnd_p0_model: Optional[lgb.LGBMClassifier],
    bnd_p24_model: Optional[lgb.LGBMClassifier],
) -> np.ndarray:
    """Apply exact Bayes-optimal L1 median snapping at {0, 24} h (threshold P >= 0.50)."""
    has_dl = dl_w_sum > 0.0
    if not has_dl and bnd_p0_model is None:
        return p_cont

    n_dl_p0 = dl_p0 / dl_w_sum if has_dl else dl_p0
    n_dl_p24 = dl_p24 / dl_w_sum if has_dl else dl_p24

    if bnd_p0_model is not None:
        lgb_p0 = bnd_p0_model.predict_proba(X_te)[:, 1].astype(np.float64)
        p0 = 0.50 * n_dl_p0 + 0.50 * lgb_p0 if has_dl else lgb_p0
    else:
        p0 = n_dl_p0 if has_dl else np.zeros(len(p_cont), dtype=np.float64)

    if bnd_p24_model is not None:
        lgb_p24 = bnd_p24_model.predict_proba(X_te)[:, 1].astype(np.float64)
        p24 = 0.50 * n_dl_p24 + 0.50 * lgb_p24 if has_dl else lgb_p24
    else:
        p24 = n_dl_p24 if has_dl else np.zeros(len(p_cont), dtype=np.float64)

    snapped = np.where(p0 >= 0.50, 0.0, np.where(p24 >= 0.50, 24.0, p_cont))
    return np.clip(snapped, 0.0, 24.0)
