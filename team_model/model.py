"""Hackathon-compliant Lean 3-Model V7 Model for INRAE Leaf Wetness Duration Prediction (2026).

Interface (matches `data/code_kit/run.py`):
    Model(
        use_sensor_physics_and_coast=True,
        use_dual_era_and_hygiene=True,
        use_synop_obs=True,
    )
    fit(train_dir, external_dir=None) -> self
    predict(test_dir, external_dir=None) -> pd.DataFrame(['station_id', 'date', 'dh'])

Ultra-Lean 3-Paradigm Architecture (~5 min RTX 4070 / ~12 min Tesla T4; ZERO ERA5, ZERO SIM2):
  Validated on strict 15-fold (3 paired-year blocks x 5 spatial-block folds) out-of-station AND
  out-of-year CV across all 6 modern PHYTOS-31 years (2019-2025, 75,314 mainland days):
    1. ConvBiGRU DualEra (48h [t-1, t], weight 0.45): Multi-scale 1D-CNN + 2-layer BiGRU + FiLM + TAP.
    2. DilatedTCNAttn DualEra (48h [t-1, t], weight 0.30): Dilated TCN (d=1..16) + 4-head Self-Attention + FiLM + TAP.
    3. LightGBM ExtraTrees L1 (daily tabular, weight 0.25): Randomized-split gradient-boosted trees (MAE loss).
  Post-processing: Exact Bayes-optimal L1 boundary snap at P(dh=0) >= 0.50 -> 0 and P(dh>=23.8) >= 0.50 -> 24
  combining 0.50 * P_DL_TAP (0.60 GRU + 0.40 TCN) + 0.50 * P_LGBM_ET (2 lightweight binary classifiers).

Three boolean-flagged Original Contributions (all True by default, max 3 per rules,
with one dedicated boolean flag for our single external data source):
  1. use_sensor_physics_and_coast:
       - Unsupervised per-(station, year) hybrid rainy-night/rainy-day hygrometer drift calibration
         (alpha=0.75) + analytical Gaussian CDF recalibration of sub-hourly u9/u8/u4 counters.
       - PHYTOS-31 dielectric freeze/thaw physics (epsilon_r: 80 liquid -> 3.2 ice around 0 C;
         METER Group): frz_i5, frz_t, liq_u9, i5_neg, dpd_frost over ice (Buck / Alduchov-Eskridge),
         plus exact 00:00-24:00 rainfall `d_rr_00_24` (matching `dh`, vs WMO 06-06 daily `rr`).
       - Coastal sea-salt aerosol deliquescence (Burkhardt 2010; Gustafsson & Franzen 2000;
         NaCl DRH = 75% RH; ~100 km e-folding scale): log(d_coast+20), exp(-d_coast/100),
         onshore marine wind index, and excess RH>75% exposure (`salt_rh`, `salt_rh_dry`),
         computed directly from `stations.csv` (lat, lon) via `coast.py` (zero external files).
       - Wang et al. (Water, 2019) station-fingerprint input pruning for sequence networks.
  2. use_dual_era_and_hygiene:
       - Multi-task DualEra transfer across the 2018 INRAE sensor switchover (old resistive grid
         2015-2017 vs modern dielectric PHYTOS-31 2019+): shared meteorological encoder feeding two
         sensor-specific output heads (era weights 1.0 / 0.75 / 0.50); strictly the modern PHYTOS-31
         head is evaluated at inference time.
       - SoftHealthV2 strictly training-only sensor hygiene: removes stuck/flatlined runs and exact
         dead/attenuated 30-day rolling windows (preserving healthy months), fixes rainy-zero checks
         to exact 00-24h rainfall, adds low-gain (`dh / wb`) annual weighting, and sets uniform
         climate weighting (`clim_power=0.0`, removing variance inflation from 1-station climates).
       - Exact Bayes-optimal L1 boundary snap at [0, 24] (0.50 DL TAP + 0.50 LGBM binary heads).
  3. use_synop_obs:
       - Official Météo-France 3-hourly WMO SYNOP surface observations (~110 MB, 12 raw .csv.gz
         files; zero leaf wetness columns; `etat_sol` excluded; documented in `external_data.md`).
       - Continuous mainland CORE40 station set learned strictly inside `fit()`; NaN-masked IDW
         (k=6) produces 6 hourly channels and clean atmospheric/station-year-demeaned daily features.
       - Degrades gracefully when `external_dir` is None or partial test dates are missing.
"""
import gc
import glob
import os
import warnings
from typing import Dict, List, Optional, Set, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

import features as F
import nn_models as NN
import synop_loader as SYN

warnings.filterwarnings("ignore")

# Base 41 hourly sequence channels prior to Wang et al. (2019) station-fingerprint pruning
V1_SEQ_CHANNELS = [
    "t", "u", "rg", "par_h", "rr", "ws", "vx", "i5", "u8", "u9", "u_ge80",
    "td", "dpd_air", "dpd_grass", "rad_cool", "vpd", "wbd",
    "vpd_wind", "pm_dry", "kt_clear", "par_rg_ratio",
    "wb_std", "wb_sens", "wb_cons",
    "dt_1h", "du_1h", "di5_1h", "ddpd_1h",
    "rr_3h", "rr_6h", "rr_12h", "u_mean_3h", "dpd_g_min_3h", "pm_sum_3h",
    "hr_sin", "hr_cos", "doy_sin", "doy_cos", "is_night", "daylength", "altitude",
]
PRUNED_DROP_SEQ = {"altitude", "par_h", "doy_sin", "doy_cos", "daylength"}
PRUNED_SEQ_CHANNELS = [c for c in V1_SEQ_CHANNELS if c not in PRUNED_DROP_SEQ]  # 36

# Base 57 static daily context columns prior to Wang et al. (2019) pruning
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
PRUNED_DROP_STATIC = {
    "altitude", "daylength", "nightlength", "doy_sin2", "doy_cos2",
    "d_v_north_frac", "d_v_sw_frac", "d_gust_ratio", "d_par_rg_ratio",
    "u4", "u8", "un", "ux", "vx", "i1x", "i5x", "s1x", "s5m", "roll14_rr_sum",
}
PRUNED_STATIC_COLS = [c for c in V1_STATIC_COLS if c not in PRUNED_DROP_STATIC]  # 38

SYNOP_STATIC_COLS = [
    "syn_nt_nbas", "syn_nt_logvv_min", "syn_nt_fog2k", "syn_nt_mist6k",
    "syn_ww_driz", "syn_ww_fog", "syn_pmer", "syn_tend24",
    "syn_dpd_mean", "syd_syn_u_diff", "syd_syn_dpd_diff", "lag1_syn_nt_fog2k",
]

RH_CAL_ALPHA = 0.75
# Nested-CV confirmed round weights (exact nested 15-fold mean = [0.446, 0.317, 0.237])
ENSEMBLE_WEIGHTS = {
    "conv_bigru": 0.45,
    "tcn_attn": 0.30,
    "lgbm_et": 0.25,
}
DL_BND_WEIGHTS = {"conv_bigru": 0.60, "tcn_attn": 0.40}


def _scan_years_in_dir(folder: str) -> List[int]:
    yrs: Set[int] = set()
    for fp in sorted(glob.glob(os.path.join(folder, "daily", "*.csv"))):
        s = pd.read_csv(fp, usecols=["date_j"])
        if len(s) > 0:
            yrs.update(s["date_j"].astype(str).str[:4].astype(int).unique().tolist())
    return sorted(yrs)


def _select_daily_cols(dy: pd.DataFrame, include_synop: bool, include_v7_phys: bool) -> List[str]:
    """Select clean daily tabular columns for LGBM_ET & boundary classifiers (exact match to V7 CV)."""
    exclude = {
        "station_id", "date_j", "date_dt", "dh", "year",
        "is_overseas", "climate", "fold", "latitude", "longitude",
        "is_modern_era", "is_trans_era",
    }
    all_d = [c for c in dy.columns if c not in exclude and not c.startswith("_") and dy[c].dtype.kind in "fi"]
    drop_tok = (
        "sim_", "lag1_sim_", "lead1_", "syn_", "lag1_syn_", "lead1_syn_",
        "era_", "lag1_era_", "lead1_era_", "roll7_era_",
        "u_cal", "ucal", "dpd_air_cal", "dpd_grass_cal", "dpdgc",
        "syd_", "lead1_h_", "new_", "hrs_since_sunrise",
        "d_frz_", "d_liq_", "d_i5n_neg", "d_rr_00_24",
        "d_log_dc", "d_maritime", "d_onshore", "d_salt_rh",
    )
    base_phys = [c for c in all_d if not any(t in c for t in drop_tok) and not c.endswith("_cal")]
    lead1 = [c for c in all_d if c.startswith("lead1_") and not any(k in c for k in ("syn_", "sim_", "era_"))]
    new_c = [c for c in ("new_cart_z2_day", "new_cart_z2_night") if c in all_d]
    cols = list(dict.fromkeys(base_phys + lead1 + new_c))
    if include_v7_phys:
        cols += [c for c in (F.V7_FREEZE_STATIC_COLS + F.V7_COAST_STATIC_COLS) if c in dy.columns]
    if include_synop:
        cols += [c for c in dy.columns if c.startswith(("syn_", "lag1_syn_", "lead1_syn_", "syd_syn_"))]
    cols += [c for c in ("is_modern_era", "is_trans_era") if c in dy.columns]
    return list(dict.fromkeys(cols))


def _align_seq_tensor(
    seq_x: np.ndarray,
    cur_channels: List[str],
    expected_channels: List[str],
    window: int = 48,
) -> np.ndarray:
    """Slice window and defensively align sequence channels (zero-fills missing external channels at predict time)."""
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


class Model:
    """Lean 3-Paradigm Dual-Era Physics-Informed Leaf Wetness Duration Model (V7)."""

    def __init__(
        self,
        use_sensor_physics_and_coast: bool = True,
        use_dual_era_and_hygiene: bool = True,
        use_synop_obs: bool = True,
    ) -> None:
        self.use_sensor_physics_and_coast = bool(use_sensor_physics_and_coast)
        self.use_dual_era_and_hygiene = bool(use_dual_era_and_hygiene)
        self.use_synop_obs = bool(use_synop_obs)

        self.synop_core_wmos_: Optional[Set[int]] = None
        self.has_synop_: bool = False
        self.is_small_data_: bool = False
        self.daily_cols_: List[str] = []
        self.seq_channels_: List[str] = []
        self.static_cols_: List[str] = []
        self.lgb_model_: Optional[lgb.LGBMRegressor] = None
        self.bnd_p0_model_: Optional[lgb.LGBMClassifier] = None
        self.bnd_p24_model_: Optional[lgb.LGBMClassifier] = None
        self.seq_models_: Dict[str, dict] = {}

    def _load_prepared(
        self, folder: str, external_dir: Optional[str], is_predict: bool
    ) -> Tuple[pd.DataFrame, Optional[np.ndarray], List[str], bool]:
        use_syn = self.use_synop_obs and (self.has_synop_ if is_predict else True) and (external_dir is not None)
        ds = F.load_dataset(
            folder,
            use_physics=True,
            return_hourly=False,
            return_sequences=True,
            external_dir=external_dir if use_syn else None,
            use_external_data=False,
            use_synop_obs=use_syn,
            synop_core_wmos=self.synop_core_wmos_,
            seq_window=48,
            rh_cal_alpha=RH_CAL_ALPHA if self.use_sensor_physics_and_coast else 0.0,
        )
        dy = ds["daily"].reset_index(drop=True)
        seq_x = ds.get("seq_x")
        seq_ch = list(ds.get("seq_channels", []))
        seq_yh = ds.get("seq_y_h")
        has_syn = bool(ds.get("has_synop", False))

        if "dh" in dy.columns:
            dy["dh"] = dy["dh"].clip(0.0, 24.0)

        dy = F.add_era_columns(dy, is_predict=is_predict)

        # Append V7 PHYTOS-31 dielectric freeze/thaw + coastal sea-salt aerosol features
        if self.use_sensor_physics_and_coast:
            dy, seq_x, seq_ch = F.add_v7_freeze_and_coast_features(
                dy, seq_x, seq_ch, folder, add_freeze=True, add_coast=True
            )

        dy.attrs["seq_y_h"] = seq_yh
        return dy, seq_x, seq_ch, has_syn

    def fit(self, train_dir: str, external_dir: Optional[str] = None) -> "Model":
        # 1. Learn continuous mainland WMO CORE40 stations strictly from training years
        self.synop_core_wmos_ = None
        if self.use_synop_obs and external_dir is not None:
            train_years = _scan_years_in_dir(train_dir)
            self.synop_core_wmos_ = SYN.learn_core_wmo_stations(external_dir, train_years)

        # 2. Load strictly per-(station, year)-isolated daily & 48h sequence dataset
        dy, seq48, seq_ch_all, self.has_synop_ = self._load_prepared(
            train_dir, external_dir, is_predict=False
        )
        seq_yh = dy.attrs.pop("seq_y_h", None)
        y_all = dy["dh"].values.astype(np.float32)
        yrs_all = dy["year"].values.astype(np.int32)
        era_mod_all = np.where(yrs_all >= 2019, 1.0, np.where(yrs_all == 2018, 0.5, 0.0)).astype(np.float32)

        # 3. Training-only sample hygiene & era weights
        if self.use_dual_era_and_hygiene:
            # DualEra neural models use w50 (1.0 / 0.75 / 0.50); daily LGBM uses all_v5 (1.0 / 0.55 / 0.25)
            idx_nn, w_nn = F.compute_soft_health_v2_weights(
                dy, use_hygiene=True, era_weights=(1.0, 0.75, 0.50), clim_power=0.0
            )
            idx_lgb, w_lgb = F.compute_soft_health_v2_weights(
                dy, use_hygiene=True, era_weights=(1.0, 0.55, 0.25), clim_power=0.0
            )
        else:
            # Baseline v5-style v4QC + climate balancing (for strict ablation of Contrib 2)
            idx_base, w_base = F.compute_soft_health_weights_and_mask(
                dy, use_regime_cleaning=True, clim_power=1.0, soft_health_power=0.0
            )
            idx_nn, w_nn = idx_base, w_base
            idx_lgb, w_lgb = idx_base, w_base

        self.is_small_data_ = len(idx_nn) < 5000

        # 4. Feature column selection
        self.daily_cols_ = _select_daily_cols(
            dy, include_synop=self.has_synop_, include_v7_phys=self.use_sensor_physics_and_coast
        )
        base_seq = PRUNED_SEQ_CHANNELS if self.use_sensor_physics_and_coast else V1_SEQ_CHANNELS
        base_st = PRUNED_STATIC_COLS if self.use_sensor_physics_and_coast else V1_STATIC_COLS
        syn_hr = [c for c in SYN.SYNOP_HOURLY_CHANNELS if self.has_synop_ and c in seq_ch_all]
        syn_st = [c for c in SYNOP_STATIC_COLS if self.has_synop_ and c in dy.columns]
        v7_hr = (
            [c for c in (F.V7_FREEZE_HR_CHANNELS + F.V7_COAST_HR_CHANNELS) if c in seq_ch_all]
            if self.use_sensor_physics_and_coast
            else []
        )
        v7_st = (
            [c for c in (F.V7_FREEZE_STATIC_COLS + F.V7_COAST_STATIC_COLS) if c in dy.columns]
            if self.use_sensor_physics_and_coast
            else []
        )
        self.seq_channels_ = list(dict.fromkeys([c for c in base_seq if c in seq_ch_all] + syn_hr + v7_hr))
        self.static_cols_ = list(dict.fromkeys([c for c in base_st if c in dy.columns] + syn_st + v7_st))

        # 5. Model 3 — Daily LightGBM ExtraTrees L1 Regressor
        X_lgb = dy.iloc[idx_lgb][self.daily_cols_].values.astype(np.float32)
        y_lgb = y_all[idx_lgb]
        n_est = 200 if self.is_small_data_ else 1200
        min_leaf = 10 if self.is_small_data_ else 60
        num_leaves = 31 if self.is_small_data_ else 63
        self.lgb_model_ = lgb.LGBMRegressor(
            objective="mae",
            extra_trees=True,
            n_estimators=n_est,
            learning_rate=0.025,
            num_leaves=num_leaves,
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
        self.lgb_model_.fit(X_lgb, y_lgb, sample_weight=w_lgb)

        # Lightweight binary boundary classifiers for exact L1 Bayes-optimal [0, 24] snap
        self.bnd_p0_model_ = None
        self.bnd_p24_model_ = None
        if self.use_dual_era_and_hygiene:
            y0 = (y_lgb <= 0.05).astype(np.int32)
            y24 = (y_lgb >= 23.8).astype(np.int32)
            c_est = 120 if self.is_small_data_ else 600
            c_leaves = 23 if self.is_small_data_ else 48
            if y0.sum() >= 15 and (1 - y0).sum() >= 15:
                self.bnd_p0_model_ = lgb.LGBMClassifier(
                    objective="binary",
                    extra_trees=True,
                    n_estimators=c_est,
                    learning_rate=0.03,
                    num_leaves=c_leaves,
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
                self.bnd_p0_model_.fit(X_lgb, y0, sample_weight=w_lgb)
            if y24.sum() >= 15 and (1 - y24).sum() >= 15:
                self.bnd_p24_model_ = lgb.LGBMClassifier(
                    objective="binary",
                    extra_trees=True,
                    n_estimators=c_est,
                    learning_rate=0.03,
                    num_leaves=c_leaves,
                    min_child_samples=min_leaf,
                    subsample=0.80,
                    subsample_freq=1,
                    colsample_bytree=0.55,
                    reg_alpha=1.5,
                    reg_lambda=4.0,
                    random_state=142,
                    n_jobs=min(14, os.cpu_count() or 4),
                    verbose=-1,
                )
                self.bnd_p24_model_.fit(X_lgb, y24, sample_weight=w_lgb)
        del X_lgb
        gc.collect()

        # 6. Models 1 & 2 — ConvBiGRU & DilatedTCNAttn (48h [t-1, t], DualEra, TAP, tail-SWA)
        self.seq_models_ = {}
        if seq48 is not None and len(seq48) == len(dy) and len(idx_nn) > 0:
            sx_tr = _align_seq_tensor(seq48[idx_nn], seq_ch_all, self.seq_channels_, window=48)
            st_tr = dy.iloc[idx_nn][self.static_cols_].values.astype(np.float32)
            syh_tr = seq_yh[idx_nn] if seq_yh is not None else None
            era_tr = era_mod_all[idx_nn] if self.use_dual_era_and_hygiene else None

            nn_epochs = 4 if self.is_small_data_ else 11
            nn_bs = 64 if self.is_small_data_ else 384
            nn_hidden = 64 if self.is_small_data_ else 128

            for arch, seed in [("conv_bigru", 2026), ("tcn_attn", 42)]:
                net, scaler = NN.train_sequence_model(
                    arch=arch,
                    seq_tr=sx_tr,
                    st_tr=st_tr,
                    y_dh_tr=y_all[idx_nn],
                    y_h_tr=syh_tr,
                    w_tr=w_nn,
                    era_is_mod_tr=era_tr,
                    dual_era=self.use_dual_era_and_hygiene,
                    day_offset=24,
                    epochs=nn_epochs,
                    batch_size=nn_bs,
                    lr=1.5e-3,
                    weight_decay=4.5e-3,
                    hidden=nn_hidden,
                    dropout=0.25,
                    hourly_loss_weight=0.35,
                    boundary_loss_weight=0.12 if self.use_dual_era_and_hygiene else 0.0,
                    noise_std=0.02,
                    swa_tail=4,
                    seed=seed,
                )
                self.seq_models_[arch] = {"model": net, "scaler": scaler}
            del sx_tr, st_tr
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        del dy, seq48, seq_yh
        gc.collect()
        return self

    def predict(self, test_dir: str, external_dir: Optional[str] = None) -> pd.DataFrame:
        dy, seq48, seq_ch_all, _ = self._load_prepared(
            test_dir, external_dir, is_predict=True
        )
        dy.attrs.pop("seq_y_h", None)

        # Ensure expected columns exist even if SYNOP is absent at predict time (graceful NaN fallback)
        needed = set(self.daily_cols_) | set(self.static_cols_)
        missing = [c for c in sorted(needed) if c not in dy.columns]
        if missing:
            dy = pd.concat([dy, pd.DataFrame(np.nan, index=dy.index, columns=missing)], axis=1)

        # 1. Daily LGBM_ET prediction
        X_te = dy[self.daily_cols_].values.astype(np.float32)
        p_lgb = np.clip(self.lgb_model_.predict(X_te), 0.0, 24.0).astype(np.float64)
        preds: Dict[str, np.ndarray] = {"lgbm_et": p_lgb}

        # 2. Sequence neural predictions (strictly modern PHYTOS-31 head) + TAP boundary probabilities
        dl_p0 = np.zeros(len(dy), dtype=np.float64)
        dl_p24 = np.zeros(len(dy), dtype=np.float64)
        dl_w_sum = 0.0
        if self.seq_models_ and seq48 is not None and len(seq48) == len(dy):
            sx_te = _align_seq_tensor(seq48, seq_ch_all, self.seq_channels_, window=48)
            st_te = dy[self.static_cols_].values.astype(np.float32)
            for arch, entry in self.seq_models_.items():
                p_dh, bp0, bp24 = NN.predict_sequence_with_boundary(
                    entry["model"], entry["scaler"], sx_te, st_te
                )
                preds[arch] = p_dh.astype(np.float64)
                bw = DL_BND_WEIGHTS.get(arch, 0.5)
                dl_p0 += bw * bp0.astype(np.float64)
                dl_p24 += bw * bp24.astype(np.float64)
                dl_w_sum += bw

        # 3. Clean 3-paradigm weighted average (0.45 ConvBiGRU + 0.30 DilatedTCNAttn + 0.25 LGBM_ET)
        active = [k for k in ENSEMBLE_WEIGHTS if k in preds]
        w_vec = np.array([ENSEMBLE_WEIGHTS[k] for k in active], dtype=np.float64)
        w_vec /= w_vec.sum()
        p_final = np.column_stack([preds[k] for k in active]) @ w_vec
        p_final = np.clip(np.nan_to_num(p_final, nan=float(np.nanmedian(p_lgb))), 0.0, 24.0)

        # 4. Exact Bayes-optimal L1 boundary snap at [0, 24] (0.50 DL TAP + 0.50 LGBM binary)
        if self.use_dual_era_and_hygiene and (dl_w_sum > 0 or self.bnd_p0_model_ is not None):
            has_dl = dl_w_sum > 0
            if has_dl:
                dl_p0 /= dl_w_sum
                dl_p24 /= dl_w_sum
            if self.bnd_p0_model_ is not None:
                lgb_p0 = self.bnd_p0_model_.predict_proba(X_te)[:, 1].astype(np.float64)
                p0 = 0.50 * dl_p0 + 0.50 * lgb_p0 if has_dl else lgb_p0
            else:
                p0 = dl_p0 if has_dl else np.zeros(len(p_final), dtype=np.float64)

            if self.bnd_p24_model_ is not None:
                lgb_p24 = self.bnd_p24_model_.predict_proba(X_te)[:, 1].astype(np.float64)
                p24 = 0.50 * dl_p24 + 0.50 * lgb_p24 if has_dl else lgb_p24
            else:
                p24 = dl_p24 if has_dl else np.zeros(len(p_final), dtype=np.float64)

            p_final = np.where(p0 >= 0.50, 0.0, np.where(p24 >= 0.50, 24.0, p_final))
            p_final = np.clip(p_final, 0.0, 24.0)

        return pd.DataFrame({
            "station_id": dy["station_id"].astype(str).values,
            "date": dy["date_j"].astype(str).values,
            "dh": p_final.astype(np.float64),
        })
