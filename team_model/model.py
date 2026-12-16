"""Hackathon-compliant Lean Water-Paper Model (v5) for INRAE Leaf Wetness Duration Prediction (2026).

Interface (matches data/code_kit/run.py):
    Model(
        use_water_pruning_and_physics=True,
        use_synop_obs=True,
        use_bayes_hurdle=True,
    )
    fit(train_dir, external_dir=None) -> self
    predict(test_dir, external_dir=None) -> pd.DataFrame(['station_id', 'date', 'dh'])

Lean 7-Model Water-Paper Architecture (~43 min on Tesla T4; ~11 min on RTX 4070; ZERO SIM2):
  Directly grounded in Wang et al. (Water 2019, "Assessing Performance of Alternative
  Empirical Models for Estimating Leaf Wetness Duration") — lean station-invariant feature
  pruning, transpiration/dew water-balance physics, and complementary Neural + Modern CART
  ensembles:
    - 5 Pruned 48h Sequence Neural Models (80% weight; 3 distinct families with FiLM static
      gating & Temporal Attention Pooling [TAP] daily-L1 + boundary heads):
        1. ConvBiGRUNet 48h TAP (42ch + 50 static, Pruned + SYNOP 6ch, v4QC, weight 0.17)
        2. ConvBiGRUNet 48h TAP (46ch + 54 static, Pruned + Wang ET4/SMLW + SYNOP 6ch, v4QC, weight 0.17)
        3. ConvBiGRUNet 48h TAP (36ch + 38 static, Pure INRAE Pruned, SoftHealthV1, weight 0.16)
        4. DilatedTCNAttnNet 48h TAP (42ch + 50 static, Pruned + SYNOP 6ch, SoftHealthV1, weight 0.18)
        5. SEConvBiLSTMNet 48h TAP (42ch + 50 static, Pruned + SYNOP 6ch, v4QC, weight 0.12)
    - 2 Modern-CART Daily L1 GBDT Models (20% weight; Pure INRAE + Physics + Wang Eq.2 CART):
        6. LightGBM ExtraTrees L1 Regressor (SoftHealth^0.5, weight 0.11)
        7. CatBoost Oblivious-Tree L1 Regressor (SoftHealth^0.5, weight 0.09)

Three boolean-flagged Original Contributions (all True by default, max 3 per rules,
with one dedicated boolean flag for our single external data source as required):
  1. use_water_pruning_and_physics:
       - Strictly per-(station, year)-isolated unsupervised hybrid rainy-night/rainy-day
         hygrometer drift self-calibration (alpha=0.75) + analytical Gaussian CDF recalibration
         of sub-hourly u9/u8/u4 counters (zero target leakage, zero external data).
       - Thermodynamic & transpiration/SMLW physics: corrected Wang et al. Eq. 2 CART z2 (RH^2),
         fixed Penman-Monteith wetness film (pm_film), separated dew vs rain canopy water balance
         (vpd_grass, dew_flux, wb_dew, wb_rain), unsupervised daytime i5 drift calibration.
       - Wang et al. (2019) station-fingerprint input pruning for neural networks (41->36 hourly
         channels, 57->38 static features, removing altitude/daylength/wind-rose memorizers).
       - Training-only sensor-health weighting (SoftHealthV1 / v4QC dual-weight bagging),
         overseas exclusion, and exact c=1.0 equal climate-zone balancing across 3-family 48h TAP
         sequence models + 2-family modern CART daily GBDTs.
  2. use_synop_obs:
       Official Météo-France 3-hourly WMO SYNOP surface observations (120 MB total, zero leaf
       wetness columns, `etat_sol` strictly excluded; documented in external_data.md):
       cloud cover/ceiling (n, nbas, hbas), visibility/fog (vv), WMO drizzle/fog codes (ww),
       sea-level pressure (pmer, tend24), and airmass DPD. Learns the continuous mainland CORE40
       station set strictly inside fit() and interpolates via NaN-masked softened IDW (k=6) to
       6 hourly-interpolated channels + 12 daily/static features (strictly station-year-demeaned
       differentials only). Degrades gracefully when external_dir is None or partial.
  3. use_bayes_hurdle:
       Exact 5-Quantile Continuous Bayes-Optimal [0, 24] L1 Hurdle Calibration:
       combines boundary probabilities P(dh==0) and P(dh>=23.8) from LGBM+CatBoost classifiers
       and all TAP sequence heads (`0.50*P_GBDT + 0.50*P_DL`), snaps P>=0.50 to exact 0/24, and
       shifts interior predictions via the exact L1 conditional-median quantile theorem
       tau* = (0.5 - p0) / (1 - p0 - p24) interpolated across 5 monotonic interior quantile
       LGBM_ET regressors [0.05, 0.25, 0.50, 0.75, 0.95] (damped scale=0.25).
"""
import gc
import glob
import os
import warnings
from typing import Dict, List, Optional, Set

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier, CatBoostRegressor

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

# Wang et al. (2019) pruned 36 hourly channels (drops station-memorizable altitude/daylength/doy/par_h)
PRUNED_DROP_SEQ = {"altitude", "par_h", "doy_sin", "doy_cos", "daylength"}
PRUNED_SEQ_CHANNELS = [c for c in V1_SEQ_CHANNELS if c not in PRUNED_DROP_SEQ]  # 36ch

# 4 Wang transpiration & separated dew/rain SMLW hourly channels (used in W1 BiGRU branch)
WATER_ET4_CHANNELS = ["le_pm", "vpd_grass", "wb_dew", "wb_rain"]

# Base 57 static daily context columns prior to Wang et al. pruning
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

# Wang et al. (2019) pruned 38 static columns (drops station-fingerprint/collinear features)
PRUNED_DROP_STATIC = {
    "altitude", "daylength", "nightlength", "doy_sin2", "doy_cos2",
    "d_v_north_frac", "d_v_sw_frac", "d_gust_ratio", "d_par_rg_ratio",
    "u4", "u8", "un", "ux", "vx", "i1x", "i5x", "s1x", "s5m", "roll14_rr_sum",
}
PRUNED_STATIC_COLS = [c for c in V1_STATIC_COLS if c not in PRUNED_DROP_STATIC]  # 38 static

# 12 clean SYNOP CORE40 static features (strictly physical + station-year-demeaned syd_*)
SYNOP_STATIC_COLS = [
    "syn_nt_nbas", "syn_nt_logvv_min", "syn_nt_fog2k", "syn_nt_mist6k",
    "syn_ww_driz", "syn_ww_fog", "syn_pmer", "syn_tend24",
    "syn_dpd_mean", "syd_syn_u_diff", "syd_syn_dpd_diff", "lag1_syn_nt_fog2k",
]

# 4 Wang transpiration / SMLW / corrected Eq.2 CART static features (used in W1 BiGRU branch)
WATER_ET4_STATIC_COLS = [
    "h_vpd_grass_mean", "h_wb_dew_sum", "h_wb_rain_sum", "new_cart_z2_night",
]

# Feature tokens excluded from base v1 before selectively adding validated pure physics groups
POST_V1_TOKENS = (
    "sim_", "lag1_sim_", "lead1_", "syn_", "lag1_syn_", "lead1_syn_",
    "hyst_", "le_pm", "pm_film", "cart_", "rain_decay", "hrs_since_rain",
    "rad_dew_rate", "frost_wet", "u_cal", "ucal", "dpd_air_cal", "dpd_grass_cal", "dpdgc",
    "sp_predawn", "sp_burnoff", "sp_midday", "sp_presunset", "sp_postsunset",
    "hrs_wet_after_sunrise", "hrs_wet_before_sunset", "hrs_pure_dew_hyst", "hrs_le_cond",
    "d_i1n_minus_i5n", "d_i1x_minus_i5x", "d_dew_dominant", "d_rain_share_night", "hrs_since_sunrise",
    "vpd_grass", "dew_flux", "wb_dew", "wb_rain", "sim_raw_", "syd_", "lead1_h_", "new_",
)

RH_CAL_ALPHA = 0.75
QUANTILE_ALPHAS = [0.05, 0.25, 0.50, 0.75, 0.95]
BAYES_SHIFT_SCALE = 0.25

# Strictly cross-year nested CV-validated weights for the 7-model Water-Lean champion (sum = 1.00)
ENSEMBLE_WEIGHTS = {
    "bigru_prun_syn_v4qc": 0.17,
    "bigru_w1_et4_syn": 0.17,
    "bigru_prun_pure_sh1": 0.16,
    "tcn_attn_prun_syn_sh1": 0.18,
    "sebilstm_prun_syn_v4qc": 0.12,
    "lgbm_et_pure": 0.11,
    "catboost_pure": 0.09,
}


def _scan_years_in_dir(folder: str) -> List[int]:
    """Quickly scan available calendar years strictly from daily CSVs in `folder`."""
    yrs: Set[int] = set()
    for fp in sorted(glob.glob(os.path.join(folder, "daily", "*.csv"))):
        s = pd.read_csv(fp, usecols=["date_j"])
        if len(s) > 0:
            yrs.update(s["date_j"].astype(str).str[:4].astype(int).unique().tolist())
    return sorted(yrs)


def _select_pure_plus_daily_cols(all_cols: List[str]) -> List[str]:
    """Select validated Pure INRAE + Physics + SMLW + Wang Eq.2 CART + daytime i5 cal daily columns."""
    base_v1 = [c for c in all_cols if not any(tok in c for tok in POST_V1_TOKENS)]
    grp_lead1 = [c for c in all_cols if c.startswith("lead1_") and "syn_" not in c and "sim_" not in c]
    grp_solar = [
        c for c in all_cols
        if any(
            tok in c
            for tok in (
                "sp_predawn", "sp_burnoff", "sp_midday", "sp_presunset", "sp_postsunset",
                "hrs_wet_after_sunrise", "hrs_wet_before_sunset",
            )
        )
    ]
    grp_phys = [
        c for c in all_cols
        if any(
            tok in c
            for tok in (
                "hyst_", "le_pm", "pm_film", "cart_", "rain_decay", "hrs_since_rain",
                "rad_dew_rate", "frost_wet", "hrs_pure_dew_hyst", "hrs_le_cond",
                "d_i1n_minus_i5n", "d_i1x_minus_i5x", "d_dew_dominant", "d_rain_share_night",
            )
        )
        and "cal" not in c
        and not c.startswith("new_")
    ]
    grp_smlw = [c for c in all_cols if any(tok in c for tok in ("vpd_grass", "dew_flux", "wb_dew", "wb_rain"))]
    grp_new_pure = [
        c for c in all_cols
        if c.startswith("new_") and not any(k in c for k in ("shelter", "cold_pool", "rh_sim"))
    ]
    return list(dict.fromkeys(base_v1 + grp_lead1 + grp_solar + grp_phys + grp_smlw + grp_new_pure))


def _select_synop_daily_cols(all_cols: List[str]) -> List[str]:
    """Select clean atmospheric SYNOP daily columns (zero raw un-demeaned station offsets)."""
    return [c for c in all_cols if c.startswith(("syn_", "lag1_syn_", "lead1_syn_", "syd_syn_"))]


def _align_seq_tensor(
    seq_x: np.ndarray,
    cur_channels: List[str],
    expected_channels: List[str],
    window: int = 48,
) -> np.ndarray:
    """Slice window and defensively align sequence channels even if external SYNOP is absent at predict time."""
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


def _interp_quantiles(q_mat: np.ndarray, alphas: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """Vectorized piecewise-linear interpolation of monotonic conditional quantile curves at tau in [0, 1]."""
    tc = np.clip(tau, float(alphas[0]), float(alphas[-1]))
    idx = np.clip(np.searchsorted(alphas, tc, side="right") - 1, 0, len(alphas) - 2)
    frac = (tc - alphas[idx]) / (alphas[idx + 1] - alphas[idx] + 1e-12)
    rows = np.arange(len(tau))
    return q_mat[rows, idx] * (1.0 - frac) + q_mat[rows, idx + 1] * frac


class Model:
    def __init__(
        self,
        use_water_pruning_and_physics: bool = True,
        use_synop_obs: bool = True,
        use_bayes_hurdle: bool = True,
    ):
        self.use_water_pruning_and_physics = bool(use_water_pruning_and_physics)
        self.use_synop_obs = bool(use_synop_obs)
        self.use_bayes_hurdle = bool(use_bayes_hurdle)

        # Learned artifacts populated strictly inside fit()
        self.synop_core_wmos_: Optional[Set[int]] = None
        self.has_synop_: bool = False
        self.is_small_data_: bool = False

        self.daily_pure_cols_: List[str] = []
        self.hurdle_cols_: List[str] = []

        self.daily_models_: Dict[str, object] = {}
        self.hurdle_p0_models_: Dict[str, object] = {}
        self.hurdle_p24_models_: Dict[str, object] = {}
        self.hurdle_q_models_: List[object] = []
        self.seq_models_: List[dict] = []

    def _prepare_daily_frame(self, dy: pd.DataFrame, folder: str, is_predict: bool) -> pd.DataFrame:
        if self.use_water_pruning_and_physics:
            return F.add_era_columns(dy, is_predict=is_predict)
        st = F._read_stations(folder)[["station_id", "longitude", "latitude"]]
        return dy.merge(st, on="station_id", how="left")

    def fit(self, train_dir: str, external_dir: Optional[str] = None) -> "Model":
        # 1. Learn continuous mainland WMO CORE40 stations strictly from training years
        self.synop_core_wmos_ = None
        if self.use_synop_obs and external_dir is not None:
            train_years = _scan_years_in_dir(train_dir)
            self.synop_core_wmos_ = SYN.learn_core_wmo_stations(external_dir, train_years)

        # 2. Load strictly per-(station, year)-isolated daily & 48h sequence dataset (ZERO SIM2)
        ds = F.load_dataset(
            train_dir,
            use_physics=self.use_water_pruning_and_physics,
            return_hourly=False,
            return_sequences=self.use_water_pruning_and_physics,
            external_dir=external_dir,
            use_external_data=False,
            use_synop_obs=self.use_synop_obs,
            synop_core_wmos=self.synop_core_wmos_,
            seq_window=48,
            rh_cal_alpha=RH_CAL_ALPHA if self.use_water_pruning_and_physics else 0.0,
        )
        dy_raw = ds["daily"]
        dy_raw["dh"] = dy_raw["dh"].clip(0.0, 24.0)
        self.has_synop_ = bool(ds.get("has_synop", False))
        seq_ch_all = list(ds.get("seq_channels", []))
        seq48 = ds.get("seq_x")
        seq_yh = ds.get("seq_y_h")

        dy_prep = self._prepare_daily_frame(dy_raw, train_dir, is_predict=False)
        y_all = dy_raw["dh"].values.astype(np.float32)

        # 3. Compute strict c=1.0 training-only sensor-health weight sets (v4QC, SH05, SH075, SH1)
        idx_v4, w_v4 = F.compute_soft_health_weights_and_mask(
            dy_raw,
            use_regime_cleaning=self.use_water_pruning_and_physics,
            clim_power=1.0,
            soft_health_power=0.0,
        )
        idx_sh05, w_sh05 = F.compute_soft_health_weights_and_mask(
            dy_raw,
            use_regime_cleaning=self.use_water_pruning_and_physics,
            clim_power=1.0,
            soft_health_power=0.5,
        )
        idx_sh075, w_sh075 = F.compute_soft_health_weights_and_mask(
            dy_raw,
            use_regime_cleaning=self.use_water_pruning_and_physics,
            clim_power=1.0,
            soft_health_power=0.75,
        )
        idx_sh1, w_sh1 = F.compute_soft_health_weights_and_mask(
            dy_raw,
            use_regime_cleaning=self.use_water_pruning_and_physics,
            clim_power=1.0,
            soft_health_power=1.0,
        )
        self.is_small_data_ = len(idx_v4) < 5000

        # 4. Select clean daily GBDT & Hurdle feature columns
        if self.use_water_pruning_and_physics:
            all_d = F.get_daily_feature_columns(dy_prep, include_era=True)
            self.daily_pure_cols_ = _select_pure_plus_daily_cols(all_d)
            syn_d = _select_synop_daily_cols(all_d) if self.has_synop_ else []
            self.hurdle_cols_ = list(dict.fromkeys(self.daily_pure_cols_ + syn_d))
        else:
            all_d = F.get_daily_feature_columns(dy_prep, include_era=False)
            raw_cols = [c for c in all_d if not c.startswith(("sim_", "lag1_sim_"))]
            self.daily_pure_cols_ = raw_cols + [c for c in ["latitude", "longitude"] if c in dy_prep.columns]
            self.hurdle_cols_ = list(self.daily_pure_cols_)

        # --- A. 2 Modern-CART Daily L1 GBDT Models (LGBM ExtraTrees + CatBoost, SH05) ---
        X_sh05 = dy_prep.iloc[idx_sh05][self.daily_pure_cols_].values.astype(np.float32)
        y_sh05 = y_all[idx_sh05]

        n_est_lgb = 200 if self.is_small_data_ else 1200
        n_iter_cb = 300 if self.is_small_data_ else 1500
        min_leaf = 10 if self.is_small_data_ else 60
        num_leaves = 31 if self.is_small_data_ else 63

        self.daily_models_ = {}
        m_et = lgb.LGBMRegressor(
            objective="mae",
            extra_trees=True,
            n_estimators=n_est_lgb,
            learning_rate=0.025,
            num_leaves=num_leaves,
            min_child_samples=min_leaf,
            subsample=0.80,
            subsample_freq=1,
            colsample_bytree=0.55,
            reg_alpha=1.5,
            reg_lambda=4.0,
            random_state=42,
            n_jobs=12,
            verbose=-1,
        )
        m_et.fit(X_sh05, y_sh05, sample_weight=w_sh05)
        self.daily_models_["lgbm_et_pure"] = m_et

        m_cb = CatBoostRegressor(
            loss_function="MAE",
            iterations=n_iter_cb,
            learning_rate=0.035,
            depth=6 if self.is_small_data_ else 7,
            l2_leaf_reg=6.0,
            random_strength=1.2,
            subsample=0.80,
            rsm=0.55,
            random_seed=42,
            thread_count=12,
            verbose=0,
        )
        m_cb.fit(X_sh05, y_sh05, sample_weight=w_sh05)
        self.daily_models_["catboost_pure"] = m_cb
        del X_sh05

        # --- B. Exact 5-Quantile Continuous Bayes-Optimal [0, 24] L1 Hurdle ---
        self.hurdle_p0_models_ = {}
        self.hurdle_p24_models_ = {}
        self.hurdle_q_models_ = []
        if self.use_bayes_hurdle:
            X_h_bnd = dy_prep.iloc[idx_sh075][self.hurdle_cols_].values.astype(np.float32)
            y_h_bnd = y_all[idx_sh075]
            y0 = (y_h_bnd <= 0.05).astype(np.int32)
            y24 = (y_h_bnd >= 23.8).astype(np.int32)

            c_est = 120 if self.is_small_data_ else 700
            cb_iter = 160 if self.is_small_data_ else 800
            c_leaf = 10 if self.is_small_data_ else 60
            c_leaves = 23 if self.is_small_data_ else 48

            if y0.sum() >= 15 and (1 - y0).sum() >= 15:
                cl0 = lgb.LGBMClassifier(
                    objective="binary",
                    extra_trees=True,
                    n_estimators=c_est,
                    learning_rate=0.028,
                    num_leaves=c_leaves,
                    min_child_samples=c_leaf,
                    subsample=0.80,
                    subsample_freq=1,
                    colsample_bytree=0.55,
                    reg_alpha=1.5,
                    reg_lambda=4.0,
                    random_state=42,
                    n_jobs=12,
                    verbose=-1,
                )
                cl0.fit(X_h_bnd, y0, sample_weight=w_sh075)
                self.hurdle_p0_models_["lgb"] = cl0

                cc0 = CatBoostClassifier(
                    loss_function="Logloss",
                    iterations=cb_iter,
                    learning_rate=0.04,
                    depth=5 if self.is_small_data_ else 6,
                    l2_leaf_reg=6.0,
                    random_seed=42,
                    thread_count=12,
                    verbose=0,
                )
                cc0.fit(X_h_bnd, y0, sample_weight=w_sh075)
                self.hurdle_p0_models_["cb"] = cc0

            if y24.sum() >= 15 and (1 - y24).sum() >= 15:
                cl24 = lgb.LGBMClassifier(
                    objective="binary",
                    extra_trees=True,
                    n_estimators=c_est,
                    learning_rate=0.028,
                    num_leaves=c_leaves,
                    min_child_samples=c_leaf,
                    subsample=0.80,
                    subsample_freq=1,
                    colsample_bytree=0.55,
                    reg_alpha=1.5,
                    reg_lambda=4.0,
                    random_state=142,
                    n_jobs=12,
                    verbose=-1,
                )
                cl24.fit(X_h_bnd, y24, sample_weight=w_sh075)
                self.hurdle_p24_models_["lgb"] = cl24

                cc24 = CatBoostClassifier(
                    loss_function="Logloss",
                    iterations=cb_iter,
                    learning_rate=0.04,
                    depth=5 if self.is_small_data_ else 6,
                    l2_leaf_reg=6.0,
                    random_seed=142,
                    thread_count=12,
                    verbose=0,
                )
                cc24.fit(X_h_bnd, y24, sample_weight=w_sh075)
                self.hurdle_p24_models_["cb"] = cc24

            del X_h_bnd

            # 5 Interior Conditional Quantile Regressors (0.05 < dh < 23.8)
            int_mask = (y_sh05 > 0.05) & (y_sh05 < 23.8)
            if int_mask.sum() >= 100:
                idx_int = idx_sh05[int_mask]
                w_int = w_sh05[int_mask].copy()
                w_int *= len(w_int) / (w_int.sum() + 1e-12)
                X_int = dy_prep.iloc[idx_int][self.hurdle_cols_].values.astype(np.float32)
                y_int = y_all[idx_int]
                q_est = 140 if self.is_small_data_ else 950
                q_leaf = 10 if self.is_small_data_ else 70
                q_leaves = 23 if self.is_small_data_ else 48
                for alpha in QUANTILE_ALPHAS:
                    mq = lgb.LGBMRegressor(
                        objective="quantile",
                        alpha=alpha,
                        extra_trees=True,
                        n_estimators=q_est,
                        learning_rate=0.028,
                        num_leaves=q_leaves,
                        min_child_samples=q_leaf,
                        subsample=0.80,
                        subsample_freq=1,
                        colsample_bytree=0.55,
                        reg_alpha=1.5,
                        reg_lambda=4.0,
                        random_state=42,
                        n_jobs=12,
                        verbose=-1,
                    )
                    mq.fit(X_int, y_int, sample_weight=w_int)
                    self.hurdle_q_models_.append(mq)
                del X_int

        gc.collect()

        if not self.use_water_pruning_and_physics:
            return self

        # --- C. 5 Pruned 48h Sequence Neural Models (3 Distinct Families + TAP + Boundary Heads) ---
        self.seq_models_ = []
        if seq48 is not None and len(seq48) == len(dy_prep) and len(idx_v4) > 0:
            syn_hr_avail = [c for c in SYN.SYNOP_HOURLY_CHANNELS if self.has_synop_ and c in seq_ch_all]
            syn_st_avail = [c for c in SYNOP_STATIC_COLS if self.has_synop_ and c in dy_prep.columns]

            ch_pruned_pure = [c for c in PRUNED_SEQ_CHANNELS if c in seq_ch_all]
            ch_pruned_syn = ch_pruned_pure + syn_hr_avail
            ch_pruned_et4_syn = ch_pruned_pure + [c for c in WATER_ET4_CHANNELS if c in seq_ch_all] + syn_hr_avail

            st_pruned_pure = [c for c in PRUNED_STATIC_COLS if c in dy_prep.columns] or self.daily_pure_cols_[:20]
            st_pruned_syn = st_pruned_pure + syn_st_avail
            st_pruned_et4_syn = st_pruned_syn + [c for c in WATER_ET4_STATIC_COLS if c in dy_prep.columns]

            nn_epochs = 4 if self.is_small_data_ else 11
            nn_bs = 64 if self.is_small_data_ else 384
            nn_hidden = 64 if self.is_small_data_ else 128

            # (key, arch, seq_channels, static_cols, weight_mode, seed)
            dl_specs = [
                ("bigru_prun_syn_v4qc",   "conv_bigru",     ch_pruned_syn,     st_pruned_syn,     "v4qc", 2026),
                ("bigru_w1_et4_syn",      "conv_bigru",     ch_pruned_et4_syn, st_pruned_et4_syn, "v4qc", 1042),
                ("bigru_prun_pure_sh1",   "conv_bigru",     ch_pruned_pure,    st_pruned_pure,    "sh1",  42),
                ("tcn_attn_prun_syn_sh1", "tcn_attn",       ch_pruned_syn,     st_pruned_syn,     "sh1",  42),
                ("sebilstm_prun_syn_v4qc","se_conv_bilstm", ch_pruned_syn,     st_pruned_syn,     "v4qc", 2026),
            ]

            for key, arch, ch_list, st_list, w_mode, sd in dl_specs:
                tr_i, tr_w = (idx_sh1, w_sh1) if w_mode == "sh1" else (idx_v4, w_v4)
                sx_tr = _align_seq_tensor(seq48[tr_i], seq_ch_all, ch_list, window=48)
                st_tr = dy_prep.iloc[tr_i][st_list].values.astype(np.float32)
                syh_tr = seq_yh[tr_i] if seq_yh is not None else None

                net, scaler, _ = NN.train_sequence_model(
                    arch=arch,
                    seq_tr=sx_tr,
                    st_tr=st_tr,
                    y_dh_tr=y_all[tr_i],
                    y_h_tr=syh_tr,
                    w_tr=tr_w,
                    epochs=nn_epochs,
                    batch_size=nn_bs,
                    lr=1.5e-3,
                    weight_decay=4.5e-3,
                    hidden=nn_hidden,
                    dropout=0.25,
                    hourly_loss_weight=0.35,
                    noise_std=0.02,
                    use_tap_head=True,
                    boundary_loss_weight=0.12 if self.use_bayes_hurdle else 0.0,
                    seed=sd,
                )
                self.seq_models_.append({
                    "key": key,
                    "arch": arch,
                    "channels": list(ch_list),
                    "static_cols": list(st_list),
                    "model": net.cpu(),
                    "scaler": scaler,
                })
                del sx_tr, st_tr
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        del ds, seq48, seq_yh, dy_prep, dy_raw
        gc.collect()
        return self

    def predict(self, test_dir: str, external_dir: Optional[str] = None) -> pd.DataFrame:
        ds = F.load_dataset(
            test_dir,
            use_physics=self.use_water_pruning_and_physics,
            return_hourly=False,
            return_sequences=self.use_water_pruning_and_physics and bool(self.seq_models_),
            external_dir=external_dir,
            use_external_data=False,
            use_synop_obs=self.use_synop_obs and self.has_synop_,
            synop_core_wmos=self.synop_core_wmos_,
            seq_window=48,
            rh_cal_alpha=RH_CAL_ALPHA if self.use_water_pruning_and_physics else 0.0,
        )
        dy_raw = ds["daily"]
        dy_prep = self._prepare_daily_frame(dy_raw, test_dir, is_predict=True)
        seq48 = ds.get("seq_x")
        cur_ch = list(ds.get("seq_channels", []))

        # Defensively ensure all expected daily/static columns exist (even if SYNOP is absent at predict time)
        needed_cols = set(self.daily_pure_cols_) | set(self.hurdle_cols_)
        for entry in self.seq_models_:
            needed_cols.update(entry["static_cols"])
        missing_cols = [c for c in sorted(needed_cols) if c not in dy_prep.columns]
        if missing_cols:
            dy_prep = pd.concat(
                [dy_prep, pd.DataFrame(np.nan, index=dy_prep.index, columns=missing_cols)],
                axis=1,
            )

        # 1. Daily Modern-CART GBDT predictions
        X_te_pure = dy_prep[self.daily_pure_cols_].values.astype(np.float32)
        comp_preds: Dict[str, np.ndarray] = {}
        for name, m in self.daily_models_.items():
            comp_preds[name] = np.clip(m.predict(X_te_pure), 0.0, 24.0).astype(np.float64)
        fallback_p = 0.55 * comp_preds["lgbm_et_pure"] + 0.45 * comp_preds["catboost_pure"]

        # 2. 5 Pruned 48h Sequence Neural Model predictions (+ TAP boundary probabilities)
        dl_p0_list: List[np.ndarray] = []
        dl_p24_list: List[np.ndarray] = []
        if self.seq_models_ and seq48 is not None and len(seq48) == len(dy_raw):
            for entry in self.seq_models_:
                sx_te = _align_seq_tensor(seq48, cur_ch, entry["channels"], window=48)
                st_te = dy_prep[entry["static_cols"]].values.astype(np.float32)
                p_dh, _, bp0, bp24 = NN.predict_sequence_with_boundary(entry["model"], entry["scaler"], sx_te, st_te)
                entry["model"] = entry["model"].cpu()
                comp_preds[entry["key"]] = np.clip(p_dh, 0.0, 24.0).astype(np.float64)
                if bp0 is not None:
                    dl_p0_list.append(bp0.astype(np.float64))
                    dl_p24_list.append(bp24.astype(np.float64))

        # 3. Clean CV-validated Weighted Mean across active models
        if self.use_water_pruning_and_physics:
            active = [k for k in ENSEMBLE_WEIGHTS if k in comp_preds]
            w_vec = np.array([ENSEMBLE_WEIGHTS[k] for k in active], dtype=np.float64)
        else:
            active = [k for k in ("lgbm_et_pure", "catboost_pure") if k in comp_preds]
            w_vec = np.array([0.55 if k == "lgbm_et_pure" else 0.45 for k in active], dtype=np.float64)
        w_vec /= w_vec.sum()
        mat = np.column_stack([comp_preds[k] for k in active])
        p_final = np.clip(np.nan_to_num(mat @ w_vec, nan=float(np.nanmedian(fallback_p))), 0.0, 24.0)

        # 4. Exact 5-Quantile Continuous Bayes-Optimal [0, 24] L1 Hurdle Calibration
        if self.use_bayes_hurdle and (self.hurdle_p0_models_ or dl_p0_list):
            X_te_h = dy_prep[self.hurdle_cols_].values.astype(np.float32)

            gbdt_p0 = None
            if self.hurdle_p0_models_:
                ps = [m.predict_proba(X_te_h)[:, 1] for m in self.hurdle_p0_models_.values()]
                gbdt_p0 = np.mean(ps, axis=0).astype(np.float64)

            gbdt_p24 = None
            if self.hurdle_p24_models_:
                ps = [m.predict_proba(X_te_h)[:, 1] for m in self.hurdle_p24_models_.values()]
                gbdt_p24 = np.mean(ps, axis=0).astype(np.float64)

            dl_p0 = np.mean(dl_p0_list, axis=0) if dl_p0_list else None
            dl_p24 = np.mean(dl_p24_list, axis=0) if dl_p24_list else None

            if gbdt_p0 is not None and dl_p0 is not None:
                p0 = 0.50 * gbdt_p0 + 0.50 * dl_p0
            else:
                p0 = gbdt_p0 if gbdt_p0 is not None else (dl_p0 if dl_p0 is not None else np.zeros(len(p_final)))

            if gbdt_p24 is not None and dl_p24 is not None:
                p24 = 0.50 * gbdt_p24 + 0.50 * dl_p24
            else:
                p24 = gbdt_p24 if gbdt_p24 is not None else (dl_p24 if dl_p24 is not None else np.zeros(len(p_final)))

            if len(self.hurdle_q_models_) == len(QUANTILE_ALPHAS):
                q_mat = np.column_stack([np.clip(mq.predict(X_te_h), 0.0, 24.0) for mq in self.hurdle_q_models_])
                q_mat = np.sort(q_mat, axis=1)  # Enforce exact quantile monotonicity
                alphas = np.asarray(QUANTILE_ALPHAS, dtype=np.float64)
                tau_star = np.clip((0.50 - p0) / np.maximum(1.0 - p0 - p24, 1e-4), 0.0, 1.0)
                q_shift = _interp_quantiles(q_mat, alphas, tau_star) - _interp_quantiles(
                    q_mat, alphas, np.full_like(tau_star, 0.50)
                )
                p_int = np.clip(p_final + BAYES_SHIFT_SCALE * q_shift, 0.0, 24.0)
            else:
                p_int = p_final

            p_final = np.where(p0 >= 0.50, 0.0, np.where(p24 >= 0.50, 24.0, p_int))
            p_final = np.clip(p_final, 0.0, 24.0)

        return pd.DataFrame({
            "station_id": dy_raw["station_id"].astype(str).values,
            "date": dy_raw["date_j"].astype(str).values,
            "dh": p_final.astype(np.float64),
        })
