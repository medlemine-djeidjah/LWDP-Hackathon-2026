"""Hackathon-compliant Model class (v4) for INRAE Leaf Wetness Duration Prediction (2026).

Interface (matches code_kit/run.py):
    Model(use_physics_and_sequence=True, use_sim2_reanalysis=True, use_bayes_hurdle=True)
    fit(train_dir, external_dir=None) -> self
    predict(test_dir, external_dir=None) -> pd.DataFrame(['station_id', 'date', 'dh'])

Three boolean-flagged Original Contributions (all True by default, max 3 per rules,
with one dedicated boolean flag for our external data source as required):
  1. use_physics_and_sequence:
       - Hourly sensor cleaning + damped unsupervised per-(station, year) rainy-night
         hygrometer drift self-calibration (alpha=0.45, correcting the 2023-2026 INRAE
         capacitive hygrometer gain drift strictly from weather with zero target leakage).
       - Thermodynamic & actinothermic dew/drying physics (Td, T-Td, grass I5-Td & I1n-Td,
         radiative cooling I5-T, VPD, Stull wet-bulb, FAO-56 Kt, signed Penman-Monteith LE,
         3-regime 1D canopy water-balance ODE, diurnal sub-periods, causal multi-day memory).
       - 14-parameter 3-Quantile Physical Canopy ODE (`CalibratedI5CanopyODE`) calibrated
         strictly on modern training INRAE rows -> daily + hourly physical trajectories for GBDTs.
       - Training-only sensor-fault QC, overseas exclusion, dropping raw lat/lon, INRAE
         2015-2018 vs 2019+ sensor-era alignment, and exact c=1.0 equal climate-zone balancing
         (matching the 1-station-per-climate Public & Private Kaggle splits).
       - Balanced 42% Multi-Resolution GBDTs (Daily L1: LGBM_ET, LGBM, CatBoost, XGB_L1_GPU;
         Hourly 6-min + ODE trajectories: Hourly_XGB_GPU, Hourly_LGBM) + 58% Three-Family
         Spatially-Regularized 48h & 72h PyTorch GPU Sequence Models (ConvBiGRUNet NoTAP & TAP,
         SEConvBiLSTMNet TAP, DilatedTCNAttnNet 48h & 72h TAP; dual raw-RH & drift-cal-RH seeds)
         with Temporal Attention Pooling Daily-L1 Residual Heads, aggregated via L1-robust
         50/50 Weighted Mean + Weighted Median.
  2. use_sim2_reanalysis:
       Météo-France SIM2 / SAFRAN 8x8 km daily meteorological reanalysis (zero leaf wetness
       columns; documented in external_data.md): downward longwave IR cooling & sky emissivity,
       Soil Wetness Index (SWI/SSWI), real/potential ET evaporative fraction, snowpack/snow
       fraction, specific humidity -> `lgbm_et_sim2` and `tcn_attn_72h_tap_sim2` (strictly pure
       physical SIM2 variables for neural nets). Degrades gracefully when external_dir is None.
  3. use_bayes_hurdle:
       Threshold-free Joint (GBDT + Sequence-DL) Bayes-Optimal [0, 24] L1 Hurdle Calibration:
       combines calibrated P(dh==0) and P(dh>=23.8) from LGBMClassifier + CatBoostClassifier
       and all TAP Sequence-DL boundary heads (`0.55 * P_GBDT + 0.45 * P_DL`), applying the
       exact L1 conditional-median theorem (`P >= 0.50` -> exact 0 or 24) with zero tuned thresholds.
"""
import gc
import warnings
from typing import Dict, List, Optional

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor

import features as F
import nn_models as NN
import physics_ode as ODE

warnings.filterwarnings("ignore")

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

RH_CAL_ALPHA = 0.45


def _weighted_median_rows(mat: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Compute row-wise weighted median for L1-robust ensembling."""
    w = np.asarray(weights, dtype=np.float64)
    w = w / (w.sum() + 1e-12)
    out = np.empty(len(mat), dtype=np.float64)
    for i in range(len(mat)):
        row = mat[i]
        idx = np.argsort(row)
        pos = min(int(np.searchsorted(np.cumsum(w[idx]), 0.5)), len(idx) - 1)
        out[i] = row[idx[pos]]
    return out


def _align_seq_tensor(
    seq_x: np.ndarray,
    cur_channels: List[str],
    expected_channels: List[str],
    window: int,
) -> np.ndarray:
    """Slice window and defensively align sequence channels even if SIM2 is partial/absent."""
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
    def __init__(
        self,
        use_physics_and_sequence: bool = True,
        use_sim2_reanalysis: bool = True,
        use_bayes_hurdle: bool = True,
    ):
        self.use_physics_and_sequence = bool(use_physics_and_sequence)
        self.use_sim2_reanalysis = bool(use_sim2_reanalysis)
        self.use_bayes_hurdle = bool(use_bayes_hurdle)

        # Learned artifacts populated strictly in fit()
        self.daily_pure_cols_: List[str] = []
        self.daily_sim2_cols_: List[str] = []
        self.hr_feat_cols_: List[str] = []
        self.hr_merge_cols_: List[str] = []
        self.static_clean_cols_: List[str] = []
        self.static_sim2_cols_: List[str] = []
        self.dl_pure_channels_: List[str] = []
        self.dl_sim2_channels_: List[str] = []
        self.has_sim2_: bool = False
        self.has_ode_: bool = False
        self.is_small_data_: bool = False

        self.ode_model_: Optional[ODE.CalibratedI5CanopyODE] = None
        self.daily_models_: Dict[str, List[object]] = {}
        self.daily_sim2_models_: Dict[str, List[object]] = {}
        self.hourly_models_: Dict[str, object] = {}
        self.hurdle_p0_models_: Dict[str, object] = {}
        self.hurdle_p24_models_: Dict[str, object] = {}
        self.seq_models_: List[dict] = []

    def _prepare_daily_frame(self, dy: pd.DataFrame, folder: str, is_predict: bool) -> pd.DataFrame:
        if self.use_physics_and_sequence:
            return F.add_era_columns(dy, is_predict=is_predict)
        st = F._read_stations(folder)[["station_id", "longitude", "latitude"]]
        return dy.merge(st, on="station_id", how="left")

    def fit(self, train_dir: str, external_dir: Optional[str] = None) -> "Model":
        need_hourly = self.use_physics_and_sequence
        ds_cal = F.load_dataset(
            train_dir,
            use_physics=self.use_physics_and_sequence,
            return_hourly=need_hourly,
            return_sequences=need_hourly,
            external_dir=external_dir,
            use_external_data=self.use_sim2_reanalysis,
            seq_window=72,
            rh_cal_alpha=RH_CAL_ALPHA if self.use_physics_and_sequence else 0.0,
        )
        dy_raw = ds_cal["daily"]
        dy_raw["dh"] = dy_raw["dh"].clip(0.0, 24.0)
        self.has_sim2_ = bool(ds_cal.get("has_sim2", False))
        seq_ch_all = list(ds_cal["seq_channels"])
        seq72_cal = ds_cal.get("seq_x")
        seq_yh = ds_cal.get("seq_y_h")

        # Strict c=1.0 equal climate-zone balancing + sensor QC + hardware-era weighting
        keep_mask, w_tr = F.compute_regime_weights_and_mask(
            dy_raw, use_regime_cleaning=self.use_physics_and_sequence, clim_power=1.0
        )
        dy_prep = self._prepare_daily_frame(dy_raw, train_dir, is_predict=False)
        tr_idx = np.flatnonzero(keep_mask.values)
        self.is_small_data_ = len(tr_idx) < 5000

        # --- 0. Fit 14-Param 3-Quantile Physical Canopy ODE strictly on training rows ---
        self.ode_model_ = None
        self.has_ode_ = False
        ode_tr_dict: Optional[Dict[str, np.ndarray]] = None
        if (
            self.use_physics_and_sequence
            and seq72_cal is not None
            and seq_yh is not None
            and np.isfinite(seq_yh[tr_idx]).all(axis=1).sum() >= 100
        ):
            mod_yrs = dy_raw.iloc[tr_idx]["year"].values
            ode_sel = (mod_yrs >= 2019) if (mod_yrs >= 2019).sum() >= 500 else np.ones(len(tr_idx), dtype=bool)
            self.ode_model_ = ODE.fit_inrae_i5_ode(
                seq72_cal[tr_idx[ode_sel], :48, :],
                seq_ch_all,
                seq_yh[tr_idx[ode_sel]],
                w_tr[ode_sel],
                epochs=15 if self.is_small_data_ else 45,
                seed=42,
            )
            ode_tr_dict = ODE.predict_inrae_i5_ode(self.ode_model_, seq72_cal[tr_idx, :48, :], seq_ch_all)
            self.has_ode_ = True

        # Select clean daily features (pure v1_318 + 14 ODE for pure models; + SIM2 for SIM2 model)
        if self.use_physics_and_sequence:
            all_d = F.get_daily_feature_columns(dy_prep, include_era=True)
            base_pure = [c for c in all_d if not any(tok in c for tok in POST_V1_TOKENS)]
            sim2_d = [c for c in all_d if c.startswith(("sim_", "lag1_sim_"))]
            self.daily_pure_cols_ = base_pure + (ODE_DAILY_COLS if self.has_ode_ else [])
            self.daily_sim2_cols_ = base_pure + sim2_d + (ODE_DAILY_COLS if self.has_ode_ else [])
        else:
            base_cols = F.get_daily_feature_columns(dy_prep, include_era=False)
            self.daily_pure_cols_ = base_cols + [c for c in ["latitude", "longitude"] if c in dy_prep.columns]
            self.daily_sim2_cols_ = list(self.daily_pure_cols_)

        tr_df = dy_prep.iloc[tr_idx].copy()
        if self.has_ode_ and ode_tr_dict is not None:
            for oc in ODE_DAILY_COLS:
                tr_df[oc] = ode_tr_dict[oc]

        X_tr_pure = tr_df[self.daily_pure_cols_]
        y_tr = tr_df["dh"].values.astype(np.float32)

        min_leaf_et = 10 if self.is_small_data_ else 40
        min_leaf_lgb = 10 if self.is_small_data_ else 45
        n_est_et = 260 if self.is_small_data_ else 1400
        n_est_lgb = 220 if self.is_small_data_ else 1200
        n_iter_cb = 350 if self.is_small_data_ else 2200
        n_est_xgb = 240 if self.is_small_data_ else 1400

        # --- 1. Daily L1 GBDT Family (RH-cal + CalibratedI5ODE, strict c=1.0) ---
        self.daily_models_ = {}
        self.daily_sim2_models_ = {}

        et_seeds = [42] if self.is_small_data_ else [42, 1042]
        self.daily_models_["lgbm_et"] = []
        for sd in et_seeds:
            m = lgb.LGBMRegressor(
                objective="mae", extra_trees=True, n_estimators=n_est_et, learning_rate=0.025,
                num_leaves=31 if self.is_small_data_ else 95, colsample_bytree=0.55,
                subsample=0.80, subsample_freq=1, min_child_samples=min_leaf_et,
                reg_alpha=1.2, reg_lambda=3.5, random_state=sd, n_jobs=8, verbose=-1,
            )
            m.fit(X_tr_pure, y_tr, sample_weight=w_tr)
            self.daily_models_["lgbm_et"].append(m)

        if self.has_sim2_ and len(self.daily_sim2_cols_) > len(self.daily_pure_cols_):
            X_tr_sim2 = tr_df[self.daily_sim2_cols_]
            self.daily_sim2_models_["lgbm_et_sim2"] = []
            for sd in et_seeds:
                ms = lgb.LGBMRegressor(
                    objective="mae", extra_trees=True, n_estimators=n_est_et, learning_rate=0.025,
                    num_leaves=31 if self.is_small_data_ else 95, colsample_bytree=0.55,
                    subsample=0.80, subsample_freq=1, min_child_samples=min_leaf_et,
                    reg_alpha=1.2, reg_lambda=3.5, random_state=sd + 77, n_jobs=8, verbose=-1,
                )
                ms.fit(X_tr_sim2, y_tr, sample_weight=w_tr)
                self.daily_sim2_models_["lgbm_et_sim2"].append(ms)
            del X_tr_sim2

        lgb_seeds = [42] if self.is_small_data_ else [42, 1042]
        self.daily_models_["lgbm"] = []
        for sd in lgb_seeds:
            m_lgb = lgb.LGBMRegressor(
                objective="mae", n_estimators=n_est_lgb, learning_rate=0.025,
                num_leaves=31 if self.is_small_data_ else 63, colsample_bytree=0.55,
                subsample=0.80, subsample_freq=1, min_child_samples=min_leaf_lgb,
                reg_alpha=1.5, reg_lambda=4.0, random_state=sd, n_jobs=8, verbose=-1,
            )
            m_lgb.fit(X_tr_pure, y_tr, sample_weight=w_tr)
            self.daily_models_["lgbm"].append(m_lgb)

        m_cb = CatBoostRegressor(
            loss_function="MAE", iterations=n_iter_cb, learning_rate=0.035,
            depth=6 if self.is_small_data_ else 7, l2_leaf_reg=6.0, random_strength=1.5,
            subsample=0.80, rsm=0.60, random_seed=42, thread_count=8, verbose=0,
        )
        m_cb.fit(X_tr_pure, y_tr, sample_weight=w_tr)
        self.daily_models_["catboost"] = [m_cb]

        m_xgb = xgb.XGBRegressor(
            objective="reg:absoluteerror", tree_method="hist",
            device="cuda" if torch.cuda.is_available() else "cpu",
            n_estimators=n_est_xgb, learning_rate=0.025, max_depth=6 if self.is_small_data_ else 7,
            min_child_weight=15 if self.is_small_data_ else 50, subsample=0.80,
            colsample_bytree=0.55, reg_alpha=1.5, reg_lambda=4.0, random_state=42, n_jobs=8,
        )
        m_xgb.fit(X_tr_pure.values.astype(np.float32), y_tr, sample_weight=w_tr)
        self.daily_models_["xgb_l1"] = [m_xgb]

        # --- 2. Bayes-Optimal [0, 24] Hurdle Classifiers (LGBM + CatBoost GPU) ---
        self.hurdle_p0_models_ = {}
        self.hurdle_p24_models_ = {}
        if self.use_bayes_hurdle and not self.is_small_data_:
            y0 = (y_tr <= 1e-4).astype(int)
            y24 = (y_tr >= 23.8).astype(int)
            if y0.sum() >= 20 and (1 - y0).sum() >= 20:
                c0_lgb = lgb.LGBMClassifier(
                    objective="binary", n_estimators=550, learning_rate=0.03, num_leaves=47,
                    colsample_bytree=0.55, subsample=0.80, subsample_freq=1, min_child_samples=60,
                    reg_alpha=1.5, reg_lambda=4.0, random_state=42, n_jobs=8, verbose=-1,
                )
                c0_lgb.fit(X_tr_pure, y0, sample_weight=w_tr)
                self.hurdle_p0_models_["lgb"] = c0_lgb

                c0_cb = CatBoostClassifier(
                    loss_function="Logloss", task_type="GPU" if torch.cuda.is_available() else "CPU",
                    iterations=1200, learning_rate=0.035, depth=6, l2_leaf_reg=6.0,
                    random_seed=42, verbose=0,
                )
                c0_cb.fit(X_tr_pure.values.astype(np.float32), y0, sample_weight=w_tr)
                self.hurdle_p0_models_["cb"] = c0_cb

            if y24.sum() >= 20 and (1 - y24).sum() >= 20:
                c24_lgb = lgb.LGBMClassifier(
                    objective="binary", n_estimators=400, learning_rate=0.03, num_leaves=31,
                    colsample_bytree=0.55, subsample=0.80, subsample_freq=1, min_child_samples=60,
                    reg_alpha=1.5, reg_lambda=4.0, random_state=142, n_jobs=8, verbose=-1,
                )
                c24_lgb.fit(X_tr_pure, y24, sample_weight=w_tr)
                self.hurdle_p24_models_["lgb"] = c24_lgb

                c24_cb = CatBoostClassifier(
                    loss_function="Logloss", task_type="GPU" if torch.cuda.is_available() else "CPU",
                    iterations=900, learning_rate=0.035, depth=6, l2_leaf_reg=6.0,
                    random_seed=142, verbose=0,
                )
                c24_cb.fit(X_tr_pure.values.astype(np.float32), y24, sample_weight=w_tr)
                self.hurdle_p24_models_["cb"] = c24_cb

        del X_tr_pure, tr_df
        gc.collect()

        if not self.use_physics_and_sequence:
            return self

        # --- 3. Hourly 6-Minute Wetness GBDTs (+ Hourly CalibratedI5ODE Trajectories!) ---
        hr_df = ds_cal.get("hourly")
        self.hourly_models_ = {}
        if hr_df is not None and len(hr_df) > 0 and "h" in hr_df.columns and hr_df["h"].notna().any():
            self.hr_merge_cols_ = [c for c in V1_HR_MERGE_COLS if c in dy_prep.columns]
            hr_full = hr_df.merge(dy_prep[["station_id", "date_j"] + self.hr_merge_cols_], on=["station_id", "date_j"], how="left")
            self.hr_feat_cols_ = list(dict.fromkeys(
                [c for c in V1_SEQ_CHANNELS if c in hr_full.columns] + self.hr_merge_cols_
            ))

            dy_key = pd.MultiIndex.from_arrays([dy_raw["station_id"].values, dy_raw["date_j"].values])
            hr_key = pd.MultiIndex.from_arrays([hr_full["station_id"].values, hr_full["date_j"].values])
            hr_to_dy = dy_key.get_indexer(hr_key)

            tr_pos = np.full(len(dy_raw), -1, dtype=np.int32)
            tr_pos[tr_idx] = np.arange(len(tr_idx), dtype=np.int32)
            safe_h2d = np.maximum(hr_to_dy, 0)
            hr_tr_mask = (hr_to_dy >= 0) & hr_full["h"].notna().values & (tr_pos[safe_h2d] >= 0)

            X_hr = hr_full.loc[hr_tr_mask, self.hr_feat_cols_].values.astype(np.float32)
            p_tr = tr_pos[hr_to_dy[hr_tr_mask]]
            if self.has_ode_ and ode_tr_dict is not None:
                h_idx = np.clip(hr_full.loc[hr_tr_mask, "heure"].values.astype(np.int32) - 1, 0, 23)
                ode_h = np.column_stack([
                    ode_tr_dict["hourly_q50"][p_tr, h_idx],
                    ode_tr_dict["hourly_q70"][p_tr, h_idx],
                    ode_tr_dict["hourly_q30"][p_tr, h_idx],
                ]).astype(np.float32)
                X_hr = np.hstack([X_hr, ode_h])

            y_hr = np.clip(hr_full.loc[hr_tr_mask, "h"].values.astype(np.float32), 0.0, 1.0)
            w_hr = w_tr[p_tr]

            m_hr_xgb = xgb.XGBRegressor(
                objective="reg:logistic", tree_method="hist",
                device="cuda" if torch.cuda.is_available() else "cpu",
                n_estimators=180 if self.is_small_data_ else 850, learning_rate=0.045,
                max_depth=6 if self.is_small_data_ else 7,
                min_child_weight=20 if self.is_small_data_ else 100,
                subsample=0.80, colsample_bytree=0.75, reg_alpha=1.0, reg_lambda=4.0,
                random_state=42, n_jobs=8,
            )
            m_hr_xgb.fit(X_hr, y_hr, sample_weight=w_hr)
            self.hourly_models_["hr_xgb"] = m_hr_xgb

            m_hr_lgb = lgb.LGBMRegressor(
                objective="xentropy", n_estimators=180 if self.is_small_data_ else 750,
                learning_rate=0.05, num_leaves=31 if self.is_small_data_ else 63,
                colsample_bytree=0.75, subsample=0.80, subsample_freq=1,
                min_child_samples=30 if self.is_small_data_ else 150,
                reg_alpha=1.0, reg_lambda=3.0, random_state=42, n_jobs=8, verbose=-1,
            )
            m_hr_lgb.fit(X_hr, y_hr, sample_weight=w_hr)
            self.hourly_models_["hr_lgbm"] = m_hr_lgb

            del hr_full, X_hr, y_hr, w_hr
        ds_cal["hourly"] = None
        del ode_tr_dict
        gc.collect()

        # --- 4. Three-Family Spatially-Regularized 48h & 72h PyTorch GPU Sequence Models ---
        # Dual-stream bagging: 1 Raw-RH seed (2023/2024 optimal) + 1 Drift-Cal-RH seed (2025/2026 optimal)!
        self.seq_models_ = []
        if seq72_cal is not None and len(seq72_cal) == len(dy_prep) and len(tr_idx) > 0:
            self.dl_pure_channels_ = [c for c in V1_SEQ_CHANNELS if c in seq_ch_all]
            sim2_b = [c for c in F.SIM2_SEQ_BROADCAST_COLS if self.has_sim2_ and c in seq_ch_all]
            self.dl_sim2_channels_ = self.dl_pure_channels_ + sim2_b
            self.static_clean_cols_ = [c for c in V1_STATIC_COLS if c in dy_prep.columns] or self.daily_pure_cols_[:20]
            self.static_sim2_cols_ = self.static_clean_cols_ + [c for c in STATIC_PURE_SIM2 if self.has_sim2_ and c in dy_prep.columns]

            sx_cal_pure = _align_seq_tensor(seq72_cal[tr_idx], seq_ch_all, self.dl_pure_channels_, 72)
            sx_cal_sim2 = _align_seq_tensor(seq72_cal[tr_idx], seq_ch_all, self.dl_sim2_channels_, 72) if sim2_b else None
            st_cal_pure = dy_prep.iloc[tr_idx][self.static_clean_cols_].values.astype(np.float32)
            st_cal_sim2 = dy_prep.iloc[tr_idx][self.static_sim2_cols_].values.astype(np.float32) if sim2_b else None
            syh_tr = seq_yh[tr_idx] if seq_yh is not None else None
            del ds_cal, seq72_cal, dy_prep, dy_raw, seq_yh
            gc.collect()

            # Load raw-RH stream (rh_cal_alpha=0.0) ONLY when full dataset (2-seed dual-stream bagging!)
            sx_raw_pure = sx_raw_sim2 = st_raw_pure = st_raw_sim2 = None
            if not self.is_small_data_:
                ds_raw = F.load_dataset(
                    train_dir, use_physics=True, return_hourly=False, return_sequences=True,
                    external_dir=external_dir, use_external_data=self.has_sim2_,
                    seq_window=72, rh_cal_alpha=0.0,
                )
                dy_r_prep = F.add_era_columns(ds_raw["daily"], is_predict=False)
                r_ch = list(ds_raw["seq_channels"])
                sx_raw_pure = _align_seq_tensor(ds_raw["seq_x"][tr_idx], r_ch, self.dl_pure_channels_, 72)
                sx_raw_sim2 = _align_seq_tensor(ds_raw["seq_x"][tr_idx], r_ch, self.dl_sim2_channels_, 72) if sim2_b else None
                st_raw_pure = dy_r_prep.iloc[tr_idx][self.static_clean_cols_].values.astype(np.float32)
                st_raw_sim2 = dy_r_prep.iloc[tr_idx][self.static_sim2_cols_].values.astype(np.float32) if sim2_b else None
                del ds_raw, dy_r_prep
                gc.collect()

            nn_hidden = 64 if self.is_small_data_ else 128
            # (key, arch, win, use_sim2, use_tap, epochs, lr, wd, drop, [(stream, seed), ...])
            dl_specs = [
                ("conv_bigru_notap",   "conv_bigru",     48, False, False, 5 if self.is_small_data_ else 10, 1.5e-3, 4.5e-3, 0.25,
                 [("cal", 42)] if self.is_small_data_ else [("raw", 42), ("cal", 1042)]),
                ("conv_bigru_tap",     "conv_bigru",     48, False, True,  5 if self.is_small_data_ else 11, 1.4e-3, 4.5e-3, 0.25,
                 [("cal", 142)] if self.is_small_data_ else [("raw", 142), ("cal", 1142)]),
                ("se_conv_bilstm_tap", "se_conv_bilstm", 48, False, True,  5 if self.is_small_data_ else 11, 1.4e-3, 4.5e-3, 0.25,
                 [("cal", 242)] if self.is_small_data_ else [("raw", 242), ("cal", 1242)]),
                ("tcn_attn_48h_tap",   "tcn_attn",       48, False, True,  6 if self.is_small_data_ else 14, 1.2e-3, 3.5e-3, 0.22,
                 [("cal", 342)] if self.is_small_data_ else [("raw", 342), ("cal", 1342)]),
                ("tcn_attn_72h_tap",   "tcn_attn",       72, False, True,  6 if self.is_small_data_ else 12, 1.2e-3, 4.0e-3, 0.24,
                 [("cal", 442)] if self.is_small_data_ else [("raw", 442), ("cal", 1442)]),
            ]
            if sx_cal_sim2 is not None:
                dl_specs.append(
                    ("tcn_attn_72h_tap_sim2", "tcn_attn", 72, True, True, 6 if self.is_small_data_ else 12, 1.2e-3, 4.0e-3, 0.24,
                     [("cal", 542)] if self.is_small_data_ else [("raw", 542), ("cal", 1542)])
                )

            for key, arch, win, use_s2, use_tap, ep, lr_v, wd_v, dr, stream_seeds in dl_specs:
                for stream, sd in stream_seeds:
                    if stream == "raw" and sx_raw_pure is not None:
                        sx_src = sx_raw_sim2 if use_s2 else sx_raw_pure
                        st_src = st_raw_sim2 if use_s2 else st_raw_pure
                    else:
                        sx_src = sx_cal_sim2 if use_s2 else sx_cal_pure
                        st_src = st_cal_sim2 if use_s2 else st_cal_pure
                    net, scaler, _ = NN.train_sequence_model(
                        arch=arch,
                        seq_tr=sx_src[:, :win, :],
                        st_tr=st_src,
                        y_dh_tr=y_tr,
                        y_h_tr=syh_tr,
                        w_tr=w_tr,
                        epochs=ep,
                        batch_size=256,
                        lr=lr_v,
                        weight_decay=wd_v,
                        hidden=nn_hidden,
                        dropout=dr,
                        hourly_loss_weight=0.35,
                        noise_std=0.02,
                        use_tap_head=use_tap,
                        boundary_loss_weight=0.12 if (use_tap and self.use_bayes_hurdle) else 0.0,
                        seed=sd,
                    )
                    self.seq_models_.append({
                        "key": key,
                        "arch": arch,
                        "window": win,
                        "use_sim2": use_s2,
                        "use_tap": use_tap,
                        "stream": stream,
                        "model": net.cpu(),
                        "scaler": scaler,
                    })
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

            del sx_cal_pure, sx_cal_sim2, st_cal_pure, st_cal_sim2
            del sx_raw_pure, sx_raw_sim2, st_raw_pure, st_raw_sim2
            gc.collect()

        return self

    def predict(self, test_dir: str, external_dir: Optional[str] = None) -> pd.DataFrame:
        need_hourly = self.use_physics_and_sequence and (
            bool(self.hourly_models_) or bool(self.seq_models_) or self.has_ode_
        )
        ds_cal = F.load_dataset(
            test_dir,
            use_physics=self.use_physics_and_sequence,
            return_hourly=need_hourly,
            return_sequences=need_hourly,
            external_dir=external_dir,
            use_external_data=self.use_sim2_reanalysis and self.has_sim2_,
            seq_window=72,
            rh_cal_alpha=RH_CAL_ALPHA if self.use_physics_and_sequence else 0.0,
        )
        dy_raw = ds_cal["daily"]
        dy_prep = self._prepare_daily_frame(dy_raw, test_dir, is_predict=True)
        seq72_cal = ds_cal.get("seq_x")
        cur_ch_cal = list(ds_cal.get("seq_channels", []))

        # 0. Compute 14-Param CalibratedI5ODE features strictly from test weather inputs
        ode_te_dict: Optional[Dict[str, np.ndarray]] = None
        if self.has_ode_ and self.ode_model_ is not None and seq72_cal is not None and len(seq72_cal) == len(dy_raw):
            ode_te_dict = ODE.predict_inrae_i5_ode(self.ode_model_, seq72_cal[:, :48, :], cur_ch_cal)
            for oc in ODE_DAILY_COLS:
                dy_prep[oc] = ode_te_dict[oc]

        needed_daily = sorted(set(self.daily_pure_cols_ + self.daily_sim2_cols_))
        missing_daily = [c for c in needed_daily if c not in dy_prep.columns]
        if missing_daily:
            dy_prep = pd.concat(
                [dy_prep, pd.DataFrame(np.nan, index=dy_prep.index, columns=missing_daily)],
                axis=1,
            )

        X_te_pure = dy_prep[self.daily_pure_cols_]
        comp_preds: Dict[str, np.ndarray] = {}

        # 1. Daily L1 GBDT predictions
        for name, m_list in self.daily_models_.items():
            if name == "xgb_l1":
                X_in = X_te_pure.values.astype(np.float32)
                p = np.mean([np.clip(m.predict(X_in), 0.0, 24.0) for m in m_list], axis=0)
            else:
                p = np.mean([np.clip(m.predict(X_te_pure), 0.0, 24.0) for m in m_list], axis=0)
            comp_preds[name] = p.astype(np.float64)

        if self.daily_sim2_models_:
            X_te_sim2 = dy_prep[self.daily_sim2_cols_]
            for name, m_list in self.daily_sim2_models_.items():
                comp_preds[name] = np.mean([np.clip(m.predict(X_te_sim2), 0.0, 24.0) for m in m_list], axis=0).astype(np.float64)

        fallback_p = 0.40 * comp_preds["lgbm_et"] + 0.30 * comp_preds["lgbm"] + 0.15 * comp_preds["xgb_l1"] + 0.15 * comp_preds["catboost"]

        # GBDT Bayes Hurdle boundary probabilities
        gbdt_p0: Optional[np.ndarray] = None
        gbdt_p24: Optional[np.ndarray] = None
        if self.use_bayes_hurdle and self.hurdle_p0_models_:
            X_f = X_te_pure.values.astype(np.float32)
            p0_lgb = self.hurdle_p0_models_["lgb"].predict_proba(X_te_pure)[:, 1] if "lgb" in self.hurdle_p0_models_ else None
            p0_cb = self.hurdle_p0_models_["cb"].predict_proba(X_f)[:, 1] if "cb" in self.hurdle_p0_models_ else None
            if p0_lgb is not None and p0_cb is not None:
                gbdt_p0 = 0.45 * p0_lgb + 0.55 * p0_cb
            else:
                gbdt_p0 = p0_lgb if p0_lgb is not None else p0_cb
        if self.use_bayes_hurdle and self.hurdle_p24_models_:
            X_f = X_te_pure.values.astype(np.float32)
            p24_lgb = self.hurdle_p24_models_["lgb"].predict_proba(X_te_pure)[:, 1] if "lgb" in self.hurdle_p24_models_ else None
            p24_cb = self.hurdle_p24_models_["cb"].predict_proba(X_f)[:, 1] if "cb" in self.hurdle_p24_models_ else None
            if p24_lgb is not None and p24_cb is not None:
                gbdt_p24 = 0.45 * p24_lgb + 0.55 * p24_cb
            else:
                gbdt_p24 = p24_lgb if p24_lgb is not None else p24_cb

        if not self.use_physics_and_sequence:
            names = ["lgbm_et", "lgbm", "xgb_l1", "catboost"]
            W = np.array([0.40, 0.30, 0.15, 0.15], dtype=np.float64)
            mat = np.column_stack([comp_preds[k] for k in names])
            p_final = np.clip(0.5 * (mat @ W + _weighted_median_rows(mat, W)), 0.0, 24.0)
            if self.use_bayes_hurdle and gbdt_p0 is not None:
                p_final = np.where(gbdt_p0 >= 0.50, 0.0, p_final)
            if self.use_bayes_hurdle and gbdt_p24 is not None:
                p_final = np.where(gbdt_p24 >= 0.50, 24.0, p_final)
            return pd.DataFrame({
                "station_id": dy_raw["station_id"].astype(str).values,
                "date": dy_raw["date_j"].astype(str).values,
                "dh": p_final.astype(np.float64),
            })

        # 2. Hourly 6-min GBDTs (+ Hourly ODE trajectories)
        hr_df = ds_cal.get("hourly")
        if self.hourly_models_ and hr_df is not None and len(hr_df) > 0:
            avail_merge = [c for c in self.hr_merge_cols_ if c in dy_prep.columns]
            hr_full = hr_df.merge(dy_prep[["station_id", "date_j"] + avail_merge], on=["station_id", "date_j"], how="left")
            missing_hr = [c for c in self.hr_feat_cols_ if c not in hr_full.columns]
            if missing_hr:
                hr_full = pd.concat(
                    [hr_full, pd.DataFrame(np.nan, index=hr_full.index, columns=missing_hr)],
                    axis=1,
                )
            dy_key = pd.MultiIndex.from_arrays([dy_raw["station_id"].values, dy_raw["date_j"].values])
            hr_key = pd.MultiIndex.from_arrays([hr_full["station_id"].values, hr_full["date_j"].values])
            hr_to_dy = dy_key.get_indexer(hr_key)
            valid_hr = hr_to_dy >= 0

            X_hr = hr_full.loc[valid_hr, self.hr_feat_cols_].values.astype(np.float32)
            if self.has_ode_ and ode_te_dict is not None:
                d_idx = hr_to_dy[valid_hr]
                h_idx = np.clip(hr_full.loc[valid_hr, "heure"].values.astype(np.int32) - 1, 0, 23)
                ode_h = np.column_stack([
                    ode_te_dict["hourly_q50"][d_idx, h_idx],
                    ode_te_dict["hourly_q70"][d_idx, h_idx],
                    ode_te_dict["hourly_q30"][d_idx, h_idx],
                ]).astype(np.float32)
                X_hr = np.hstack([X_hr, ode_h])

            for name, m_hr in self.hourly_models_.items():
                p_day = fallback_p.copy()
                p_h = np.clip(m_hr.predict(X_hr), 0.0, 1.0)
                s_df = pd.DataFrame({"dy_idx": hr_to_dy[valid_hr], "p": p_h}).groupby("dy_idx")["p"].agg(["sum", "count"])
                p_day[s_df.index.values] = np.clip(s_df["sum"].values * (24.0 / np.maximum(s_df["count"].values, 1.0)), 0.0, 24.0)
                comp_preds[name] = p_day
            del hr_full, X_hr

        # 3. Three-Family PyTorch GPU Sequence Predictions (dual raw-RH & drift-cal-RH streams!)
        dl_p0_list: List[np.ndarray] = []
        dl_p24_list: List[np.ndarray] = []
        if self.seq_models_ and seq72_cal is not None and len(seq72_cal) == len(dy_raw):
            for col in set(self.static_clean_cols_ + self.static_sim2_cols_):
                if col not in dy_prep.columns:
                    dy_prep[col] = np.nan
            st_cal_pure = dy_prep[self.static_clean_cols_].values.astype(np.float32)
            st_cal_sim2 = dy_prep[self.static_sim2_cols_].values.astype(np.float32)

            need_raw = any(e.get("stream") == "raw" for e in self.seq_models_)
            seq72_raw = cur_ch_raw = st_raw_pure = st_raw_sim2 = None
            if need_raw:
                ds_raw = F.load_dataset(
                    test_dir, use_physics=True, return_hourly=False, return_sequences=True,
                    external_dir=external_dir, use_external_data=self.use_sim2_reanalysis and self.has_sim2_,
                    seq_window=72, rh_cal_alpha=0.0,
                )
                dy_r_prep = F.add_era_columns(ds_raw["daily"], is_predict=True)
                for col in set(self.static_clean_cols_ + self.static_sim2_cols_):
                    if col not in dy_r_prep.columns:
                        dy_r_prep[col] = np.nan
                seq72_raw = ds_raw["seq_x"]
                cur_ch_raw = list(ds_raw["seq_channels"])
                st_raw_pure = dy_r_prep[self.static_clean_cols_].values.astype(np.float32)
                st_raw_sim2 = dy_r_prep[self.static_sim2_cols_].values.astype(np.float32)
                del ds_raw, dy_r_prep

            key_preds: Dict[str, List[np.ndarray]] = {}
            for entry in self.seq_models_:
                use_raw = (entry.get("stream") == "raw") and (seq72_raw is not None)
                src_seq = seq72_raw if use_raw else seq72_cal
                src_ch = cur_ch_raw if use_raw else cur_ch_cal
                exp_ch = self.dl_sim2_channels_ if entry["use_sim2"] else self.dl_pure_channels_
                sx_te = _align_seq_tensor(src_seq, src_ch, exp_ch, entry["window"])
                if use_raw:
                    st_te = st_raw_sim2 if entry["use_sim2"] else st_raw_pure
                else:
                    st_te = st_cal_sim2 if entry["use_sim2"] else st_cal_pure
                p_dh, _, bp0, bp24 = NN.predict_sequence_with_boundary(entry["model"], entry["scaler"], sx_te, st_te)
                entry["model"] = entry["model"].cpu()
                key_preds.setdefault(entry["key"], []).append(p_dh)
                if bp0 is not None:
                    dl_p0_list.append(bp0)
                    dl_p24_list.append(bp24)
            for k, plist in key_preds.items():
                comp_preds[k] = np.mean(plist, axis=0).astype(np.float64)

        # CV-validated v4 Ensemble Weights (42% Multi-Res GBDTs / 58% 3-Family Bagged Sequence DL, c=1.0)
        weight_spec = {
            "lgbm_et": 0.08,
            "lgbm_et_sim2": 0.07,
            "lgbm": 0.09,
            "catboost": 0.04,
            "xgb_l1": 0.06,
            "hr_xgb": 0.04,
            "hr_lgbm": 0.04,
            "conv_bigru_notap": 0.11,
            "conv_bigru_tap": 0.11,
            "se_conv_bilstm_tap": 0.10,
            "tcn_attn_48h_tap": 0.11,
            "tcn_attn_72h_tap": 0.08,
            "tcn_attn_72h_tap_sim2": 0.07,
        }
        # Preserve exact 42/58 GBDT/DL balance if SIM2 is disabled or external_dir=None
        if "lgbm_et_sim2" not in comp_preds and "lgbm_et" in comp_preds:
            weight_spec["lgbm_et"] += weight_spec["lgbm_et_sim2"]
        if "tcn_attn_72h_tap_sim2" not in comp_preds and "tcn_attn_72h_tap" in comp_preds:
            weight_spec["tcn_attn_72h_tap"] += weight_spec["tcn_attn_72h_tap_sim2"]

        active_names = [k for k in weight_spec if k in comp_preds]
        W = np.array([weight_spec[k] for k in active_names], dtype=np.float64)
        W /= W.sum()
        mat = np.column_stack([comp_preds[k] for k in active_names])

        # L1-robust 50/50 Weighted Mean + Weighted Median aggregation
        p_final = 0.5 * (mat @ W + _weighted_median_rows(mat, W))
        p_final = np.clip(np.nan_to_num(p_final, nan=float(np.nanmedian(fallback_p))), 0.0, 24.0)

        # Threshold-Free Joint (GBDT + Sequence-DL) Bayes-Optimal [0, 24] L1 Hurdle (P >= 0.50)
        if self.use_bayes_hurdle and not self.is_small_data_:
            dl_p0 = np.mean(dl_p0_list, axis=0) if dl_p0_list else None
            dl_p24 = np.mean(dl_p24_list, axis=0) if dl_p24_list else None
            if gbdt_p0 is not None and dl_p0 is not None:
                j_p0 = 0.55 * gbdt_p0 + 0.45 * dl_p0
            else:
                j_p0 = gbdt_p0 if gbdt_p0 is not None else dl_p0
            if gbdt_p24 is not None and dl_p24 is not None:
                j_p24 = 0.55 * gbdt_p24 + 0.45 * dl_p24
            else:
                j_p24 = gbdt_p24 if gbdt_p24 is not None else dl_p24

            if j_p0 is not None:
                p_final = np.where(j_p0 >= 0.50, 0.0, p_final)
            if j_p24 is not None:
                p_final = np.where(j_p24 >= 0.50, 24.0, p_final)

        return pd.DataFrame({
            "station_id": dy_raw["station_id"].astype(str).values,
            "date": dy_raw["date_j"].astype(str).values,
            "dh": p_final.astype(np.float64),
        })
