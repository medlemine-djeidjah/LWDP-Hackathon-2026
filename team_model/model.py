"""Hackathon-compliant Model class (v3) for INRAE Leaf Wetness Duration Prediction (2026).

Interface (matches code_kit/run.py):
    Model(use_physics_and_sequence=True, use_sim2_reanalysis=True, use_meteofrance_pretrain=True)
    fit(train_dir, external_dir=None) -> self
    predict(test_dir, external_dir=None) -> pd.DataFrame(['station_id', 'date', 'dh'])

Three boolean-flagged Original Contributions (all True by default, max 3 per rules,
with one dedicated boolean flag per external data source as required):
  1. use_physics_and_sequence:
       Hourly sensor cleaning + thermodynamic & actinothermic dew/drying physics (Td, T-Td,
       grass I5-Td & I1n-Td, radiative cooling I5-T, VPD, Stull wet-bulb, FAO-56 clearness Kt,
       Penman-Monteith drying, 3-regime 1D canopy water-balance ODE, diurnal sub-periods,
       causal multi-day memory) + training-only sensor-fault QC, overseas exclusion, dropping
       raw lat/lon, INRAE 2015-2018 vs 2019+ sensor-era alignment, gentle (1/n_st)^0.25 climate
       balancing + Multi-Resolution Ensemble (Daily L1 GBDTs + Hourly 6-min GBDTs + 48h & 72h
       spatially-regularized PyTorch GPU sequence architectures) via L1-optimal 50/50 Weighted
       Mean + Weighted Median + boundary snapping.
  2. use_sim2_reanalysis:
       Météo-France SIM2 / SAFRAN 8x8 km daily meteorological reanalysis (zero leaf wetness
       columns; documented in external_data.md): downward longwave IR cooling & sky emissivity,
       Soil Wetness Index (SWI/SSWI), real/potential ET evaporative fraction, snowpack/snow
       fraction, specific humidity, plus microclimate anomalies for GBDTs only (strictly pure
       physical SIM2 variables for neural nets). Degrades gracefully if external_dir is None
       or partially covers test years.
  3. use_meteofrance_pretrain:
       Physics-Guided Cross-France Transfer Learning via Météo-France 94-Department BASE/HOR
       hourly stations (strictly weather-only whitelist — NEVER reads DHUMEC; strictly excludes
       all 14 test station IDs + 25 km radius; strictly filters out 2024/2026 BEFORE processing;
       verified 0h UTC alignment & 0.483x agroclimatic wind scaling). Fits a pure 14-parameter
       3-quantile Physical Canopy ODE strictly on INRAE training data, pre-trains a France-wide
       48h UniversalWeatherBackbone across ~157 clean radiation stations (~280k station-days),
       and fine-tunes a Residual-Skip DualStreamTransferNet on INRAE. NEVER reads Météo-France
       in predict(). When external_dir is None, pre-trains gracefully on INRAE training stations.
"""
import gc
import warnings
from typing import Dict, List, Optional

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from catboost import CatBoostRegressor

import features as F
import meteofrance_pretrain as MFP
import nn_models as NN

warnings.filterwarnings("ignore")

# Clean station physical context for neural networks (zero station-identifying anomalies!)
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

# Pure physical SIM2 variables ONLY for neural networks (NO station-vs-SAFRAN anomalies!)
STATIC_PURE_SIM2 = [
    "sim_net_lw_mean", "sim_sky_emissivity", "sim_swi", "sim_sswi_10j",
    "sim_evap_frac", "sim_snow_precip_frac", "sim_hteurneige", "sim_q",
    "lag1_sim_net_lw_mean", "lag1_sim_swi",
]

# Daily features merged into hourly 6-minute GBDTs (trees benefit from microclimate anomalies too)
HOURLY_MERGE_DAILY_CANDIDATES = [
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


def _weighted_median_rows(mat: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Compute row-wise weighted median for L1-robust ensembling."""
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


def _align_seq_tensor(
    seq_x: np.ndarray,
    cur_channels: List[str],
    expected_channels: List[str],
    window: int,
) -> np.ndarray:
    """Slice window and defensively align sequence channels even if external SIM2 is partial/absent."""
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
        use_meteofrance_pretrain: bool = True,
    ):
        self.use_physics_and_sequence = bool(use_physics_and_sequence)
        self.use_sim2_reanalysis = bool(use_sim2_reanalysis)
        self.use_meteofrance_pretrain = bool(use_meteofrance_pretrain)

        # Learned artifacts populated strictly in fit()
        self.daily_feat_cols_: List[str] = []
        self.hr_feat_cols_: List[str] = []
        self.hr_merge_cols_: List[str] = []
        self.static_clean_cols_: List[str] = []
        self.static_sim2_cols_: List[str] = []
        self.base_seq_channels_: List[str] = []
        self.full_seq_channels_: List[str] = []
        self.mf_extra_channels_: List[str] = []
        self.has_sim2_: bool = False
        self.mf_stations_used_: int = 0
        self.is_small_data_: bool = False

        self.daily_models_: Dict[str, List[object]] = {}
        self.hourly_models_: Dict[str, object] = {}
        self.seq_models_: List[dict] = []
        self.transfer_models_: List[dict] = []

    def _prepare_daily_frame(self, dy: pd.DataFrame, folder: str, is_predict: bool) -> pd.DataFrame:
        df = dy
        if self.use_physics_and_sequence:
            df = F.add_era_columns(df, is_predict=is_predict)
        else:
            st = F._read_stations(folder)[["station_id", "longitude", "latitude"]]
            df = df.merge(st, on="station_id", how="left")
        return df

    def fit(self, train_dir: str, external_dir: Optional[str] = None) -> "Model":
        need_hourly = self.use_physics_and_sequence
        ds = F.load_dataset(
            train_dir,
            use_physics=self.use_physics_and_sequence,
            return_hourly=need_hourly,
            return_sequences=need_hourly,
            external_dir=external_dir,
            use_external_data=self.use_sim2_reanalysis,
            seq_window=72,
        )
        dy_raw = ds["daily"]
        dy_raw["dh"] = dy_raw["dh"].clip(0.0, 24.0)
        self.has_sim2_ = bool(ds.get("has_sim2", False))
        self.full_seq_channels_ = list(ds["seq_channels"])
        sim_b_set = set(F.SIM2_SEQ_BROADCAST_COLS)
        self.base_seq_channels_ = [c for c in self.full_seq_channels_ if c not in sim_b_set]

        # Sensor QC, regime alignment & gentle (1/n_st)^0.25 climate balancing strictly on training rows
        keep_mask, w_tr = F.compute_regime_weights_and_mask(
            dy_raw, use_regime_cleaning=self.use_physics_and_sequence
        )
        dy_prep = self._prepare_daily_frame(dy_raw, train_dir, is_predict=False)

        if self.use_physics_and_sequence:
            self.daily_feat_cols_ = F.get_daily_feature_columns(dy_prep, include_era=True)
        else:
            base_cols = F.get_daily_feature_columns(dy_prep, include_era=False)
            self.daily_feat_cols_ = base_cols + [c for c in ["latitude", "longitude"] if c in dy_prep.columns]

        tr_idx = np.flatnonzero(keep_mask.values)
        tr_df = dy_prep.iloc[tr_idx]
        X_tr = tr_df[self.daily_feat_cols_]
        y_tr = tr_df["dh"].values.astype(np.float32)

        self.is_small_data_ = len(tr_df) < 5000
        min_leaf_et = 10 if self.is_small_data_ else 40
        min_leaf_lgb = 10 if self.is_small_data_ else 50
        n_est_lgb = 220 if self.is_small_data_ else 1200
        n_est_et = 260 if self.is_small_data_ else 1400
        n_iter_cb = 350 if self.is_small_data_ else 2200

        # --- 1. Daily L1 GBDT Family (always trained) ---
        self.daily_models_ = {}

        et_seeds = [42] if self.is_small_data_ else [42, 1042]
        self.daily_models_["lgbm_et"] = []
        for sd in et_seeds:
            m = lgb.LGBMRegressor(
                objective="mae",
                extra_trees=True,
                n_estimators=n_est_et,
                learning_rate=0.025,
                num_leaves=31 if self.is_small_data_ else 95,
                colsample_bytree=0.55,
                subsample=0.80,
                subsample_freq=1,
                min_child_samples=min_leaf_et,
                reg_alpha=1.2,
                reg_lambda=3.5,
                random_state=sd,
                n_jobs=8,
                verbose=-1,
            )
            m.fit(X_tr, y_tr, sample_weight=w_tr)
            self.daily_models_["lgbm_et"].append(m)

        lgb_seeds = [42] if self.is_small_data_ else [42, 1042]
        self.daily_models_["lgbm"] = []
        for sd in lgb_seeds:
            m_lgb = lgb.LGBMRegressor(
                objective="mae",
                n_estimators=n_est_lgb,
                learning_rate=0.025,
                num_leaves=31 if self.is_small_data_ else 63,
                colsample_bytree=0.55,
                subsample=0.80,
                subsample_freq=1,
                min_child_samples=min_leaf_lgb,
                reg_alpha=1.5,
                reg_lambda=4.0,
                random_state=sd,
                n_jobs=8,
                verbose=-1,
            )
            m_lgb.fit(X_tr, y_tr, sample_weight=w_tr)
            self.daily_models_["lgbm"].append(m_lgb)

        m_cb = CatBoostRegressor(
            loss_function="MAE",
            iterations=n_iter_cb,
            learning_rate=0.035,
            depth=6 if self.is_small_data_ else 7,
            l2_leaf_reg=6.0,
            random_strength=1.5,
            subsample=0.80,
            rsm=0.60,
            random_seed=42,
            thread_count=8,
            verbose=0,
        )
        m_cb.fit(X_tr, y_tr, sample_weight=w_tr)
        self.daily_models_["catboost"] = [m_cb]

        if not self.use_physics_and_sequence:
            return self

        # --- 2. Hourly 6-minute Wetness GBDTs (summed over 24h -> daily dh) ---
        hr_df = ds.get("hourly")
        self.hourly_models_ = {}
        if hr_df is not None and len(hr_df) > 0 and "h" in hr_df.columns and hr_df["h"].notna().any():
            self.hr_merge_cols_ = [c for c in HOURLY_MERGE_DAILY_CANDIDATES if c in dy_prep.columns]
            dy_sub = dy_prep[["station_id", "date_j"] + self.hr_merge_cols_]
            hr_full = hr_df.merge(dy_sub, on=["station_id", "date_j"], how="left")
            self.hr_feat_cols_ = list(dict.fromkeys(
                [c for c in self.base_seq_channels_ if c in hr_full.columns] + self.hr_merge_cols_
            ))

            dy_key = pd.MultiIndex.from_arrays([dy_raw["station_id"].values, dy_raw["date_j"].values])
            hr_key = pd.MultiIndex.from_arrays([hr_full["station_id"].values, hr_full["date_j"].values])
            hr_to_dy = dy_key.get_indexer(hr_key)

            dy_keep = np.zeros(len(dy_raw), dtype=bool)
            dy_w = np.zeros(len(dy_raw), dtype=np.float32)
            dy_keep[tr_idx] = True
            dy_w[tr_idx] = w_tr

            hr_tr_mask = (hr_to_dy >= 0) & hr_full["h"].notna().values & dy_keep[np.maximum(hr_to_dy, 0)]
            X_hr = hr_full.loc[hr_tr_mask, self.hr_feat_cols_].values.astype(np.float32)
            y_hr = np.clip(hr_full.loc[hr_tr_mask, "h"].values.astype(np.float32), 0.0, 1.0)
            w_hr = dy_w[hr_to_dy[hr_tr_mask]]

            m_hr_xgb = xgb.XGBRegressor(
                objective="reg:logistic",
                tree_method="hist",
                device="cuda" if torch.cuda.is_available() else "cpu",
                n_estimators=180 if self.is_small_data_ else 800,
                learning_rate=0.045,
                max_depth=6 if self.is_small_data_ else 7,
                min_child_weight=20 if self.is_small_data_ else 100,
                subsample=0.80,
                colsample_bytree=0.75,
                reg_alpha=1.0,
                reg_lambda=4.0,
                random_state=42,
                n_jobs=8,
            )
            m_hr_xgb.fit(X_hr, y_hr, sample_weight=w_hr)
            self.hourly_models_["hr_xgb"] = m_hr_xgb

            m_hr_lgb = lgb.LGBMRegressor(
                objective="xentropy",
                n_estimators=180 if self.is_small_data_ else 750,
                learning_rate=0.05,
                num_leaves=31 if self.is_small_data_ else 63,
                colsample_bytree=0.75,
                subsample=0.80,
                subsample_freq=1,
                min_child_samples=30 if self.is_small_data_ else 150,
                reg_alpha=1.0,
                reg_lambda=3.0,
                random_state=42,
                n_jobs=8,
                verbose=-1,
            )
            m_hr_lgb.fit(X_hr, y_hr, sample_weight=w_hr)
            self.hourly_models_["hr_lgbm"] = m_hr_lgb

            del hr_full, X_hr, y_hr, w_hr
            ds["hourly"] = None
            gc.collect()

        # --- 3. Spatially-Regularized 48h & 72h PyTorch GPU Sequence Models ---
        seq72 = ds.get("seq_x")
        seq_yh = ds.get("seq_y_h")
        train_years_all = sorted({int(y) for y in dy_raw["year"].unique() if int(y) not in (2024, 2026)})
        mod_yrs_tr = dy_raw.iloc[tr_idx]["year"].values.copy()
        del ds, dy_raw, X_tr, tr_df
        gc.collect()
        self.seq_models_ = []
        self.transfer_models_ = []
        if seq72 is not None and len(seq72) == len(dy_prep) and len(tr_idx) > 0:
            self.static_clean_cols_ = [c for c in STATIC_CLEAN_BASE if c in dy_prep.columns]
            if not self.static_clean_cols_:
                self.static_clean_cols_ = self.daily_feat_cols_[:20]
            self.static_sim2_cols_ = self.static_clean_cols_ + [
                c for c in STATIC_PURE_SIM2 if c in dy_prep.columns
            ]

            st_clean_tr = dy_prep.iloc[tr_idx][self.static_clean_cols_].values.astype(np.float32)
            st_sim2_tr = dy_prep.iloc[tr_idx][self.static_sim2_cols_].values.astype(np.float32)
            syh_tr = seq_yh[tr_idx] if seq_yh is not None else None
            del dy_prep, seq_yh
            gc.collect()

            nn_hidden = 64 if self.is_small_data_ else 128
            ep_gru = 5 if self.is_small_data_ else 10
            ep_tcn = 6 if self.is_small_data_ else 12
            has_sim2_seq = self.has_sim2_ and (len(self.full_seq_channels_) > len(self.base_seq_channels_))

            dl_specs = [
                ("conv_bigru_clean", "conv_bigru", 48, False, ep_gru, 1.5e-3, [42] if self.is_small_data_ else [42, 1042, 2042]),
            ]
            if has_sim2_seq:
                dl_specs.append(
                    ("conv_bigru_sim2", "conv_bigru", 48, True, ep_gru, 1.5e-3, [342] if self.is_small_data_ else [342, 1342])
                )
            dl_specs.extend([
                ("tcn_attn_72h", "tcn_attn", 72, has_sim2_seq, ep_tcn, 1.4e-3, [142] if self.is_small_data_ else [142, 1142]),
                ("tcn_attn_48h", "tcn_attn", 48, has_sim2_seq, ep_tcn, 1.4e-3, [242] if self.is_small_data_ else [242, 1242]),
            ])

            n_base = len(self.base_seq_channels_)
            for key, arch, win, use_s2, ep, lr_val, seeds in dl_specs:
                sx_tr = seq72[tr_idx, :win, :] if use_s2 else seq72[tr_idx, :win, :n_base]
                st_src = st_sim2_tr if use_s2 else st_clean_tr
                for sd in seeds:
                    net, scaler, _ = NN.train_sequence_model(
                        arch=arch,
                        seq_tr=sx_tr,
                        st_tr=st_src,
                        y_dh_tr=y_tr,
                        y_h_tr=syh_tr,
                        w_tr=w_tr,
                        epochs=ep,
                        batch_size=256,
                        lr=lr_val,
                        weight_decay=4.5e-3,
                        hidden=nn_hidden,
                        dropout=0.25,
                        hourly_loss_weight=0.35,
                        noise_std=0.0,
                        seed=sd,
                    )
                    net = net.cpu()
                    self.seq_models_.append({
                        "key": key,
                        "arch": arch,
                        "window": win,
                        "use_sim2": use_s2,
                        "model": net,
                        "scaler": scaler,
                    })
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

            # --- 4. 94-Department Météo-France Calibrated-Physics Pre-Training -> INRAE Transfer ---
            has_shared = all(c in self.base_seq_channels_ for c in MFP.SHARED_PRETRAIN_CHANNELS)
            if self.use_meteofrance_pretrain and has_shared and syh_tr is not None:
                core_idx = [self.base_seq_channels_.index(c) for c in MFP.SHARED_PRETRAIN_CHANNELS]
                core_set = set(core_idx)
                self.mf_extra_channels_ = [c for i, c in enumerate(self.base_seq_channels_) if i not in core_set]
                extra_idx = [i for i in range(len(self.base_seq_channels_)) if i not in core_set]

                core_inrae_tr = seq72[tr_idx, :48, :][:, :, core_idx].copy()
                extra_inrae_tr = seq72[tr_idx, :48, :][:, :, extra_idx].copy()
                del seq72, st_sim2_tr
                gc.collect()

                # 4a. Fit pure 14-parameter 3-quantile physical canopy ODE strictly on modern INRAE training rows
                ode_sel = (mod_yrs_tr >= 2019) if (mod_yrs_tr >= 2019).sum() >= 500 else np.ones(len(tr_idx), dtype=bool)
                ode = MFP.fit_calibrated_canopy_ode(
                    core_inrae_tr[ode_sel],
                    syh_tr[ode_sel],
                    w_tr[ode_sel],
                    epochs=10 if self.is_small_data_ else 45,
                    seed=42,
                )

                # 4b. Stream all 94 Météo-France departments (ONLY training years present in train_dir, NEVER 2024/2026!)
                #     Gracefully falls back to INRAE-only pre-training if external_dir is None or mf files absent.
                sx_mf = np.zeros((0, 48, len(MFP.SHARED_PRETRAIN_CHANNELS)), dtype=np.float32)
                self.mf_stations_used_ = 0
                if external_dir is not None:
                    sx_mf, self.mf_stations_used_ = MFP.load_meteofrance_weather_sequences(
                        external_dir=external_dir,
                        allowed_years=train_years_all,
                        exclude_radius_km=25.0,
                        seq_window=48,
                        max_stations=6 if self.is_small_data_ else 250,
                        max_days_total=3000 if self.is_small_data_ else 280_000,
                        seed=42,
                    )

                sx_pre = sx_mf if len(sx_mf) >= 500 else core_inrae_tr
                sy_pre = MFP.simulate_targets_with_ode(ode, sx_pre)

                # 4c. Pre-train France-wide 48h UniversalWeatherBackbone on calibrated 3-quantile physics
                pm, c_mean, c_std = MFP.pretrain_universal_model(
                    sx_pre,
                    sy_pre,
                    arch="conv_bigru",
                    seq_window=48,
                    hidden=nn_hidden,
                    epochs=2 if self.is_small_data_ else 7,
                    batch_size=128 if self.is_small_data_ else 512,
                    lr=2.2e-3,
                    seed=542,
                )
                del sx_mf, sx_pre, sy_pre, ode
                gc.collect()

                # 4d. Fine-tune Residual-Skip DualStreamTransferNet on INRAE with gentle c=0.25 weights (2 seeds)
                ft_seeds = [542] if self.is_small_data_ else [542, 1542]
                for sd in ft_seeds:
                    ft_net, ft_meta = MFP.finetune_transfer_model(
                        pm,
                        c_mean,
                        c_std,
                        core_inrae_tr,
                        extra_inrae_tr,
                        st_clean_tr,
                        y_tr,
                        syh_tr,
                        w_tr,
                        epochs=4 if self.is_small_data_ else 11,
                        warmup_epochs=1,
                        batch_size=256,
                        backbone_lr=3.0e-4,
                        head_lr=1.3e-3,
                        weight_decay=4.5e-3,
                        dropout=0.25,
                        hourly_loss_weight=0.35,
                        seed=sd,
                    )
                    self.transfer_models_.append({"key": "mf94_conv_bigru_clean", "model": ft_net.cpu(), "meta": ft_meta})
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

        return self

    def predict(self, test_dir: str, external_dir: Optional[str] = None) -> pd.DataFrame:
        # Note: Météo-France BASE/HOR is NEVER read in predict() — only INRAE test inputs (+ optional SIM2).
        need_hourly = self.use_physics_and_sequence and (
            bool(self.hourly_models_) or bool(self.seq_models_) or bool(self.transfer_models_)
        )
        ds = F.load_dataset(
            test_dir,
            use_physics=self.use_physics_and_sequence,
            return_hourly=need_hourly,
            return_sequences=need_hourly,
            external_dir=external_dir,
            use_external_data=self.use_sim2_reanalysis and self.has_sim2_,
            seq_window=72,
        )
        dy_raw = ds["daily"]
        dy_prep = self._prepare_daily_frame(dy_raw, test_dir, is_predict=True)

        missing_daily = [c for c in self.daily_feat_cols_ if c not in dy_prep.columns]
        if missing_daily:
            dy_prep = pd.concat(
                [dy_prep, pd.DataFrame(np.nan, index=dy_prep.index, columns=missing_daily)],
                axis=1,
            )
        X_te = dy_prep[self.daily_feat_cols_]

        comp_preds: Dict[str, np.ndarray] = {}
        # 1. Daily GBDT predictions
        for name, m_list in self.daily_models_.items():
            p = np.mean([np.clip(m.predict(X_te), 0.0, 24.0) for m in m_list], axis=0)
            comp_preds[name] = p.astype(np.float64)

        fallback_p = 0.45 * comp_preds["lgbm_et"] + 0.35 * comp_preds["lgbm"] + 0.20 * comp_preds["catboost"]

        if not self.use_physics_and_sequence:
            names = ["lgbm_et", "lgbm", "catboost"]
            W = np.array([0.45, 0.35, 0.20], dtype=np.float64)
            mat = np.column_stack([comp_preds[k] for k in names])
            p_final = 0.5 * (mat @ W + _weighted_median_rows(mat, W))
            p_final = np.clip(p_final, 0.0, 24.0)
            if not self.is_small_data_:
                p_final = np.where(p_final > 23.3, 24.0, np.where(p_final < 0.85, 0.0, p_final))
            return pd.DataFrame({
                "station_id": dy_raw["station_id"].astype(str).values,
                "date": dy_raw["date_j"].astype(str).values,
                "dh": p_final.astype(np.float64),
            })

        # 2. Hourly 6-min GBDT predictions summed to daily
        hr_df = ds.get("hourly")
        if self.hourly_models_ and hr_df is not None and len(hr_df) > 0:
            avail_merge = [c for c in self.hr_merge_cols_ if c in dy_prep.columns]
            dy_sub = dy_prep[["station_id", "date_j"] + avail_merge]
            hr_full = hr_df.merge(dy_sub, on=["station_id", "date_j"], how="left")
            missing_hr = [c for c in self.hr_feat_cols_ if c not in hr_full.columns]
            if missing_hr:
                hr_full = pd.concat(
                    [hr_full, pd.DataFrame(np.nan, index=hr_full.index, columns=missing_hr)],
                    axis=1,
                )
            X_hr = hr_full[self.hr_feat_cols_].values.astype(np.float32)

            dy_key = pd.MultiIndex.from_arrays([dy_raw["station_id"].values, dy_raw["date_j"].values])
            hr_key = pd.MultiIndex.from_arrays([hr_full["station_id"].values, hr_full["date_j"].values])
            hr_to_dy = dy_key.get_indexer(hr_key)
            valid_hr = hr_to_dy >= 0

            for name, m_hr in self.hourly_models_.items():
                p_day = fallback_p.copy()
                p_h = np.clip(m_hr.predict(X_hr[valid_hr]), 0.0, 1.0)
                s_df = pd.DataFrame({"dy_idx": hr_to_dy[valid_hr], "p": p_h}).groupby("dy_idx")["p"].agg(["sum", "count"])
                dh_sum = np.clip(s_df["sum"].values * (24.0 / np.maximum(s_df["count"].values, 1.0)), 0.0, 24.0)
                p_day[s_df.index.values] = dh_sum
                comp_preds[name] = p_day

        # 3. PyTorch GPU sequence & 94-Dept Météo-France transfer predictions
        seq72 = ds.get("seq_x")
        cur_seq_ch = list(ds.get("seq_channels", []))
        if seq72 is not None and len(seq72) == len(dy_raw):
            for col in set(self.static_clean_cols_ + self.static_sim2_cols_):
                if col not in dy_prep.columns:
                    dy_prep[col] = np.nan
            st_clean_te = dy_prep[self.static_clean_cols_].values.astype(np.float32)
            st_sim2_te = dy_prep[self.static_sim2_cols_].values.astype(np.float32)

            if self.seq_models_:
                key_preds: Dict[str, List[np.ndarray]] = {}
                for entry in self.seq_models_:
                    exp_ch = self.full_seq_channels_ if entry["use_sim2"] else self.base_seq_channels_
                    sx_te = _align_seq_tensor(seq72, cur_seq_ch, exp_ch, entry["window"])
                    st_te = st_sim2_te if entry["use_sim2"] else st_clean_te
                    p_nn = NN.predict_sequence_model(entry["model"], entry["scaler"], sx_te, st_te)
                    entry["model"] = entry["model"].cpu()
                    key_preds.setdefault(entry["key"], []).append(p_nn)
                for k, plist in key_preds.items():
                    comp_preds[k] = np.mean(plist, axis=0).astype(np.float64)

            if self.transfer_models_:
                cx_te = _align_seq_tensor(seq72, cur_seq_ch, MFP.SHARED_PRETRAIN_CHANNELS, 48)
                ex_te = _align_seq_tensor(seq72, cur_seq_ch, self.mf_extra_channels_, 48)
                tf_preds: Dict[str, List[np.ndarray]] = {}
                for entry in self.transfer_models_:
                    pdh, _ = MFP.predict_transfer_model(entry["model"], entry["meta"], cx_te, ex_te, st_clean_te)
                    entry["model"] = entry["model"].cpu()
                    tf_preds.setdefault(entry["key"], []).append(pdh)
                for k, plist in tf_preds.items():
                    comp_preds[k] = np.mean(plist, axis=0).astype(np.float64)

        # CV-validated v3 Ensemble Weights (2.569 AVG_clim / 2.493 AVG_all — 68% Multi-Arch Sequence DL / 32% GBDT)
        weight_spec = {
            "conv_bigru_clean": 0.20,
            "conv_bigru_sim2": 0.14,
            "mf94_conv_bigru_clean": 0.12,
            "tcn_attn_72h": 0.14,
            "tcn_attn_48h": 0.08,
            "lgbm_et": 0.10,
            "lgbm": 0.09,
            "catboost": 0.04,
            "hr_xgb": 0.05,
            "hr_lgbm": 0.04,
        }
        # Preserve exact DL / GBDT balance when either external source is ablated
        if "conv_bigru_sim2" not in comp_preds and "conv_bigru_clean" in comp_preds:
            weight_spec["conv_bigru_clean"] += weight_spec["conv_bigru_sim2"]
        if "mf94_conv_bigru_clean" not in comp_preds and "conv_bigru_clean" in comp_preds:
            weight_spec["conv_bigru_clean"] += 0.06
            if "tcn_attn_72h" in comp_preds:
                weight_spec["tcn_attn_72h"] += 0.03
            if "tcn_attn_48h" in comp_preds:
                weight_spec["tcn_attn_48h"] += 0.03

        active_names = [k for k in weight_spec if k in comp_preds]
        W = np.array([weight_spec[k] for k in active_names], dtype=np.float64)
        W /= W.sum()
        mat = np.column_stack([comp_preds[k] for k in active_names])

        # L1-optimal 50/50 Weighted Mean + Weighted Median aggregation
        p_final = 0.5 * (mat @ W + _weighted_median_rows(mat, W))
        p_final = np.clip(np.nan_to_num(p_final, nan=float(np.nanmedian(fallback_p))), 0.0, 24.0)

        # Conservative L1 boundary snapping (validated on both hidden 2025 & 2023 CV)
        if not self.is_small_data_:
            p_final = np.where(p_final > 23.3, 24.0, np.where(p_final < 0.85, 0.0, p_final))

        return pd.DataFrame({
            "station_id": dy_raw["station_id"].astype(str).values,
            "date": dy_raw["date_j"].astype(str).values,
            "dh": p_final.astype(np.float64),
        })
