"""Groupe 10 — Dual-Era Physics-Informed 3-Paradigm Model for Leaf Wetness Duration.

IMT Mines Alès (3A 2IA) × INRAE AgroClim — Hackathon 2026.

Code-Kit Interface (`code_kit/run.py`):
    Model(
        use_sensor_physics_and_coast: bool = True,
        use_dual_era_and_hygiene: bool = True,
        use_synop_obs: bool = True,
    )
    fit(train_dir, external_dir=None) -> self
    predict(test_dir, external_dir=None) -> pd.DataFrame(['station_id', 'date', 'dh'])

Ensemble Summary:
  - 0.45  ConvBiGRU Dual-Era     (48h [t-1, t] multi-scale 1D-CNN + 2-layer BiGRU + FiLM + TAP)
  - 0.30  DilatedTCNAttn Dual-Era(48h [t-1, t] dilated TCN d=1..16 + 4-head Attention + FiLM + TAP)
  - 0.25  LightGBM ExtraTrees L1 (472 daily physical & solar-phase features, exact MAE loss)
  - Post  Exact Bayes-optimal L1 boundary snap at {0, 24} h (0.50 DL TAP + 0.50 LGBM binary heads)
"""
import gc
import warnings
from typing import Dict, List, Optional, Set, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd

import features as F
import nn_models as NN
import pipeline as P
import synop_loader as SYN

warnings.filterwarnings("ignore")


class Model:
    """Dual-Era Physics-Informed 3-Paradigm Leaf Wetness Duration Predictor (Groupe 10)."""

    def __init__(
        self,
        use_sensor_physics_and_coast: bool = True,
        use_dual_era_and_hygiene: bool = True,
        use_synop_obs: bool = True,
    ) -> None:
        self.use_sensor_physics_and_coast = bool(use_sensor_physics_and_coast)
        self.use_dual_era_and_hygiene = bool(use_dual_era_and_hygiene)
        self.use_synop_obs = bool(use_synop_obs)

        # Learned state (strictly populated inside fit())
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

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _prepare_dataset(
        self, folder: str, external_dir: Optional[str], is_predict: bool
    ) -> Tuple[pd.DataFrame, Optional[np.ndarray], List[str], Optional[np.ndarray], bool]:
        """Load per-(station, year) isolated physics, 48h sequences, and optional SYNOP features."""
        use_syn = (
            self.use_synop_obs
            and (self.has_synop_ if is_predict else True)
            and (external_dir is not None)
        )
        ds = F.load_dataset(
            folder,
            use_physics=True,
            return_hourly=False,
            return_sequences=True,
            external_dir=external_dir if use_syn else None,
            use_synop_obs=use_syn,
            synop_core_wmos=self.synop_core_wmos_,
            seq_window=48,
            rh_cal_alpha=P.RH_CAL_ALPHA if self.use_sensor_physics_and_coast else 0.0,
        )
        dy = ds["daily"].reset_index(drop=True)
        seq_x = ds.get("seq_x")
        seq_ch = list(ds.get("seq_channels", []))
        seq_yh = ds.get("seq_y_h")
        has_syn = bool(ds.get("has_synop", False))

        if "dh" in dy.columns:
            dy["dh"] = dy["dh"].clip(0.0, 24.0)

        dy = F.add_era_columns(dy, is_predict=is_predict)

        if self.use_sensor_physics_and_coast:
            dy, seq_x, seq_ch = F.add_freeze_and_coast_features(
                dy, seq_x, seq_ch, folder, add_freeze=True, add_coast=True
            )
        return dy, seq_x, seq_ch, seq_yh, has_syn

    def _training_weights(
        self, dy: pd.DataFrame
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute strictly training-only sensor hygiene masks & hardware-era sample weights."""
        if self.use_dual_era_and_hygiene:
            idx_nn, w_nn = F.compute_sensor_hygiene_weights(
                dy, use_hygiene=True, era_weights=(1.0, 0.75, 0.50), clim_power=0.0
            )
            idx_lgb, w_lgb = F.compute_sensor_hygiene_weights(
                dy, use_hygiene=True, era_weights=(1.0, 0.55, 0.25), clim_power=0.0
            )
            return idx_nn, w_nn, idx_lgb, w_lgb

        idx_base, w_base = F.compute_soft_health_weights_and_mask(
            dy, use_regime_cleaning=True, clim_power=1.0, soft_health_power=0.0
        )
        return idx_base, w_base, idx_base, w_base

    # ------------------------------------------------------------------
    # Public Code-Kit API
    # ------------------------------------------------------------------

    def fit(self, train_dir: str, external_dir: Optional[str] = None) -> "Model":
        """Preprocess training data and fit the 3-paradigm Dual-Era ensemble."""
        # 1. Learn continuous mainland WMO CORE40 stations strictly from training years
        self.synop_core_wmos_ = (
            SYN.learn_core_wmo_stations(external_dir, P.scan_years_in_dir(train_dir))
            if (self.use_synop_obs and external_dir is not None)
            else None
        )

        # 2. Build leakage-free daily & 48h sequence dataset
        dy, seq48, seq_ch_all, seq_yh, self.has_synop_ = self._prepare_dataset(
            train_dir, external_dir, is_predict=False
        )
        y_all = dy["dh"].values.astype(np.float32)
        yrs_all = dy["year"].values.astype(np.int32)
        era_mod = np.where(yrs_all >= 2019, 1.0, np.where(yrs_all == 2018, 0.5, 0.0)).astype(np.float32)

        # 3. Compute training-only sensor hygiene & hardware-era weights
        idx_nn, w_nn, idx_lgb, w_lgb = self._training_weights(dy)
        self.is_small_data_ = len(idx_nn) < 5000

        # 4. Resolve daily tabular, 48h sequence, and static feature schemas
        self.daily_cols_, self.seq_channels_, self.static_cols_ = P.resolve_feature_sets(
            dy, seq_ch_all, self.has_synop_, self.use_sensor_physics_and_coast
        )

        # 5. Model 3 — Daily LightGBM ExtraTrees L1 + binary [0, 24] boundary heads
        X_lgb = dy.iloc[idx_lgb][self.daily_cols_].values.astype(np.float32)
        self.lgb_model_, self.bnd_p0_model_, self.bnd_p24_model_ = P.fit_tabular_models(
            X_lgb, y_all[idx_lgb], w_lgb,
            is_small_data=self.is_small_data_,
            fit_boundary_heads=self.use_dual_era_and_hygiene,
        )
        del X_lgb
        gc.collect()

        # 6. Models 1 & 2 — ConvBiGRU & DilatedTCNAttn (48h [t-1, t], Dual-Era, TAP, tail-SWA)
        self.seq_models_ = {}
        if seq48 is not None and len(seq48) == len(dy) and len(idx_nn) > 0:
            self.seq_models_ = P.fit_sequence_models(
                sx_tr=P.align_seq_tensor(seq48[idx_nn], seq_ch_all, self.seq_channels_, window=48),
                st_tr=dy.iloc[idx_nn][self.static_cols_].values.astype(np.float32),
                y_dh_tr=y_all[idx_nn],
                y_h_tr=seq_yh[idx_nn] if seq_yh is not None else None,
                w_tr=w_nn,
                era_tr=era_mod[idx_nn] if self.use_dual_era_and_hygiene else None,
                dual_era=self.use_dual_era_and_hygiene,
                is_small_data=self.is_small_data_,
            )

        del dy, seq48, seq_yh
        gc.collect()
        return self

    def predict(self, test_dir: str, external_dir: Optional[str] = None) -> pd.DataFrame:
        """Predict daily leaf wetness duration (hours in [0, 24]) for all test station-days."""
        dy, seq48, seq_ch_all, _, _ = self._prepare_dataset(
            test_dir, external_dir, is_predict=True
        )

        # Graceful NaN fill for any external columns absent at inference time
        missing = sorted((set(self.daily_cols_) | set(self.static_cols_)) - set(dy.columns))
        if missing:
            dy = pd.concat([dy, pd.DataFrame(np.nan, index=dy.index, columns=missing)], axis=1)

        # 1. Daily LightGBM ExtraTrees inference
        X_te = dy[self.daily_cols_].values.astype(np.float32)
        p_lgb = np.clip(self.lgb_model_.predict(X_te), 0.0, 24.0).astype(np.float64)
        preds: Dict[str, np.ndarray] = {"lgbm_et": p_lgb}

        # 2. Sequence neural inference (modern PHYTOS-31 head) + TAP boundary probabilities
        dl_p0 = np.zeros(len(dy), dtype=np.float64)
        dl_p24 = np.zeros(len(dy), dtype=np.float64)
        dl_w_sum = 0.0
        if self.seq_models_ and seq48 is not None and len(seq48) == len(dy):
            sx_te = P.align_seq_tensor(seq48, seq_ch_all, self.seq_channels_, window=48)
            st_te = dy[self.static_cols_].values.astype(np.float32)
            for arch, entry in self.seq_models_.items():
                p_dh, bp0, bp24 = NN.predict_sequence_with_boundary(
                    entry["model"], entry["scaler"], sx_te, st_te
                )
                preds[arch] = p_dh.astype(np.float64)
                bw = P.DL_BND_WEIGHTS.get(arch, 0.5)
                dl_p0 += bw * bp0.astype(np.float64)
                dl_p24 += bw * bp24.astype(np.float64)
                dl_w_sum += bw

        # 3. Weighted 3-paradigm blend + Exact Bayes-optimal L1 boundary snap at {0, 24} h
        p_final = P.blend_predictions(preds, fallback_pred=p_lgb)
        if self.use_dual_era_and_hygiene:
            p_final = P.apply_bayes_l1_snap(
                p_final, X_te, dl_p0, dl_p24, dl_w_sum,
                self.bnd_p0_model_, self.bnd_p24_model_,
            )

        return pd.DataFrame({
            "station_id": dy["station_id"].astype(str).values,
            "date": dy["date_j"].astype(str).values,
            "dh": p_final.astype(np.float64),
        })
