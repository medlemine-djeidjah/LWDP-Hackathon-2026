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

Ensemble Summary (Unaltered 3-Paradigm Architecture, Dual-Regime Multi-Seed Bagging):
  - 0.45  ConvBiGRU Dual-Era     (48h [t-1, t] multi-scale 1D-CNN + 2-layer BiGRU + FiLM + TAP)
  - 0.30  DilatedTCNAttn Dual-Era(48h [t-1, t] dilated TCN d=1..16 + 4-head Attention + FiLM + TAP)
  - 0.25  LightGBM ExtraTrees L1 (daily physical, solar-phase & enriched WMO SYNOP features)
  - Post  70% Weighted Mean + 30% Weighted Median + Exact Bayes L1 boundary snap at {0, 24} h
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
        self.feat_spec_: Dict[str, List[str]] = {}
        self.daily_cols_: List[str] = []
        self.seq_channels_: List[str] = []
        self.static_cols_: List[str] = []
        self.lgb_models_a_: List[lgb.LGBMRegressor] = []
        self.lgb_models_b_: List[lgb.LGBMRegressor] = []
        self.bnd_p0_models_: List[lgb.LGBMClassifier] = []
        self.bnd_p24_models_: List[lgb.LGBMClassifier] = []
        self.seq_models_: Dict[str, List[dict]] = {}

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

    def _training_weights(self, dy: pd.DataFrame) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """Compute strictly training-only sensor hygiene masks & Dual-Regime hardware-era weights."""
        if self.use_dual_era_and_hygiene:
            # Regime A: Full modern 2019-2025 (w_2019=1.0, upper_gain_cap=0.0)
            idx_nn_a, w_nn_a = F.compute_sensor_hygiene_weights(
                dy, use_hygiene=True, era_weights=(1.0, 0.75, 0.50),
                clim_power=0.0, w_2019=1.0, upper_gain_cap=0.0,
            )
            idx_lgb_a, w_lgb_a = F.compute_sensor_hygiene_weights(
                dy, use_hygiene=True, era_weights=(1.0, 0.55, 0.25),
                clim_power=0.0, w_2019=1.0, upper_gain_cap=0.0,
            )
            # Regime B: Aged-sensor steady-state 2020-2025 (w_2019=0.0, upper_gain_cap=1.45)
            idx_b, w_b = F.compute_sensor_hygiene_weights(
                dy, use_hygiene=True, era_weights=(1.0, 0.75, 0.50),
                clim_power=0.0, w_2019=0.0, upper_gain_cap=1.45,
            )
            return {
                "nn_a": (idx_nn_a, w_nn_a),
                "lgb_a": (idx_lgb_a, w_lgb_a),
                "nn_b": (idx_b, w_b),
                "lgb_b": (idx_b, w_b),
            }

        idx_base, w_base = F.compute_soft_health_weights_and_mask(
            dy, use_regime_cleaning=True, clim_power=1.0, soft_health_power=0.0
        )
        return {"nn_a": (idx_base, w_base), "lgb_a": (idx_base, w_base)}

    # ------------------------------------------------------------------
    # Public Code-Kit API
    # ------------------------------------------------------------------

    def fit(self, train_dir: str, external_dir: Optional[str] = None) -> "Model":
        """Preprocess training data and fit the Dual-Regime 3-paradigm Dual-Era ensemble."""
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

        # 3. Compute training-only sensor hygiene & Dual-Regime hardware-era weights
        w_map = self._training_weights(dy)
        idx_nn_a, w_nn_a = w_map["nn_a"]
        idx_lgb_a, w_lgb_a = w_map["lgb_a"]
        idx_nn_b, w_nn_b = w_map.get("nn_b", (None, None))
        idx_lgb_b, w_lgb_b = w_map.get("lgb_b", (None, None))
        self.is_small_data_ = len(idx_nn_a) < 5000

        # 4. Resolve Dual-Regime daily tabular, 48h sequence, and static feature schemas
        self.feat_spec_ = P.resolve_dual_regime_features(
            dy, seq_ch_all, self.has_synop_, self.use_sensor_physics_and_coast
        )
        self.daily_cols_ = self.feat_spec_["daily_b"] if self.use_dual_era_and_hygiene else self.feat_spec_["daily_a"]
        self.seq_channels_ = self.feat_spec_["seq_b"] if self.use_dual_era_and_hygiene else self.feat_spec_["seq_a"]
        self.static_cols_ = self.feat_spec_["st_b"] if self.use_dual_era_and_hygiene else self.feat_spec_["st_a"]

        # 5. Model 3 — Dual-Regime LightGBM ExtraTrees L1 + binary [0, 24] boundary heads
        X_lgb_a = dy.iloc[idx_lgb_a][self.feat_spec_["daily_a"]].values.astype(np.float32)
        X_lgb_b = (
            dy.iloc[idx_lgb_b][self.feat_spec_["daily_b"]].values.astype(np.float32)
            if (self.use_dual_era_and_hygiene and idx_lgb_b is not None)
            else None
        )
        self.lgb_models_a_, self.lgb_models_b_, self.bnd_p0_models_, self.bnd_p24_models_ = P.fit_tabular_models(
            X_a=X_lgb_a,
            y_a=y_all[idx_lgb_a],
            w_a=w_lgb_a,
            X_b=X_lgb_b,
            y_b=y_all[idx_lgb_b] if idx_lgb_b is not None else None,
            w_b=w_lgb_b,
            is_small_data=self.is_small_data_,
            fit_dual_regime=self.use_dual_era_and_hygiene,
        )
        del X_lgb_a, X_lgb_b
        gc.collect()

        # 6. Models 1 & 2 — Dual-Regime ConvBiGRU & DilatedTCNAttn (exact unaltered DualEraSeqNet)
        self.seq_models_ = {}
        if seq48 is not None and len(seq48) == len(dy) and len(idx_nn_a) > 0:
            sx_a = P.align_seq_tensor(seq48[idx_nn_a], seq_ch_all, self.feat_spec_["seq_a"], window=48)
            st_a = dy.iloc[idx_nn_a][self.feat_spec_["st_a"]].values.astype(np.float32)
            if self.use_dual_era_and_hygiene and idx_nn_b is not None:
                sx_b = P.align_seq_tensor(seq48[idx_nn_b], seq_ch_all, self.feat_spec_["seq_b"], window=48)
                st_b = dy.iloc[idx_nn_b][self.feat_spec_["st_b"]].values.astype(np.float32)
                y_b = y_all[idx_nn_b]
                yh_b = seq_yh[idx_nn_b] if seq_yh is not None else None
                era_b = era_mod[idx_nn_b]
            else:
                sx_b = st_b = y_b = yh_b = era_b = None

            self.seq_models_ = P.fit_sequence_models(
                sx_a=sx_a, st_a=st_a, y_a=y_all[idx_nn_a],
                yh_a=seq_yh[idx_nn_a] if seq_yh is not None else None,
                w_a=w_nn_a, era_a=era_mod[idx_nn_a] if self.use_dual_era_and_hygiene else None,
                sx_b=sx_b, st_b=st_b, y_b=y_b, yh_b=yh_b, w_b=w_nn_b, era_b=era_b,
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
        all_req = (
            set(self.feat_spec_["daily_a"])
            | set(self.feat_spec_["daily_b"])
            | set(self.feat_spec_["st_a"])
            | set(self.feat_spec_["st_b"])
        )
        missing = sorted(all_req - set(dy.columns))
        if missing:
            dy = pd.concat([dy, pd.DataFrame(np.nan, index=dy.index, columns=missing)], axis=1)

        # 1. Dual-Regime LightGBM ExtraTrees inference
        X_te_a = dy[self.feat_spec_["daily_a"]].values.astype(np.float32)
        p_lgb_a = np.mean(
            [np.clip(m.predict(X_te_a), 0.0, 24.0).astype(np.float64) for m in self.lgb_models_a_],
            axis=0,
        )
        preds: Dict[str, np.ndarray] = {"lgbm_et_a": p_lgb_a}
        if self.lgb_models_b_:
            X_te_b = dy[self.feat_spec_["daily_b"]].values.astype(np.float32)
            p_lgb_b = np.mean(
                [np.clip(m.predict(X_te_b), 0.0, 24.0).astype(np.float64) for m in self.lgb_models_b_],
                axis=0,
            )
            preds["lgbm_et_b"] = p_lgb_b

        # 2. Dual-Regime sequence neural inference (modern PHYTOS-31 head) + TAP boundary probabilities
        dl_p0 = np.zeros(len(dy), dtype=np.float64)
        dl_p24 = np.zeros(len(dy), dtype=np.float64)
        dl_w_sum = 0.0
        if self.seq_models_ and seq48 is not None and len(seq48) == len(dy):
            sx_te_a = P.align_seq_tensor(seq48, seq_ch_all, self.feat_spec_["seq_a"], window=48)
            st_te_a = dy[self.feat_spec_["st_a"]].values.astype(np.float32)
            has_b = any(k.endswith("_b") for k in self.seq_models_)
            sx_te_b = P.align_seq_tensor(seq48, seq_ch_all, self.feat_spec_["seq_b"], window=48) if has_b else None
            st_te_b = dy[self.feat_spec_["st_b"]].values.astype(np.float32) if has_b else None

            for key, bag in self.seq_models_.items():
                is_b = key.endswith("_b")
                sx_cur = sx_te_b if is_b else sx_te_a
                st_cur = st_te_b if is_b else st_te_a
                p_dh_acc = np.zeros(len(dy), dtype=np.float64)
                bp0_acc = np.zeros(len(dy), dtype=np.float64)
                bp24_acc = np.zeros(len(dy), dtype=np.float64)
                for entry in bag:
                    p_dh, bp0, bp24 = NN.predict_sequence_with_boundary(
                        entry["model"], entry["scaler"], sx_cur, st_cur
                    )
                    p_dh_acc += p_dh.astype(np.float64) / len(bag)
                    bp0_acc += bp0.astype(np.float64) / len(bag)
                    bp24_acc += bp24.astype(np.float64) / len(bag)
                preds[key] = p_dh_acc
                bw = P.DL_BND_WEIGHTS.get(key, 0.25)
                dl_p0 += bw * bp0_acc
                dl_p24 += bw * bp24_acc
                dl_w_sum += bw

        # 3. L1-optimal 70% Weighted Mean + 30% Weighted Median blend + Exact Bayes L1 snap
        p_final = P.blend_predictions(preds, fallback_pred=p_lgb_a)
        if self.use_dual_era_and_hygiene:
            p_final = P.apply_bayes_l1_snap(
                p_final, X_te_a, dl_p0, dl_p24, dl_w_sum,
                self.bnd_p0_models_, self.bnd_p24_models_,
            )

        return pd.DataFrame({
            "station_id": dy["station_id"].astype(str).values,
            "date": dy["date_j"].astype(str).values,
            "dh": p_final.astype(np.float64),
        })
