"""Phase 3 Benchmark (Option 2): 94-Department Météo-France Calibrated-Physics Pre-Training -> INRAE Fine-Tuning.

Strictly zero leakage & 100% compliant:
  - Streams all 94 mainland departments (188 raw `.csv.gz` files, explicit weather whitelist — NEVER reads DHUMEC).
  - Excludes exact test IDs + 25 km around ALL 14 test stations AND all 39 INRAE training stations (ZERO spatial overlap!).
  - Exact 0h UTC alignment (`hh=00 -> prev_day heure=24`, corr=0.9854) and empirical 10m->2m wind scaling (`0.483 * FF`).
  - Calibrates a pure 14-parameter 3-quantile (tau=0.50, 0.70, 0.30) Physical Canopy Water-Balance ODE strictly on
    INRAE training years (`<=2023` for hidden 2025; `!=2023` for hidden 2023) — ~2.92 h MAE pure physics!
  - Pre-trains universal 48h `ConvBiGRU` and 72h `Dilated ResTCN + Self-Attention` backbones on ~150k-230k simulated
    station-days across all 94 mainland departments, then fine-tunes Residual-Skip `DualStreamTransferNet` on INRAE
    under the EXACT SAME 5-fold Spatial-Temporal CV (Hidden 2025 & Hidden 2023).
  - Benchmarks every single v3 model AND v3/v2+v3 ensembles directly against v1 (`2.6116`) and v2 (`2.5888`).
"""
import gc
import os
import sys
import time
import warnings
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "team_model"))

import features as F
import meteofrance_pretrain as MFP
import nn_models as NN

DATA_TRAIN = os.path.join(ROOT, "data", "train")
EXT_DIR = os.path.join(ROOT, "external_data")
ART_DIR = os.path.join(ROOT, "artifacts")
CACHE_DIR = os.path.join(ART_DIR, "v2_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

VAL_YEARS = [2025, 2023]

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
STATIC_PURE_SIM2 = [
    "sim_net_lw_mean", "sim_sky_emissivity", "sim_swi", "sim_sswi_10j",
    "sim_evap_frac", "sim_snow_precip_frac", "sim_hteurneige", "sim_q",
    "lag1_sim_net_lw_mean", "lag1_sim_swi",
]


def eval_oof(df_meta: pd.DataFrame, preds: np.ndarray) -> Tuple[float, float, float]:
    p = np.clip(preds, 0.0, 24.0)
    ae = np.abs(df_meta["dh"].values - p)
    overall = float(ae.mean())
    cm = float(pd.DataFrame({"c": df_meta["climate"].values, "ae": ae}).groupby("c")["ae"].mean().mean())
    bias = float((p - df_meta["dh"].values).mean())
    return cm, overall, bias


def wmed_rows(mat: np.ndarray, w: np.ndarray) -> np.ndarray:
    w = np.asarray(w, dtype=np.float64)
    w /= w.sum()
    out = np.empty(len(mat), dtype=np.float64)
    for i in range(len(mat)):
        idx = np.argsort(mat[i])
        pos = min(int(np.searchsorted(np.cumsum(w[idx]), 0.5)), len(idx) - 1)
        out[i] = mat[i, idx[pos]]
    return out


def apply_blend(df: pd.DataFrame, cols: List[str], weights: List[float], wmed_alpha: float = 0.5) -> np.ndarray:
    W = np.asarray(weights, dtype=np.float64)
    W /= W.sum()
    M = df[cols].values.astype(np.float64)
    p = (1.0 - wmed_alpha) * (M @ W) + wmed_alpha * wmed_rows(M, W)
    p = np.clip(p, 0.0, 24.0)
    return np.where(p > 23.3, 24.0, np.where(p < 0.85, 0.0, p))


def main():
    t0 = time.time()
    print("=" * 104)
    print("PHASE 3 (OPTION 2): 94-DEPT METEO-FRANCE CALIBRATED-PHYSICS PRE-TRAINING -> INRAE FINE-TUNING")
    print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print("=" * 104, flush=True)

    # 1. Load INRAE + Pure SIM2 72h sequences
    ds = F.load_dataset(
        DATA_TRAIN, use_physics=True, return_hourly=False, return_sequences=True,
        external_dir=EXT_DIR, use_external_data=True, seq_window=72,
    )
    dy = ds["daily"]
    dy["dh"] = dy["dh"].clip(0.0, 24.0)
    seq72 = ds["seq_x"]
    seq_yh = ds["seq_y_h"]
    ch = list(ds["seq_channels"])

    sim_b_set = set(F.SIM2_SEQ_BROADCAST_COLS)
    core_idx = [ch.index(c) for c in MFP.SHARED_PRETRAIN_CHANNELS]
    core_set = set(core_idx)
    extra_clean_idx = [i for i, c in enumerate(ch) if i not in core_set and c not in sim_b_set]
    extra_sim2_idx = [i for i in range(len(ch)) if i not in core_set]

    core_seq_inrae = seq72[:, :, core_idx]
    extra_clean_inrae = seq72[:, :, extra_clean_idx]
    extra_sim2_inrae = seq72[:, :, extra_sim2_idx]
    print(
        f"[1/4] INRAE 72h loaded in {time.time()-t0:.1f}s | core={core_seq_inrae.shape} "
        f"| extra_clean={extra_clean_inrae.shape} | extra_sim2={extra_sim2_inrae.shape}",
        flush=True,
    )

    dy_tr = F.add_era_columns(dy, is_predict=False)
    dy_va = F.add_era_columns(dy, is_predict=True)
    st_clean_cols = [c for c in STATIC_CLEAN_BASE if c in dy_tr.columns]
    st_sim2_cols = st_clean_cols + [c for c in STATIC_PURE_SIM2 if c in dy_tr.columns]

    st_clean_tr = dy_tr[st_clean_cols].values.astype(np.float32)
    st_clean_va = dy_va[st_clean_cols].values.astype(np.float32)
    st_sim2_tr = dy_tr[st_sim2_cols].values.astype(np.float32)
    st_sim2_va = dy_va[st_sim2_cols].values.astype(np.float32)

    st_df = F._read_stations(DATA_TRAIN)
    inrae_all_coords = [(float(r["latitude"]), float(r["longitude"])) for _, r in st_df.iterrows()]
    inrae_all_ids = set(st_df["station_id"].astype(str).tolist())

    val_indices: Dict[int, np.ndarray] = {}
    oof_meta: Dict[int, pd.DataFrame] = {}
    for vy in VAL_YEARS:
        vm = (dy["year"].values == vy) & (~dy["is_overseas"].values) & dy["dh"].notna().values
        val_indices[vy] = np.flatnonzero(vm)
        oof_meta[vy] = dy.iloc[val_indices[vy]][["station_id", "date_j", "year", "climate", "fold", "dh"]].reset_index(drop=True)

    # 2. Stream all 94 Météo-France departments ONCE per hidden year (strictly >25 km from ALL 53 INRAE stations!)
    mf_data: Dict[int, Tuple[np.ndarray, np.ndarray, int]] = {}
    for vy in VAL_YEARS:
        t_mf = time.time()
        allowed_yrs = [2020, 2021, 2022, 2023] if vy == 2025 else [2020, 2021, 2022, 2025]
        sx_mf, n_st = MFP.load_meteofrance_weather_sequences(
            EXT_DIR,
            allowed_years=allowed_yrs,
            extra_exclude_coords=inrae_all_coords,
            extra_exclude_ids=inrae_all_ids,
            exclude_radius_km=25.0,
            seq_window=72,
            max_stations=250,
            max_days_total=260_000,
            seed=42,
        )
        # Fit pure 14-parameter 3-quantile physical canopy ODE strictly on modern INRAE training years (zero val year!)
        if vy == 2025:
            ode_m = (dy["year"].values >= 2019) & (dy["year"].values <= 2023) & (~dy["is_overseas"].values)
        else:
            ode_m = (dy["year"].values >= 2019) & (dy["year"].values != 2023) & (~dy["is_overseas"].values)
        cand_ode = dy.loc[ode_m]
        keep_ode, w_ode = F.compute_regime_weights_and_mask(cand_ode, use_regime_cleaning=True)
        ode_idx = cand_ode.index[keep_ode].values

        ode = MFP.fit_calibrated_canopy_ode(
            core_seq_inrae[ode_idx, :48, :], seq_yh[ode_idx], w_ode, epochs=45, seed=42
        )
        # Verify ODE accuracy on val_year INRAE (diagnostic only)
        va_ode_y = MFP.simulate_targets_with_ode(ode, core_seq_inrae[val_indices[vy], :48, :])
        ode_cm, ode_am, ode_b = eval_oof(oof_meta[vy], va_ode_y[:, :, 0].sum(axis=1))

        # Simulate physically calibrated 3-quantile trajectories across ALL 94 departments!
        sy_mf = MFP.simulate_targets_with_ode(ode, sx_mf)
        mf_data[vy] = (sx_mf, sy_mf, n_st)
        print(
            f"[2/4] MF 94-Dept pool for hidden {vy} (yrs={allowed_yrs}, >25km from ALL 53 INRAE): "
            f"{n_st} stations, {len(sx_mf):,} days in {time.time()-t_mf:.1f}s | "
            f"Calibrated ODE on {vy}: clim={ode_cm:.4f} all={ode_am:.4f} bias={ode_b:+.3f} | "
            f"MF sim means={[round(float(sy_mf[:,:,k].sum(axis=1).mean()),2) for k in [2,0,1]]}",
            flush=True,
        )

    # 3. Pre-train TWO universal 94-department backbones per hidden year (48h ConvBiGRU + 72h Dilated TCN_Attn)
    #    and fine-tune 3 diverse Residual-Skip DualStreamTransferNet models!
    pretrain_cfgs = [
        ("conv_bigru_48", "conv_bigru", 48, 7, 2.2e-3, 542),
        ("tcn_attn_72",   "tcn_attn",   72, 7, 2.0e-3, 642),
    ]
    pretrained_cache: Dict[Tuple[int, str], Tuple[MFP.SimulatorPretrainModel, np.ndarray, np.ndarray]] = {}
    for vy in VAL_YEARS:
        sx_mf, sy_mf, _ = mf_data[vy]
        for key, arch, win, pre_ep, pre_lr, sd in pretrain_cfgs:
            t_p = time.time()
            pm, cmn, csd = MFP.pretrain_universal_model(
                sx_mf, sy_mf, arch=arch, seq_window=win, hidden=128,
                epochs=pre_ep, batch_size=512, lr=pre_lr, seed=sd,
            )
            pretrained_cache[(vy, key)] = (pm, cmn, csd)
            print(
                f"[3/4] Pre-trained {key:15s} (hidden {vy}, {pre_ep} ep on {len(sx_mf):,} MF days) in {time.time()-t_p:.1f}s",
                flush=True,
            )

    # Free massive Météo-France pre-training tensors before fine-tuning
    del mf_data
    gc.collect()

    # 4. Fine-tune 3 Residual-Skip Dual-Stream Transfer models on 5-Fold Spatial-Temporal CV
    ft_specs = [
        # (name, pre_key, use_sim2, epochs, bb_lr, hd_lr, seed_base)
        ("v3_MF94_ConvBiGRU_48h_Clean",    "conv_bigru_48", False, 11, 3.0e-4, 1.3e-3, 542),
        ("v3_MF94_ConvBiGRU_48h_PureSIM2", "conv_bigru_48", True,  11, 3.0e-4, 1.3e-3, 742),
        ("v3_MF94_TCN_Attn_72h_PureSIM2",  "tcn_attn_72",   True,  12, 3.0e-4, 1.3e-3, 642),
    ]

    v3_preds: Dict[str, Dict[int, np.ndarray]] = {}
    print("\n" + "-" * 104)
    print("[4/4] FINE-TUNING 94-DEPT PRE-TRAINED TRANSFER MODELS ON INRAE (5-FOLD SPATIAL-TEMPORAL CV)")
    print("-" * 104, flush=True)

    for mname, pkey, use_s2, ft_ep, bb_lr, hd_lr, sd_base in ft_specs:
        t_m = time.time()
        ex_src = extra_sim2_inrae if use_s2 else extra_clean_inrae
        st_tr_src = st_sim2_tr if use_s2 else st_clean_tr
        st_va_src = st_sim2_va if use_s2 else st_clean_va

        preds_by_yr = {}
        for vy in VAL_YEARS:
            pm, cmn, csd = pretrained_cache[(vy, pkey)]
            full_dh = np.zeros(len(dy), dtype=np.float32)
            full_hp = np.zeros((len(dy), 24), dtype=np.float32)
            for f in range(5):
                if vy == 2025:
                    tr_base = (dy["fold"].values != f) & (dy["year"].values <= 2023)
                else:
                    tr_base = (dy["fold"].values != f) & (dy["year"].values != vy)
                va_mask = (dy["fold"].values == f) & (dy["year"].values == vy) & (~dy["is_overseas"].values) & dy["dh"].notna().values
                cand = dy.loc[tr_base]
                keep_rel, w_tr = F.compute_regime_weights_and_mask(cand, use_regime_cleaning=True)
                ti = cand.index[keep_rel].values
                vi = np.flatnonzero(va_mask)

                ft_net, meta = MFP.finetune_transfer_model(
                    pm, cmn, csd,
                    core_seq_inrae[ti], ex_src[ti], st_tr_src[ti],
                    dy["dh"].values[ti], seq_yh[ti], w_tr,
                    epochs=ft_ep, warmup_epochs=1, batch_size=256,
                    backbone_lr=bb_lr, head_lr=hd_lr,
                    weight_decay=4.5e-3, dropout=0.25, hourly_loss_weight=0.35, seed=sd_base + f,
                )
                pdh, php = MFP.predict_transfer_model(ft_net, meta, core_seq_inrae[vi], ex_src[vi], st_va_src[vi])
                full_dh[vi] = pdh
                full_hp[vi] = php
                del ft_net
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            preds_by_yr[vy] = full_dh[val_indices[vy]]
            np.save(os.path.join(CACHE_DIR, f"{mname}_{vy}.npy"), preds_by_yr[vy].astype(np.float32))
            np.save(os.path.join(CACHE_DIR, f"{mname}_{vy}_prof.npy"), full_hp[val_indices[vy]].astype(np.float32))

        v3_preds[mname] = preds_by_yr
        c25, a25, b25 = eval_oof(oof_meta[2025], preds_by_yr[2025])
        c23, a23, b23 = eval_oof(oof_meta[2023], preds_by_yr[2023])
        print(
            f"  >> {mname:30s} | 2025: clim={c25:.4f} all={a25:.4f} b={b25:+.3f} "
            f"| 2023: clim={c23:.4f} all={a23:.4f} b={b23:+.3f} "
            f"| AVG_c={0.5*(c25+c23):.4f} AVG_a={0.5*(a25+a23):.4f} | {time.time()-t_m:5.1f}s",
            flush=True,
        )

    # 5. Immediate apples-to-apples ensemble evaluation merging into cached v2 OOFs!
    o25_path = os.path.join(ART_DIR, "oof_v2_2025.csv")
    o23_path = os.path.join(ART_DIR, "oof_v2_2023.csv")
    if os.path.exists(o25_path) and os.path.exists(o23_path):
        o25 = pd.read_csv(o25_path)
        o23 = pd.read_csv(o23_path)
        for mname, pdict in v3_preds.items():
            o25[mname] = pdict[2025]
            o23[mname] = pdict[2023]
        o25.to_csv(os.path.join(ART_DIR, "oof_v3_2025.csv"), index=False)
        o23.to_csv(os.path.join(ART_DIR, "oof_v3_2023.csv"), index=False)

        print("\n" + "=" * 104)
        print("PHASE 3 ENSEMBLE COMPARISON (v2 BASELINE = 2.5888 AVG_clim / 2.5071 AVG_all)")
        print("=" * 104)
        ens_tests = [
            ("v2_Baseline_66DL_34GBDT",
             ["v2_ConvBiGRU_48h_Clean","v2_ConvBiGRU_48h_PureSIM2","v2_TCN_Attn_72h_PureSIM2","v2_TCN_Attn_48h_PureSIM2",
              "v2_LGBM_ET_SIM2","v2_LGBM_Full_SIM2","v2_CatBoost_SIM2","v2_Hourly_XGB_SIM2","v2_Hourly_LGBM_SIM2"],
             [0.24, 0.16, 0.15, 0.11, 0.10, 0.10, 0.04, 0.06, 0.04]),
            ("v3_Pretrained3DL_Only_Snap",
             ["v3_MF94_ConvBiGRU_48h_Clean","v3_MF94_ConvBiGRU_48h_PureSIM2","v3_MF94_TCN_Attn_72h_PureSIM2"],
             [0.36, 0.32, 0.32]),
            ("v3_Pretrained3DL_66 + GBDT_34",
             ["v3_MF94_ConvBiGRU_48h_Clean","v3_MF94_ConvBiGRU_48h_PureSIM2","v3_MF94_TCN_Attn_72h_PureSIM2",
              "v2_LGBM_ET_SIM2","v2_LGBM_Full_SIM2","v2_CatBoost_SIM2","v2_Hourly_XGB_SIM2","v2_Hourly_LGBM_SIM2"],
             [0.24, 0.21, 0.21, 0.10, 0.10, 0.04, 0.06, 0.04]),
            ("v3_Hybrid_Pretrain38_v2DL28_GB34",
             ["v3_MF94_ConvBiGRU_48h_Clean","v3_MF94_ConvBiGRU_48h_PureSIM2","v3_MF94_TCN_Attn_72h_PureSIM2",
              "v2_ConvBiGRU_48h_Clean","v2_ConvBiGRU_48h_PureSIM2","v2_TCN_Attn_72h_PureSIM2",
              "v2_LGBM_ET_SIM2","v2_LGBM_Full_SIM2","v2_CatBoost_SIM2","v2_Hourly_XGB_SIM2","v2_Hourly_LGBM_SIM2"],
             [0.14, 0.12, 0.12, 0.11, 0.08, 0.09, 0.10, 0.10, 0.04, 0.06, 0.04]),
            ("v3_Hybrid_Pretrain48_v2DL22_GB30",
             ["v3_MF94_ConvBiGRU_48h_Clean","v3_MF94_ConvBiGRU_48h_PureSIM2","v3_MF94_TCN_Attn_72h_PureSIM2",
              "v2_ConvBiGRU_48h_Clean","v2_TCN_Attn_72h_PureSIM2",
              "v2_LGBM_ET_SIM2","v2_LGBM_Full_SIM2","v2_CatBoost_SIM2","v2_Hourly_XGB_SIM2","v2_Hourly_LGBM_SIM2"],
             [0.18, 0.15, 0.15, 0.12, 0.10, 0.09, 0.09, 0.04, 0.05, 0.03]),
        ]
        for ename, cols, ws in ens_tests:
            p25 = apply_blend(o25, cols, ws, 0.5)
            p23 = apply_blend(o23, cols, ws, 0.5)
            c25, a25, b25 = eval_oof(o25, p25)
            c23, a23, b23 = eval_oof(o23, p23)
            print(
                f"  {ename:34s} | 2025: clim={c25:.4f} all={a25:.4f} b={b25:+.3f} "
                f"| 2023: clim={c23:.4f} all={a23:.4f} b={b23:+.3f} "
                f"| AVG_c={0.5*(c25+c23):.4f} AVG_a={0.5*(a25+a23):.4f}",
                flush=True,
            )

    print(f"\nPhase 3 (94-Dept Météo-France Pre-Training) completed in {(time.time()-t0)/60.0:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
