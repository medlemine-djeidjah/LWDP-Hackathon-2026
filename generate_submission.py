"""Train the Lean 7-Model Water-Paper Champion (v5) on full training data (2015-2023 + 2025)
under strict c=1.0 equal climate-zone balancing with:
  - Strictly per-(station, year)-isolated unsupervised Hybrid RH drift calibration (alpha=0.75)
    + analytical Gaussian CDF u9/u8/u4 sub-hourly counter recalibration
  - Wang et al. (Water 2019) station-fingerprint NN pruning (41->36ch, 57->38 static) +
    corrected Eq.2 CART z2 (RH^2) + fixed Penman-Monteith film + SMLW separated dew/rain +
    unsupervised daytime i5 drift calibration
  - Official Météo-France 3-hourly WMO SYNOP CORE40 observations (~120 MB, ZERO SIM2, ZERO leaf
    wetness, `etat_sol` strictly excluded; 6ch hourly-interpolated + 12 daily/static features)
  - Lean 7-Model Ensemble (80% 3-Family Pruned 48h TAP Sequence DL: 3x ConvBiGRU, 1x DilatedTCNAttn,
    1x SEConvBiLSTM + 20% 2-Family Modern-CART Daily GBDTs: LGBM_ET + CatBoost)
  - Exact 5-Quantile Continuous Bayes-Optimal [0, 24] L1 Hurdle Calibration (tau*, scale=0.25)

Outputs:
  - `artifacts/submission_v5_water_lean.csv` (verified 9,898-row Kaggle submission)
  - `submission.csv` (latest verified 9,898-row Kaggle submission)
  - `artifacts/predictions_all_53stations_v5_water_lean.csv` (validated via official code_kit/run.py::check())
"""
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "team_model"))
sys.path.insert(0, os.path.join(ROOT, "data", "code_kit"))

from model import Model
import run as kit_run

DATA_TRAIN = os.path.join(ROOT, "data", "train")
DATA_TEST = os.path.join(ROOT, "data", "test")
EXT_DIR = os.path.join(ROOT, "external_data")
SAMPLE_SUB = os.path.join(ROOT, "data", "sample_submission.csv")
OUT_ALL = os.path.join(ROOT, "artifacts", "predictions_all_53stations_v5_water_lean.csv")
OUT_V5 = os.path.join(ROOT, "artifacts", "submission_v5_water_lean.csv")
OUT_SUB = os.path.join(ROOT, "submission.csv")
V4_REF = os.path.join(ROOT, "artifacts", "submission_v4.csv")
V1_REF = os.path.join(ROOT, "artifacts", "submission_v1_2.51597.csv")


def main():
    os.makedirs(os.path.dirname(OUT_ALL), exist_ok=True)
    ext_arg = EXT_DIR if os.path.isdir(EXT_DIR) else None
    print("=" * 102)
    print("TRAINING LEAN 7-MODEL WATER-PAPER CHAMPION (v5) | ZERO SIM2 | SYNOP CORE40 | 5-Q BAYES HURDLE")
    print(f"External data dir: {ext_arg}")
    print("=" * 102, flush=True)

    model = Model(
        use_water_pruning_and_physics=True,
        use_synop_obs=True,
        use_bayes_hurdle=True,
    )

    t0 = time.time()
    model.fit(DATA_TRAIN, external_dir=ext_arg)
    t1 = time.time()
    print(
        f"\n[FIT] Completed full v5 Water-Lean training in {t1 - t0:.1f} s ({(t1 - t0) / 60.0:.2f} min) "
        f"| has_synop={model.has_synop_} | core_wmos={len(model.synop_core_wmos_ or ())} "
        f"| daily_pure={len(model.daily_pure_cols_)} | hurdle_cols={len(model.hurdle_cols_)} "
        f"| daily_models={len(model.daily_models_)} | seq_models={len(model.seq_models_)} "
        f"| hurdle_q={len(model.hurdle_q_models_)}",
        flush=True,
    )

    pred_raw = model.predict(DATA_TEST, external_dir=ext_arg)
    t2 = time.time()
    print(f"[PREDICT] Completed prediction on all 53 test-folder stations in {t2 - t1:.1f} s", flush=True)

    # Validate using the exact official organisers' `code_kit/run.py::check()`
    pred_checked = kit_run.check(pred_raw, DATA_TEST)
    pred_checked.to_csv(OUT_ALL, index=False)
    print(f"[CHECK] Official code_kit/run.py check() PASSED ({len(pred_checked)} rows saved to {OUT_ALL})")

    # Build exact Kaggle submission matching sample_submission.csv (9,898 rows, 14 unseen stations)
    sub_tmpl = pd.read_csv(SAMPLE_SUB)
    pred_checked["id"] = pred_checked["station_id"].astype(str) + "_" + pred_checked["date"].astype(str)
    sub = sub_tmpl[["id"]].merge(pred_checked[["id", "dh"]], on="id", how="left")

    assert len(sub) == len(sub_tmpl), f"Row mismatch: {len(sub)} vs {len(sub_tmpl)}"
    assert list(sub.columns) == ["id", "dh"], f"Column mismatch: {list(sub.columns)}"
    assert (sub["id"].values == sub_tmpl["id"].values).all(), "ID ordering mismatch!"
    assert sub["dh"].notna().all(), f"Found {sub['dh'].isna().sum()} NaN predictions!"
    assert np.isfinite(sub["dh"].values).all(), "Non-finite predictions detected!"
    assert (sub["dh"] >= 0.0).all() and (sub["dh"] <= 24.0).all(), "Predictions out of [0, 24] bounds!"

    sub["dh"] = sub["dh"].round(4)
    sub.to_csv(OUT_V5, index=False)
    sub.to_csv(OUT_SUB, index=False)
    print("\n[SUCCESS] Verified Kaggle v5 Water-Lean submission written to:")
    print(f"          - {OUT_V5}")
    print(f"          - {OUT_SUB}")
    print(f"          Rows: {len(sub)} | Nulls: {sub['dh'].isna().sum()} | Min: {sub['dh'].min():.4f} | Max: {sub['dh'].max():.4f}")

    # Detailed sanity distribution & v5 vs v4 (2.43323 LB, #2) and v1 (2.51597 LB) diff report
    sub["station_id"] = sub["id"].str.split("_").str[0]
    sub["date"] = sub["id"].str.split("_").str[1]
    sub["year"] = sub["date"].str[:4]
    sub["month"] = sub["date"].str[5:7].astype(int)
    st_meta = pd.read_csv(os.path.join(DATA_TEST, "stations.csv"), dtype={"station_id": str})
    sub = sub.merge(st_meta[["station_id", "name", "altitude"]], on="station_id", how="left")

    for tag, ref_path in [("v4 (2.43323 LB #2)", V4_REF), ("v1 (2.51597 LB)", V1_REF)]:
        if os.path.exists(ref_path):
            ref = pd.read_csv(ref_path)
            col_d = f"diff_{tag[:2]}"
            sub[col_d] = sub["dh"].values - ref["dh"].values
            print(
                f"\n[DIFF vs {tag}] MAD={sub[col_d].abs().mean():.4f} h "
                f"| Mean shift={sub[col_d].mean():+.4f} h "
                f"| 2024 shift={sub.loc[sub['year']=='2024', col_d].mean():+.4f} h "
                f"| 2026 shift={sub.loc[sub['year']=='2026', col_d].mean():+.4f} h "
                f"| Corr={sub['dh'].corr(ref['dh']):.5f}"
            )

    print("\n=== SUBMISSION SUMMARY BY YEAR (14 UNSEEN TEST STATIONS) ===")
    print(
        sub.groupby("year")["dh"]
        .agg(["count", "mean", "median", "std", lambda s: (s == 0).mean(), lambda s: (s >= 23.9).mean()])
        .rename(columns={"<lambda_0>": "frac_0", "<lambda_1>": "frac_24"})
        .round(3)
        .to_string()
    )

    print("\n=== SUBMISSION SUMMARY BY UNSEEN TEST STATION (2024 & 2026) ===")
    agg_spec = {
        "n": ("dh", "count"),
        "mean_dh": ("dh", "mean"),
        "med_dh": ("dh", "median"),
        "frac_0": ("dh", lambda s: (s == 0).mean()),
        "mean_2024": ("dh", lambda s: s[sub.loc[s.index, "year"] == "2024"].mean()),
        "mean_2026": ("dh", lambda s: s[sub.loc[s.index, "year"] == "2026"].mean()),
    }
    if "diff_v4" in sub.columns:
        agg_spec["vs_v4_24"] = ("diff_v4", lambda s: s[sub.loc[s.index, "year"] == "2024"].mean())
        agg_spec["vs_v4_26"] = ("diff_v4", lambda s: s[sub.loc[s.index, "year"] == "2026"].mean())
    st_sum = sub.groupby(["station_id", "name", "altitude"]).agg(**agg_spec).round(2)
    print(st_sum.to_string())

    print("\n=== SUBMISSION SEASONALITY (MEAN DH BY MONTH) ===")
    print(sub.groupby("month")["dh"].mean().round(2).to_frame("mean_dh").T.to_string())
    print(f"\nTotal end-to-end runtime (fit + predict + verify): {(time.time() - t0) / 60.0:.2f} min", flush=True)


if __name__ == "__main__":
    main()
