"""Train the Lean 3-Model V7 Dual-Era Physics-Informed Champion on full data (2015-2023 + 2025).

Outputs:
  - `artifacts/submission_v7_lean3.csv` (verified 9,898-row Kaggle submission)
  - `submission.csv` (latest verified 9,898-row Kaggle submission)
  - `artifacts/predictions_all_53stations_v7_lean3.csv` (validated via official code_kit/run.py::check())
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
import coast as CST
import run as kit_run

DATA_TRAIN = os.path.join(ROOT, "data", "train")
DATA_TEST = os.path.join(ROOT, "data", "test")
EXT_DIR = os.path.join(ROOT, "external_data")
SAMPLE_SUB = os.path.join(ROOT, "data", "sample_submission.csv")
OUT_ALL = os.path.join(ROOT, "artifacts", "predictions_all_53stations_v8_dualregime.csv")
OUT_V8 = os.path.join(ROOT, "artifacts", "submission_v8_dualregime.csv")
OUT_SUB = os.path.join(ROOT, "submission.csv")
V7_REF = os.path.join(ROOT, "artifacts", "submission_v7_lean3.csv")
V5_REF = os.path.join(ROOT, "artifacts", "submission_v5_water_lean.csv")
V6_REF = os.path.join(ROOT, "artifacts", "submission_v6_dualres.csv")
V4_REF = os.path.join(ROOT, "artifacts", "submission_v4.csv")


def main():
    os.makedirs(os.path.dirname(OUT_ALL), exist_ok=True)
    ext_arg = EXT_DIR if os.path.isdir(EXT_DIR) else None
    print("=" * 100)
    print("TRAINING DUAL-REGIME 3-PARADIGM V8 CHAMPION | ENRICHED SYNOP CORE40 | 70/30 MEAN+WMED + BAYES L1 SNAP")
    print(f"External data dir: {ext_arg}")
    print("=" * 100, flush=True)

    model = Model(
        use_sensor_physics_and_coast=True,
        use_dual_era_and_hygiene=True,
        use_synop_obs=True,
    )

    t0 = time.time()
    model.fit(DATA_TRAIN, external_dir=ext_arg)
    t1 = time.time()
    print(
        f"\n[FIT] Completed full V7 training in {t1 - t0:.1f} s ({(t1 - t0) / 60.0:.2f} min) "
        f"| has_synop={model.has_synop_} | core_wmos={len(model.synop_core_wmos_ or ())} "
        f"| daily_cols={len(model.daily_cols_)} | seq_ch={len(model.seq_channels_)} "
        f"| static_cols={len(model.static_cols_)} | seq_models={list(model.seq_models_.keys())}",
        flush=True,
    )

    pred_raw = model.predict(DATA_TEST, external_dir=ext_arg)
    t2 = time.time()
    print(f"[PREDICT] Completed prediction on all 53 test-folder stations in {t2 - t1:.1f} s", flush=True)

    pred_checked = kit_run.check(pred_raw, DATA_TEST)
    pred_checked.to_csv(OUT_ALL, index=False)
    print(f"[CHECK] Official code_kit/run.py check() PASSED ({len(pred_checked)} rows saved to {OUT_ALL})")

    # Overseas 97* sanity check
    ov = pred_checked[pred_checked["station_id"].astype(str).str.startswith("97")].copy()
    ov["yr"] = ov["date"].astype(str).str[:4]
    print(f"[OVERSEAS 97*] 2024 mean={ov[ov['yr']=='2024']['dh'].mean():.3f} | 2026 mean={ov[ov['yr']=='2026']['dh'].mean():.3f}")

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
    sub.to_csv(OUT_V8, index=False)
    sub.to_csv(OUT_SUB, index=False)
    print(f"\n[SUCCESS] Verified Kaggle V8 submission written to:\n  - {OUT_V8}\n  - {OUT_SUB}")
    print(f"Rows: {len(sub)} | Nulls: 0 | Min: {sub['dh'].min():.4f} | Max: {sub['dh'].max():.4f}")

    sub["station_id"] = sub["id"].str.split("_").str[0]
    sub["date"] = sub["id"].str.split("_").str[1]
    sub["year"] = sub["date"].str[:4]
    st_meta = pd.read_csv(os.path.join(DATA_TEST, "stations.csv"), dtype={"station_id": str})
    st_meta["dcoast"] = [CST.dist_to_coast_km(la, lo) for la, lo in zip(st_meta["latitude"], st_meta["longitude"])]
    sub = sub.merge(st_meta[["station_id", "name", "altitude", "dcoast"]], on="station_id", how="left")

    for tag, ref_path in [("V7 (2.5248 CV)", V7_REF), ("v5 (2.38249 LB)", V5_REF), ("V6 (2.41508 LB)", V6_REF), ("v4 (2.43323 LB)", V4_REF)]:
        if os.path.exists(ref_path):
            ref = pd.read_csv(ref_path)
            col_d = f"d_{tag[:2]}"
            sub[col_d] = sub["dh"].values - ref["dh"].values
            print(
                f"[DIFF vs {tag}] MAD={sub[col_d].abs().mean():.4f} h | "
                f"Mean={sub[col_d].mean():+.4f} h | "
                f"2024={sub.loc[sub['year']=='2024', col_d].mean():+.4f} h | "
                f"2026={sub.loc[sub['year']=='2026', col_d].mean():+.4f} h | "
                f"Corr={sub['dh'].corr(ref['dh']):.5f}"
            )

    print("\n=== BY YEAR (14 UNSEEN TEST STATIONS) ===")
    print(
        sub.groupby("year")["dh"]
        .agg(["count", "mean", "median", "std", lambda s: (s == 0).mean(), lambda s: (s >= 23.9).mean()])
        .rename(columns={"<lambda_0>": "frac_0", "<lambda_1>": "frac_24"})
        .round(3)
        .to_string()
    )

    print("\n=== BY UNSEEN TEST STATION (sorted by distance to coast) ===")
    st_sum = sub.groupby(["station_id", "name", "altitude", "dcoast"]).agg(
        mean_24=("dh", lambda s: s[sub.loc[s.index, "year"] == "2024"].mean()),
        mean_26=("dh", lambda s: s[sub.loc[s.index, "year"] == "2026"].mean()),
        vs_v5_24=("d_v5", lambda s: s[sub.loc[s.index, "year"] == "2024"].mean()),
        vs_v5_26=("d_v5", lambda s: s[sub.loc[s.index, "year"] == "2026"].mean()),
    ).reset_index().sort_values("dcoast").round(2)
    print(st_sum.to_string(index=False))
    print(f"\nTotal runtime: {(time.time() - t0) / 60.0:.2f} min", flush=True)


if __name__ == "__main__":
    main()
