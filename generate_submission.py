"""Train the winning v3 Model kit on full training data (2015-2023 + 2025)
with Météo-France SIM2 reanalysis + 94-Department Météo-France BASE/HOR
Calibrated-Physics Pre-Training + gentle c=0.25 climate balancing, and generate
the verified Kaggle `submission.csv` + full 53-station `predictions_all_53stations_v3.csv`.

Strictly adheres to all Hackathon rules:
- Calls `team_model/model.py::Model` directly (`fit(data/train, external_dir)` -> `predict(data/test, external_dir)`).
- Zero leakage: `fit()` never sees `data/test`, any of the 14 test stations (or any MF station within 25 km),
  2024/2026 years, or any `DHUMEC` column. `predict()` never reads Météo-France BASE/HOR.
- Verifies exact schema, ordering, row count (9,898), finite values in [0, 24],
  and per-station/per-year sanity checks against `data/sample_submission.csv`.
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
OUT_ALL = os.path.join(ROOT, "artifacts", "predictions_all_53stations_v3.csv")
OUT_SUB = os.path.join(ROOT, "submission.csv")


def main():
    os.makedirs(os.path.dirname(OUT_ALL), exist_ok=True)
    ext_arg = EXT_DIR if os.path.isdir(EXT_DIR) else None
    print("=" * 100)
    print("TRAINING WINNING v3 MODEL KIT (c=0.25 + SIM2 + 94-DEPT METEO-FRANCE CALIBRATED PRE-TRAINING)")
    print(f"External data dir: {ext_arg}")
    print("=" * 100, flush=True)

    model = Model(
        use_physics_and_sequence=True,
        use_sim2_reanalysis=True,
        use_meteofrance_pretrain=True,
    )

    t0 = time.time()
    model.fit(DATA_TRAIN, external_dir=ext_arg)
    t1 = time.time()
    print(
        f"\n[FIT] Completed full v3 training in {t1 - t0:.1f} s ({(t1 - t0) / 60.0:.2f} min) "
        f"| has_sim2={model.has_sim2_} | mf_stations_used={model.mf_stations_used_} "
        f"| daily_feats={len(model.daily_feat_cols_)} | seq_models={len(model.seq_models_)} "
        f"| transfer_models={len(model.transfer_models_)}",
        flush=True,
    )

    pred_raw = model.predict(DATA_TEST, external_dir=ext_arg)
    t2 = time.time()
    print(f"[PREDICT] Completed prediction on all 53 test-folder stations in {t2 - t1:.1f} s", flush=True)

    # Validate using the exact official organisers' `code_kit/run.py::check()`
    pred_checked = kit_run.check(pred_raw, DATA_TEST)
    pred_checked.to_csv(OUT_ALL, index=False)
    print(f"[CHECK] Official code_kit/run.py check() PASSED ({len(pred_checked)} rows saved to {OUT_ALL})")

    # Build exact Kaggle submission.csv matching sample_submission.csv (9,898 rows, 14 unseen stations)
    sub_tmpl = pd.read_csv(SAMPLE_SUB)
    pred_checked["id"] = pred_checked["station_id"].astype(str) + "_" + pred_checked["date"].astype(str)
    sub = sub_tmpl[["id"]].merge(pred_checked[["id", "dh"]], on="id", how="left")

    # Strict verification assertions
    assert len(sub) == len(sub_tmpl), f"Row mismatch: {len(sub)} vs {len(sub_tmpl)}"
    assert list(sub.columns) == ["id", "dh"], f"Column mismatch: {list(sub.columns)}"
    assert (sub["id"].values == sub_tmpl["id"].values).all(), "ID ordering mismatch!"
    assert sub["dh"].notna().all(), f"Found {sub['dh'].isna().sum()} NaN predictions!"
    assert np.isfinite(sub["dh"].values).all(), "Non-finite predictions detected!"
    assert (sub["dh"] >= 0.0).all() and (sub["dh"] <= 24.0).all(), "Predictions out of [0, 24] bounds!"

    sub["dh"] = sub["dh"].round(4)
    sub.to_csv(OUT_SUB, index=False)
    print(f"\n[SUCCESS] Verified Kaggle v3 submission written to: {OUT_SUB}")
    print(f"          Rows: {len(sub)} | Nulls: {sub['dh'].isna().sum()} | Min: {sub['dh'].min():.4f} | Max: {sub['dh'].max():.4f}")

    # Detailed sanity distribution report
    sub["station_id"] = sub["id"].str.split("_").str[0]
    sub["date"] = sub["id"].str.split("_").str[1]
    sub["year"] = sub["date"].str[:4]
    sub["month"] = sub["date"].str[5:7].astype(int)
    st_meta = pd.read_csv(os.path.join(DATA_TEST, "stations.csv"), dtype={"station_id": str})
    sub = sub.merge(st_meta[["station_id", "name", "altitude"]], on="station_id", how="left")

    print("\n=== SUBMISSION SUMMARY BY YEAR (14 UNSEEN TEST STATIONS) ===")
    print(
        sub.groupby("year")["dh"]
        .agg(["count", "mean", "median", "std", lambda s: (s == 0).mean(), lambda s: (s >= 23.9).mean()])
        .rename(columns={"<lambda_0>": "frac_0", "<lambda_1>": "frac_24"})
        .round(3)
        .to_string()
    )

    print("\n=== SUBMISSION SUMMARY BY UNSEEN TEST STATION (2024 & 2026) ===")
    st_sum = sub.groupby(["station_id", "name", "altitude"]).agg(
        n=("dh", "count"),
        mean_dh=("dh", "mean"),
        med_dh=("dh", "median"),
        frac_0=("dh", lambda s: (s == 0).mean()),
        mean_2024=("dh", lambda s: s[sub.loc[s.index, "year"] == "2024"].mean()),
        mean_2026=("dh", lambda s: s[sub.loc[s.index, "year"] == "2026"].mean()),
    ).round(2)
    print(st_sum.to_string())

    print("\n=== SUBMISSION SEASONALITY (MEAN DH BY MONTH) ===")
    print(sub.groupby("month")["dh"].mean().round(2).to_frame("mean_dh").T.to_string())
    print(f"\nTotal end-to-end runtime (fit + predict + verify): {(time.time() - t0) / 60.0:.2f} min", flush=True)


if __name__ == "__main__":
    main()
