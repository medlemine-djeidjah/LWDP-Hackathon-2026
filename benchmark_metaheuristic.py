"""Measure the scope for reweighting and differential evolution on archived predictions.

Run benchmark_meta_physics.py first. Only the calibration step is cross-fitted here.
Historical OOF models were not retrained inside the calibration splits.
"""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, minimize
from threadpoolctl import threadpool_limits

from audit_results import KEY, META, YEARS, blend, metrics
from data.code_kit.run import check
from team_model.features import MAINLAND_CLIMATE_MAP, SPATIAL_FOLD_MAP

A = Path("artifacts")
SEEDS = (42, 142, 242)
# Match the full v4 model's weights. The cache has one raw humidity stream per net.
V4 = {
    "LGBM_ET": 0.08,
    "LGBM_ET_SIM2": 0.07,
    "LGBM": 0.09,
    "CatBoost": 0.04,
    "XGB_L1": 0.06,
    "Hourly_XGB": 0.04,
    "Hourly_LGBM": 0.04,
    "ConvBiGRU_48h_NoTAP": 0.11,
    "ConvBiGRU_48h_TAP": 0.11,
    "SEConvBiLSTM_48h_TAP": 0.10,
    "TCN_Attn_48h_TAP": 0.11,
    "TCN_Attn_72h_TAP": 0.08,
    "TCN_Attn_72h_TAP_SIM2": 0.07,
}
V2 = [
    "v2_" + k
    for k in (
        "ConvBiGRU_48h_Clean",
        "ConvBiGRU_48h_PureSIM2",
        "TCN_Attn_72h_PureSIM2",
        "TCN_Attn_48h_PureSIM2",
        "LGBM_ET_SIM2",
        "LGBM_Full_SIM2",
        "CatBoost_SIM2",
        "Hourly_XGB_SIM2",
        "Hourly_LGBM_SIM2",
    )
]


def v4_proxy(d):
    # v4 files are positional. Rebuild benchmark_v4's sorted station/date order
    # and check against the archived pure ensemble before using any predictions.
    pred, p0, p24 = {}, {}, {}
    for key in [*V4, "Hourly_CatBoost", "Hurdle_LGBM", "Hurdle_CatBoost"]:
        with np.load(A / "v4_cache" / f"v4_{key}.npz") as cache:
            for name, dest in [("p", pred), ("p0_", p0), ("p24_", p24)]:
                if name + "2023" in cache:
                    parts = [cache[name + str(y)] for y in YEARS]
                    for y, part in zip(YEARS, parts):
                        if part.shape != ((d.year == y).sum(),) or not np.isfinite(part).all():
                            raise ValueError(f"Bad cache for {key} {y}")
                    dest[key] = np.concatenate(parts)

    def ensemble(spec, lgb_share):
        x = np.column_stack([pred[k] for k in spec])
        w = np.array(list(spec.values()))
        w /= w.sum()
        order = x.argsort(axis=1)
        idx = ((w / (w.sum() + 1e-12))[order].cumsum(axis=1) >= 0.5).argmax(axis=1)
        rows = np.arange(len(d))
        out = 0.5 * (x @ w + x[rows, order[rows, idx]])
        for head, endpoint in [(p0, 0), (p24, 24)]:
            tree = lgb_share * head["Hurdle_LGBM"] + (1 - lgb_share) * head["Hurdle_CatBoost"]
            neural = np.mean([head[k] for k in spec if "_TAP" in k], axis=0)
            out[0.55 * tree + 0.45 * neural >= 0.5] = endpoint
        return out

    summary = json.loads((A / "benchmark_v4_summary.json").read_text())
    pure = dict(
        zip(
            [k.removeprefix("v4_") for k in summary["pure_keys"]],
            [0.13, 0.08, 0.06, 0.05, 0.04, 0.04, 0.04, 0.10, 0.10, 0.10, 0.13, 0.13],
            strict=True,
        )
    )
    ref = ensemble(pure, 0.50)
    for year in YEARS:
        mask = d.year == year
        expected = [summary[f"v4_pure_hurdle_{year}_{m}"] for m in ["all", "clim"]]
        np.testing.assert_allclose(
            metrics(d[mask], abs(ref[mask] - d.dh[mask])), expected, rtol=0, atol=1e-6
        )
    return ensemble(V4, 0.45), np.column_stack(list(pred.values()))


def load():
    raw = pd.concat(
        [
            pd.read_csv(p, dtype={"station_id": str}, usecols=KEY + ["dh", "rr"])
            for p in sorted(Path("data/train/daily").glob("*.csv"))
        ]
    )
    raw["year"] = raw.date_j.str[:4].astype(int)
    raw["climate"] = raw.station_id.map(MAINLAND_CLIMATE_MAP)
    raw["fold"] = raw.station_id.map(SPATIAL_FOLD_MAP)
    d = raw[raw.year.isin(YEARS) & raw.climate.notna() & raw.dh.notna()].copy()
    d = d.sort_values(["year", *KEY]).reset_index(drop=True)
    if d.duplicated(KEY).any():
        raise ValueError("Duplicate station-day")

    def read(prefix):
        oof = pd.concat(
            [pd.read_csv(A / f"oof_{prefix}{y}.csv", dtype={"station_id": str}) for y in YEARS],
            ignore_index=True,
        )
        pd.testing.assert_frame_equal(oof[META], d[META], check_dtype=False, check_exact=True)
        return oof

    first, second = read(""), read("v2_")
    v1 = [
        "05_LGBM_FullPhys",
        "06_LGBM_ExtraTrees",
        "07_CatBoost_FullPhys",
        "10_Hourly_LGBM_Sum",
        "11_Hourly_XGB_GPU_Sum",
        "12_PyTorch_ConvBiGRU",
        "13_PyTorch_TCN_Attn",
    ]
    d["v1"] = blend(first, v1, [0.10, 0.20, 0.04, 0.05, 0.06, 0.26, 0.29], False)
    d["v2"] = blend(second, V2, [0.24, 0.16, 0.15, 0.11, 0.10, 0.10, 0.04, 0.06, 0.04], False)
    d["v4"], fourth = v4_proxy(d)
    physics = pd.read_csv(A / "meta_physics_oof.csv", dtype={"station_id": str})
    keys = KEY + ["dh", "year", "fold"]
    pd.testing.assert_frame_equal(physics[keys], d[keys], check_dtype=False, check_exact=True)
    d[["initial", "evolved"]] = physics[["initial", "evolved"]]
    # Daily predictions only. Exclude v3 (pretraining split issue) and fitted stacks.
    base = [k for k in first if k[:2].isdigit() and 1 <= int(k[:2]) <= 13]
    matrix = np.column_stack(
        [
            first[base],
            second[V2 + ["v2_XGB_GPU_SIM2", "v2_PhysUNet_48h_PureSIM2"]],
            fourth,
            d[["initial", "evolved", "v1", "v2", "v4"]],
        ]
    )
    if not np.isfinite(matrix).all() or matrix.min() < 0 or matrix.max() > 24:
        raise ValueError("Invalid prediction")
    return d, matrix


def blend_bounds(x, y, weights):
    """Bound the minimum MAE of one global convex combination, even with label access.

    For any vector s with abs(s_i) <= weights_i, weighted MAE dominates
    s @ (Xw - y), which is at least min_j s @ (X[:, j] - y) on the simplex.
    A smooth absolute loss yields a near-optimal witness. Solver convergence is
    unnecessary for validity since the bounds use feasible points on both sides.
    """
    residual = x - y[:, None]
    w = np.full(x.shape[1], 1 / x.shape[1])
    for eps in [0.05, 0.001, 0.00001]:

        def objective(v):
            r = residual @ v
            norm = np.sqrt(r * r + eps**2)
            return weights @ norm, residual.T @ (weights * (r / norm))

        result = minimize(
            objective,
            w,
            method="SLSQP",
            jac=True,
            bounds=[(0, 1)] * len(w),
            constraints={"type": "eq", "fun": lambda v: v.sum() - 1, "jac": lambda v: np.ones_like(v)},
            options={"ftol": 1e-12, "maxiter": 300},
        )
        w = np.maximum(result.x, 0)
        w /= w.sum()
    r = residual @ w
    witness = weights * (r / np.sqrt(r * r + eps**2))
    return float((witness @ residual).min()), float(weights @ np.abs(r))


def inputs(d):
    return np.ascontiguousarray(d[["v1", "v2", "v4", "rr"]].fillna({"rr": 0}).to_numpy().T)


def calibrate(params, data):
    v1, v2, v4, rain = data
    # Allocate the non-v4 part between v1 and v2. Both fractions are in [0,1].
    share, mix = params[:2]
    pooled = v4 + share * (mix * v1 + (1 - mix) * v2 - v4)
    if len(params) == 2:
        return pooled
    wet_share, wet_mix, low, high, dry_cut, wet_cut = params[2:]
    rainy = v4 + wet_share * (wet_mix * v1 + (1 - wet_mix) * v2 - v4)
    p = np.where(rain > 0, rainy, pooled)
    # Continuous adjustment near the tails and discontinuous endpoint decisions.
    p += low * np.maximum(1 - p / 6, 0) + high * np.maximum((p - 12) / 12, 0)
    return np.where(p <= dry_cut, 0, np.where(p >= 24 - wet_cut, 24, p))


def optimize(d, weather, seed):
    data = inputs(d)
    y = d.dh.to_numpy()
    weights = 1 / d.groupby(["year", "climate"]).dh.transform("size").to_numpy()
    weights /= weights.sum()
    bounds = [(0, 1)] * 2
    if weather:
        bounds += [(0, 1)] * 2 + [(-1, 0), (0, 2), (0, 1.5), (0, 1.5)]

    def objective(params):
        return weights @ np.abs(calibrate(params, data) - y)

    return differential_evolution(
        objective,
        bounds,
        seed=seed,
        maxiter=32,
        popsize=6,
        x0=np.zeros(len(bounds)),
        polish=False,
        tol=1e-6,
    ).x


def cross_fit(d, weather, seed):
    pred = np.full(len(d), np.nan)
    for year in YEARS:
        for fold in range(5):
            train = d[(d.year != year) & (d.fold != fold)]
            valid = (d.year == year) & (d.fold == fold)
            if set(train.station_id).intersection(d.station_id[valid]):
                raise ValueError("Station overlap")
            params = optimize(train, weather, seed + year + fold)
            pred[valid] = calibrate(params, inputs(d[valid]))
    if not np.isfinite(pred).all() or pred.min() < 0 or pred.max() > 24:
        raise ValueError("Invalid cross-fitted predictions")
    return pred


def panel_sensitivity(d):
    """Enumerate one development station per climate, keeping both years together."""
    err = d[["v4", "de_weights"]].sub(d.dh, axis=0).abs()
    sums = err.assign(n=1).groupby([d.climate, d.station_id]).sum()
    groups = [g.to_numpy() for _, g in sums.groupby(level=0)]
    totals = np.array(list(product(*groups))).sum(axis=1)
    delta = (totals[:, 1] - totals[:, 0]) / totals[:, 2]
    return {
        "count": len(delta),
        "fraction_improved": float((delta < 0).mean()),
        "delta_quantiles_025_50_975": np.quantile(delta, [0.025, 0.5, 0.975]).tolist(),
    }


def candidate_weights(d):
    # Refit on all training OOF rows only after cross-fitting for evaluation.
    fits = [optimize(d, False, seed) for seed in SEEDS]
    return np.mean([[a * b, a * (1 - b), 1 - a] for a, b in fits], axis=0)


def write_candidate(weights):
    """Apply frozen weights to the three archived predictions, aligned by station/day."""
    keys = ["station_id", "date"]
    frames = []
    for suffix in ["", "_v2", "_v4"]:
        raw = pd.read_csv(A / f"predictions_all_53stations{suffix}.csv", dtype={"station_id": str})
        frames.append(check(raw, "data/test").set_index(keys).dh)
    aligned = pd.concat(frames, axis=1)
    # Even three exact 24s can yield 24.000000000000004 in floating point.
    dh = np.clip(aligned.to_numpy() @ weights, 0, 24)
    full = pd.Series(dh, index=aligned.index, name="dh").reset_index()
    full = check(full, "data/test")
    full.index = full.station_id + "_" + full.date
    sample = pd.read_csv("data/sample_submission.csv", usecols=["id"])
    sample["dh"] = full.loc[sample.id, "dh"].to_numpy().round(4)
    if not sample.id.is_unique or not sample.dh.between(0, 24).all():
        raise ValueError("Invalid submission")
    path = A / "submission_meta_de.csv"
    sample.to_csv(path, index=False)
    print(f"Checked {len(full)} rows, wrote {len(sample)} to {path}")


def main(candidate=False):
    d, x = load()
    print(f"{len(d)} days, {d.station_id.nunique()} stations, {x.shape[1]} prediction columns")
    balance = 1 / d.groupby(["year", "climate"]).dh.transform("size").to_numpy()
    results = {}
    for kind, w in [("pooled", np.ones(len(d))), ("balanced", balance)]:
        bounds = blend_bounds(x, d.dh.to_numpy(), w / w.sum())
        print(kind, "fixed convex MAE bounds", bounds, flush=True)
        results[kind + "_bounds"] = bounds

    # Deliberately optimistic diagnostic. Even a different set of weights chosen
    # with the labels for each station, year and rain status has limited scope.
    oracle = np.zeros(2)
    for _, group in d.groupby(["station_id", "year", d.rr.gt(0)]):
        bounds = blend_bounds(x[group.index], group.dh.to_numpy(), np.full(len(group), 1 / len(group)))
        oracle += np.array(bounds) * len(group) / len(d)
    results["station_year_rain_oracle_bounds"] = oracle.tolist()
    print("Station/year/rain oracle bounds", oracle)

    d["equal"] = d[["v1", "v2", "v4"]].mean(axis=1)
    d["plus_physics"] = 0.9 * d.v4 + 0.1 * d.evolved
    models = ["initial", "evolved", "v1", "v2", "v4", "equal", "plus_physics"]
    for name, weather in [("de_weights", False), ("de_weather", True)]:
        runs = [cross_fit(d, weather, seed) for seed in SEEDS]
        results[name + "_seeds"] = [metrics(d, abs(p - d.dh)) for p in runs]
        d[name] = np.mean(runs, axis=0)
        models.append(name)

    rows = {}
    for name in models:
        err = abs(d[name] - d.dh)
        delta = err - abs(d.v4 - d.dh)
        pooled, balanced = metrics(d, err)
        rows[name] = {
            "pooled": pooled,
            "balanced": balanced,
            **{str(y): err[d.year == y].mean() for y in YEARS},
            "wins_vs_v4": int((delta.groupby(d.station_id).mean() < 0).sum()),
        }
    print(pd.DataFrame(rows).T.round(6).to_string())
    results["metrics"] = rows
    results["panels"] = panel_sensitivity(d)
    weights = candidate_weights(d)
    results["candidate_weights"] = dict(zip(["v1", "v2", "v4"], weights, strict=True))
    print(results["panels"], results["candidate_weights"])
    d[META + models].to_csv(A / "meta_oof.csv", index=False)
    (A / "meta_results.json").write_text(json.dumps(results, indent=2) + "\n")
    if candidate:
        write_candidate(weights)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidate", action="store_true", help="Also write artifacts/submission_meta_de.csv"
    )
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        main(args.candidate)
