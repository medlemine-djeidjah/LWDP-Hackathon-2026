"""Station and year holdouts for the standalone simple_svr kit, with ablations."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from simple_svr.model import Model, load, weather, regressor, sample_indices
from team_model.features import MAINLAND_CLIMATE_MAP, SPATIAL_FOLD_MAP


def run():
    d, x = load("data/train", training=True)
    d["fold"] = d.station_id.map(SPATIAL_FOLD_MAP)
    d["climate"] = d.station_id.map(MAINLAND_CLIMATE_MAP)
    if d.fold.isna().any() or d.climate.isna().any():
        raise ValueError("Missing station metadata")

    def fit_fold(fold):
        seed = 6100 + fold
        tr = d.dh.between(0, 24) & (d.year < 2023) & (d.fold != fold)
        va = d.dh.notna() & d.year.isin([2023, 2025]) & (d.fold == fold)
        out = d[va].copy()
        xt = np.ascontiguousarray(x[:, :, tr])
        y = d.dh.to_numpy()[tr]
        xv = np.ascontiguousarray(x[:, :, va])
        j = sample_indices(len(y), 10000, seed + 100)
        z = weather(xt[:, :, j])
        direct = regressor(z.shape[1]).fit(z, y[j])
        out["svr"] = np.clip(direct.predict(weather(xv)), 0, 24)
        print(fold, "direct", abs(out.svr - out.dh).mean(), flush=True)
        for evolution, name in [(True, "evolved"), (False, "fixed")]:
            model = Model(use_evolution=evolution).fit_arrays(xt, y, seed)
            out[name + "_svr"] = model.predict_arrays(xv)
            model.use_svr = False
            out[name] = model.predict_arrays(xv)
            print(fold, name, abs(out[name + "_svr"] - out.dh).mean(), flush=True)
        plain = Model(use_sensitivity=False).fit_arrays(xt, y, seed)
        out["no_sensitivity"] = plain.predict_arrays(xv)
        return out

    with ThreadPoolExecutor(3) as pool:
        out = pd.concat(pool.map(fit_fold, range(5)), ignore_index=True)
    out = out.sort_values(["year", "station_id", "date_j"])
    rows = {}
    for model in ["fixed", "evolved", "svr", "fixed_svr", "no_sensitivity", "evolved_svr"]:
        err = abs(out[model] - out.dh)
        if not out[model].between(0, 24).all():
            raise ValueError(model)
        rows[model] = {
            "pooled": err.mean(),
            "balanced": err.groupby([out.year, out.climate]).mean().mean(),
            **err.groupby(out.year).mean().to_dict(),
        }
    print(pd.DataFrame(rows).T.round(6))
    Path("artifacts").mkdir(exist_ok=True)
    out.to_csv("artifacts/simple_svr_oof.csv", index=False)


if __name__ == "__main__":
    run()
