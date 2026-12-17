"""Fit the standalone hourly film using 2019–22 data outside each station fold."""

from pathlib import Path

import numpy as np
import pandas as pd

from simple_svr.model import Model, START, film_hours, load
from team_model.features import SPATIAL_FOLD_MAP


def main():
    d, x = load("data/train", training=True)
    d["fold"] = d.station_id.map(SPATIAL_FOLD_MAP)
    results = []
    for fold in range(5):
        train = d.dh.between(0, 24) & d.fold.ne(fold) & d.year.lt(2023)
        valid = d.dh.notna() & d.fold.eq(fold) & d.year.isin([2023, 2025])
        model = Model(use_svr=False).fit_arrays(x[:, :, train], d.dh.to_numpy()[train], 6100 + fold)
        out = d[valid].copy()
        test = np.ascontiguousarray(x[:, :, valid])
        out["initial"] = film_hours(START, test)
        out["evolved"] = model.predict_arrays(test)
        print(fold, model.params_.round(3), (out.evolved - out.dh).abs().mean(), flush=True)
        results.append(out)
    oof = pd.concat(results, ignore_index=True).sort_values(["year", "station_id", "date_j"])
    for model in ["initial", "evolved"]:
        error = (oof[model] - oof.dh).abs()
        print(model, error.mean(), error.groupby(oof.year).mean().to_dict())
    Path("artifacts").mkdir(exist_ok=True)
    oof.to_csv("artifacts/meta_physics_oof.csv", index=False)


if __name__ == "__main__":
    main()
