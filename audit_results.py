"""Read-only checks for the archived LWDP runs. Run from the project root without -O."""
import gzip
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from data.code_kit.run import check
from team_model.features import MAINLAND_CLIMATE_MAP, SPATIAL_FOLD_MAP

A = Path("artifacts")
KEY = ["station_id", "date_j"]
META = KEY + ["year", "climate", "fold", "dh"]
YEARS = [2023, 2025]


def files():
    with ZipFile("hackathon-2-ia-2026.zip") as z:
        names = {p for p in z.namelist() if not p.endswith("/")}
        assert names == {str(p.relative_to("data")) for p in Path("data").rglob("*")
                         if p.is_file() and "__pycache__" not in p.parts}
        for name in names:
            assert (Path("data") / name).read_bytes() == z.read(name), name
        print("Matched archive files", len(names))
    mf = list(Path("external_data/meteofrance_hor").glob("*.csv.gz"))
    count = 0
    for p in mf:
        with gzip.open(p, "rt") as source:
            count += "DHUMEC" in source.readline().strip().split(";")
    print("DHUMEC header only", count, "of", len(mf))
    sample = pd.read_csv("data/sample_submission.csv")
    ids = set(sample.id.str.split("_").str[0])
    assert len(ids) == 14 and len(sample) == 9898 and sample.id.is_unique
    assert ids.isdisjoint(pd.read_csv("data/train/stations.csv", dtype=str).station_id)
    for v, suffix in enumerate(["", "_v2", "_v3"], 1):
        p = pd.read_csv(A / f"predictions_all_53stations{suffix}.csv", dtype={"station_id": str})
        full = check(p, "data/test")
        assert len(full) == len(p)
        full.index = full.station_id + "_" + full.date
        path, = A.glob(f"submission_v{v}_*.csv")
        s = pd.read_csv(path)
        assert s.columns.tolist() == ["id", "dh"] and s.id.equals(sample.id)
        np.testing.assert_array_equal(s.dh, full.loc[s.id, "dh"].round(4))
        print(path.name, "matched", len(s), "of", len(full))
        if v == 3:
            print("submission.csv matches v3 byte for byte", path.read_bytes() == Path("submission.csv").read_bytes())


def metrics(d, error):
    e = pd.Series(np.asarray(error), index=d.index)
    assert np.isfinite(e).all()
    return e.mean(), e.groupby([d.year, d.climate]).mean().mean()


def blend(frame, columns, weights, normalize_like_model=True):
    # Reconstruct the two historical conventions for ties at exactly 50% weight.
    x = frame[columns].to_numpy(dtype=float)
    w = np.array(weights, dtype=float)
    w /= w.sum()
    order = np.argsort(x, axis=1)
    cum = (w / (w.sum() + (1e-12 if normalize_like_model else 0)))[order].cumsum(axis=1)
    j = order[np.arange(len(x)), (cum >= .5).argmax(axis=1)]
    p = (x @ w + x[np.arange(len(x)), j]) / 2
    return np.where(p < .85, 0, np.where(p > 23.3, 24, p))


def saved():
    raw = pd.concat([pd.read_csv(p, dtype={"station_id": str}, usecols=KEY+["dh","rr","u9","tm"])
                     for p in sorted(Path("data/train/daily").glob("*.csv"))], ignore_index=True)
    raw["year"] = raw.date_j.str[:4].astype(int)
    assert not raw.year.isin([2024, 2026]).any()
    raw["climate"] = raw.station_id.map(MAINLAND_CLIMATE_MAP)
    raw["fold"] = raw.station_id.map(SPATIAL_FOLD_MAP)
    raw = raw[raw.year.isin(YEARS) & raw.climate.notna() & raw.dh.notna()].sort_values(["year", *KEY]).reset_index(drop=True)
    assert not raw.duplicated(KEY).any()
    def read(prefix):
        frame = pd.concat([pd.read_csv(A/f"oof_{prefix}{y}.csv", dtype={"station_id": str})
                           for y in YEARS], ignore_index=True)
        pd.testing.assert_frame_equal(frame[META], raw[META], check_dtype=False, check_exact=True)
        assert np.isfinite(frame.drop(columns=META)).all().all()
        return frame

    first, second, third = map(read, ["", "v2_", "v3_"])
    pd.testing.assert_frame_equal(second, third[second.columns], check_exact=True)
    print("All OOF keys, folds and targets match", raw.groupby("year").size().to_dict())
    for frame, tag in [(first, ""), (second, "_v2")]:
        table = pd.read_csv(A/f"benchmark{tag}_results.csv").set_index("model")
        for model, row in table.iterrows():
            assert frame[model].between(0, 24).all()
            e = (frame[model]-raw.dh).abs()
            for year in YEARS:
                mask = raw.year == year
                a, c = metrics(raw[mask], e[mask])
                for name, value in [("allMAE", a), ("climMAE", c)]:
                    assert abs(value - row[f"{name}_{year}"]) <= .000051, (model, year, value)
            assert abs(metrics(raw, e)[1] - row.avg_climMAE) < .00011
        print("Verified benchmark rows", len(table))

    cols = ["v2_"+s for s in ("ConvBiGRU_48h_Clean", "ConvBiGRU_48h_PureSIM2",
            "TCN_Attn_72h_PureSIM2", "TCN_Attn_48h_PureSIM2", "LGBM_ET_SIM2",
            "LGBM_Full_SIM2", "CatBoost_SIM2", "Hourly_XGB_SIM2", "Hourly_LGBM_SIM2")]
    v1 = [first.columns[5+i] for i in [5,6,7,10,11,12,13]]
    raw["v1"] = blend(first, v1, [.10,.20,.04,.05,.06,.26,.29], False)
    raw["v1_script_tie"] = blend(first, v1, [.10,.20,.04,.05,.06,.26,.29])
    raw["v2"] = blend(second, cols, [.24,.16,.15,.11,.10,.10,.04,.06,.04], False)
    mf = "v3_MF94_ConvBiGRU_48h_Clean"
    weights = [.20,.14,.14,.08,.10,.09,.04,.05,.04,.12]
    raw["v3_default_proxy"] = blend(third, cols+[mf], weights)
    mix = third.copy()
    for col in cols[:6]:
        # These arrays have no keys. Positional alignment is an unverified assumption.
        mix[col] = np.concatenate([np.load(A/f"c025_cache/c025_{col[3:]}_{y}.npy") for y in YEARS])
    raw["v3_mixed_cache"] = blend(mix, cols+[mf], weights, False)
    raw["v3_mixed_script_tie"] = blend(mix, cols+[mf], weights)
    predictions = [first[v1], second[cols], mix[cols[:6]], third[[mf]]]
    extra = A/"audit_hourly_oof.csv"
    if extra.exists():
        cnn = pd.read_csv(extra, dtype={"station_id": str})
        assert len(cnn) == len(raw)
        raw = raw.merge(cnn, on=META, how="left", validate="one_to_one")
        raw["half_cnn_v2"] = (raw.daily_l1+raw.v2)/2
        raw["half_cnn_v1"] = (raw.daily_l1+raw.v1)/2
    memory = A/"audit_memory_oof.csv"
    if memory.exists():
        mem = pd.read_csv(memory, dtype={"station_id": str})
        assert len(mem) == len(raw)
        raw = raw.merge(mem, on=META, how="left", validate="one_to_one")
        raw["half_memory_v2"] = (raw.memory_daily+raw.v2)/2
    for k in raw.columns[raw.columns.get_loc("v1"):]:
        e = (raw[k]-raw.dh).abs()
        print(k, "pooled / balanced", np.round(metrics(raw,e),6),
              "by year", [np.round(metrics(g,e.loc[g.index]),6) for _,g in raw.groupby("year")])
    mat = pd.concat(predictions, axis=1).to_numpy()
    dist = np.maximum(0, np.maximum(mat.min(1)-raw.dh, raw.dh-mat.max(1)))
    print("Oracle convex hull, 23 component columns, no snapping", metrics(raw, dist))
    all_models = np.column_stack([first.iloc[:,6:19], second.iloc[:,6:12],
                                  second.iloc[:,18:47:7], third.iloc[:,-3:], mix[cols[:6]]])
    assert all_models.shape == (len(raw), 33)
    lo, hi = all_models.min(1), all_models.max(1)
    dist = np.maximum(0, np.maximum(lo-raw.dh, raw.dh-hi))
    print("Oracle convex hull, all 33 base columns, no snapping", metrics(raw, dist))
    e = raw.v2-raw.dh
    print("u9 baseline", raw.u9.count(), (raw.u9-raw.dh).abs().mean())
    print("Errors above 6 hours", (e.abs() > 6).mean())
    print("Perfect endpoint correction", e.abs().where(raw.dh.between(0,24,inclusive="neither"),0).mean())
    # Sample one station per climate, keeping paired errors from both years together.
    diff = e.abs() - (raw.v1-raw.dh).abs()
    paired = diff.groupby([raw.climate, raw.station_id]).mean()
    rng = np.random.default_rng(42)
    draws = np.mean([rng.choice(v.to_numpy(), size=20000) for _,v in paired.groupby(level=0)], axis=0)
    print("Illustrative 7-site v2-v1 differences", np.quantile(draws, [.025,.5,.975]))
    g = raw.assign(error=e, ae=e.abs()).groupby(["station_id","year"])
    print("Oracle station-year bias correction",metrics(raw,(raw.v2-g.error.transform("median")).clip(0,24).sub(raw.dh).abs()))
    tab = g.agg(n=("dh","size"), mean=("dh","mean"), bias=("error","mean"), mae=("ae","mean"))
    print(tab.sort_values("mae").iloc[[0,1,2,-5,-4,-3,-2,-1]].round(3))
    print("v2 by year and climate",e.abs().groupby([raw.climate, raw.year]).mean().unstack().round(4))
    print("v2 within 1h", (e.abs() <= 1).mean(), "errors > 6h share of total", e.abs()[e.abs()>6].sum()/e.abs().sum())
    high_rain_zero = (raw.rr>5) & raw.dh.eq(0)
    print("Rain above 5 mm and dh=0", high_rain_zero.sum(),
          "error share", e.abs()[high_rain_zero].sum()/e.abs().sum())
    if extra.exists():
        delta = (raw.half_cnn_v2-raw.dh).abs()-e.abs()
        print("Half CNN vs v2, station wins", (delta.groupby(raw.station_id).mean()<0).sum())
        print("Half CNN vs v2, fold deltas", delta.groupby([raw.fold,raw.year]).mean().unstack())
    for name, mask in [("rain",raw.rr>0), ("no rain",raw.rr==0), ("dry label",raw.dh==0),
                       ("interior",raw.dh.between(0,24,inclusive="neither")), ("24h label",raw.dh==24)]:
        print(name, mask.sum(), "MAE", round(e[mask].abs().mean(),4),
              "error share", round(e[mask].abs().sum()/e.abs().sum(),4))
    return raw


if __name__ == "__main__":
    files()
    saved()
