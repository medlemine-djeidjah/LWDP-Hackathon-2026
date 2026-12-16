"""Measure recovery of the film feature with a patch applied to a temporary copy."""
import importlib.util
import shutil
import subprocess
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd


def check():
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp, "team_model/features.py")
        path.parent.mkdir()
        shutil.copyfile("team_model/features.py", path)
        subprocess.run(["git", "apply", str(Path("pm_film_recovery.patch").resolve())],
                       cwd=temp, check=True)
        spec = importlib.util.spec_from_file_location("patched", path)
        patched = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(patched)
        stats = []
        for st in pd.read_csv("data/train/stations.csv", dtype=str).itertuples():
            if st.station_id not in patched.MAINLAND_CLIMATE_MAP:
                continue
            h = pd.read_csv(f"data/train/hourly/{st.station_id}.csv")
            f = patched.clean_and_enrich_station_hourly(h, float(st.altitude), float(st.latitude))
            # Original loop never recovered a NaN before a gap reset.
            time = f.date_dt + pd.to_timedelta(f.heure, unit="h")
            seg = (time.diff() > pd.Timedelta(hours=2)).cumsum()
            missing = ~np.isfinite(f.le_pm)
            affected = missing.groupby(seg).cummax() & ~missing
            assert np.array_equal(f.pm_film.isna(), missing)
            assert f.pm_film[~missing].between(0, 1).all()
            stats.append(pd.DataFrame(dict(sid=st.station_id, year=f.date_dt.dt.year,
                                           affected=affected, missing=missing)))
        df = pd.concat(stats, ignore_index=True)
        print(df.groupby("year").agg({"affected":"sum","missing":"sum","sid":"size"}))
        print("Recovered", df.affected.sum(), "of", len(df), "station-hours on",
              df.loc[df.affected, "sid"].nunique(), "stations")


if __name__ == "__main__":
    check()
