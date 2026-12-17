"""Estimate hours of wetness with a water film and an RBF support vector regressor."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

# Threshold in degrees C, grass fraction, wind penalty, radiation penalty,
# frost penalty, rain response, wetting rate, drying rate, film threshold.
BOUNDS = [(0.3, 3.5), (0, 1), (0, 1), (0, 0.1), (0, 3), (0.2, 4), (0.1, 2), (0.05, 1), (0, 0.6)]
START = [1.5, 0.5, 0.2, 0.025, 1, 2, 0.5, 0.2, 0.15]


def station_inputs(root, sid, training):
    days = pd.read_csv(
        root / "daily" / f"{sid}.csv", usecols=["date_j", "dh"] if training else ["date_j"]
    )
    days["year"] = days.date_j.str[:4].astype(int)
    if training:
        days = days[days.year >= 2019]
    days = days.sort_values("date_j")
    days["station_id"] = sid
    cols = ["date_j", "heure", "t", "u", "i5", "vt", "rg", "rr"]
    hr = pd.read_csv(root / "hourly" / f"{sid}.csv", usecols=cols)
    grid = pd.MultiIndex.from_product([days.date_j, range(1, 25)], names=cols[:2])
    hr = hr.set_index(cols[:2]).reindex(grid)
    temp = hr.t.clip(-35, 50).fillna(12)
    gamma = np.log(hr.u.clip(1, 100).fillna(75) / 100) + 17.625 * temp / (243.04 + temp)
    dpd = temp - 243.04 * gamma / (17.625 - gamma)
    drivers = (
        np.stack(
            [
                dpd,
                (temp - hr.i5).fillna(0).clip(-10, 10),
                hr.vt.fillna(4).clip(0, 40) / 3.6,
                hr.rg.fillna(0).clip(0, 450),
                ((1 - temp) / 3).clip(0, 1),
                np.sqrt(hr.rr.fillna(0).clip(0, 4)),
                temp,
            ]
        )
        .astype("float32")
        .reshape(7, -1, 24)
    )
    # Eight hours of warm-up only across consecutive days of the same year.
    contig = pd.to_datetime(days.date_j).diff().dt.days.eq(1) & days.year.eq(days.year.shift())
    before = np.roll(drivers[:, :, -8:], 1, axis=1)
    before[:, ~contig.to_numpy(), :] = 0
    before[0, ~contig.to_numpy(), :] = 50
    return days, np.concatenate([before, drivers], axis=2).transpose(0, 2, 1)


def film_hours(params, drivers):
    """drivers has shape (7 weather signals, 8 warm-up + 24 target hours, days)."""
    threshold, grass, wind, sun, frost, rain, gain, loss, cutoff = params
    dpd, cooling, ws, rg, freeze, rr = drivers[:6]
    potential = threshold - dpd + grass * cooling - wind * ws - sun * rg - frost * freeze
    # Positive potential deposits dew. Rain can wet the surface during net drying.
    flux = gain * np.maximum(potential, 0) + loss * np.minimum(potential, 0) + rain * rr
    film = np.zeros(flux.shape[1], dtype=flux.dtype)
    hours = np.zeros_like(film)
    for i, change in enumerate(flux):
        film = np.clip(film + change, 0, 1)
        if i >= 8:
            hours += np.clip((film - cutoff) * 3, 0, 1)
    return hours


def load(folder, training):
    root = Path(folder)
    ids = sorted(p.stem for p in (root / "daily").glob("*.csv"))
    if training:
        # Keep mainland stations for this mainland prediction task.
        ids = [sid for sid in ids if not sid.startswith("97")]
    days, x = zip(*(station_inputs(root, sid, training) for sid in ids))
    return pd.concat(days, ignore_index=True), np.ascontiguousarray(np.concatenate(x, axis=2))


def evolve(x, y, seed):
    def objective(params):
        return np.abs(film_hours(params, x) - y).mean()

    return differential_evolution(
        objective, BOUNDS, x0=START, seed=seed, maxiter=40, popsize=6, tol=1e-5, polish=False
    ).x


def weather(x):
    """Eight weather summaries. Exclude the warm-up from today's measurements."""
    dpd, cooling, wind, sun, _, rain, temp = x[:, 8:]
    night = sun < 3

    def night_mean(values):
        return (values * night).sum(0) / np.maximum(night.sum(0), 1)

    return np.column_stack(
        [
            night_mean(temp),
            night_mean(wind),
            night_mean(cooling),
            night.sum(0),
            (dpd < 1.5).sum(0),
            (rain > 0).sum(0),
            np.log1p((rain**2).sum(0)),
            (x[5, :8] > 0).sum(0),
        ]
    )


def features(x, params, use_sensitivity=True):
    hours = film_hours(params, x)
    if not use_sensitivity:
        return hours, np.column_stack([weather(x), hours])
    # Sensitivity of the predicted duration to a half-degree change in dew onset.
    shift = np.zeros(len(params))
    shift[0] = 0.5
    return hours, np.column_stack(
        [weather(x), hours, film_hours(params - shift, x), film_hours(params + shift, x)]
    )


def regressor(n_features):
    return make_pipeline(
        StandardScaler(), SVR(kernel="rbf", C=5, gamma=0.25 / n_features, epsilon=0.0, cache_size=192)
    )


def sample_indices(n, limit, seed):
    return np.random.default_rng(seed).choice(n, min(n, limit), replace=False)


class Model:
    def __init__(self, use_evolution=True, use_svr=True, use_sensitivity=True):
        self.use_evolution = use_evolution
        self.use_svr = use_svr
        self.use_sensitivity = use_sensitivity

    def fit(self, train_dir, external_dir=None):
        d, x = load(train_dir, training=True)
        valid = d.dh.between(0, 24)
        if not valid.any():
            raise ValueError("Training requires labeled mainland days from 2019 onward")
        return self.fit_arrays(x[:, :, valid], d.dh.to_numpy()[valid])

    def fit_arrays(self, x, y, seed=6100):
        self.params_ = np.array(START)
        if self.use_evolution:
            i = sample_indices(len(y), 6000, seed)
            self.params_ = evolve(np.ascontiguousarray(x[:, :, i]), y[i], seed)
        if self.use_svr:
            # Bound exact kernel training cost with a reproducible uniform sample.
            j = sample_indices(len(y), 10000, seed + 100)
            h, z = features(x[:, :, j], self.params_, self.use_sensitivity)
            self.svr_ = regressor(z.shape[1]).fit(z, y[j] - h)
        return self

    def predict_arrays(self, x):
        if not self.use_svr:
            return film_hours(self.params_, x)
        h, z = features(x, self.params_, self.use_sensitivity)
        return np.clip(h + self.svr_.predict(z), 0, 24)

    def predict(self, test_dir, external_dir=None):
        d, x = load(test_dir, training=False)
        out = d[["station_id", "date_j"]].rename(columns={"date_j": "date"})
        out["dh"] = self.predict_arrays(x)
        return out
