"""Independent, training-only temporal CNN check. Run from the project root."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from team_model.features import MAINLAND_CLIMATE_MAP, SPATIAL_FOLD_MAP

ROOT = Path("data/train")


def station(sid):
    d = pd.read_csv(ROOT / "daily" / f"{sid}.csv", usecols=["date_j", "dh"])
    h = pd.read_csv(ROOT / "hourly" / f"{sid}.csv")
    d = d[d.date_j >= "2019"].sort_values("date_j").reset_index(drop=True)
    d["station_id"] = sid
    d["year"] = d.date_j.str[:4].astype(int)
    d["climate"] = MAINLAND_CLIMATE_MAP[sid]
    d["fold"] = SPATIAL_FOLD_MAP[sid]
    assert set(d.year) <= {2019, 2020, 2021, 2022, 2023, 2025}
    grid = pd.MultiIndex.from_product([d.date_j, range(1, 25)], names=["date_j", "heure"])
    h = h.set_index(["date_j", "heure"]).reindex(grid)
    # Fixed transformations only. No station statistics or validation imputation.
    t = h.t.clip(-35, 50)
    rh = h.u.clip(1, 100)
    cold = (h.i5 - t).clip(-12, 12)
    g = np.log(rh / 100) + 17.625 * t / (243.04 + t)
    dpd = t - 243.04 * g / (17.625 - g)
    hours = grid.get_level_values(1).to_numpy() * np.pi / 12
    x = np.stack([
        (t-12)/10, (rh-87)/15, cold/3, dpd.clip(0, 10)/3, (dpd+cold).clip(-6, 10)/3,
        h.u8.clip(0, 1), h.u9.clip(0, 1), np.log1p(h.rr.clip(0, 30)*10),
        np.log1p(h.vt.clip(0, 120))/2, h.vx.clip(0, 35)/7,
        np.sqrt(h.rg.clip(0, 450))/10, np.sqrt(h.par_h.clip(0, 450))/10,
        np.sin(hours), np.cos(hours), h.i5.isna(), h.u.isna()
    ], axis=1).astype("float32").reshape(-1, 24, 16)
    x = np.nan_to_num(x, nan=0.)
    # Include 12 h before and 4 h after, always within the same year.
    contig = pd.to_datetime(d.date_j).diff().dt.days.eq(1) & d.year.eq(d.year.shift())
    before = np.where(contig.to_numpy()[:, None, None], np.roll(x, 1, 0)[:, -12:], x[:, :1])
    after = np.where(contig.shift(-1, fill_value=False).to_numpy()[:, None, None],
                     np.roll(x, -1, 0)[:, :4], x[:, -1:])
    y = h.h.where(h.h.between(0, 1)).to_numpy("float32").reshape(-1, 24)
    return d, np.concatenate([before, x, after], axis=1), y


class WetNet(nn.Module):
    """Two outputs for each hour, trained on hourly fractions and daily MAE separately."""
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv1d(16, 32, 1)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.BatchNorm1d(32), nn.SiLU(), nn.Dropout1d(.1),
                          nn.Conv1d(32, 32, 3, dilation=k, padding=k))
            for k in (1, 2, 4, 8)
        ])
        self.head = nn.Conv1d(32, 2, 1)

    def forward(self, x):
        z = self.stem(x)
        for block in self.blocks:
            z = z + block(z)
        out = self.head(z[:, :, 12:36])
        return out[:, 0], out[:, 1].sigmoid().sum(1)


class Persistence(nn.Module):
    def __init__(self):
        super().__init__()
        # Each of eight latent surfaces has a wetting tendency and a memory coefficient.
        self.weather = nn.Sequential(nn.Linear(24, 32), nn.SiLU(), nn.Linear(32, 16))
        self.output = nn.Linear(8, 2)

    def forward(self, x):
        cur = x[:, :36, :12]
        prev = torch.cat((cur[:, :1], cur[:, :-1]), dim=1)
        tendency, memory = self.weather(torch.cat([cur, prev], -1)).sigmoid().chunk(2, dim=-1)
        state = tendency[:, 0]
        steps = []
        for t in range(1, 36):
            state = torch.lerp(tendency[:, t], state, memory[:, t])
            if t >= 12:
                steps.append(state)
        logits = self.output(torch.stack(steps, dim=1))
        return logits[:, :, 0], logits[:, :, 1].sigmoid().sum(1)


def run(memory=False):
    if memory:
        architecture, epochs, batch_size, lr = Persistence, 8, 1024, .025
        hourly_name, daily_name, tag = "memory_hourly", "memory_daily", "memory"
    else:
        architecture, epochs, batch_size, lr = WetNet, 10, 512, .005
        hourly_name, daily_name, tag = "sum_hourly", "daily_l1", "hourly"
    torch.set_num_threads(4)
    data, features, hours = zip(*(station(s) for s in sorted(MAINLAND_CLIMATE_MAP)))
    d = pd.concat(data, ignore_index=True)
    x = torch.from_numpy(np.concatenate(features))
    if not memory:
        x = x.transpose(1, 2).contiguous()
    h = torch.from_numpy(np.concatenate(hours))
    y = torch.tensor(d.dh.values, dtype=torch.float32)
    result = []
    for year in (2025, 2023):
        for fold in range(5):
            torch.manual_seed(2400 + fold)
            train = d.dh.notna() & d.fold.ne(fold) & d.year.ne(year)
            valid = d.dh.notna() & d.fold.eq(fold) & d.year.eq(year)
            assert not set(d.station_id[train]) & set(d.station_id[valid])
            tr = torch.from_numpy(np.flatnonzero(train))
            va = torch.from_numpy(np.flatnonzero(valid))
            model = architecture()
            opt = torch.optim.AdamW(model.parameters(), lr=lr)
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
            for _ in range(epochs):
                for i in tr[torch.randperm(len(tr))].split(batch_size):
                    logits, daily = model(x[i])
                    aux = F.binary_cross_entropy_with_logits(logits, h[i].nan_to_num(), reduction="none")
                    loss = (daily-y[i]).abs().mean() + 4*(aux*h[i].isfinite()).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                schedule.step()
            model.eval()
            with torch.no_grad():
                logits, daily = model(x[va])
            f = d[valid].copy()
            f[hourly_name] = logits.sigmoid().sum(1).numpy()
            f[daily_name] = daily.numpy()
            result.append(f)
            print(year, fold, len(f), (f[daily_name]-f.dh).abs().mean(), flush=True)
    out = pd.concat(result, ignore_index=True)
    for name in [hourly_name, daily_name]:
        e = (out[name]-out.dh).abs()
        assert np.isfinite(e).all()
        print(name, "pooled", e.mean(), "balanced", e.groupby([out.year,out.climate]).mean().mean())
    Path("artifacts").mkdir(exist_ok=True)
    out.to_csv(f"artifacts/audit_{tag}_oof.csv", index=False)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memory", action="store_true", help="Run the MEDHI-inspired model instead of the CNN")
    run(parser.parse_args().memory)
