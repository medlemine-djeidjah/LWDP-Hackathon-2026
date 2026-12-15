"""INRAE-Calibrated 14-Parameter 3-Quantile Physical Canopy Water-Balance ODE (with i5 grass cooling).

Fitted STRICTLY on training fold rows inside fit() (zero test data, zero station memorization).
Uses ONLY 8 physical hourly drivers:
  [rr, dpd_grass, dpd_air, ws, u_cal, pm_dry, le_pm, t]
Produces 3 calibrated physical quantile wetness trajectories (tau = 0.50, 0.70, 0.30) at hourly
resolution (N, 24, 3) plus compact daily physical summary features for GBDTs, DL & Hurdle calibration.
"""
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import nn_models as NN

ODE_DRIVER_COLS: List[str] = [
    "rr", "dpd_grass", "dpd_air", "ws", "u_cal", "pm_dry", "le_pm", "t",
]


def extract_i5_ode_drivers(seq_x: np.ndarray, seq_channels: List[str]) -> np.ndarray:
    """Extract (N, T, 8) physical ODE drivers from sequence tensor by channel name (T=48 or 72)."""
    ch_map = {c: i for i, c in enumerate(seq_channels)}
    u_key = "u_cal" if "u_cal" in ch_map else "u"
    le_key = "le_pm" if "le_pm" in ch_map else "pm_dry"
    cols = ["rr", "dpd_grass", "dpd_air", "ws", u_key, "pm_dry", le_key, "t"]
    t_len = seq_x.shape[1]
    out = np.zeros((seq_x.shape[0], t_len, 8), dtype=np.float32)
    defaults = [0.0, 2.0, 2.0, 1.5, 75.0, 0.1, 0.0, 10.0]
    for j, (cname, dval) in enumerate(zip(cols, defaults)):
        idx = ch_map.get(cname)
        if idx is not None:
            out[:, :, j] = np.nan_to_num(seq_x[:, :, idx], nan=dval)
        else:
            out[:, :, j] = dval
    out[:, :, 0] = np.clip(out[:, :, 0], 0.0, 3.0)
    out[:, :, 3] = np.clip(out[:, :, 3], 0.0, 30.0)
    out[:, :, 4] = np.clip(out[:, :, 4], 1.0, 100.0)
    return out


class CalibratedI5CanopyODE(nn.Module):
    """Pure 14-parameter 1D Physical Canopy Water-Balance ODE using measured grass i5 & signed LE."""

    def __init__(self, n_regimes: int = 3):
        super().__init__()
        self.n_regimes = n_regimes
        self.k_rain = nn.Parameter(torch.full((n_regimes,), 0.60))
        self.theta_dpdg = nn.Parameter(torch.tensor([0.8, 1.5, 0.2][:n_regimes], dtype=torch.float32))
        self.k_dew_dpdg = nn.Parameter(torch.full((n_regimes,), 0.16))
        self.theta_dpda = nn.Parameter(torch.tensor([1.0, 1.8, 0.4][:n_regimes], dtype=torch.float32))
        self.k_dew_dpda = nn.Parameter(torch.full((n_regimes,), 0.08))
        self.theta_u = nn.Parameter(torch.tensor([90.0, 85.0, 94.0][:n_regimes], dtype=torch.float32))
        self.k_dew_u = nn.Parameter(torch.full((n_regimes,), 0.08))
        self.k_wind_dew = nn.Parameter(torch.full((n_regimes,), 0.22))
        self.k_pm = nn.Parameter(torch.full((n_regimes,), 0.45))
        self.k_le = nn.Parameter(torch.full((n_regimes,), 0.80))
        self.k_dpd_ev = nn.Parameter(torch.full((n_regimes,), 0.04))
        self.theta_ev = nn.Parameter(torch.full((n_regimes,), 1.4))
        self.frost_c = nn.Parameter(torch.full((n_regimes,), 0.04))
        self.w_scale = nn.Parameter(torch.full((n_regimes,), 8.5))
        self.w_bias = nn.Parameter(torch.full((n_regimes,), -1.2))

    def forward(self, x: torch.Tensor, return_all_steps: bool = False) -> torch.Tensor:
        # x: (B, 48, 8) -> [rr, dpd_grass, dpd_air, ws, u_cal, pm_dry, le_pm, t]
        rr = x[:, :, 0:1]
        dpdg = x[:, :, 1:2]
        dpda = x[:, :, 2:3]
        ws = x[:, :, 3:4]
        rh = x[:, :, 4:5]
        pm = torch.relu(x[:, :, 5:6])
        le = x[:, :, 6:7]  # signed: negative = radiative condensation, positive = evap
        t = x[:, :, 7:8]

        kr = F.softplus(self.k_rain)
        kdg = F.softplus(self.k_dew_dpdg)
        kda = F.softplus(self.k_dew_dpda)
        kdu = F.softplus(self.k_dew_u)
        kwd = F.softplus(self.k_wind_dew)
        kpm = F.softplus(self.k_pm)
        kle = F.softplus(self.k_le)
        kdev = F.softplus(self.k_dpd_ev)
        wsc = F.softplus(self.w_scale)

        wind_eff = torch.exp(-kwd * torch.relu(ws - 0.4))
        dew = (
            torch.relu(self.theta_dpdg - dpdg) * kdg * wind_eff
            + torch.relu(self.theta_dpda - dpda) * kda * wind_eff
            + torch.relu((rh - self.theta_u) / 10.0) * kdu
        )
        frost_adj = self.frost_c * torch.sigmoid(-(t - 1.0))
        evap = pm * kpm + le * kle + torch.relu(dpda - self.theta_ev) * kdev
        delta = kr * rr + dew + frost_adj - evap

        W = torch.zeros(x.size(0), self.n_regimes, device=x.device, dtype=x.dtype)
        outs = []
        for s in range(x.size(1)):
            W = torch.clamp(W + delta[:, s, :], 0.0, 1.0)
            if return_all_steps or (24 <= s < 48):
                outs.append(torch.sigmoid(wsc * W + self.w_bias))
        return torch.stack(outs, dim=1)  # (B, 24, 3) or (B, T, 3)


def fit_inrae_i5_ode(
    seq_tr_48: np.ndarray,
    seq_channels: List[str],
    y_h_tr: np.ndarray,
    w_tr: np.ndarray,
    epochs: int = 40,
    batch_size: int = 2048,
    lr: float = 0.05,
    seed: int = 42,
    device: Optional[str] = None,
) -> CalibratedI5CanopyODE:
    """Fit 14-param 3-quantile physical canopy ODE strictly on training rows."""
    NN.set_seed(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    valid = np.isfinite(y_h_tr).all(axis=1) & (w_tr > 0)
    drv = extract_i5_ode_drivers(seq_tr_48[valid], seq_channels)
    yh = np.clip(y_h_tr[valid], 0.0, 1.0).astype(np.float32)
    ww = w_tr[valid].astype(np.float32)

    tx = torch.from_numpy(drv).to(dev)
    ty = torch.from_numpy(yh).to(dev)
    tw = torch.from_numpy(ww).to(dev)
    taus = torch.tensor([0.50, 0.70, 0.30], device=dev)

    ode = CalibratedI5CanopyODE(3).to(dev)
    opt = torch.optim.Adam(ode.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    n = len(tx)
    bs = min(batch_size, max(64, n // 8))
    for _ in range(epochs):
        ode.train()
        perm = torch.randperm(n, device=dev)
        for st in range(0, n, bs):
            idx = perm[st : st + bs]
            ph = ode(tx[idx])
            by = ty[idx].unsqueeze(-1)
            bw = tw[idx].unsqueeze(-1)
            bw_norm = bw / (bw.sum() + 1e-6)

            err_d = by.sum(dim=1) - ph.sum(dim=1)
            pin_d = torch.maximum(taus * err_d, (taus - 1.0) * err_d)
            l_day = (bw_norm * pin_d).sum(dim=0).mean()

            err_h = by - ph
            pin_h = torch.maximum(taus * err_h, (taus - 1.0) * err_h).mean(dim=1)
            l_hr = 6.0 * (bw_norm * pin_h).sum(dim=0).mean()

            loss = l_day + 0.5 * l_hr
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()

    del tx, ty, tw
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    ode.eval()
    return ode.cpu()


def predict_inrae_i5_ode(
    ode: CalibratedI5CanopyODE,
    seq_x: np.ndarray,
    seq_channels: List[str],
    batch_size: int = 4096,
    device: Optional[str] = None,
    return_seq_trajectories: bool = False,
) -> Dict[str, np.ndarray]:
    """Run fitted 14-param i5 ODE and return compact daily summary features + hourly trajectories."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    drv = extract_i5_ode_drivers(seq_x, seq_channels)
    ode = ode.to(dev)
    ode.eval()
    outs = []
    with torch.no_grad():
        for st in range(0, len(drv), batch_size):
            bx = torch.from_numpy(drv[st : st + batch_size]).to(dev, non_blocking=True)
            outs.append(ode(bx, return_all_steps=return_seq_trajectories).cpu().numpy().astype(np.float32))
    ode.cpu()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    hp_all = np.concatenate(outs, axis=0)  # (N, T, 3) if return_seq_trajectories else (N, 24, 3)
    hp = hp_all[:, 24:48, :] if return_seq_trajectories else hp_all[:, :24, :]
    q50 = hp[:, :, 0]
    q70 = hp[:, :, 1]
    q30 = hp[:, :, 2]

    # Calibrated ODE morning dry-out hour & evening onset hour + EOD carryover
    hrs = np.arange(1, 25, dtype=np.float32)[None, :]
    dry_m = (hrs >= 5) & (hrs <= 17) & (q50 < 0.35)
    burn_hr = np.where(dry_m, hrs, 25.0).min(axis=1)
    burn_hr = np.where(burn_hr > 24.0, 18.0, burn_hr).astype(np.float32)

    on_m = (hrs >= 15) & (q50 >= 0.45)
    on_hr = np.where(on_m, hrs, 25.0).min(axis=1).astype(np.float32)

    res = {
        "cal_ode_q50_sum": q50.sum(axis=1).astype(np.float32),
        "cal_ode_q70_sum": q70.sum(axis=1).astype(np.float32),
        "cal_ode_q30_sum": q30.sum(axis=1).astype(np.float32),
        "cal_ode_iqr": (q70.sum(axis=1) - q30.sum(axis=1)).astype(np.float32),
        "cal_ode_q50_night": q50[:, 0:6].sum(axis=1).astype(np.float32),
        "cal_ode_q50_morn": q50[:, 6:12].sum(axis=1).astype(np.float32),
        "cal_ode_q50_aft": q50[:, 12:18].sum(axis=1).astype(np.float32),
        "cal_ode_q50_eve": q50[:, 18:24].sum(axis=1).astype(np.float32),
        "cal_ode_q50_max": q50.max(axis=1).astype(np.float32),
        "cal_ode_q50_min": q50.min(axis=1).astype(np.float32),
        "cal_ode_q50_gt05": (q50 >= 0.5).sum(axis=1).astype(np.float32),
        "cal_ode_burnoff_hr": burn_hr,
        "cal_ode_onset_hr": on_hr,
        "cal_ode_eod": q50[:, 22:24].mean(axis=1).astype(np.float32),
        "hourly_q50": q50.astype(np.float32),
        "hourly_q70": q70.astype(np.float32),
        "hourly_q30": q30.astype(np.float32),
    }
    if return_seq_trajectories:
        res["seq_ode"] = hp_all.astype(np.float32)  # (N, T, 3) -> [q50, q70, q30]
    return res
