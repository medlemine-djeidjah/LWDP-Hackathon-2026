"""Clean, unified V7 sequence neural architectures for INRAE Leaf Wetness Duration Prediction.

Supports three distinct, compact 48h ([day t-1, day t]) hourly-to-daily architectures:
  - `conv_bigru`:     Multi-scale 1D-CNN (k=3,5,7) + 2-layer BiGRU + FiLM static gating + TAP head.
  - `se_conv_bilstm`: Squeeze-and-Excitation 1D-CNN + 2-layer BiLSTM + FiLM static gating + TAP head.
  - `tcn_attn`:       Multi-scale 1D-CNN + 5-block Dilated TCN (d=1..16) + 4-head Self-Attention + FiLM + TAP head.

Key V7 architectural contribution (`dual_era=True`):
  Multi-task hardware-generation transfer across the 2018 INRAE sensor switchover (old resistive grid
  2015-2017 vs modern dielectric PHYTOS-31 2019+). A single shared meteorological encoder feeds two
  sensor-specific output heads (`mod` for PHYTOS-31, `old` for resistive, soft 0.5/0.5 mix during the
  2018 staggered rollout). At inference time, strictly the modern PHYTOS-31 head is evaluated.

Hardware compatibility:
  Automatically selects native BF16 on Ampere/Ada+ GPUs (RTX 4070/A100), FP16 + GradScaler on Turing
  GPUs (Tesla T4, SM 7.5), and FP32 on CPU.
"""
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as TF


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class MultiScaleConvStem(nn.Module):
    """Parallel k=3, 5, 7 1D convolutions + 1x1 residual projection with LayerNorm."""

    def __init__(self, in_ch: int, hidden: int, dropout: float = 0.175):
        super().__init__()
        cp = hidden // 3
        cr = hidden - 2 * cp
        self.c3 = nn.Conv1d(in_ch, cp, kernel_size=3, padding=1)
        self.c5 = nn.Conv1d(in_ch, cp, kernel_size=5, padding=2)
        self.c7 = nn.Conv1d(in_ch, cr, kernel_size=7, padding=3)
        self.proj = nn.Conv1d(in_ch, hidden, kernel_size=1)
        self.norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xt = x.transpose(1, 2)
        h = TF.gelu(torch.cat([self.c3(xt), self.c5(xt), self.c7(xt)], dim=1)) + self.proj(xt)
        return self.drop(self.norm(h.transpose(1, 2)))


class SEConvStem(nn.Module):
    """Multi-scale 1D-CNN stem augmented with channel-wise Squeeze-and-Excitation gating."""

    def __init__(self, in_ch: int, hidden: int, dropout: float = 0.175):
        super().__init__()
        self.ms = MultiScaleConvStem(in_ch, hidden, dropout=dropout)
        mid = max(16, hidden // 4)
        self.se = nn.Sequential(
            nn.Linear(hidden, mid),
            nn.GELU(),
            nn.Linear(mid, hidden),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ms(x)
        return h * self.se(h.mean(dim=1)).unsqueeze(1)


class DilatedResBlock(nn.Module):
    """Residual dilated 1D convolution block with LayerNorm and GELU."""

    def __init__(self, hidden: int, dilation: int, dropout: float = 0.25):
        super().__init__()
        self.c1 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=dilation, dilation=dilation)
        self.c2 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=dilation, dilation=dilation)
        self.n1 = nn.LayerNorm(hidden)
        self.n2 = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(TF.gelu(self.n1(self.c1(x.transpose(1, 2)).transpose(1, 2))))
        h = self.drop(self.n2(self.c2(h.transpose(1, 2)).transpose(1, 2)))
        return TF.gelu(x + h)


class TAPHead(nn.Module):
    """Temporal Attention Pooling Daily-L1 Residual + Boundary Logit Head.

    Starts strictly from the physical integral `sum(h_prob)` (zero-initialized residual output)
    and adds a bounded correction in [-4, +4] h to shift from conditional hourly mean to
    conditional daily L1 median, alongside calibrated P(dh==0) and P(dh>=23.8) logits.
    """

    def __init__(self, day_dim: int, static_dim: int, hidden: int = 128, dropout: float = 0.25):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(day_dim + 1, hidden // 2),
            nn.Tanh(),
            nn.Linear(hidden // 2, 2),
        )
        self.mlp = nn.Sequential(
            nn.Linear(2 * day_dim + static_dim + 4, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.GELU(),
        )
        self.res_out = nn.Linear(hidden // 2, 1)
        nn.init.zeros_(self.res_out.weight)
        nn.init.zeros_(self.res_out.bias)
        self.b0 = nn.Linear(hidden // 2, 1)
        self.b24 = nn.Linear(hidden // 2, 1)
        nn.init.constant_(self.b0.bias, -1.5)
        nn.init.constant_(self.b24.bias, -3.0)

    def forward(
        self, day_h: torch.Tensor, st: torch.Tensor, h_prob: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dh_base = h_prob.sum(dim=-1)
        aw = torch.softmax(self.attn(torch.cat([day_h, h_prob.unsqueeze(-1)], dim=-1)), dim=1)
        p1 = (day_h * aw[:, :, 0:1]).sum(dim=1)
        p2 = (day_h * aw[:, :, 1:2]).sum(dim=1)
        stats = torch.stack(
            [
                dh_base / 24.0,
                (h_prob > 0.5).float().mean(dim=-1),
                h_prob.max(dim=-1).values,
                h_prob.min(dim=-1).values,
            ],
            dim=-1,
        )
        feat = self.mlp(torch.cat([p1, p2, st, stats], dim=-1))
        delta = 4.0 * torch.tanh(self.res_out(feat).squeeze(-1))
        dh_pred = torch.clamp(dh_base + delta, 0.0, 24.0)
        return dh_pred, self.b0(feat).squeeze(-1), self.b24(feat).squeeze(-1)


class V7SeqNet(nn.Module):
    """Unified 48h sequence encoder with FiLM static conditioning, TAP head, and optional DualEra heads."""

    def __init__(
        self,
        arch: str,
        seq_dim: int,
        static_dim: int,
        day_offset: int = 24,
        hidden: int = 128,
        dropout: float = 0.25,
        dual_era: bool = True,
        n_layers: int = 2,
    ):
        super().__init__()
        self.arch = arch
        self.day_offset = day_offset
        self.dual_era = dual_era

        if arch == "conv_bigru":
            self.stem = MultiScaleConvStem(seq_dim, hidden, dropout=dropout * 0.7)
            self.enc = nn.GRU(
                hidden, hidden, num_layers=n_layers, batch_first=True,
                bidirectional=True, dropout=dropout if n_layers > 1 else 0.0,
            )
            day_dim = 2 * hidden
        elif arch == "se_conv_bilstm":
            self.stem = SEConvStem(seq_dim, hidden, dropout=dropout * 0.7)
            self.enc = nn.LSTM(
                hidden, hidden, num_layers=n_layers, batch_first=True,
                bidirectional=True, dropout=dropout if n_layers > 1 else 0.0,
            )
            day_dim = 2 * hidden
        elif arch == "tcn_attn":
            self.stem = MultiScaleConvStem(seq_dim, hidden, dropout=dropout * 0.7)
            self.enc = nn.Sequential(*[DilatedResBlock(hidden, d, dropout=dropout) for d in (1, 2, 4, 8, 16)])
            self.attn = nn.MultiheadAttention(hidden, num_heads=4, dropout=dropout * 0.5, batch_first=True)
            self.anorm = nn.LayerNorm(hidden)
            day_dim = hidden
        else:
            raise ValueError(f"Unsupported arch={arch!r}")

        self.st_net = nn.Sequential(
            nn.Linear(static_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(),
        )
        self.film = nn.Linear(hidden, 2 * day_dim)
        self.h_head_mod = nn.Sequential(
            nn.Linear(day_dim + hidden, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden, 1),
        )
        self.tap_mod = TAPHead(day_dim, hidden, hidden=hidden, dropout=dropout)
        if dual_era:
            self.h_head_old = nn.Sequential(
                nn.Linear(day_dim + hidden, hidden), nn.LayerNorm(hidden), nn.GELU(),
                nn.Dropout(dropout), nn.Linear(hidden, 1),
            )
            self.tap_old = TAPHead(day_dim, hidden, hidden=hidden, dropout=dropout)
        self.last_boundary_logits: Optional[Tuple[torch.Tensor, torch.Tensor]] = None

    def forward(
        self,
        sx: torch.Tensor,
        st: torch.Tensor,
        era_is_mod: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.stem(sx)
        if self.arch in ("conv_bigru", "se_conv_bilstm"):
            enc_out, _ = self.enc(h)
        else:
            enc_out = self.enc(h)
            ao, _ = self.attn(enc_out, enc_out, enc_out, need_weights=False)
            enc_out = self.anorm(enc_out + ao)

        day_h = enc_out[:, self.day_offset : self.day_offset + 24, :]
        st_e = self.st_net(st)
        gamma, beta = self.film(st_e).chunk(2, dim=-1)
        day_h = day_h * (1.0 + 0.25 * torch.tanh(gamma).unsqueeze(1)) + 0.25 * beta.unsqueeze(1)
        fused = torch.cat([day_h, st_e.unsqueeze(1).expand(-1, 24, -1)], dim=-1)

        hm = torch.sigmoid(self.h_head_mod(fused)).squeeze(-1)
        dm, l0m, l24m = self.tap_mod(day_h, st_e, hm)

        if self.dual_era and era_is_mod is not None:
            ho = torch.sigmoid(self.h_head_old(fused)).squeeze(-1)
            do, l0o, l24o = self.tap_old(day_h, st_e, ho)
            m = era_is_mod.float()
            dh = m * dm + (1.0 - m) * do
            hp = m.unsqueeze(-1) * hm + (1.0 - m.unsqueeze(-1)) * ho
            self.last_boundary_logits = (m * l0m + (1.0 - m) * l0o, m * l24m + (1.0 - m) * l24o)
            return dh, hp

        self.last_boundary_logits = (l0m, l24m)
        return dm, hm


class SequenceStandardizer:
    """Strictly training-fit z-score standardizer (clipped to [-10, 10]) with NaN mean-imputation."""

    def __init__(self) -> None:
        self.sm_: Optional[np.ndarray] = None
        self.ss_: Optional[np.ndarray] = None
        self.tm_: Optional[np.ndarray] = None
        self.ts_: Optional[np.ndarray] = None

    def fit(self, seq_x: np.ndarray, st_x: np.ndarray) -> "SequenceStandardizer":
        sx = np.nan_to_num(seq_x.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        flat = sx.reshape(-1, sx.shape[-1])
        step = max(1, len(flat) // 250_000)
        ss = flat[::step]
        self.sm_ = ss.mean(axis=0).astype(np.float32)
        self.ss_ = np.maximum(ss.std(axis=0), 1e-4).astype(np.float32)

        st = st_x.astype(np.float32)
        tm = np.nanmean(st, axis=0).astype(np.float32)
        tm = np.where(np.isfinite(tm), tm, 0.0).astype(np.float32)
        st_f = np.where(np.isfinite(st), st, tm)
        self.tm_ = tm
        self.ts_ = np.maximum(st_f.std(axis=0), 1e-4).astype(np.float32)
        return self

    def transform(self, seq_x: np.ndarray, st_x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        sx = np.nan_to_num(seq_x.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        sx = np.clip((sx - self.sm_) / self.ss_, -10.0, 10.0).astype(np.float32)
        st = st_x.astype(np.float32)
        st_f = np.where(np.isfinite(st), st, self.tm_)
        st = np.clip((st_f - self.tm_) / self.ts_, -10.0, 10.0).astype(np.float32)
        return sx, st


def train_sequence_model(
    arch: str,
    seq_tr: np.ndarray,
    st_tr: np.ndarray,
    y_dh_tr: np.ndarray,
    y_h_tr: Optional[np.ndarray],
    w_tr: np.ndarray,
    era_is_mod_tr: Optional[np.ndarray] = None,
    dual_era: bool = True,
    day_offset: int = 24,
    epochs: int = 11,
    batch_size: int = 384,
    lr: float = 1.5e-3,
    weight_decay: float = 4.5e-3,
    hidden: int = 128,
    dropout: float = 0.25,
    hourly_loss_weight: float = 0.35,
    boundary_loss_weight: float = 0.12,
    noise_std: float = 0.02,
    swa_tail: int = 4,
    seed: int = 2026,
    device: Optional[str] = None,
) -> Tuple[V7SeqNet, SequenceStandardizer]:
    """Train a V7SeqNet with joint Daily-L1 + Hourly-BCE + Boundary-BCE loss and tail-SWA."""
    set_seed(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_bf16 = dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] >= 8 and torch.cuda.is_bf16_supported()
    use_fp16 = dev.type == "cuda" and (not use_bf16)
    amp_enabled = use_bf16 or use_fp16
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    grad_scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    scaler = SequenceStandardizer().fit(seq_tr, st_tr)
    sx_n, st_n = scaler.transform(seq_tr, st_tr)

    if y_h_tr is None:
        yh_arr = np.zeros((len(y_dh_tr), 24), dtype=np.float32)
        yh_mask = np.zeros((len(y_dh_tr), 24), dtype=np.float32)
    else:
        yh_mask = np.isfinite(y_h_tr).astype(np.float32)
        yh_arr = np.nan_to_num(np.clip(y_h_tr, 0.0, 1.0), nan=0.0).astype(np.float32)

    n_tr = len(sx_n)
    bs = min(batch_size, max(16, n_tr // 8))

    t_sx = torch.from_numpy(sx_n).to(amp_dtype if amp_enabled else torch.float32)
    t_st = torch.from_numpy(st_n)
    t_dh = torch.from_numpy(y_dh_tr.astype(np.float32))
    t_h = torch.from_numpy(yh_arr)
    t_hm = torch.from_numpy(yh_mask)
    t_w = torch.from_numpy(w_tr.astype(np.float32))
    t_era = (
        torch.from_numpy(era_is_mod_tr.astype(np.float32))
        if (dual_era and era_is_mod_tr is not None)
        else None
    )

    gpu_resident = False
    if dev.type == "cuda" and (t_sx.nbytes + t_st.nbytes) < 2_400_000_000:
        try:
            t_sx, t_st, t_dh, t_h, t_hm, t_w = (
                t_sx.to(dev), t_st.to(dev), t_dh.to(dev), t_h.to(dev), t_hm.to(dev), t_w.to(dev)
            )
            if t_era is not None:
                t_era = t_era.to(dev)
            gpu_resident = True
        except RuntimeError:
            t_sx, t_st, t_dh, t_h, t_hm, t_w = (
                t_sx.cpu(), t_st.cpu(), t_dh.cpu(), t_h.cpu(), t_hm.cpu(), t_w.cpu()
            )
            if t_era is not None:
                t_era = t_era.cpu()
            torch.cuda.empty_cache()

    model = V7SeqNet(
        arch=arch,
        seq_dim=sx_n.shape[-1],
        static_dim=st_n.shape[-1],
        day_offset=day_offset,
        hidden=hidden,
        dropout=dropout,
        dual_era=dual_era,
    ).to(dev)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.03)
    tail_states = []

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, device=dev if gpu_resident else torch.device("cpu"))
        for start in range(0, n_tr, bs):
            idx = perm[start : start + bs]
            if gpu_resident:
                bx, bst, bdh, bh, bhm, bw = t_sx[idx], t_st[idx], t_dh[idx], t_h[idx], t_hm[idx], t_w[idx]
                bera = t_era[idx] if t_era is not None else None
            else:
                bx = t_sx[idx].to(dev, non_blocking=True)
                bst = t_st[idx].to(dev, non_blocking=True)
                bdh = t_dh[idx].to(dev, non_blocking=True)
                bh = t_h[idx].to(dev, non_blocking=True)
                bhm = t_hm[idx].to(dev, non_blocking=True)
                bw = t_w[idx].to(dev, non_blocking=True)
                bera = t_era[idx].to(dev, non_blocking=True) if t_era is not None else None

            if noise_std > 0.0 and ep < int(epochs * 0.85):
                bx = bx + torch.randn_like(bx) * noise_std

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                dh_pred, h_pred = model(bx, bst, era_is_mod=bera)
            dh_pred = dh_pred.float()
            h_pred = h_pred.float()

            w_sum = bw.sum() + 1e-6
            loss = (bw * torch.abs(dh_pred - bdh)).sum() / w_sum

            if hourly_loss_weight > 0.0 and bhm.sum() > 0:
                hp = torch.clamp(h_pred, 1e-5, 1.0 - 1e-5)
                bce = -(bh * torch.log(hp) + (1.0 - bh) * torch.log(1.0 - hp))
                per_row = (bce * bhm).sum(dim=-1) / (bhm.sum(dim=-1) + 1e-6)
                loss = loss + hourly_loss_weight * ((bw * 6.0 * per_row).sum() / w_sum)

            if boundary_loss_weight > 0.0 and model.last_boundary_logits is not None:
                l0, l24 = model.last_boundary_logits
                y0 = (bdh <= 1e-4).float()
                y24 = (bdh >= 23.8).float()
                lb = (
                    TF.binary_cross_entropy_with_logits(l0.float(), y0, reduction="none")
                    + TF.binary_cross_entropy_with_logits(l24.float(), y24, reduction="none")
                )
                loss = loss + boundary_loss_weight * ((bw * lb).sum() / w_sum)

            if use_fp16:
                grad_scaler.scale(loss).backward()
                grad_scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                grad_scaler.step(opt)
                grad_scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
        sched.step()

        if ep >= max(0, epochs - swa_tail):
            tail_states.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})

    del t_sx, t_st, t_dh, t_h, t_hm, t_w, t_era
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    if tail_states:
        avg_state: Dict[str, torch.Tensor] = {}
        for k in tail_states[0]:
            if tail_states[0][k].is_floating_point():
                avg_state[k] = sum(st[k] for st in tail_states) / len(tail_states)
            else:
                avg_state[k] = tail_states[-1][k]
        model.load_state_dict(avg_state)

    model.eval()
    return model.cpu(), scaler


def predict_sequence_with_boundary(
    model: V7SeqNet,
    scaler: SequenceStandardizer,
    seq_te: np.ndarray,
    st_te: np.ndarray,
    batch_size: int = 1024,
    device: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict daily LWD (using strictly the modern PHYTOS-31 head) + boundary probabilities (p0, p24)."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_bf16 = dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] >= 8 and torch.cuda.is_bf16_supported()
    use_fp16 = dev.type == "cuda" and (not use_bf16)
    amp_enabled = use_bf16 or use_fp16
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    sx_n, st_n = scaler.transform(seq_te, st_te)
    model = model.to(dev)
    model.eval()

    preds, p0s, p24s = [], [], []
    with torch.no_grad():
        for start in range(0, len(sx_n), batch_size):
            vx = torch.from_numpy(sx_n[start : start + batch_size]).to(dev)
            vs = torch.from_numpy(st_n[start : start + batch_size]).to(dev)
            ve = torch.ones(len(vx), dtype=torch.float32, device=dev) if model.dual_era else None
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                dp, _ = model(vx, vs, era_is_mod=ve)
            preds.append(dp.float().cpu().numpy())
            l0, l24 = model.last_boundary_logits
            p0s.append(torch.sigmoid(l0.float()).cpu().numpy())
            p24s.append(torch.sigmoid(l24.float()).cpu().numpy())

    model.cpu()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return (
        np.clip(np.concatenate(preds), 0.0, 24.0),
        np.concatenate(p0s),
        np.concatenate(p24s),
    )
