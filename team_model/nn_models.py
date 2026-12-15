"""PyTorch GPU sequence models (v4) for INRAE Leaf Wetness Duration Prediction.

Supports flexible sequence lengths T (e.g. T=48 [day t-1, day t] or T=72 centered
[day t-1, day t, day t+1], automatically extracting target day t = slice [24:48]).

Four distinct hourly-to-daily sequence architectures fused with static daily context:
  1. ConvBiGRUNet: Multi-scale 1D-CNN stem + 2-layer Bidirectional GRU + FiLM static fusion.
  2. DilatedTCNAttnNet: Multi-scale Dilated ResTCN + Multi-Head Temporal Self-Attention + FiLM.
  3. SEConvBiLSTMNet (v4): Squeeze-and-Excitation Multi-Scale 1D-CNN + 2-layer BiLSTM
     (explicit cell state tracking canopy wetness accumulation) + FiLM static fusion.
  4. PhysWetnessUNet: Differentiable 16-surface Physical Canopy Water-Balance Cell + 1D ResUNet.

v4 Head Upgrade (`use_tap_head=True`):
  - Temporal Attention Pooling Daily-L1 Residual Head decouples the daily L1 conditional median
    from the hourly BCE conditional mean (`dh_pred = clamp(sum(h_prob) + zero_init_delta, 0, 24)`).
  - Optional joint boundary probability heads (`P(dh==0)`, `P(dh>=23.8)`) for Bayes-optimal L1
    hurdle calibration without altering the default `(dh_pred, h_prob)` return signature.
"""
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class MultiScaleConvStem(nn.Module):
    def __init__(self, in_ch: int, hidden: int, dropout: float = 0.1):
        super().__init__()
        c_part = hidden // 3
        c_rem = hidden - 2 * c_part
        self.c3 = nn.Conv1d(in_ch, c_part, kernel_size=3, padding=1)
        self.c5 = nn.Conv1d(in_ch, c_part, kernel_size=5, padding=2)
        self.c7 = nn.Conv1d(in_ch, c_rem, kernel_size=7, padding=3)
        self.proj = nn.Conv1d(in_ch, hidden, kernel_size=1)
        self.norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xt = x.transpose(1, 2)
        h = torch.cat([self.c3(xt), self.c5(xt), self.c7(xt)], dim=1)
        h = F.gelu(h) + self.proj(xt)
        h = h.transpose(1, 2)
        return self.drop(self.norm(h))


class TemporalAttentionDailyHead(nn.Module):
    """Temporal Attention Pooling Daily-L1 Residual + Boundary Hurdle Head (v4).

    Decouples the daily L1 conditional median (`dh_pred`) from the hourly BCE conditional
    mean (`h_prob.sum(-1)`). Zero-initialized on the final residual layer so training starts
    strictly at the physical integral `sum(h_prob)` and learns the exact skew/median correction.
    Also outputs calibrated boundary logits for `P(dh == 0)` and `P(dh >= 23.8)`.
    """

    def __init__(self, day_dim: int, static_dim: int, hidden: int = 128, dropout: float = 0.2):
        super().__init__()
        self.attn_score = nn.Sequential(
            nn.Linear(day_dim + 1, hidden // 2),
            nn.Tanh(),
            nn.Linear(hidden // 2, 2),  # 2 attention heads (e.g. onset/burnoff vs peak wetness)
        )
        in_dim = 2 * day_dim + static_dim + 4  # 2 attn pools + static + 4 h_prob summary stats
        self.shared = nn.Sequential(
            nn.Linear(in_dim, hidden),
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

        self.b0_out = nn.Linear(hidden // 2, 1)    # logit P(dh == 0)
        self.b24_out = nn.Linear(hidden // 2, 1)   # logit P(dh >= 23.8)
        nn.init.constant_(self.b0_out.bias, -1.5)
        nn.init.constant_(self.b24_out.bias, -3.0)

    def forward(
        self, day_h: torch.Tensor, st: torch.Tensor, h_prob: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dh_base = h_prob.sum(dim=-1)  # (B,)
        h_in = torch.cat([day_h, h_prob.unsqueeze(-1)], dim=-1)  # (B, 24, D+1)
        attn_w = torch.softmax(self.attn_score(h_in), dim=1)     # (B, 24, 2)
        p1 = (day_h * attn_w[:, :, 0:1]).sum(dim=1)              # (B, D)
        p2 = (day_h * attn_w[:, :, 1:2]).sum(dim=1)              # (B, D)

        stats = torch.stack(
            [
                dh_base / 24.0,
                (h_prob > 0.5).float().mean(dim=-1),
                h_prob.max(dim=-1).values,
                h_prob.min(dim=-1).values,
            ],
            dim=-1,
        )  # (B, 4)
        feat = self.shared(torch.cat([p1, p2, st, stats], dim=-1))
        delta = 4.0 * torch.tanh(self.res_out(feat).squeeze(-1))
        dh_pred = torch.clamp(dh_base + delta, 0.0, 24.0)
        logit_0 = self.b0_out(feat).squeeze(-1)
        logit_24 = self.b24_out(feat).squeeze(-1)
        return dh_pred, logit_0, logit_24


class SEConvStem(nn.Module):
    """Squeeze-and-Excitation Multi-Scale 1D-CNN Stem that dynamically re-weights weather channels."""

    def __init__(self, in_ch: int, hidden: int, dropout: float = 0.15):
        super().__init__()
        self.base = MultiScaleConvStem(in_ch, hidden, dropout=dropout)
        se_mid = max(16, hidden // 4)
        self.se = nn.Sequential(
            nn.Linear(hidden, se_mid),
            nn.GELU(),
            nn.Linear(se_mid, hidden),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.base(x)  # (B, T, H)
        gate = self.se(h.mean(dim=1)).unsqueeze(1)  # (B, 1, H)
        return h * (0.5 + gate)


class ConvBiGRUNet(nn.Module):
    """Multi-Scale 1D-CNN + 2-Layer BiGRU + FiLM Static Context -> Hourly & Daily LWD."""

    def __init__(
        self,
        seq_dim: int,
        static_dim: int,
        seq_len: int = 72,
        hidden: int = 144,
        dropout: float = 0.18,
        use_tap_head: bool = False,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.use_tap_head = use_tap_head
        self.stem = MultiScaleConvStem(seq_dim, hidden, dropout=dropout * 0.7)
        self.gru = nn.GRU(
            input_size=hidden,
            hidden_size=hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.static_net = nn.Sequential(
            nn.Linear(static_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.film = nn.Linear(hidden, 4 * hidden)
        self.head = nn.Sequential(
            nn.Linear(2 * hidden + hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        self.tap_head = TemporalAttentionDailyHead(2 * hidden, hidden, hidden=hidden, dropout=dropout) if use_tap_head else None
        self.last_boundary_logits: Optional[Tuple[torch.Tensor, torch.Tensor]] = None

    def forward(self, seq_x: torch.Tensor, static_x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.stem(seq_x)             # (B, T, H)
        gru_out, _ = self.gru(h)         # (B, T, 2H)
        day_h = gru_out[:, 24:48, :]     # (B, 24, 2H) -> target day t hours 1..24

        st = self.static_net(static_x)
        gamma, beta = self.film(st).chunk(2, dim=-1)
        day_h = day_h * (1.0 + 0.25 * torch.tanh(gamma).unsqueeze(1)) + 0.25 * beta.unsqueeze(1)

        st_exp = st.unsqueeze(1).expand(-1, 24, -1)
        fused = torch.cat([day_h, st_exp], dim=-1)
        h_prob = torch.sigmoid(self.head(fused)).squeeze(-1)
        if self.tap_head is not None:
            dh_pred, l0, l24 = self.tap_head(day_h, st, h_prob)
            self.last_boundary_logits = (l0, l24)
        else:
            dh_pred = h_prob.sum(dim=-1)
            self.last_boundary_logits = None
        return dh_pred, h_prob


class SEConvBiLSTMNet(nn.Module):
    """Squeeze-and-Excitation Multi-Scale 1D-CNN + 2-Layer BiLSTM + FiLM -> Hourly & Daily LWD."""

    def __init__(
        self,
        seq_dim: int,
        static_dim: int,
        seq_len: int = 72,
        hidden: int = 128,
        dropout: float = 0.22,
        use_tap_head: bool = True,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.use_tap_head = use_tap_head
        self.stem = SEConvStem(seq_dim, hidden, dropout=dropout * 0.7)
        self.lstm = nn.LSTM(
            input_size=hidden,
            hidden_size=hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.day_norm = nn.LayerNorm(2 * hidden)
        self.static_net = nn.Sequential(
            nn.Linear(static_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.film = nn.Linear(hidden, 4 * hidden)
        self.head = nn.Sequential(
            nn.Linear(2 * hidden + hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        self.tap_head = TemporalAttentionDailyHead(2 * hidden, hidden, hidden=hidden, dropout=dropout) if use_tap_head else None
        self.last_boundary_logits: Optional[Tuple[torch.Tensor, torch.Tensor]] = None

    def forward(self, seq_x: torch.Tensor, static_x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.stem(seq_x)             # (B, T, H)
        lstm_out, _ = self.lstm(h)       # (B, T, 2H)
        day_h = self.day_norm(lstm_out[:, 24:48, :])

        st = self.static_net(static_x)
        gamma, beta = self.film(st).chunk(2, dim=-1)
        day_h = day_h * (1.0 + 0.25 * torch.tanh(gamma).unsqueeze(1)) + 0.25 * beta.unsqueeze(1)

        st_exp = st.unsqueeze(1).expand(-1, 24, -1)
        fused = torch.cat([day_h, st_exp], dim=-1)
        h_prob = torch.sigmoid(self.head(fused)).squeeze(-1)
        if self.tap_head is not None:
            dh_pred, l0, l24 = self.tap_head(day_h, st, h_prob)
            self.last_boundary_logits = (l0, l24)
        else:
            dh_pred = h_prob.sum(dim=-1)
            self.last_boundary_logits = None
        return dh_pred, h_prob


class DilatedResBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float = 0.18):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation)
        self.norm1 = nn.LayerNorm(channels)
        self.norm2 = nn.LayerNorm(channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x
        h = self.conv1(x.transpose(1, 2)).transpose(1, 2)
        h = self.drop(F.gelu(self.norm1(h)))
        h = self.conv2(h.transpose(1, 2)).transpose(1, 2)
        h = self.drop(F.gelu(self.norm2(h)))
        return res + h


class DilatedTCNAttnNet(nn.Module):
    """Multi-Scale Dilated ResTCN + Multi-Head Temporal Self-Attention + FiLM Static Gating."""

    def __init__(
        self,
        seq_dim: int,
        static_dim: int,
        seq_len: int = 72,
        hidden: int = 144,
        dropout: float = 0.18,
        use_tap_head: bool = False,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.use_tap_head = use_tap_head
        self.in_proj = nn.Sequential(
            nn.Linear(seq_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, hidden) * 0.02)
        dilations = [1, 2, 4, 8, 16] if seq_len >= 72 else [1, 2, 4, 8]
        self.tcn = nn.Sequential(*[DilatedResBlock(hidden, dilation=d, dropout=dropout) for d in dilations])
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=4,
            dim_feedforward=hidden * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.attn = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.static_net = nn.Sequential(
            nn.Linear(static_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.film = nn.Linear(hidden, 2 * hidden)
        self.head = nn.Sequential(
            nn.Linear(2 * hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        self.tap_head = TemporalAttentionDailyHead(hidden, hidden, hidden=hidden, dropout=dropout) if use_tap_head else None
        self.last_boundary_logits: Optional[Tuple[torch.Tensor, torch.Tensor]] = None

    def forward(self, seq_x: torch.Tensor, static_x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.in_proj(seq_x) + self.pos_emb[:, : seq_x.size(1), :]
        h = self.tcn(h)
        h = self.attn(h)
        day_h = h[:, 24:48, :]

        st = self.static_net(static_x)
        gamma, beta = self.film(st).chunk(2, dim=-1)
        day_h = day_h * (1.0 + 0.25 * torch.tanh(gamma).unsqueeze(1)) + 0.25 * beta.unsqueeze(1)
        st_exp = st.unsqueeze(1).expand(-1, 24, -1)
        h_prob = torch.sigmoid(self.head(torch.cat([day_h, st_exp], dim=-1))).squeeze(-1)
        if self.tap_head is not None:
            dh_pred, l0, l24 = self.tap_head(day_h, st, h_prob)
            self.last_boundary_logits = (l0, l24)
        else:
            dh_pred = h_prob.sum(dim=-1)
            self.last_boundary_logits = None
        return dh_pred, h_prob


class LearnableCanopyWaterCell(nn.Module):
    """Differentiable physical canopy water-balance layer over K parallel virtual leaf surfaces.

    At each hour t:
        inflow_t  = scale_in  * softplus(W_in(h_t))  >= 0  (rain interception + dew condensation)
        evap_t    = scale_out * softplus(W_out(h_t)) >= 0  (radiative + aerodynamic drying)
        W_t       = clamp(W_{t-1} + inflow_t - evap_t, 0, 1)

    Enforces physical conservation of mass and bounded leaf water storage [0, 1].
    """

    def __init__(self, hidden: int, n_surfaces: int = 16):
        super().__init__()
        self.n_surfaces = n_surfaces
        self.rate_net = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 2 * n_surfaces),
        )
        # Initialize rates to gentle physical step scale (~0.15/h)
        nn.init.constant_(self.rate_net[-1].bias, -1.0)
        self.log_step = nn.Parameter(torch.full((n_surfaces,), -1.2))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: (B, T, H)
        B, T, _ = h.shape
        rates = self.rate_net(h)  # (B, T, 2K)
        inflow, outflow = rates.chunk(2, dim=-1)
        step = torch.sigmoid(self.log_step).view(1, 1, self.n_surfaces) * 0.6
        delta = step * (F.softplus(inflow) - F.softplus(outflow))  # (B, T, K)

        w = torch.zeros(B, self.n_surfaces, device=h.device, dtype=h.dtype)
        states = []
        for t in range(T):
            w = torch.clamp(w + delta[:, t, :], 0.0, 1.0)
            states.append(w)
        return torch.stack(states, dim=1)  # (B, T, K)


class Conv1DBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.15):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=3, padding=1)
        self.skip = nn.Conv1d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()
        self.gn1 = nn.GroupNorm(8, out_ch)
        self.gn2 = nn.GroupNorm(8, out_ch)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        h = self.drop(F.gelu(self.gn1(self.conv1(x))))
        h = self.drop(F.gelu(self.gn2(self.conv2(h))))
        return h + self.skip(x)


class PhysWetnessUNet(nn.Module):
    """Physics-Informed Differentiable Canopy Water-Balance Cell + Multi-Scale 1D ResUNet + FiLM."""

    def __init__(
        self,
        seq_dim: int,
        static_dim: int,
        seq_len: int = 72,
        hidden: int = 128,
        dropout: float = 0.18,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.stem = MultiScaleConvStem(seq_dim, hidden, dropout=dropout * 0.7)
        self.water_cell = LearnableCanopyWaterCell(hidden, n_surfaces=16)

        # 1D ResUNet: T -> T/2 -> T/4 -> T/2 -> T (works cleanly for T=48 or T=72!)
        self.enc1 = Conv1DBlock(hidden + 16, hidden, dropout=dropout)
        self.enc2 = Conv1DBlock(hidden, hidden, dropout=dropout)
        self.bot = Conv1DBlock(hidden, hidden * 2, dropout=dropout)
        self.dec2 = Conv1DBlock(hidden * 2 + hidden, hidden, dropout=dropout)
        self.dec1 = Conv1DBlock(hidden + hidden, hidden, dropout=dropout)

        self.static_net = nn.Sequential(
            nn.Linear(static_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.film = nn.Linear(hidden, 2 * hidden)
        self.head = nn.Sequential(
            nn.Linear(2 * hidden + 16, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, seq_x: torch.Tensor, static_x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.stem(seq_x)                       # (B, T, H)
        w_phys = self.water_cell(h)                # (B, T, 16) differentiable physical water films!

        x_in = torch.cat([h, w_phys], dim=-1).transpose(1, 2)  # (B, H+16, T)
        e1 = self.enc1(x_in)                       # (B, H, T)
        p1 = F.avg_pool1d(e1, kernel_size=2, stride=2)
        e2 = self.enc2(p1)                         # (B, H, T/2)
        p2 = F.avg_pool1d(e2, kernel_size=2, stride=2)
        b = self.bot(p2)                           # (B, 2H, T/4)

        u2 = F.interpolate(b, size=e2.size(-1), mode="linear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))
        u1 = F.interpolate(d2, size=e1.size(-1), mode="linear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, e1], dim=1)).transpose(1, 2)  # (B, T, H)

        day_h = d1[:, 24:48, :]
        day_w = w_phys[:, 24:48, :]

        st = self.static_net(static_x)
        gamma, beta = self.film(st).chunk(2, dim=-1)
        day_h = day_h * (1.0 + 0.25 * torch.tanh(gamma).unsqueeze(1)) + 0.25 * beta.unsqueeze(1)
        st_exp = st.unsqueeze(1).expand(-1, 24, -1)

        h_prob = torch.sigmoid(self.head(torch.cat([day_h, st_exp, day_w], dim=-1))).squeeze(-1)
        dh_pred = h_prob.sum(dim=-1)
        return dh_pred, h_prob


class SequenceStandardizer:
    """Leakage-free channel-wise standardizer learned strictly on training folds."""

    def __init__(self):
        self.seq_mean_: Optional[np.ndarray] = None
        self.seq_std_: Optional[np.ndarray] = None
        self.st_med_: Optional[np.ndarray] = None
        self.st_mean_: Optional[np.ndarray] = None
        self.st_std_: Optional[np.ndarray] = None

    def fit(self, seq_x: np.ndarray, static_x: np.ndarray) -> "SequenceStandardizer":
        step = max(1, len(seq_x) // 25000)
        sub_s = seq_x[::step].reshape(-1, seq_x.shape[-1])
        self.seq_mean_ = np.nanmean(sub_s, axis=0).astype(np.float32)
        self.seq_std_ = np.nanstd(sub_s, axis=0).astype(np.float32)
        self.seq_std_ = np.where(self.seq_std_ < 1e-5, 1.0, self.seq_std_).astype(np.float32)
        np.nan_to_num(self.seq_mean_, copy=False, nan=0.0)

        st = static_x.astype(np.float32)
        self.st_med_ = np.nanmedian(st, axis=0).astype(np.float32)
        np.nan_to_num(self.st_med_, copy=False, nan=0.0)
        st_filled = np.where(np.isfinite(st), st, self.st_med_)
        self.st_mean_ = st_filled.mean(axis=0).astype(np.float32)
        self.st_std_ = st_filled.std(axis=0).astype(np.float32)
        self.st_std_ = np.where(self.st_std_ < 1e-5, 1.0, self.st_std_).astype(np.float32)
        return self

    def transform(self, seq_x: np.ndarray, static_x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        sx = (np.nan_to_num(seq_x, nan=0.0) - self.seq_mean_) / self.seq_std_
        sx = np.clip(sx, -10.0, 10.0).astype(np.float32)

        st = static_x.astype(np.float32)
        st = np.where(np.isfinite(st), st, self.st_med_)
        st = (st - self.st_mean_) / self.st_std_
        st = np.clip(st, -10.0, 10.0).astype(np.float32)
        return sx, st


def train_sequence_model(
    arch: str,
    seq_tr: np.ndarray,
    st_tr: np.ndarray,
    y_dh_tr: np.ndarray,
    y_h_tr: Optional[np.ndarray],
    w_tr: np.ndarray,
    seq_va: Optional[np.ndarray] = None,
    st_va: Optional[np.ndarray] = None,
    y_dh_va: Optional[np.ndarray] = None,
    epochs: int = 24,
    batch_size: int = 256,
    lr: float = 1.4e-3,
    weight_decay: float = 1.5e-3,
    hidden: int = 144,
    dropout: float = 0.18,
    hourly_loss_weight: float = 0.35,
    noise_std: float = 0.025,
    use_tap_head: bool = False,
    boundary_loss_weight: float = 0.12,
    seed: int = 42,
    device: Optional[str] = None,
) -> Tuple[nn.Module, SequenceStandardizer, dict]:
    """Train ConvBiGRUNet, DilatedTCNAttnNet, SEConvBiLSTMNet, or PhysWetnessUNet with Joint Daily-L1 + Hourly-BCE Loss."""
    set_seed(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    scaler = SequenceStandardizer().fit(seq_tr, st_tr)
    sx_tr, stx_tr = scaler.transform(seq_tr, st_tr)

    if y_h_tr is None:
        yh_arr = np.zeros((len(y_dh_tr), 24), dtype=np.float32)
        yh_mask = np.zeros((len(y_dh_tr), 24), dtype=np.float32)
    else:
        yh_mask = np.isfinite(y_h_tr).astype(np.float32)
        yh_arr = np.nan_to_num(np.clip(y_h_tr, 0.0, 1.0), nan=0.0).astype(np.float32)

    bs = min(batch_size, max(16, len(sx_tr) // 8))
    n_tr = len(sx_tr)

    # Fast GPU-resident vectorized batching (10-20x faster than Python TensorDataset DataLoader!)
    # Falls back to vectorized CPU slicing cleanly if tensor exceeds ~2.2 GB VRAM budget.
    t_sx = torch.from_numpy(sx_tr)
    t_st = torch.from_numpy(stx_tr)
    t_dh = torch.from_numpy(y_dh_tr.astype(np.float32))
    t_h = torch.from_numpy(yh_arr)
    t_hm = torch.from_numpy(yh_mask)
    t_w = torch.from_numpy(w_tr.astype(np.float32))

    gpu_resident = False
    if dev.type == "cuda" and (t_sx.nbytes + t_st.nbytes) < 2_400_000_000:
        try:
            t_sx = t_sx.to(dev)
            t_st = t_st.to(dev)
            t_dh = t_dh.to(dev)
            t_h = t_h.to(dev)
            t_hm = t_hm.to(dev)
            t_w = t_w.to(dev)
            gpu_resident = True
        except RuntimeError:
            t_sx = t_sx.cpu(); t_st = t_st.cpu(); t_dh = t_dh.cpu()
            t_h = t_h.cpu(); t_hm = t_hm.cpu(); t_w = t_w.cpu()
            torch.cuda.empty_cache()

    has_val = seq_va is not None and st_va is not None and y_dh_va is not None and len(seq_va) > 0
    if has_val:
        sx_va, stx_va = scaler.transform(seq_va, st_va)
        v_sx = torch.from_numpy(sx_va)
        v_st = torch.from_numpy(stx_va)

    seq_len = int(seq_tr.shape[1])
    if arch == "conv_bigru":
        model = ConvBiGRUNet(seq_tr.shape[-1], st_tr.shape[-1], seq_len=seq_len, hidden=hidden, dropout=dropout, use_tap_head=use_tap_head).to(dev)
    elif arch == "tcn_attn":
        model = DilatedTCNAttnNet(seq_tr.shape[-1], st_tr.shape[-1], seq_len=seq_len, hidden=hidden, dropout=dropout, use_tap_head=use_tap_head).to(dev)
    elif arch == "se_conv_bilstm":
        model = SEConvBiLSTMNet(seq_tr.shape[-1], st_tr.shape[-1], seq_len=seq_len, hidden=hidden, dropout=dropout, use_tap_head=use_tap_head).to(dev)
    elif arch == "phys_unet":
        model = PhysWetnessUNet(seq_tr.shape[-1], st_tr.shape[-1], seq_len=seq_len, hidden=hidden, dropout=dropout).to(dev)
    else:
        raise ValueError(f"Unknown arch: {arch}")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)
    # Native BF16 on Ampere/Ada/Hopper (SM>=8); native FP16 Tensor Cores + GradScaler on Turing (Tesla T4, SM 7.5)
    use_bf16 = dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] >= 8 and torch.cuda.is_bf16_supported()
    use_fp16 = dev.type == "cuda" and (not use_bf16)
    amp_enabled = use_bf16 or use_fp16
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    grad_scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    best_val_mae = float("inf")
    best_state = None
    tail_states = []

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, device=dev if gpu_resident else torch.device("cpu"))
        for start in range(0, n_tr, bs):
            idx = perm[start : start + bs]
            if gpu_resident:
                bx, bst, bdh, bh, bhm, bw = t_sx[idx], t_st[idx], t_dh[idx], t_h[idx], t_hm[idx], t_w[idx]
            else:
                bx = t_sx[idx].to(dev, non_blocking=True)
                bst = t_st[idx].to(dev, non_blocking=True)
                bdh = t_dh[idx].to(dev, non_blocking=True)
                bh = t_h[idx].to(dev, non_blocking=True)
                bhm = t_hm[idx].to(dev, non_blocking=True)
                bw = t_w[idx].to(dev, non_blocking=True)

            # Mild sensor-jitter augmentation during first 85% of epochs
            if noise_std > 0.0 and ep < int(epochs * 0.85):
                bx = bx + torch.randn_like(bx) * noise_std

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                dh_pred, h_pred = model(bx, bst)
            dh_pred = dh_pred.float()
            h_pred = h_pred.float()
            loss_day = (bw * torch.abs(dh_pred - bdh)).sum() / (bw.sum() + 1e-6)

            if hourly_loss_weight > 0.0 and bhm.sum() > 0:
                hp = torch.clamp(h_pred, 1e-5, 1.0 - 1e-5)
                bce = -(bh * torch.log(hp) + (1.0 - bh) * torch.log(1.0 - hp))
                per_row_h_err = (bce * bhm).sum(dim=-1) / (bhm.sum(dim=-1) + 1e-6)
                loss_hr = (bw * 6.0 * per_row_h_err).sum() / (bw.sum() + 1e-6)
                loss = loss_day + hourly_loss_weight * loss_hr
            else:
                loss = loss_day

            if boundary_loss_weight > 0.0 and getattr(model, "last_boundary_logits", None) is not None:
                l0, l24 = model.last_boundary_logits
                y0 = (bdh <= 1e-4).float()
                y24 = (bdh >= 23.8).float()
                bce0 = F.binary_cross_entropy_with_logits(l0.float(), y0, reduction="none")
                bce24 = F.binary_cross_entropy_with_logits(l24.float(), y24, reduction="none")
                loss_bnd = (bw * (bce0 + bce24)).sum() / (bw.sum() + 1e-6)
                loss = loss + boundary_loss_weight * loss_bnd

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

        if has_val:
            model.eval()
            preds = []
            with torch.no_grad():
                for start in range(0, len(v_sx), 512):
                    vx = v_sx[start : start + 512].to(dev, non_blocking=True)
                    vst = v_st[start : start + 512].to(dev, non_blocking=True)
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                        p_dh, _ = model(vx, vst)
                    preds.append(p_dh.float().cpu().numpy())
            p_all = np.clip(np.concatenate(preds), 0.0, 24.0)
            val_mae = float(np.mean(np.abs(p_all - y_dh_va)))
            if val_mae < best_val_mae:
                best_val_mae = val_mae
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            if ep >= max(0, epochs - 4):
                tail_states.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})

    # Explicitly release GPU-resident training tensors before returning
    del t_sx, t_st, t_dh, t_h, t_hm, t_w
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    if has_val and best_state is not None:
        model.load_state_dict(best_state)
    elif tail_states:
        avg_state = {}
        for k in tail_states[0]:
            if tail_states[0][k].is_floating_point():
                avg_state[k] = sum(st[k] for st in tail_states) / len(tail_states)
            else:
                avg_state[k] = tail_states[-1][k]
        model.load_state_dict(avg_state)

    model.eval()
    return model, scaler, {"best_val_mae": best_val_mae}


def predict_sequence_model(
    model: nn.Module,
    scaler: SequenceStandardizer,
    seq_x: np.ndarray,
    static_x: np.ndarray,
    batch_size: int = 1024,
    device: Optional[str] = None,
) -> np.ndarray:
    """Predict daily dh in [0, 24] from a trained PyTorch sequence model."""
    dh, _ = predict_sequence_hourly(model, scaler, seq_x, static_x, batch_size=batch_size, device=device)
    return dh


def predict_sequence_hourly(
    model: nn.Module,
    scaler: SequenceStandardizer,
    seq_x: np.ndarray,
    static_x: np.ndarray,
    batch_size: int = 1024,
    device: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return both daily dh_pred (N,) and hourly wetness profile h_prob (N, 24)."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_bf16 = dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] >= 8 and torch.cuda.is_bf16_supported()
    amp_enabled = dev.type == "cuda"
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    model = model.to(dev)
    model.eval()
    sx, stx = scaler.transform(seq_x, static_x)
    t_sx = torch.from_numpy(sx)
    t_st = torch.from_numpy(stx)
    dh_list, h_list = [], []
    with torch.no_grad():
        for start in range(0, len(t_sx), batch_size):
            bx = t_sx[start : start + batch_size].to(dev, non_blocking=True)
            bst = t_st[start : start + batch_size].to(dev, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                p_dh, p_h = model(bx, bst)
            dh_list.append(p_dh.float().cpu().numpy())
            h_list.append(p_h.float().cpu().numpy())
    return (
        np.clip(np.concatenate(dh_list), 0.0, 24.0).astype(np.float32),
        np.clip(np.concatenate(h_list, axis=0), 0.0, 1.0).astype(np.float32),
    )


def predict_sequence_with_boundary(
    model: nn.Module,
    scaler: SequenceStandardizer,
    seq_x: np.ndarray,
    static_x: np.ndarray,
    batch_size: int = 1024,
    device: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Return (dh_pred, h_prob, p_zero, p_full) from a TAP-enabled sequence model."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_bf16 = dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] >= 8 and torch.cuda.is_bf16_supported()
    amp_enabled = dev.type == "cuda"
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    model = model.to(dev)
    model.eval()
    sx, stx = scaler.transform(seq_x, static_x)
    t_sx = torch.from_numpy(sx)
    t_st = torch.from_numpy(stx)
    dh_list, h_list, p0_list, p24_list = [], [], [], []
    has_bnd = False
    with torch.no_grad():
        for start in range(0, len(t_sx), batch_size):
            bx = t_sx[start : start + batch_size].to(dev, non_blocking=True)
            bst = t_st[start : start + batch_size].to(dev, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                p_dh, p_h = model(bx, bst)
            dh_list.append(p_dh.float().cpu().numpy())
            h_list.append(p_h.float().cpu().numpy())
            bl = getattr(model, "last_boundary_logits", None)
            if bl is not None:
                has_bnd = True
                p0_list.append(torch.sigmoid(bl[0].float()).cpu().numpy())
                p24_list.append(torch.sigmoid(bl[1].float()).cpu().numpy())
    dh_arr = np.clip(np.concatenate(dh_list), 0.0, 24.0).astype(np.float32)
    h_arr = np.clip(np.concatenate(h_list, axis=0), 0.0, 1.0).astype(np.float32)
    p0_arr = np.concatenate(p0_list).astype(np.float32) if has_bnd else None
    p24_arr = np.concatenate(p24_list).astype(np.float32) if has_bnd else None
    return dh_arr, h_arr, p0_arr, p24_arr
