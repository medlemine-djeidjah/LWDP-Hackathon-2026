#!/usr/bin/env python3
"""Generate publication-quality vector (PDF) and high-DPI (PNG) figures for TECHNICAL_REPORT_V5.md."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# Publication styling (Ocean Dusk palette, colorblind-safe, clean despine)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "legend.frameon": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.18,
    "grid.linestyle": "-",
    "lines.linewidth": 2.0,
    "lines.markersize": 5.5,
})

DEEP_TEAL = "#264653"
TEAL = "#2A9D8F"
GOLD = "#E9C46A"
AMBER = "#F4A261"
CORAL = "#E76F51"
BLUE = "#0072B2"
GRAY = "#94A3B8"
LIGHT_GRAY = "#CBD5E1"


def make_fig1():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Panel A: Full Iteration Progression (CV climMAE & allMAE)
    versions = [
        "Template\nHGB Raw",
        "v1\nPure\nLB 2.516",
        "v2\n+SIM2\nLB 2.516",
        "v3\n+MF94\nLB 2.526",
        "v4 (#2)\n16m, SIM2\nLB 2.433",
        "v5 Lean\n7m, 0 SIM2\nLB 2.382!",
    ]
    clim_mae = [3.3573, 2.6116, 2.5888, 2.5703, 2.5758, 2.5260]
    all_mae  = [3.2268, 2.5223, 2.5072, 2.4946, 2.4922, 2.4466]

    x = np.arange(len(versions))
    w = 0.36
    c_bars = [GRAY, DEEP_TEAL, DEEP_TEAL, LIGHT_GRAY, BLUE, CORAL]
    a_bars = [LIGHT_GRAY, TEAL, TEAL, "#E2E8F0", "#56B4E9", AMBER]

    b1 = ax1.bar(x - w / 2, clim_mae, w, color=c_bars, edgecolor="white", linewidth=0.6, label="CV AVG climMAE (7 climate zones)")
    b2 = ax1.bar(x + w / 2, all_mae,  w, color=a_bars, edgecolor="white", linewidth=0.6, label="CV AVG allMAE (pooled)")

    for bar, val in zip(b1, clim_mae):
        fw = "bold" if val == 2.5260 else "normal"
        col = CORAL if val == 2.5260 else "#1E293B"
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.018, f"{val:.4f}",
                 ha="center", va="bottom", fontsize=7.6, fontweight=fw, color=col, rotation=0)
    for bar, val in zip(b2, all_mae):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.018, f"{val:.4f}",
                 ha="center", va="bottom", fontsize=7.0, color="#475569")

    ax1.set_ylim(2.35, 3.55)
    ax1.set_xticks(x)
    ax1.set_xticklabels(versions, fontsize=8.0)
    ax1.set_ylabel("Strict 5-Fold x 2-Year CV MAE (hours)")
    ax1.set_title("(a) End-to-End Solution Progression (v0 to v5 Water-Lean)")
    ax1.legend(loc="upper right")
    ax1.annotate(
        "CV: -0.0498 h vs v4\nLB: 2.38249 (-0.0507 h!)\n2.3x faster (7 models)",
        xy=(5 - w / 2, 2.585), xytext=(3.15, 2.92),
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.6, connectionstyle="arc3,rad=-0.16"),
        fontsize=8.0, fontweight="bold", color=CORAL,
        bbox=dict(boxstyle="round,pad=0.32", fc="#FFF5F2", ec=CORAL, lw=0.9),
    )

    # Panel B: Official 3-Flag Ablation on Strict CV (c=1.0)
    abl_labels = [
        "v4 Production\n(16 models, ~110m T4)",
        "v5 No Wang Pruning\n& No SYNOP (7m)",
        "v5 Flag 2 OFF:\nuse_synop_obs=False",
        "v5 Flag 3 OFF:\nuse_bayes_hurdle=False",
        "v5 Full Champion\n(All 3 Flags ON, ~43m T4)",
    ]
    abl_vals = [2.5758, 2.5680, 2.5485, 2.5349, 2.5260]
    abl_deltas = ["ref", "-0.0078", "-0.0273", "-0.0409", "-0.0498 h"]
    y = np.arange(len(abl_labels))
    cols = [BLUE, GRAY, DEEP_TEAL, TEAL, CORAL]

    bars = ax2.barh(y, abl_vals, height=0.56, color=cols, edgecolor="white", linewidth=0.6)
    ax2.set_xlim(2.48, 2.605)
    ax2.set_yticks(y)
    ax2.set_yticklabels(abl_labels, fontsize=8.3)
    ax2.invert_yaxis()
    ax2.set_xlabel("Strict CV AVG climMAE (hours, lower is better)")
    ax2.set_title("(b) Exact 3-Flag Ablation Study (Strict c=1.0 CV)")

    for bar, v, d in zip(bars, abl_vals, abl_deltas):
        fw = "bold" if v == 2.5260 else "normal"
        txt = f"{v:.4f} ({d})" if d != "ref" else f"{v:.4f} (v4)"
        ax2.text(v + 0.0018, bar.get_y() + bar.get_height() / 2, txt,
                 va="center", fontsize=8.0, fontweight=fw, color=CORAL if v == 2.5260 else "#1E293B")

    fig.tight_layout(w_pad=2.2)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT_DIR, f"fig1_progression_and_ablation.{ext}"))
    plt.close(fig)


def make_fig2():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Panel A: Wang Pruning + SYNOP CORE40 Breakthrough Across ALL 4 Neural Families
    fams = ["ConvBiGRU\n(48h TAP)", "SEConvBiLSTM\n(48h TAP)", "DilatedTCNAttn\n(48h TAP)", "PhysUNet\n(48h TAP)"]
    unpruned = [2.6307, 2.6433, 2.6660, 2.6545]
    pruned_syn = [2.5889, 2.5973, 2.5980, 2.5999]
    deltas = [p - u for u, p in zip(unpruned, pruned_syn)]

    x = np.arange(len(fams))
    w = 0.34
    b1 = ax1.bar(x - w / 2, unpruned, w, color=LIGHT_GRAY, edgecolor="white", label="Unpruned 41ch Pure INRAE")
    b2 = ax1.bar(x + w / 2, pruned_syn, w, color=TEAL, edgecolor="white", label="Wang-Pruned (36ch) + SYNOP 6ch")

    # Add P1 (Pruned Pure) marker on ConvBiGRU to decompose Pruning vs SYNOP!
    ax1.scatter([0], [2.6077], color=CORAL, s=55, zorder=5, marker="D", label="Wang-Pruned Pure Only (2.6077)")

    for i, (u, p, d) in enumerate(zip(unpruned, pruned_syn, deltas)):
        ax1.text(x[i] - w / 2, u + 0.0025, f"{u:.4f}", ha="center", va="bottom", fontsize=7.5, color="#475569")
        ax1.text(x[i] + w / 2, p + 0.0030, f"{p:.4f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=DEEP_TEAL)
        ax1.text(x[i] + w / 2, p - 0.008, f"{d:+.3f}", ha="center", va="top", fontsize=6.6, fontweight="bold", color="white")

    ax1.axhline(2.60, color=CORAL, linestyle="--", linewidth=1.1, alpha=0.85, label="2.60 h single-model barrier")
    ax1.set_ylim(2.56, 2.718)
    ax1.set_xticks(x)
    ax1.set_xticklabels(fams, fontsize=8.1)
    ax1.set_ylabel("Single-Model 1-Seed CV AVG climMAE (h)")
    ax1.set_title("(a) Wang Pruning + SYNOP Lift Across All 4 Neural Families")
    ax1.legend(loc="upper left", fontsize=7.6)

    # Panel B: The 7 Champion Models vs Ensemble & Hurdle
    models = [
        "CatBoost L1 Pure (w=0.09)",
        "LGBM_ET L1 Pure (w=0.11)",
        "ConvBiGRU Pure Pruned (w=0.16)",
        "DilatedTCNAttn SYN (w=0.18)",
        "SEConvBiLSTM SYN (w=0.12)",
        "ConvBiGRU W1+ET4 SYN (w=0.17)",
        "ConvBiGRU Prun+SYN (w=0.17)",
        "v4 16-Model Reference",
        "7-Model Blend (Raw Mean)",
        "7-Model + 5-Q Bayes Hurdle",
    ]
    scores = [2.7228, 2.6842, 2.6077, 2.5980, 2.5973, 2.5921, 2.5889, 2.5758, 2.5349, 2.5260]
    m_cols = [AMBER, AMBER, TEAL, TEAL, TEAL, TEAL, TEAL, BLUE, DEEP_TEAL, CORAL]

    y = np.arange(len(models))
    bars = ax2.barh(y, scores, height=0.62, color=m_cols, edgecolor="white", linewidth=0.5)
    ax2.set_xlim(2.49, 2.765)
    ax2.set_yticks(y)
    ax2.set_yticklabels(models, fontsize=8.0)
    ax2.invert_yaxis()
    ax2.set_xlabel("Strict CV AVG climMAE (hours)")
    ax2.set_title("(b) Individual 7-Model Constituents vs Final Champion")

    for bar, s in zip(bars, scores):
        fw = "bold" if s in (2.5260, 2.5349, 2.5758) else "normal"
        col = CORAL if s == 2.5260 else (BLUE if s == 2.5758 else "#1E293B")
        ax2.text(s + 0.003, bar.get_y() + bar.get_height() / 2, f"{s:.4f}",
                 va="center", fontsize=7.8, fontweight=fw, color=col)

    fig.tight_layout(w_pad=2.2)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT_DIR, f"fig2_wang_pruning_and_models.{ext}"))
    plt.close(fig)


def make_fig3():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Panel A: Forensic Dual Sensor Non-Stationarity (2015-2025 Real Training Data)
    years = np.array([2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2025])
    dh_minus_u9 = np.array([-3.048, -3.156, -3.107, -1.060, 0.773, -0.119, -0.940, -0.887, -0.135, -0.353])
    rainy_ux98  = np.array([62.1, 64.3, 59.8, 61.9, 65.8, 64.3, 64.8, 61.9, 46.5, 25.7])

    ax1.axvspan(2014.6, 2017.5, color="#F1F5F9", alpha=0.85, zorder=0)
    ax1.axvspan(2022.5, 2025.4, color="#FFF5F2", alpha=0.85, zorder=0)

    l1 = ax1.plot(years, dh_minus_u9, color=DEEP_TEAL, marker="o", label="Mean (dh - u9) [hours, left axis]")
    ax1.axhline(0.0, color=DEEP_TEAL, linestyle=":", linewidth=0.9, alpha=0.5)
    ax1.set_xlabel("Training Year (35 Mainland INRAE Stations)")
    ax1.set_ylabel("Mean (dh - u9) [hours]", color=DEEP_TEAL)
    ax1.tick_params(axis="y", labelcolor=DEEP_TEAL)
    ax1.set_ylim(-4.5, 2.1)
    ax1.set_xticks(years)
    ax1.set_xticklabels([str(y) for y in years], rotation=30)

    ax1r = ax1.twinx()
    ax1r.spines["top"].set_visible(False)
    ax1r.grid(False)
    l2 = ax1r.plot(years, rainy_ux98, color=CORAL, marker="s", linestyle="--", label="Rainy Days (RR>=2mm) with UX>=98% [%, right]")
    ax1r.set_ylabel("Rainy-Day Saturation UX >= 98% (%)", color=CORAL)
    ax1r.tick_params(axis="y", labelcolor=CORAL)
    ax1r.set_ylim(5, 85)

    ax1.text(2016.0, 1.48, "Old Resistive\nSensor Era", ha="center", fontsize=7.8, color="#475569", fontweight="bold")
    ax1.text(2024.0, 1.48, "Hygrometer\nGain Drift!", ha="center", fontsize=7.8, color=CORAL, fontweight="bold")
    ax1r.annotate("61.9% -> 25.7%\n(2.5x collapse!)", xy=(2025, 25.7), xytext=(2019.6, 29.0),
                  arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.4),
                  fontsize=7.8, fontweight="bold", color=CORAL)

    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="lower left", fontsize=7.3)
    ax1.set_title("(a) Forensic Discovery: Hardware Era Shift & RH Drift")

    # Panel B: v5 minus v4 Prediction Shifts on the 14 Unseen Test Stations (2024 & 2026)
    stations = [
        "CHAUX-DES-PRES (852m)",
        "LAQUEUILLE (1100m)",
        "LE PIN-AU-HARAS (204m)",
        "MIRECOURT (289m)",
        "PLOUDANIEL (85m)",
        "AUZEVILLE-TOL. (150m)",
        "PRIGONRIEUX (30m)",
        "MONTREUIL-B. (60m)",
        "MONS-EN-CH. (85m)",
        "ST-LAURENT-PR. (3m)",
        "AVIGNON (24m)",
        "BERGHEIM (309m)",
        "LE RHEU (34m)",
        "GRUISSAN (40m)",
    ]
    d24 = np.array([0.68, 0.41, 0.39, 0.25, 0.16, 0.32, 0.07, -0.06, -0.15, -0.21, -0.04, -0.09, -0.14, -0.17])
    d26 = np.array([0.18, 0.23, 0.27, 0.38, 0.38, 0.17, 0.24,  0.34,  0.17,  0.14, -0.11, -0.15, -0.13, -0.27])

    y = np.arange(len(stations))
    h = 0.36
    ax2.barh(y - h / 2, d24, height=h, color=DEEP_TEAL, label="2024 Shift (v5 - v4)")
    ax2.barh(y + h / 2, d26, height=h, color=CORAL, label="2026 Shift (v5 - v4)")
    ax2.axvline(0.0, color="#334155", linewidth=0.9)
    ax2.set_yticks(y)
    ax2.set_yticklabels(stations, fontsize=7.6)
    ax2.invert_yaxis()
    ax2.set_xlabel("Mean Daily LWD Shift: v5 Water-Lean minus v4 (hours)")
    ax2.set_title("(b) Physically Coherent Shifts Across 14 Unseen Test Stations")
    ax2.legend(loc="lower right", fontsize=7.8)

    fig.tight_layout(w_pad=2.2)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT_DIR, f"fig3_forensic_and_climate.{ext}"))
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    print("Successfully generated fig1, fig2, fig3 (PNG + PDF) in", OUT_DIR)
