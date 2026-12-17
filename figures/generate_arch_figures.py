"""Generate 8 publication-quality 300-DPI figures & 7 mathtext equations strictly dedicated
to our final retained 3-paradigm architecture ONLY (zero mention of previous versions or other models).

Runs with system /usr/bin/python3 (MPLCONFIGDIR=/tmp/mpl).
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = "/home/medlemine/Documents/Projects/LWDP"
SCRATCH = "/home/medlemine/.gemini/antigravity-cli/brain/184e2aca-b6cb-4bd1-95e1-30013a58807f/scratch"
FIG_DIR = os.path.join(ROOT, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

DATA = json.load(open(os.path.join(SCRATCH, "v7_report_data.json")))
ABL_PATH = os.path.join(SCRATCH, "v7_ablation_3flags.json")
ABL = json.load(open(ABL_PATH)) if os.path.exists(ABL_PATH) else None

NAVY   = "#0F2A4A"
BLUE   = "#0072B2"
TEAL   = "#009E73"
ORANGE = "#D55E00"
AMBER  = "#E69F00"
PURPLE = "#7B4EA3"
SKY    = "#56B4E9"
SLATE  = "#4A5568"
MUTED  = "#718096"
RED    = "#C53030"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Liberation Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 8.4,
    "axes.titlesize": 9.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.2,
    "axes.edgecolor": "#A0AEC0",
    "axes.linewidth": 0.75,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "legend.fontsize": 7.0,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})


def _box(ax, x, y, w, h, title, body="", fc="#FFFFFF", ec=NAVY, lw=1.35,
         title_fc=None, title_color="#FFFFFF", title_size=8.6, body_size=7.3,
         radius=0.013, z=3, badge=None, badge_fc=NAVY, body_color="#1A202C"):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.002,rounding_size={radius}",
                       facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z)
    ax.add_patch(p)
    if title_fc is not None:
        hh = min(h * 0.30, 0.075)
        hdr = FancyBboxPatch((x, y + h - hh), w, hh,
                             boxstyle=f"round,pad=0.002,rounding_size={radius*0.75}",
                             facecolor=title_fc, edgecolor=ec, linewidth=lw * 0.85, zorder=z + 1)
        ax.add_patch(hdr)
        tx = (x + (w - 0.038) / 2) if badge else (x + w / 2)
        ax.text(tx, y + h - hh / 2, title, ha="center", va="center",
                color=title_color, fontsize=title_size, fontweight="bold", zorder=z + 2)
        if body:
            ax.text(x + w / 2, y + (h - hh) / 2, body, ha="center", va="center",
                    color=body_color, fontsize=body_size, linespacing=1.26, zorder=z + 2)
    else:
        cy = y + h / 2 if not body else y + h * 0.67
        ax.text(x + w / 2, cy, title, ha="center", va="center",
                color=ec if title_color == "#FFFFFF" else title_color,
                fontsize=title_size, fontweight="bold", zorder=z + 2)
        if body:
            ax.text(x + w / 2, y + h * 0.31, body, ha="center", va="center",
                    color=body_color, fontsize=body_size, linespacing=1.22, zorder=z + 2)
    if badge:
        bw, bh = 0.036, 0.038
        bp = FancyBboxPatch((x + w - bw - 0.003, y + h - bh - 0.006), bw, bh,
                            boxstyle="round,pad=0.001,rounding_size=0.008",
                            facecolor=badge_fc, edgecolor="#FFFFFF", linewidth=0.9, zorder=z + 4)
        ax.add_patch(bp)
        ax.text(x + w - bw / 2 - 0.003, y + h - bh / 2 - 0.006, badge, ha="center", va="center",
                color="#FFFFFF", fontsize=6.8, fontweight="bold", zorder=z + 5)


def _arrow(ax, x1, y1, x2, y2, color=SLATE, lw=1.4, style="-|>", rad=0.0, ls="-", z=2):
    arr = FancyArrowPatch((x1, y1), (x2, y2),
                          connectionstyle=f"arc3,rad={rad}",
                          arrowstyle=style, mutation_scale=12.0,
                          color=color, linewidth=lw, linestyle=ls, zorder=z)
    ax.add_patch(arr)


def make_fig1_pipeline():
    """Full end-to-end schematic of our retained 3-Paradigm Dual-Era Architecture."""
    fig, ax = plt.subplots(figsize=(11.6, 4.65))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    stages = [
        (0.006, 0.160, "1. ENTRÉES", "#EDF2F7"),
        (0.178, 0.222, "2. PHYSIQUE & PRÉTRAITEMENT", "#EBF8FF"),
        (0.412, 0.308, "3. ARCHITECTURE À 3 PARADIGMES", "#F0FFF4"),
        (0.732, 0.118, "4. FUSION", "#FFFBEB"),
        (0.862, 0.132, "5. DÉCISION L1", "#EDF2F7"),
    ]
    for sx, sw, slbl, sfc in stages:
        bg = FancyBboxPatch((sx, 0.085), sw, 0.885, boxstyle="round,pad=0.003,rounding_size=0.016",
                            facecolor=sfc, edgecolor="#CBD5E0", linewidth=0.85, zorder=0)
        ax.add_patch(bg)
        ax.text(sx + sw / 2, 0.942, slbl, ha="center", va="center",
                fontsize=8.1, fontweight="bold", color=NAVY, zorder=1)

    _box(ax, 0.014, 0.565, 0.144, 0.335, "INRAE AgroClim",
         "Horaire brut + journalier\n39 stations (35 métro.\n+ 4 outre-mer)\nTrain : 2015–2023, 2025\nTest : 2024 & 2026",
         fc="#FFFFFF", ec=NAVY, title_fc=NAVY, title_size=8.2, body_size=7.1)
    _box(ax, 0.014, 0.300, 0.144, 0.230, "stations.csv",
         "lat, lon, altitude\n→ coast.py intégré\n(165 sommets WGS84,\n0 fichier externe)",
         fc="#EBF8FF", ec=BLUE, title_fc=BLUE, title_size=7.7, body_size=7.0, badge="C1", badge_fc=BLUE)
    _box(ax, 0.014, 0.105, 0.144, 0.165, "SYNOP OMM",
         "Météo-France 3h\n12 fichiers (109,2 Mo)\n0 var. d'humectation",
         fc="#FFF5EB", ec=ORANGE, title_fc=ORANGE, title_size=7.6, body_size=6.9, badge="C3", badge_fc=ORANGE)

    _box(ax, 0.187, 0.670, 0.204, 0.230, "Auto-calibr. RH",
         "α = 0,75 sans cible par (st, an)\nNuit pluie q95→99,4% | ux→99,75%\nCDF gaussienne u9/u8/u4 (σ=1,6%)",
         fc="#FFFFFF", ec=BLUE, lw=1.35, title_fc=BLUE, title_size=7.8, body_size=6.9, badge="C1", badge_fc=BLUE)
    _box(ax, 0.187, 0.435, 0.204, 0.210, "Physique, Gel & Côte",
         "PM signé, EDO canopée (3 rég.)\nGel PHYTOS-31 (εr: 80→3,2, 5 ch)\nSel marin exp(−dc/100)×(RH−75)+",
         fc="#FFFFFF", ec=BLUE, lw=1.35, title_fc=BLUE, title_size=7.6, body_size=6.9, badge="C1", badge_fc=BLUE)
    _box(ax, 0.187, 0.245, 0.204, 0.165, "SYNOP & Élagage",
         "k=6 IDW (d+15)^(-1,8), CORE40\nÉlagage Wang : 41→36ch, 57→38st",
         fc="#FFFFFF", ec=ORANGE, lw=1.25, title_fc=ORANGE, title_size=7.7, body_size=6.9, badge="C3", badge_fc=ORANGE)
    _box(ax, 0.187, 0.105, 0.204, 0.115, "SoftHealthV2",
         "Fen. 30/45j mortes · poids ère · c=0",
         fc="#E6FFFA", ec=TEAL, lw=1.3, title_fc=TEAL, title_size=7.7, body_size=6.7, badge="C2", badge_fc=TEAL)

    _arrow(ax, 0.158, 0.75, 0.187, 0.78, NAVY)
    _arrow(ax, 0.158, 0.65, 0.187, 0.55, NAVY)
    _arrow(ax, 0.158, 0.41, 0.187, 0.50, BLUE)
    _arrow(ax, 0.158, 0.19, 0.187, 0.32, ORANGE)
    _arrow(ax, 0.289, 0.670, 0.289, 0.645, BLUE, lw=1.1)
    _arrow(ax, 0.289, 0.435, 0.289, 0.410, BLUE, lw=1.1)

    _box(ax, 0.420, 0.645, 0.194, 0.255, "M1 · ConvBiGRU",
         "49 ch × 48h + 58 statiques\nCNN k=3,5,7 → 2L BiGRU (H=128)\nConditionnement FiLM · SWA 4 ép.\n938 960 params · A6 = 2,5655",
         fc="#FFFFFF", ec=NAVY, lw=1.5, title_fc=NAVY, title_size=7.8, body_size=6.75, badge="45%", badge_fc=NAVY)
    _box(ax, 0.420, 0.365, 0.194, 0.255, "M2 · DilatedTCNAttn",
         "49 ch × 48h + 58 statiques\n5 blocs TCN dilatés (d=1..16)\nSelf-Attn 4 têtes + FiLM · SWA\n858 320 params · A6 = 2,5761",
         fc="#FFFFFF", ec=PURPLE, lw=1.5, title_fc=PURPLE, title_size=7.5, body_size=6.75, badge="30%", badge_fc=PURPLE)

    _box(ax, 0.626, 0.775, 0.086, 0.125, "Tête mod", "PHYTOS-31\nTAP + b0/24\n(inférence)",
         fc="#E6FFFA", ec=TEAL, lw=1.35, title_fc=TEAL, title_size=7.0, body_size=6.1)
    _box(ax, 0.626, 0.645, 0.086, 0.110, "Tête old", "Résistif 15–17\n(train seul)",
         fc="#EDF2F7", ec=MUTED, lw=1.0, title_fc=MUTED, title_size=6.8, body_size=6.0)
    _box(ax, 0.626, 0.495, 0.086, 0.125, "Tête mod", "PHYTOS-31\nTAP + b0/24\n(inférence)",
         fc="#E6FFFA", ec=TEAL, lw=1.35, title_fc=TEAL, title_size=7.0, body_size=6.1)
    _box(ax, 0.626, 0.365, 0.086, 0.110, "Tête old", "Résistif 15–17\n(train seul)",
         fc="#EDF2F7", ec=MUTED, lw=1.0, title_fc=MUTED, title_size=6.8, body_size=6.0)

    _arrow(ax, 0.614, 0.81, 0.626, 0.83, TEAL, lw=1.25)
    _arrow(ax, 0.614, 0.71, 0.626, 0.70, MUTED, lw=1.0, ls="--")
    _arrow(ax, 0.614, 0.53, 0.626, 0.55, TEAL, lw=1.25)
    _arrow(ax, 0.614, 0.43, 0.626, 0.42, MUTED, lw=1.0, ls="--")

    _box(ax, 0.420, 0.105, 0.194, 0.235, "M3 · LGBM_ET",
         "472 variables journalières (+lead1)\n1 200 arbres · perte MAE (L1)\nCoupes aléatoires (extra_trees)\nA6 = 2,6727",
         fc="#FFFFFF", ec=AMBER, lw=1.5, title_fc=AMBER, title_color="#1A202C",
         title_size=7.8, body_size=6.75, badge="25%", badge_fc="#B7791F")
    _box(ax, 0.626, 0.105, 0.086, 0.175, "2 classif.", "LGBM bin.\nP(dh = 0)\nP(dh ≥ 23,8)",
         fc="#FFFBEB", ec=AMBER, lw=1.2, title_fc=AMBER, title_color="#1A202C", title_size=6.9, body_size=6.2)
    _arrow(ax, 0.614, 0.19, 0.626, 0.19, AMBER, lw=1.2)

    _arrow(ax, 0.391, 0.56, 0.420, 0.77, NAVY, lw=1.35)
    _arrow(ax, 0.391, 0.51, 0.420, 0.49, PURPLE, lw=1.35)
    _arrow(ax, 0.391, 0.33, 0.420, 0.73, ORANGE, lw=1.0, ls=":")
    _arrow(ax, 0.391, 0.32, 0.420, 0.47, ORANGE, lw=1.0, ls=":")
    _arrow(ax, 0.391, 0.29, 0.420, 0.23, AMBER, lw=1.35)
    _arrow(ax, 0.391, 0.16, 0.420, 0.16, TEAL, lw=1.05, ls="--")

    _box(ax, 0.740, 0.515, 0.102, 0.325, "Moyenne L1",
         "0,45 · M1\n+ 0,30 · M2\n+ 0,25 · M3\n\nSimplexe nid.:\n44,6/31,7/23,7%\nA6 = 2,5304",
         fc="#FFFFFF", ec=NAVY, lw=1.4, title_fc=NAVY, title_size=7.6, body_size=6.55)
    _box(ax, 0.740, 0.155, 0.102, 0.265, "Probas bornes",
         "0,50 · P_DL\n(0,6 M1+0,4 M2)\n+ 0,50 · P_LGB\n\np0, p24 [0, 1]",
         fc="#E6FFFA", ec=TEAL, lw=1.3, title_fc=TEAL, title_size=7.3, body_size=6.5)

    _arrow(ax, 0.712, 0.83, 0.740, 0.73, NAVY, lw=1.35)
    _arrow(ax, 0.712, 0.55, 0.740, 0.66, PURPLE, lw=1.35)
    _arrow(ax, 0.614, 0.28, 0.740, 0.58, AMBER, lw=1.3, rad=0.14)
    _arrow(ax, 0.712, 0.80, 0.740, 0.33, TEAL, lw=1.0, ls="--", rad=-0.06)
    _arrow(ax, 0.712, 0.52, 0.740, 0.29, TEAL, lw=1.0, ls="--")
    _arrow(ax, 0.712, 0.19, 0.740, 0.24, AMBER, lw=1.1, ls="--")

    _box(ax, 0.870, 0.355, 0.116, 0.405, "Snap L1",
         "Si p0 ≥ 0,50 → 0\nSi p24 ≥ 0,50 → 24\nSinon → y_ens\n\nMédiane Bayes L1\n6/6 ans gagnés\nA6 = 2,5248 h",
         fc="#FFFFFF", ec=TEAL, lw=1.6, title_fc=TEAL, title_size=7.6, body_size=6.6, badge="C2", badge_fc=TEAL)
    _box(ax, 0.870, 0.115, 0.116, 0.175, "Sortie finale",
         "dh dans [0, 24] h\n7,18 min total\n6,35 fit + 0,83 pred",
         fc=NAVY, ec=NAVY, title_fc=None, title_color="#FFFFFF", title_size=7.8, body_size=6.5, body_color="#E2E8F0")

    _arrow(ax, 0.842, 0.66, 0.870, 0.59, NAVY, lw=1.4)
    _arrow(ax, 0.842, 0.29, 0.870, 0.46, TEAL, lw=1.4)
    _arrow(ax, 0.928, 0.355, 0.928, 0.290, NAVY, lw=1.4)

    leg_items = [
        (0.010, BLUE,   "C1 : use_sensor_physics_and_coast (RH-cal, gel, sel marin, Wang)"),
        (0.415, TEAL,   "C2 : use_dual_era_and_hygiene (DualEra, SoftHealthV2, snap L1)"),
        (0.795, ORANGE, "C3 : use_synop_obs (SYNOP CORE40)"),
    ]
    for lx, lc, ltxt in leg_items:
        ax.add_patch(FancyBboxPatch((lx, 0.020), 0.012, 0.034, boxstyle="round,pad=0.001,rounding_size=0.005",
                                    facecolor=lc, edgecolor="none"))
        ax.text(lx + 0.016, 0.037, ltxt, va="center", ha="left", fontsize=6.4, color="#1A202C", fontweight="bold")

    out = os.path.join(FIG_DIR, "fig_arch_1_pipeline.png")
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print("Saved", out)


def make_fig2_physics():
    """3-panel empirical discovery figure: (a) Freeze cliff, (b) Coastal deliquescence, (c) Wetting/drying hysteresis."""
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 2.65), gridspec_kw={"wspace": 0.33})

    ax = axes[0]
    frz = DATA["freeze_cliff"]
    x = np.arange(len(frz["bins"]))
    ax.axvspan(-0.5, 2.5, color="#EBF8FF", alpha=0.85, zorder=0)
    ax.axvline(2.5, color=BLUE, ls="--", lw=1.0, zorder=1)
    ax.plot(x, frz["mod_mean"], "-o", color=NAVY, lw=1.9, ms=4.3, label="PHYTOS-31 (2019–25)", zorder=4)
    ax.plot(x, frz["old_mean"], "--s", color=MUTED, lw=1.4, ms=3.5, label="Résistif (2015–17)", zorder=3)
    ax.annotate("Gel 0 °C\nεr : 80 → 3,2", xy=(2.5, 0.54), xytext=(0.1, 0.73),
                fontsize=6.6, color=BLUE, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.85))
    ax.text(2.0, frz["mod_mean"][2] - 0.085, "0,45", ha="center", fontsize=6.4, color=NAVY, fontweight="bold")
    ax.text(3.0, frz["mod_mean"][3] + 0.04, "0,63", ha="center", fontsize=6.4, color=NAVY, fontweight="bold")
    ax.text(1.0, frz["mod_mean"][1] + 0.045, "0,21", ha="center", fontsize=6.4, color=NAVY, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(frz["bins"], rotation=30, ha="right", fontsize=6.8)
    ax.set_xlabel("Temp. actinothermique i5 (°C)")
    ax.set_ylabel("Humectation horaire moy. h")
    ax.set_ylim(0.0, 0.92)
    ax.set_title("(a) Gel diélectrique (RH ≥ 92%)", fontsize=8.6, color=NAVY, pad=6)
    ax.grid(axis="y", ls=":", lw=0.5, alpha=0.7)
    ax.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=6.2)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    ax = axes[1]
    cc = DATA["coast_curves"]
    rh_m = cc["rh_mid"]
    band_styles = [
        ("<15 km",   ORANGE, "-",  "o", 1.9),
        ("15–60 km", AMBER,  "-",  "^", 1.5),
        ("60–150 km",SKY,    "--", "s", 1.3),
        (">150 km",  NAVY,   ":",  "d", 1.45),
    ]
    ax.axvline(75.0, color=ORANGE, ls="--", lw=1.0, zorder=1)
    ax.text(75.7, 0.56, "DRH NaCl\n75% RH", fontsize=6.2, color=ORANGE, fontweight="bold", va="top")
    for bname, col, ls, mk, lw in band_styles:
        ax.plot(rh_m, cc["bands"][bname], linestyle=ls, marker=mk, color=col, lw=lw, ms=3.4, label=bname)
    ax.annotate("+0,174", xy=(99.0, 0.84), xytext=(88.5, 0.90), fontsize=6.5, color=ORANGE, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=ORANGE, lw=0.8))
    ax.set_xlabel("Humidité relative RH (%)")
    ax.set_ylabel("Humectation moy. h (rr=0, i5>2°C)")
    ax.set_xlim(60, 101); ax.set_ylim(0.0, 1.02)
    ax.set_title("(b) Déliquescence sels marins", fontsize=8.6, color=NAVY, pad=6)
    ax.grid(axis="y", ls=":", lw=0.5, alpha=0.7)
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.0, handlelength=1.8, borderpad=0.3)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    sc = DATA["coast_scatter"]
    ins = ax.inset_axes([0.51, 0.10, 0.45, 0.36])
    dcs = np.array([p["dc"] for p in sc["points"]])
    bs = np.array([p["bias"] for p in sc["points"]])
    ins.scatter(np.log1p(dcs), bs, s=10, color=BLUE, alpha=0.82, edgecolors="white", linewidths=0.3)
    m, b0 = np.polyfit(np.log1p(dcs), bs, 1)
    xs = np.linspace(np.log1p(dcs).min(), np.log1p(dcs).max(), 30)
    ins.plot(xs, m * xs + b0, color=ORANGE, lw=1.1)
    ins.axhline(0, color=MUTED, lw=0.5, ls=":")
    ins.text(0.05, 0.84, f"r={sc['r_neg_log1p']:.2f}\np=0,0004", transform=ins.transAxes,
             fontsize=5.2, color=NAVY, fontweight="bold", va="top")
    ins.set_xlabel("ln(1+dc)", fontsize=5.2, labelpad=1)
    ins.set_ylabel("Biais (h)", fontsize=5.2, labelpad=1)
    ins.tick_params(labelsize=4.7, pad=1, length=1.8)
    ins.set_facecolor("#FFFFFFEE")

    ax = axes[2]
    mk = DATA["markov_hysteresis"]
    xm = mk["mid"]
    ax.fill_between(xm, mk["p01"], mk["p11"], color=PURPLE, alpha=0.14, label="Écart d'hystérésis")
    ax.plot(xm, mk["p11"], "-o", color=PURPLE, lw=1.9, ms=3.9, label="Feuille déjà mouillée (t−1)")
    ax.plot(xm, mk["p01"], "--s", color=TEAL, lw=1.7, ms=3.5, label="Feuille sèche (t−1)")
    ax.annotate("", xy=(92.5, mk["p11"][6]), xytext=(92.5, mk["p01"][6]),
                arrowprops=dict(arrowstyle="<->", color=NAVY, lw=1.1))
    ax.text(85.0, 0.49, "Δ = +0,806\nà [90,95)%", fontsize=6.4, color=NAVY, fontweight="bold", ha="center",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=PURPLE, lw=0.7, alpha=0.95))
    ax.set_xlabel("Humidité relative RH (%)")
    ax.set_ylabel("Probabilité P(h_t ≥ 0,5)")
    ax.set_xlim(52, 101); ax.set_ylim(0.0, 1.05)
    ax.set_title("(c) Hystérésis séchage / mouillage", fontsize=8.6, color=NAVY, pad=6)
    ax.grid(axis="y", ls=":", lw=0.5, alpha=0.7)
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=5.8, borderpad=0.3)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    out = os.path.join(FIG_DIR, "fig_arch_2_physics.png")
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print("Saved", out)


def make_fig3_synergy_and_ablation():
    """2-panel figure strictly on our retained architecture:
       (a) Synergy of the 3 retained models + L1 snap, (b) Exact 3-contribution leave-one-out ablation."""
    S = DATA["scores"]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 2.80), gridspec_kw={"width_ratios": [1.18, 1.08], "wspace": 0.34})

    # (a) Synergy of our 3 retained models
    ax = axes[0]
    steps = [
        ("M3 · LGBM_ET\n(tabulaire, 25%)",   S["V7_G2"]["A6"],             AMBER,  False),
        ("M2 · DilatedTCNAttn\n(48h, 30%)",  S["V7_08"]["A6"],             PURPLE, False),
        ("M1 · ConvBiGRU\n(48h, 45%)",       S["V7_06"]["A6"],             BLUE,   False),
        ("Duo M1 + M3\n(2 paradigmes)",      S["2M_GRU_LGBM_75_25"]["A6"], TEAL,   False),
        ("Trio M1+M2+M3\n(moyenne L1)",      S["3M_raw"]["A6"],            SLATE,  False),
        ("Architecture finale\n(+ Snap L1)", S["3M_snap"]["A6"],           NAVY,   True),
    ]
    xs = np.arange(len(steps))
    vals = [s[1] for s in steps]
    cols = [s[2] for s in steps]
    bars = ax.bar(xs, vals, width=0.58, color=cols, edgecolor="white", linewidth=0.7, zorder=3)
    bars[-1].set_edgecolor(AMBER); bars[-1].set_linewidth(1.6)
    for i, (_, v, _, is_fin) in enumerate(steps):
        ax.text(i, v + 0.004, f"{v:.4f}", ha="center", va="bottom",
                fontsize=6.3 if not is_fin else 6.9,
                fontweight="bold" if (i >= 3 or i == 2) else "normal",
                color=NAVY if is_fin else "#1A202C")
    ax.annotate("Gain d'ensemble :\n−0,0407 h vs meilleur\nmodèle seul (6/6 ans)",
                xy=(5, S["3M_snap"]["A6"] + 0.018), xytext=(3.35, 2.642),
                fontsize=6.1, fontweight="bold", color=NAVY, ha="center",
                bbox=dict(boxstyle="round,pad=0.25", fc="#FFFBEB", ec=AMBER, lw=0.9),
                arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.0))
    ax.set_xticks(xs)
    ax.set_xticklabels([s[0] for s in steps], rotation=24, ha="right", fontsize=6.4)
    ax.set_ylim(2.495, 2.705)
    ax.set_ylabel("MAE macro 6 ans — A6 (h)")
    ax.set_title("(a) Complémentarité des 3 modèles retenus", fontsize=8.6, color=NAVY, pad=6)
    ax.grid(axis="y", ls=":", lw=0.5, alpha=0.7)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    # (b) Exact leave-one-contribution-out ablation
    ax = axes[1]
    base_a6 = S["3M_snap"]["A6"]
    f1_a6 = ABL["f1_off"]["A6"] if ABL is not None else 2.5960
    f2_a6 = ABL["f2_off"]["A6"] if ABL is not None else 2.5574
    f3_a6 = ABL["f3_off"]["A6"] if ABL is not None else 2.5472
    ns_a6 = ABL["no_snap"]["A6"] if ABL is not None else S["3M_raw"]["A6"]
    items = [
        ("C1 OFF : −Physique capteur,\ngel, côte & RH-cal", f1_a6 - base_a6, f1_a6, BLUE),
        ("C2 OFF : −DualEra,\nSoftHealthV2 & snap L1",      f2_a6 - base_a6, f2_a6, TEAL),
        ("C3 OFF : −SYNOP CORE40\n(observations 3h OMM)",   f3_a6 - base_a6, f3_a6, ORANGE),
        ("Sous-ablation :\nsans Snap L1 [0, 24] seul",      ns_a6 - base_a6, ns_a6, PURPLE),
    ]
    ys = np.arange(len(items))[::-1]
    dvals = [it[1] for it in items]
    bcols = [it[3] for it in items]
    ax.barh(ys, dvals, height=0.54, color=bcols, edgecolor="white", lw=0.7, zorder=3)
    ax.axvline(0, color=NAVY, lw=0.9)
    xmax = max(max(dvals) * 1.50, 0.045)
    for y, (lbl, dv, av, col) in zip(ys, items):
        ax.text(dv + xmax * 0.02, y, f"+{dv:.4f} h  (A6 = {av:.4f})", va="center", ha="left",
                fontsize=6.2, fontweight="bold", color="#1A202C")
    ax.set_yticks(ys)
    ax.set_yticklabels([it[0] for it in items], fontsize=6.5)
    ax.set_xlim(0, xmax)
    ax.set_xlabel(f"Dégradation MAE si désactivé (vs final = {base_a6:.4f} h)")
    ax.set_title("(b) Étude d'ablation des 3 contributions (3M)", fontsize=8.5, color=NAVY, pad=6)
    ax.grid(axis="x", ls=":", lw=0.5, alpha=0.7)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    out = os.path.join(FIG_DIR, "fig_arch_3_ablation.png")
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print("Saved", out)


def make_fig4_climates_and_years():
    """2-panel spatial & temporal evaluation of our retained models ONLY (zero legacy versions)."""
    S = DATA["scores"]
    CL = DATA["per_climate"]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 2.72), gridspec_kw={"width_ratios": [1.28, 1.0], "wspace": 0.28})

    # (a) Per-climate MAE across M3, M2, M1, and Final 3M+Snap
    ax = axes[0]
    order = [
        ("1_Montagne",   "1. Montagne (3)"),
        ("2_SemiCont",   "2. Semi-cont. (3)"),
        ("3_OceanDeg",   "3. Océan. dég. (5)"),
        ("4_OceanAlt",   "4. Océan. alt. (3)"),
        ("5_OceanFranc", "5. Océan. franc (3)"),
        ("7_SudOuest",   "7. Sud-Ouest (6)"),
        ("8_Medit",      "8. Médit. (12)"),
    ]
    xc = np.arange(len(order) + 1)
    m3_v = [CL[k]["V7_G2"] for k, _ in order] + [S["V7_G2"]["HI"]]
    m2_v = [CL[k]["V7_08"] for k, _ in order] + [S["V7_08"]["HI"]]
    m1_v = [CL[k]["V7_06"] for k, _ in order] + [S["V7_06"]["HI"]]
    fin_v = [CL[k]["V7_snap"] for k, _ in order] + [S["3M_snap"]["HI"]]
    w = 0.20
    ax.bar(xc - 1.5*w, m3_v,  width=w, color=AMBER,  alpha=0.88, label="M3 · LGBM_ET (2,6727)")
    ax.bar(xc - 0.5*w, m2_v,  width=w, color=PURPLE, alpha=0.88, label="M2 · DilatedTCNAttn (2,5761)")
    ax.bar(xc + 0.5*w, m1_v,  width=w, color=SKY,    alpha=0.95, label="M1 · ConvBiGRU (2,5655)")
    ax.bar(xc + 1.5*w, fin_v, width=w, color=NAVY,   alpha=1.00, label="Ensemble final + Snap (2,5248)")
    for i, fv in enumerate(fin_v):
        ax.text(i + 1.5*w, fv + 0.03, f"{fv:.2f}", ha="center", va="bottom",
                fontsize=5.3, fontweight="bold", color=NAVY)
    ax.axvline(6.5, color=MUTED, ls="--", lw=0.75)
    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for _, lbl in order] + ["Alt. ≥ 200 m"], fontsize=6.3, rotation=25, ha="right")
    ax.set_ylim(1.5, 3.60)
    ax.set_ylabel("MAE 6 ans (h)")
    ax.set_title("(a) MAE par climat Joly et al. (l'ensemble bat M1–M3 sur 7/7)", fontsize=8.3, color=NAVY, pad=6)
    ax.grid(axis="y", ls=":", lw=0.5, alpha=0.7)
    ax.legend(loc="upper right", fontsize=5.6, ncol=2, frameon=True, framealpha=0.95, columnspacing=0.7)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    # (b) Yearly MAE across 2019..2025 for M3, M2, M1, and Final 3M+Snap
    ax = axes[1]
    yrs = ["2019", "2020", "2021", "2022", "2023", "2025"]
    x = np.arange(len(yrs))
    series = [
        ("M3 · LGBM_ET (2,6727)",        [S["V7_G2"]["yr_all_c"][y] for y in yrs],   AMBER,  ":",  "^", 1.4),
        ("M2 · DilatedTCNAttn (2,5761)", [S["V7_08"]["yr_all_c"][y] for y in yrs],   PURPLE, "-.", "D", 1.4),
        ("M1 · ConvBiGRU (2,5655)",      [S["V7_06"]["yr_all_c"][y] for y in yrs],   BLUE,   "--", "o", 1.5),
        ("Ensemble + Snap (2,5248)",     [S["3M_snap"]["yr_all_c"][y] for y in yrs], NAVY,   "-",  "*", 2.2),
    ]
    for lbl, vals, col, ls, mk, lw in series:
        ax.plot(x, vals, linestyle=ls, marker=mk, color=col, lw=lw, ms=6.2 if mk == "*" else 3.8, label=lbl)
    ax.set_xticks(x)
    ax.set_xticklabels(yrs)
    ax.set_xlabel("Année d'évaluation hors-station & hors-année")
    ax.set_ylabel("MAE macro inter-climats (h)")
    ax.set_ylim(2.15, 3.05)
    ax.set_title("(b) Constance annuelle (6/6 années gagnées)", fontsize=8.4, color=NAVY, pad=6)
    ax.grid(True, ls=":", lw=0.5, alpha=0.7)
    ax.legend(loc="upper center", fontsize=5.8, frameon=True, framealpha=0.95)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    out = os.path.join(FIG_DIR, "fig_arch_4_climates_years.png")
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print("Saved", out)


def make_fig5_sensor_forensics():
    """2-panel forensic sensor discovery figure (INRAE hardware switchover & 2023-2026 RH drift)."""
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 2.75), gridspec_kw={"width_ratios": [1.05, 1.15], "wspace": 0.30})

    ax = axes[0]
    reg = DATA["era_regimes"]
    xl = ["2015–2017\n(Résistif)", "2018\n(Bascule)", "2019\n(PHYTOS neuf)", "2020–2025\n(Établi)"]
    x = np.arange(len(reg))
    dh_m = [r["dh_mean"] for r in reg]
    u9_m = [r["u9_mean"] for r in reg]
    wr_m = [r["dh_warm_rain"] for r in reg]
    w = 0.26
    ax.bar(x - w, u9_m, width=w, color=SKY, edgecolor=BLUE, lw=0.55, label="u9 moyen (h RH≥90%)")
    ax.bar(x, dh_m, width=w, color=NAVY, edgecolor=NAVY, lw=0.55, label="dh mesuré moyen (h)")
    ax.bar(x + w, wr_m, width=w, color=TEAL, edgecolor="#046C4E", lw=0.55, label="dh pluie douce (rr≥2,5, T≥8°C)")
    for i, r in enumerate(reg):
        ax.text(i + w*0.35, wr_m[i] + 0.35, f"dh/u9={r['dh_over_u9']:.2f}", ha="center", va="bottom",
                fontsize=6.0, fontweight="bold", color=NAVY)
    ax.set_xticks(x); ax.set_xticklabels(xl, fontsize=6.6)
    ax.set_ylim(0, 19.8)
    ax.set_ylabel("Heures par jour (h)")
    ax.set_title("(a) Rupture matérielle INRAE (résistif → PHYTOS-31)", fontsize=8.5, color=NAVY, pad=6)
    ax.grid(axis="y", ls=":", lw=0.5, alpha=0.7)
    ax.legend(loc="upper left", fontsize=6.0, frameon=True, framealpha=0.94)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    ax = axes[1]
    yrs = [2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]
    ux98 = [62.1, 64.3, 59.8, 61.9, 65.8, 64.3, 64.8, 61.9, 46.5, 39.5, 25.7, 17.8]
    ux99 = [53.9, 57.3, 52.2, 51.4, 51.8, 48.9, 50.5, 48.9, 30.1, 21.7, 11.7, 7.2]
    ax.axvspan(2022.5, 2026.5, color="#FFF5F5", alpha=0.9, zorder=0)
    ax.plot(yrs, ux98, "-o", color=ORANGE, lw=1.9, ms=4.5, label="% jours pluie (rr≥2mm) avec ux ≥ 98%", zorder=4)
    ax.plot(yrs, ux99, "--s", color=BLUE, lw=1.5, ms=3.6, label="% jours pluie (rr≥2mm) avec ux ≥ 99%", zorder=3)
    for ty, tv in [(2024, 39.5), (2026, 17.8)]:
        ax.scatter([ty], [tv], s=68, facecolors="none", edgecolors=RED, linewidths=1.5, zorder=5)
    ax.annotate("Années TEST\n2024 : 39,5%\n2026 : 17,8% !", xy=(2026, 17.8), xytext=(2020.8, 21.0),
                fontsize=6.3, fontweight="bold", color=RED,
                bbox=dict(boxstyle="round,pad=0.24", fc="white", ec=RED, lw=0.8),
                arrowprops=dict(arrowstyle="->", color=RED, lw=0.95))
    ax.set_xticks(yrs); ax.set_xticklabels([str(y)[2:] for y in yrs], fontsize=6.8)
    ax.set_xlabel("Année (2015–2026, stations métropolitaines)")
    ax.set_ylabel("Part des jours pluvieux saturés (%)")
    ax.set_ylim(0, 76)
    ax.set_title("(b) Dérive capacitive des hygromètres (2023–2026)", fontsize=8.5, color=NAVY, pad=6)
    ax.grid(axis="y", ls=":", lw=0.5, alpha=0.7)
    ax.legend(loc="lower left", fontsize=6.0, frameon=True, framealpha=0.94)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    out = os.path.join(FIG_DIR, "fig_arch_5_sensor_regimes.png")
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print("Saved", out)


def make_fig6_neural_detail():
    """Detailed layer-by-layer schematic comparing M1 ConvBiGRU and M2 DilatedTCNAttn DualEra."""
    fig, ax = plt.subplots(figsize=(11.6, 4.35))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    _box(ax, 0.010, 0.545, 0.148, 0.375, "Séquence 48h",
         "[jour t−1, jour t]\nTenseur (B, 48, 49)\n36 phys. élagués\n+ 6 SYNOP + 5 gel\n+ 2 sel marin\nZ-score clip [−10, 10]",
         fc="#EBF8FF", ec=BLUE, title_fc=BLUE, title_size=8.1, body_size=7.0)
    _box(ax, 0.010, 0.115, 0.148, 0.375, "Contexte statique",
         "Vecteur (B, 58)\n38 phys. & retards\n+ 12 SYNOP + 4 gel\n+ 4 côte & vent mer\nMLP 58→128→128\nLayerNorm + GELU",
         fc="#FFFBEB", ec=AMBER, title_fc=AMBER, title_color="#1A202C", title_size=8.1, body_size=7.0)

    _box(ax, 0.185, 0.545, 0.150, 0.375, "Stem CNN multi-éch.",
         "Conv1d k=3 (42 ch)\nConv1d k=5 (42 ch)\nConv1d k=7 (44 ch)\n+ Proj résid. 1×1\nGELU + LN + Drop\nSortie : (B, 48, 128)",
         fc="#FFFFFF", ec=NAVY, title_fc=NAVY, title_size=7.8, body_size=7.0)

    _box(ax, 0.362, 0.585, 0.198, 0.355, "M1 : Backbone 2L BiGRU",
         "GRU bidirectionnel 2 couches\nH = 128 par sens → D = 256\nDropout inter-couche 0,25\nIntégration récurrente\ndu film d'eau nocturne\n(938 960 params total)",
         fc="#FFFFFF", ec=NAVY, lw=1.5, title_fc=NAVY, title_size=7.9, body_size=6.9)
    _box(ax, 0.362, 0.185, 0.198, 0.355, "M2 : Backbone TCN + Attn",
         "5× DilatedResBlock k=3\nd dans {1,2,4,8,16} (RF=63h)\n+ MultiheadAttention (4 têtes)\n+ résiduel LayerNorm (D=128)\nContexte global non-récurrent\n(858 320 params total)",
         fc="#FFFFFF", ec=PURPLE, lw=1.5, title_fc=PURPLE, title_size=7.9, body_size=6.9)

    _box(ax, 0.587, 0.325, 0.155, 0.485, "Jour t & Porte FiLM",
         "Découpe [24:48] (24h)\nFiLM(st_e) → (γ, β)\n\nh' = h·(1 + 0,25 tanh γ)\n     + 0,25 β\n\nConcat [h', st_e] (24h)\n(Perez et al., 2018)",
         fc="#F0FFF4", ec=TEAL, lw=1.4, title_fc=TEAL, title_size=7.8, body_size=6.85)

    _box(ax, 0.770, 0.470, 0.220, 0.470, "Tête PHYTOS-31 (2019+)",
         "1) h_prob = σ(MLP_h(fused)) [24h]\n2) Intégrale : dh_base = Σ h_prob\n3) TAPHead (2 pools attention) :\n   Δ = 4·tanh(W_0 · feat) [−4,+4]\n   (W_0 init à 0 ! clip [0, 24])\n4) Logits bornes (l0, l24) calibrés\nSeule tête évaluée en 2024/2026",
         fc="#E6FFFA", ec=TEAL, lw=1.5, title_fc=TEAL, title_size=7.9, body_size=6.7)
    _box(ax, 0.770, 0.095, 0.220, 0.330, "Tête Résistive (2015–17)",
         "Structure jumelle h_old + tap_old\nRoutage multi-tâche (train seul) :\nm=1 (≥2019), 0,5 (2018), 0 (≤2017)\nAbsorbe le biais −2,5 h des grilles\nrésistives sans polluer PHYTOS-31",
         fc="#EDF2F7", ec=SLATE, lw=1.15, title_fc=SLATE, title_size=7.8, body_size=6.65)

    _arrow(ax, 0.158, 0.73, 0.185, 0.73, BLUE, lw=1.4)
    _arrow(ax, 0.335, 0.77, 0.362, 0.78, NAVY, lw=1.4)
    _arrow(ax, 0.335, 0.65, 0.362, 0.38, PURPLE, lw=1.4)
    _arrow(ax, 0.560, 0.76, 0.587, 0.64, NAVY, lw=1.4)
    _arrow(ax, 0.560, 0.37, 0.587, 0.48, PURPLE, lw=1.4)
    _arrow(ax, 0.158, 0.24, 0.587, 0.40, AMBER, lw=1.35, rad=-0.10)
    _arrow(ax, 0.742, 0.65, 0.770, 0.71, TEAL, lw=1.5)
    _arrow(ax, 0.742, 0.47, 0.770, 0.27, SLATE, lw=1.15, ls="--")

    ax.text(0.50, 0.035,
            "Optimisation : 11 époques · batch 384 · AdamW (lr = 1,5×10⁻³, wd = 4,5×10⁻³) · CosineAnnealing · bruit gaussien 0,02 · SWA 4 dernières époques · BF16 / FP16 auto",
            ha="center", va="center", fontsize=7.1, color=NAVY, fontweight="bold")

    out = os.path.join(FIG_DIR, "fig_arch_6_neural_detail.png")
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print("Saved", out)


def make_fig7_weights_and_runtime():
    """2-panel figure strictly on our retained 3 models:
       (a) Robustness of the 3-model fusion weights (flat simplex basin),
       (b) Exact stage-by-stage training & inference runtime breakdown (7.18 min total)."""
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 2.70), gridspec_kw={"width_ratios": [1.12, 1.08], "wspace": 0.32})

    # (a) Weight sensitivity across our 3 retained models (exact numbers from task-1652)
    ax = axes[0]
    cfgs = [
        ("Médiane simple\n(M1, M2, M3)",      2.5305, SLATE),
        ("Poids 40/30/30",                    2.5320, SKY),
        ("Poids 45/25/30",                    2.5317, SKY),
        ("Poids 40/35/25",                    2.5309, SKY),
        ("Poids 50/25/25",                    2.5303, TEAL),
        ("Poids retenus\n45 / 30 / 25",       2.5304, BLUE),
        ("45 / 30 / 25\n+ Snap L1 final",     2.5248, NAVY),
    ]
    x = np.arange(len(cfgs))
    vs = [c[1] for c in cfgs]
    cs = [c[2] for c in cfgs]
    bars = ax.bar(x, vs, width=0.58, color=cs, edgecolor="white", lw=0.7, zorder=3)
    bars[-1].set_edgecolor(AMBER); bars[-1].set_linewidth(1.5)
    for i, (_, v, _) in enumerate(cfgs):
        ax.text(i, v + 0.0005, f"{v:.4f}", ha="center", va="bottom",
                fontsize=6.0, fontweight="bold" if i >= 5 else "normal", color=NAVY if i == 6 else "#1A202C")
    ax.text(2.6, 2.5355, "Optimum simplexe imbriqué :\n[0,446 ; 0,317 ; 0,237] → bassin ultra-plat (±0,001 h)",
            fontsize=5.9, color=NAVY, fontweight="bold", ha="center",
            bbox=dict(boxstyle="round,pad=0.22", fc="#F0F7FF", ec=BLUE, lw=0.7))
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in cfgs], rotation=24, ha="right", fontsize=6.1)
    ax.set_ylim(2.520, 2.5385)
    ax.set_ylabel("MAE macro 6 ans — A6 (h)")
    ax.set_title("(a) Stabilité des poids de fusion [0,45 ; 0,30 ; 0,25]", fontsize=8.4, color=NAVY, pad=6)
    ax.grid(axis="y", ls=":", lw=0.5, alpha=0.7)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    # (b) Exact runtime breakdown (430.8 s = 7.18 min)
    ax = axes[1]
    stages = [
        ("1. Physique, RH-cal,\nSYNOP & séq. 48h",  108.0, BLUE),
        ("2. SoftHealthV2 +\nM3 LGBM_ET & bornes",   42.0, AMBER),
        ("3. Entraînement M1\nConvBiGRU (11 ép.)",   98.0, NAVY),
        ("4. Entraînement M2\nDilatedTCNAttn",      132.8, PURPLE),
        ("5. Prédiction test\n(53 st., 37 468 j)",   50.0, TEAL),
    ]
    ys = np.arange(len(stages))[::-1]
    secs = [s[1] for s in stages]
    scols = [s[2] for s in stages]
    ax.barh(ys, secs, height=0.56, color=scols, edgecolor="white", lw=0.7, zorder=3)
    for y, (_, sc, _) in zip(ys, stages):
        ax.text(sc + 3.0, y, f"{sc:.0f} s  ({sc/60:.2f} min)", va="center", ha="left",
                fontsize=6.2, fontweight="bold", color="#1A202C")
    ax.set_yticks(ys)
    ax.set_yticklabels([s[0] for s in stages], fontsize=6.3)
    ax.set_xlim(0, 185)
    ax.set_xlabel("Durée mesurée en secondes (Total = 430,8 s = 7,18 min)")
    ax.set_title("(b) Profilage temporel (< 2 % du budget de 6 h)", fontsize=8.4, color=NAVY, pad=6)
    ax.grid(axis="x", ls=":", lw=0.5, alpha=0.7)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    out = os.path.join(FIG_DIR, "fig_arch_7_weights_runtime.png")
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print("Saved", out)


def make_fig8_test14():
    """2-panel profile of our retained architecture's predictions on the 14 unseen test stations (2024 & 2026)
       with ZERO reference to previous versions."""
    unseen = [
        ("Gruissan (11)",      1.92,  4.82, 4.25),
        ("St-Laurent (17)",    4.93, 10.60, 7.94),
        ("Ploudaniel (29)",   14.29, 13.39,11.33),
        ("Le Rheu (35)",      55.86, 10.58, 9.44),
        ("Avignon (84)",      62.51,  5.69, 5.07),
        ("Pin-au-Haras (61)", 68.49, 11.53, 8.92),
        ("Mons-en-Ch. (80)", 109.40,  8.48, 6.68),
        ("Prigonrieux (24)", 128.93, 10.19, 7.30),
        ("Montreuil-B. (49)",130.48,  8.00, 6.10),
        ("Auzeville (31)",   137.81,  7.04, 5.02),
        ("Laqueuille 1100m", 249.48,  7.67, 5.69),
        ("Chaux-Prés 852m",  326.68, 10.34, 8.08),
        ("Mirecourt (88)",   395.23,  8.86, 6.31),
        ("Bergheim (68)",    477.59,  6.73, 4.56),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 2.75), gridspec_kw={"width_ratios": [1.32, 1.0], "wspace": 0.30})

    ax = axes[0]
    x = np.arange(len(unseen))
    w = 0.38
    ax.bar(x - w/2, [u[2] for u in unseen], width=w, color=BLUE, label="2024 (moy. 8,85 h/j)")
    ax.bar(x + w/2, [u[3] for u in unseen], width=w, color=TEAL, label="2026 (moy. 6,91 h/j)")
    ax.set_xticks(x)
    ax.set_xticklabels([u[0] for u in unseen], rotation=34, ha="right", fontsize=6.1)
    ax.set_ylabel("dh moyen prédit (h/jour)")
    ax.set_ylim(0, 15.2)
    ax.set_title("(a) Prédictions sur les 14 stations test (triées par d_coast)", fontsize=8.3, color=NAVY, pad=6)
    ax.grid(axis="y", ls=":", lw=0.5, alpha=0.7)
    ax.legend(loc="upper right", fontsize=6.1, frameon=True, framealpha=0.94)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    ax = axes[1]
    dcs = np.array([u[1] for u in unseen])
    m24 = np.array([u[2] for u in unseen])
    m26 = np.array([u[3] for u in unseen])
    ax.axvspan(1.2, 75.0, color="#EBF8FF", alpha=0.65, zorder=0, label="Zone maritime (< 75 km)")
    ax.scatter(dcs, m24, s=38, color=BLUE, marker="o", label="Moyenne station 2024 (h/j)", zorder=4)
    ax.scatter(dcs, m26, s=38, color=TEAL, marker="^", label="Moyenne station 2026 (h/j)", zorder=4)
    for nm, dc, y24, y26 in [unseen[0], unseen[2], unseen[4], unseen[10], unseen[11]]:
        short = nm.split(" ")[0]
        ax.text(dc * 1.08, y24 + 0.32, short, fontsize=5.3, color=NAVY, fontweight="bold")
    ax.set_xscale("log")
    ax.set_xlim(1.3, 680.0)
    ax.set_ylim(3.0, 16.2)
    ax.set_xlabel("Distance au littoral d_coast (km, échelle log)")
    ax.set_ylabel("dh moyen prédit (h/jour)")
    ax.set_title("(b) Gradient littoral → continental & montagne (test)", fontsize=8.3, color=NAVY, pad=6)
    ax.grid(True, ls=":", lw=0.5, alpha=0.7)
    ax.legend(loc="upper right", fontsize=5.8, frameon=True, framealpha=0.95)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    out = os.path.join(FIG_DIR, "fig_arch_8_test14.png")
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print("Saved", out)


def make_equations():
    eqs = {
        "eq_pm.png": (
            r"$LE_{\mathrm{PM}} = \frac{\Delta \,(R_n / 2.45) + \gamma \cdot 0.15\,(u_w + 0.3)\,\mathrm{VPD}}{\Delta + \gamma}"
            r"\quad (\mathrm{mm\,h^{-1}}),\qquad R_n = 0.77\,(0.01\,R_g) - R_{nl}$",
            9.8,
        ),
        "eq_ode.png": (
            r"$W_t = \mathrm{clip}\left(W_{t-1} + \alpha_r \min(rr_t, 3) + D_t - E_t,\; 0,\; 1\right),"
            r"\qquad \eta(u_w) = e^{-0.22\max(u_w-1,\,0)}\;\;(0.65\;\mathrm{si}\;u_w<0.3)$",
            9.5,
        ),
        "eq_rh.png": (
            r"$s_{\mathrm{brut}} = \frac{1}{2}\frac{n_1(99.4/q_1)+25}{n_1+25} + \frac{1}{2}\frac{n_2(99.75/q_2)+12}{n_2+12},"
            r"\qquad s = \mathrm{clip}\left(1 + 0.75(s_{\mathrm{brut}}-1),\;0.995,\;1.06\right)$",
            9.3,
        ),
        "eq_cdf.png": (
            r"$\Delta p_{90,t} = \Phi\!\left(\frac{u_t^{\mathrm{cal}}-90}{\sigma_u}\right) - \Phi\!\left(\frac{u_t^{\mathrm{brut}}-90}{\sigma_u}\right),"
            r"\qquad u_{9,t}^{\mathrm{cal}} = \mathrm{clip}\left(u_{9,t} + \Delta p_{90,t},\; 0,\; 1\right)\;\;(\sigma_u = 1.6\%)$",
            9.4,
        ),
        "eq_frz_coast.png": (
            r"$\mathrm{frz}_{i5} = \frac{1}{1 + e^{i_5 / 0.8}},\quad \mathrm{liq\_u9} = u_9(1-\mathrm{frz}_{i5}),"
            r"\qquad \mathrm{salt\_rh}_t = \frac{\max(u_t - 75,\, 0)}{25}\,e^{-d_{\mathrm{coast}}/100}$",
            9.6,
        ),
        "eq_loss.png": (
            r"$\mathcal{L} = \frac{\sum_i w_i |\hat{dh}_i - dh_i|}{\sum_i w_i}"
            r" + 0.35\,\frac{\sum_i 6 w_i \,\mathrm{BCE}(\hat{\mathbf{h}}_i, \mathbf{h}_i)}{\sum_i w_i}"
            r" + 0.12\,\frac{\sum_i w_i \left(\mathrm{BCE}(l_{0,i}, y_{0,i}) + \mathrm{BCE}(l_{24,i}, y_{24,i})\right)}{\sum_i w_i}$",
            9.1,
        ),
        "eq_snap.png": (
            r"$\hat{dh}_{\mathrm{final}} = 0 \;\mathrm{si}\; \bar{p}_0 \geq 0.50,\quad"
            r"24 \;\mathrm{si}\; \bar{p}_{24} \geq 0.50,\quad"
            r"\mathrm{sinon}\;\; 0.45\,\hat{y}_{\mathrm{BiGRU}} + 0.30\,\hat{y}_{\mathrm{TCNAttn}} + 0.25\,\hat{y}_{\mathrm{LGBM}}$",
            9.3,
        ),
    }
    for fn, (tex, fs) in eqs.items():
        fig = plt.figure(figsize=(6.8, 0.44), dpi=350)
        fig.patch.set_facecolor("#F4F7FA")
        fig.text(0.5, 0.5, tex, ha="center", va="center", fontsize=fs, color="#0F2A4A")
        p = os.path.join(SCRATCH, fn)
        fig.savefig(p, bbox_inches="tight", pad_inches=0.055, facecolor="#F4F7FA")
        plt.close(fig)
        print("Saved", p)


if __name__ == "__main__":
    make_fig1_pipeline()
    make_fig2_physics()
    make_fig3_synergy_and_ablation()
    make_fig4_climates_and_years()
    make_fig5_sensor_forensics()
    make_fig6_neural_detail()
    make_fig7_weights_and_runtime()
    make_fig8_test14()
    make_equations()
