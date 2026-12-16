#!/usr/bin/env python3
"""
Publication-Grade Scientific Figure & Zero-Empty LaTeX Booktabs Table Generator
for PharMOT-DDI (09_SCI_Figure_Illustrator).

Reads 100% SHA-256 locked GPU server results (245/245 folds verified) directly from:
    research/04_server_results/locked_facts.json

Generates inside research/04_server_results/figures/:
    - fig1_model_architecture.{pdf,png}         (Methods ONLY: NC Graphic-First 2x2 Z-Flow)
    - fig2_sota_benchmark_comparison.{pdf,png}  (Results 3.2: 9 Baselines vs. PharMOT-DDI)
    - fig3_ablation_and_efficiency.{pdf,png}    (Results 3.3: F0-F4, M1-M4 & Zero-LM Gain)
    - fig4_dataset_and_fold_profile.{pdf,png}   (Results 3.1/3.4: Tail, OOF Coverage & 5-Fold Wins)
    - fig5_mechanistic_interpretability.{pdf,png} (Results 3.5: Expert Shares, OT Gate & PK/PD Roles)
    - fig6_3d_case_qtc_herg.{pdf,png}           (Results 3.6: 3D Case I — Ciprofloxacin <-> Haloperidol)
    - fig7_3d_case_pk_induction.{pdf,png}       (Results 3.6: 3D Case II — Rifampin -> Lovastatin)
    - fig8_3d_case_twocold_bradycardia.{pdf,png}(Results 3.6: 3D Case III — Fentanyl <-> Metoprolol)
    - table1_main_sota.tex .. table5_case_studies.tex

Automatically purges stale figure files and syncs ONLY .pdf and .png figures flat into:
    research/05_manuscript/
"""

import json
import os
import re
import shutil
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_pharmot_ddi_cache")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, hsv_to_rgb, rgb_to_hsv, to_rgba
from matplotlib.container import BarContainer
from matplotlib.lines import Line2D
from matplotlib.patches import (
    Arc,
    Circle,
    Ellipse,
    FancyArrowPatch,
    FancyBboxPatch,
    PathPatch,
    Polygon,
    Rectangle,
)
from matplotlib.path import Path as MplPath
import numpy as np
from scipy import stats

# ---------------------------------------------------------------------------
# Workspace Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
RESEARCH_ROOT = SCRIPT_DIR.parent
LOCKED_FACTS_PATH = SCRIPT_DIR / "locked_facts.json"
FIG_DIR = SCRIPT_DIR / "figures"
MANUSCRIPT_FIG_DIR = RESEARCH_ROOT / "05_manuscript"

# ---------------------------------------------------------------------------
# 5-Family Reference Academic Palette & Sober NC Architecture Accents
# ---------------------------------------------------------------------------
PALETTE: Dict[str, str] = {
    # Family E: Berry Burgundy-Rose (PharMOT-DDI / Active Warheads / Peaks)
    "berry": "#BC6E80",
    "berry_dark": "#8F3D4F",
    "berry_rich": "#914153",
    "berry_sub": "#F2E2E6",
    "berry_bg": "#FAF3F5",
    # Family A: Oxford Navy-Blue (Primary Structure / Encoders / 2D Baselines)
    "navy": "#4E769E",
    "navy_mid": "#5B7C9B",
    "navy_dark": "#2B4C7E",
    "navy_deep": "#2E4D72",
    "navy_sub": "#DFECF3",
    "navy_bg": "#F4F8FC",
    # Family C: Forest Pine-Teal (BRICS Motifs / TWOSIDES / Observed Mediators)
    "teal": "#43877E",
    "teal_dark": "#2D6B64",
    "teal_muted": "#4A7872",
    "teal_sub": "#D6ECE8",
    "teal_bg": "#F2FAF8",
    # Family D: Royal Iris-Purple (KG Baselines / Relation Prior / Val)
    "purple": "#7862A8",
    "purple_dark": "#5E468A",
    "purple_sub": "#E5E0F5",
    "purple_bg": "#F6F4FC",
    # Family B: Warm Amber-Bronze (PK/PD Mediators / Two-Cold / OOF Imputation)
    "amber": "#C28B4E",
    "amber_dark": "#9D6833",
    "amber_muted": "#8C6740",
    "amber_sub": "#F4EBD7",
    "amber_bg": "#FAF5EA",
    # Neutral Academic Canvas & Ink
    "cerulean": "#5186A8",
    "seafoam": "#76A89D",
    "silver": "#9AA6B5",
    "mist": "#FAFBFD",
    "hairline": "#D0D8E2",
    "slate_line": "#CBD5E1",
    "slate_mid": "#526071",
    "slate_dark": "#1E293B",
    "slate_light": "#E8EEF4",
    "white": "#FFFFFF",
}

REF_CONTACT_CMAP = LinearSegmentedColormap.from_list(
    "ref_contact_teal_navy",
    ["#F5F9EE", "#DBE9D8", "#8BBCC3", "#5186A8", "#2B4C7E"],
    N=256,
)

REF_ROSE_CMAP = LinearSegmentedColormap.from_list(
    "ref_berry_rose",
    ["#FDF7F8", "#F2DFE4", "#DDAAB7", "#BC6E80", "#8F3D4F"],
    N=256,
)

REF_PURPLE_CMAP = LinearSegmentedColormap.from_list(
    "ref_royal_purple",
    ["#F7F5FC", "#E3DDF3", "#B1A3D4", "#7862A8", "#5E468A"],
    N=256,
)

REF_BLUE_CMAP = LinearSegmentedColormap.from_list(
    "ref_oxford_blue",
    ["#F4F8FC", "#DCE8F4", "#9BB8D4", "#5B7C9B", "#2B4C7E"],
    N=256,
)

REF_ELECTRO_CMAP = LinearSegmentedColormap.from_list(
    "ref_electro_burgundy_navy",
    ["#914153", "#BC6E80", "#E8EEF4", "#4E769E", "#2E4D72"],
    N=256,
)


def apply_morandi_rcparams() -> None:
    """Applies clean Nature/Bioinformatics typography and compact padding."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.2,
        "axes.titlesize": 11.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.4,
        "axes.labelweight": "bold",
        "axes.edgecolor": "#2B3542",
        "axes.linewidth": 0.85,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "legend.fontsize": 7.9,
        "grid.linewidth": 0.48,
        "grid.alpha": 0.34,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.01,
        "mathtext.fontset": "dejavusans",
    })


def clamp_morandi_rgba(color, max_sat: float = 0.68, sat_scale: float = 0.90):
    """Prevents neon oversaturation (S > max_sat) while preserving rich 0.38-0.68 reference colors."""
    if color is None or (isinstance(color, str) and color.lower() == "none"):
        return color
    try:
        r, g, b, a = to_rgba(color)
    except Exception:
        return color
    if a == 0.0:
        return (r, g, b, a)
    h, s, v = rgb_to_hsv(np.array([r, g, b], dtype=float))
    if s > max_sat:
        s = min(s * sat_scale, max_sat)
    rgb = hsv_to_rgb(np.array([h, np.clip(s, 0.0, max_sat), np.clip(v, 0.0, 1.0)]))
    return (float(rgb[0]), float(rgb[1]), float(rgb[2]), float(a))


def style_borderless_legend(leg, max_sat: float = 0.68) -> None:
    """Strips borders from all Rectangle handles inside a Matplotlib Legend."""
    if leg is None:
        return
    handles = getattr(leg, "legend_handles", getattr(leg, "legendHandles", []))
    for handle in handles:
        if isinstance(handle, Rectangle):
            handle.set_edgecolor("none")
            handle.set_linewidth(0.0)
            handle.set_facecolor(clamp_morandi_rgba(handle.get_facecolor(), max_sat=max_sat))


def enforce_borderless_morandi(fig: plt.Figure, max_sat: float = 0.68) -> None:
    """
    Post-render pass enforcing:
    1. 100% borderless bars & legend bar Rectangle handles (edgecolor='none', linewidth=0).
    2. Anti-neon saturation clamping (S <= max_sat) preserving rich 5-Family Reference hues.
    3. Fixed uniform experimental subplot title typography:
       - Main panels A-F: fontsize=11.0 pt, fontweight='bold', pad=7.5 pt.
       - Compact sub-grids A1-A4: fontsize=10.0 pt, fontweight='bold', pad=6.0 pt.
    """
    bar_rects = set()
    for ax in fig.axes:
        for container in ax.containers:
            if isinstance(container, BarContainer):
                for patch in container.patches:
                    patch.set_edgecolor("none")
                    patch.set_linewidth(0.0)
                    bar_rects.add(patch)

        for p in ax.patches:
            fc = p.get_facecolor()
            if fc is not None and len(fc) == 4 and fc[3] > 0.0:
                p.set_facecolor(clamp_morandi_rgba(fc, max_sat=max_sat))
            if p not in bar_rects:
                ec = p.get_edgecolor()
                if ec is not None and len(ec) == 4 and ec[3] > 0.0:
                    p.set_edgecolor(clamp_morandi_rgba(ec, max_sat=max_sat))

        for ln in ax.lines:
            ln.set_color(clamp_morandi_rgba(ln.get_color(), max_sat=max_sat))

        for col in ax.collections:
            fcs = col.get_facecolor()
            if fcs is not None and len(fcs) > 0:
                col.set_facecolor([clamp_morandi_rgba(c, max_sat=max_sat) for c in fcs])
            ecs = col.get_edgecolor()
            if ecs is not None and len(ecs) > 0:
                col.set_edgecolor([clamp_morandi_rgba(c, max_sat=max_sat) for c in ecs])

        for img in ax.images:
            cmap = img.get_cmap()
            lut = cmap(np.linspace(0.0, 1.0, 256))
            lut_clamped = np.array([clamp_morandi_rgba(c, max_sat=max_sat) for c in lut])
            img.set_cmap(LinearSegmentedColormap.from_list(f"{cmap.name}_ref", lut_clamped, N=256))

        for txt in ax.texts + [ax.title, ax._left_title, ax.xaxis.label, ax.yaxis.label]:
            if txt is not None:
                txt.set_color(clamp_morandi_rgba(txt.get_color(), max_sat=max_sat))
                bb = txt.get_bbox_patch()
                if bb is not None:
                    bb.set_facecolor(clamp_morandi_rgba(bb.get_facecolor(), max_sat=max_sat))
                    bb.set_edgecolor(clamp_morandi_rgba(bb.get_edgecolor(), max_sat=max_sat))

    all_legends = list(fig.legends) + [ax.get_legend() for ax in fig.axes if ax.get_legend() is not None]
    for leg in all_legends:
        style_borderless_legend(leg, max_sat=max_sat)

    # Fixed uniform experimental subplot title sizing (zero dynamic width inflation)
    groups: Dict[str, List[plt.Axes]] = {}
    for ax in fig.axes:
        t_str = ax.get_title(loc="left") or ax.get_title(loc="center")
        if not t_str or not t_str.strip():
            continue
        s = t_str.strip()
        if re.match(r"^A[1-4]\s+", s):
            groups.setdefault("subgrid", []).append(ax)
        elif re.match(r"^[A-F]\s+", s):
            groups.setdefault("main", []).append(ax)

    for gname, ax_list in groups.items():
        final_fs = 10.0 if gname == "subgrid" else 11.0
        pad_val = 6.0 if gname == "subgrid" else 7.5
        for ax in ax_list:
            loc = "left" if ax.get_title(loc="left") else "center"
            t_str = ax.get_title(loc=loc)
            ax.set_title(
                t_str,
                loc=loc,
                fontsize=final_fs,
                fontweight="bold",
                color=PALETTE["slate_dark"],
                pad=pad_val,
            )
    fig.canvas.draw()


def save_dual_format(fig: plt.Figure, stem: str, dpi: int = 300) -> None:
    """Applies borderless/Morandi/fixed-title enforcer and exports PDF (Type 42) + PNG (>=300 DPI)."""
    enforce_borderless_morandi(fig, max_sat=0.68)
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.01, facecolor="white")
    fig.savefig(png_path, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.01, facecolor="white")
    plt.close(fig)
    print(f"[SAVED] {pdf_path.name} & {png_path.name}")


def clean_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    """Applies Nature-style open top/right spines and calm dashed grid."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#2B3542")
    ax.spines["bottom"].set_color("#2B3542")
    ax.spines["left"].set_linewidth(0.85)
    ax.spines["bottom"].set_linewidth(0.85)
    ax.tick_params(colors="#2B3542", length=3.4, width=0.8)
    ax.set_axisbelow(True)
    if grid_axis in ("x", "y", "both"):
        ax.grid(axis=grid_axis, color=PALETTE["slate_light"], linestyle="--", linewidth=0.65, alpha=0.85)


# ---------------------------------------------------------------------------
# Vector Graphic Helpers for NC Graphic-First Architecture Diagram (Fig. 1)
# ---------------------------------------------------------------------------
def _draw_nc_panel(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    letter: str,
    title: str,
    accent: str,
) -> None:
    """Draws a uniform neutral mist-white NC panel with slender top hairline accent & bold lowercase letter."""
    bg = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.0,rounding_size=0.32",
        facecolor=PALETTE["mist"],
        edgecolor=PALETTE["hairline"],
        linewidth=0.75,
        zorder=1,
    )
    ax.add_patch(bg)
    # Slender single-hue top hairline accent rule
    ax.plot([x + 0.45, x + w - 0.45], [y + h - 0.12, y + h - 0.12], color=accent, lw=1.85, solid_capstyle="butt", zorder=3)
    # Tier 1: Lowercase NC panel letter + concise bold accent title
    ax.text(x + 1.15, y + h - 1.95, letter, ha="left", va="center", fontsize=14.6, fontweight="bold",
            color=PALETTE["slate_dark"], zorder=5)
    ax.text(x + 3.45, y + h - 1.90, title, ha="left", va="center", fontsize=11.8, fontweight="bold",
            color=accent, zorder=5)


def _draw_vec_arrow(
    ax: plt.Axes,
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    color: str = "#2B4C7E",
    lw: float = 1.4,
    rad: float = 0.0,
    ls: str = "-",
    ms: float = 11.0,
    zorder: int = 8,
) -> None:
    arr = FancyArrowPatch(
        p1,
        p2,
        arrowstyle="-|>,head_length=0.42,head_width=0.25",
        mutation_scale=ms,
        linewidth=lw,
        linestyle=ls,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=0.0,
        shrinkB=0.0,
        zorder=zorder,
    )
    ax.add_patch(arr)


def _draw_bezier_arc(
    ax: plt.Axes,
    p0: Tuple[float, float],
    c1: Tuple[float, float],
    c2: Tuple[float, float],
    p3: Tuple[float, float],
    color: str,
    lw: float = 1.15,
    ls: str = "-",
    zorder: int = 6,
) -> None:
    path = MplPath([p0, c1, c2, p3], [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4])
    ax.add_patch(PathPatch(path, facecolor="none", edgecolor=color, linewidth=lw, linestyle=ls, zorder=zorder))


# ---------------------------------------------------------------------------
# FIGURE 1: PharMOT-DDI NC Graphic-First 2x2 Planar Z-Flow Architecture
# (Methods ONLY — Zero External Pretraining, Zero Suptitle Banner, <= 85 Spans)
# ---------------------------------------------------------------------------
def build_fig1_architecture() -> None:
    # 10.2 x 6.65 in -> H/W = 0.652 <= 0.72; on A4 width 6.27 in, scale = 0.615 -> 10.0 pt canvas = 6.15 pt printed (>= 6.13 pt)
    fig = plt.figure(figsize=(10.2, 6.65))
    ax = fig.add_axes([0.004, 0.004, 0.992, 0.992])
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 65.2)
    ax.axis("off")

    ACC_BLUE = PALETTE["navy_dark"]   # #2B4C7E (Primary Accent 1)
    ACC_BURG = PALETTE["berry_dark"]  # #8F3D4F (Primary Accent 2)
    ACC_SAGE = PALETTE["teal_muted"]  # #4A7872 (Secondary: BRICS / OT)
    ACC_BRNZ = PALETTE["amber_muted"] # #8C6740 (Secondary: PK/PD OOF)
    INK = PALETTE["slate_dark"]
    SUB = PALETTE["slate_mid"]
    CARD_EC = "#CBD5E1"

    # Strict 3-Tier Typography (Tier 1 in _draw_nc_panel: 14.6pt / 11.8pt; Tier 2: 10.8pt bold; Tier 3: 10.0pt regular)
    FS_T2 = 10.7
    FS_T3 = 10.0

    # Four uniform neutral NC stage panels with generous 4.6-unit vertical central gutter (y=30.3..34.9)
    _draw_nc_panel(ax, 0.8, 34.9, 47.4, 29.5, "a", "Five Leak-Free Modalities & Ridge OOF Bridge", ACC_BLUE)
    _draw_nc_panel(ax, 51.8, 34.9, 47.4, 29.5, "b", "Electronic GLI-GINE & Motif Distillation", ACC_BLUE)
    _draw_nc_panel(ax, 0.8, 0.8, 47.4, 29.5, "c", "Relation Conditioner & Four Coupled Experts", ACC_BURG)
    _draw_nc_panel(ax, 51.8, 0.8, 47.4, 29.5, "d", "Endpoint Masking, Soft Gate & Unified Loss", ACC_BURG)

    # =========================================================================
    # PANEL a: Shared Drug a, b Pipeline -> 5 Leak-Free Modalities & Ridge OOF Bridge
    # =========================================================================
    # Shared Drug-Pair Input Pill feeding both molecular graph & structural fingerprint branches
    ax.add_patch(FancyBboxPatch((1.6, 58.3), 15.6, 2.25, boxstyle="round,pad=0,rounding_size=0.35",
                                facecolor="#EAF1F8", edgecolor=ACC_BLUE, lw=0.8, zorder=4))
    ax.text(9.4, 59.42, "Drug a, b (Shared)", ha="center", va="center", fontsize=FS_T3, fontweight="bold",
            color=ACC_BLUE, zorder=6)
    _draw_vec_arrow(ax, (9.4, 58.25), (9.4, 56.15), color=ACC_BLUE, lw=1.15, ms=8.5, zorder=7)
    _draw_vec_arrow(ax, (17.35, 59.42), (20.4, 59.42), color=ACC_BLUE, lw=1.15, ls="--", ms=8.5, zorder=7)

    # a1. Left Graphic: Electronic Molecular Graph + BRICS Motif Halos
    ax.add_patch(Ellipse((8.0, 50.3), 9.0, 10.2, facecolor="#EBF2F9", edgecolor=ACC_BLUE, lw=0.75, ls="--", zorder=2))
    ax.add_patch(Ellipse((17.4, 50.3), 7.2, 9.4, facecolor="#EAF4F2", edgecolor=ACC_SAGE, lw=0.75, ls="--", zorder=2))

    ring_ang = np.linspace(0, 2 * np.pi, 7)[:-1] + np.pi / 6
    rx = 7.9 + 2.85 * np.cos(ring_ang)
    ry = 50.3 + 3.25 * np.sin(ring_ang)
    for k in range(6):
        ax.plot([rx[k], rx[(k + 1) % 6]], [ry[k], ry[(k + 1) % 6]], color=INK, lw=1.2, zorder=3)
    ax.add_patch(Circle((7.9, 50.3), 1.50, facecolor="none", edgecolor=ACC_BLUE, lw=0.8, ls=":", zorder=3))
    m2_pts = [(14.8, 51.3), (17.6, 53.0), (19.6, 50.3), (17.6, 47.6)]
    ax.plot([rx[0], m2_pts[0][0]], [ry[0], m2_pts[0][1]], color=ACC_BURG, lw=1.55, zorder=3)
    for p, q in [(m2_pts[0], m2_pts[1]), (m2_pts[1], m2_pts[2]), (m2_pts[2], m2_pts[3]), (m2_pts[0], m2_pts[3])]:
        ax.plot([p[0], q[0]], [p[1], q[1]], color=INK, lw=1.2, zorder=3)
    ax.plot([12.85, 12.85], [44.8, 55.8], color=ACC_BURG, lw=1.1, ls=":", zorder=4)

    atom_cols_1 = [ACC_BLUE, "#5B84AE", ACC_BURG, "#5B84AE", ACC_BLUE, "#8FAEC9"]
    for k in range(6):
        ax.add_patch(Circle((rx[k], ry[k]), 0.78, facecolor=atom_cols_1[k], edgecolor="#FFFFFF", lw=0.65, zorder=5))
    atom_cols_2 = [ACC_SAGE, ACC_BURG, ACC_SAGE, ACC_BLUE]
    for (px, py), col in zip(m2_pts, atom_cols_2):
        ax.add_patch(Circle((px, py), 0.78, facecolor=col, edgecolor="#FFFFFF", lw=0.65, zorder=5))

    ax.text(11.6, 42.3, "BRICS Graph (K Motifs)", ha="center", va="center", fontsize=FS_T2, fontweight="bold", color=INK, zorder=6)
    ax.text(10.0, 37.6, "178-D Atom · 18-D Bond", ha="center", va="center", fontsize=FS_T3, color=SUB, zorder=6)

    # a2. Top-Right Graphic: Intentional Rhythmic Borderless Fingerprint + ADME Silhouette
    ax.text(34.35, 59.42, "1024-D Fingerprints + 20-D ADME", ha="center", va="center", fontsize=10.1, fontweight="bold", color=INK, zorder=6)
    fp_x0, fp_y0 = 25.0, 53.0
    bar_h_fp = [1.8, 3.6, 2.5, 1.4, 4.1, 3.0, 1.6, 3.4, 4.0, 2.2, 1.5, 2.9, 1.7, 2.4, 3.1, 3.7, 2.9, 2.1]
    for idx, bh in enumerate(bar_h_fp):
        col = ACC_BLUE if idx < 12 else ACC_SAGE
        ax.add_patch(Rectangle((fp_x0 + idx * 1.18, fp_y0), 0.82, bh, facecolor=col, edgecolor="none", lw=0, zorder=4))
    ax.plot([fp_x0 - 0.35, fp_x0 + 18 * 1.18], [fp_y0, fp_y0], color=SUB, lw=0.65, zorder=3)

    # Clean downward structural imputation feed arrow: Fingerprints + ADME -> 5-Fold Ridge OOF
    _draw_vec_arrow(ax, (28.4, 52.85), (28.4, 50.65), color=ACC_BRNZ, lw=1.15, ms=8.0, zorder=7)

    # a3. Bottom-Right Graphic: Connected 5-Fold Ridge OOF -> Funnel -> 193-D PK/PD
    ax.text(28.4, 49.2, "5-Fold Ridge OOF", ha="center", va="center", fontsize=FS_T2, fontweight="bold", color=ACC_BRNZ, zorder=6)
    ax.text(43.2, 49.2, "193-D PK/PD", ha="center", va="center", fontsize=FS_T2, fontweight="bold", color=ACC_BLUE, zorder=6)

    cv_x0, cv_y0 = 24.8, 44.6
    for f_i in range(5):
        fc = ACC_BURG if f_i == 2 else ACC_BLUE
        ax.add_patch(Rectangle((cv_x0 + f_i * 1.44, cv_y0), 1.18, 2.85, facecolor=fc, edgecolor="none", lw=0, zorder=4))
    _draw_vec_arrow(ax, (32.0, 46.02), (33.55, 46.02), color=ACC_BRNZ, lw=1.1, ms=7.8, zorder=7)

    funnel_a = Polygon([(33.7, 47.6), (38.0, 46.8), (38.0, 45.25), (33.7, 44.45)],
                       closed=True, facecolor="#F3EBDF", edgecolor=ACC_BRNZ, lw=0.95, zorder=4)
    ax.add_patch(funnel_a)
    _draw_vec_arrow(ax, (38.15, 46.02), (39.65, 46.02), color=ACC_BLUE, lw=1.1, ms=7.8, zorder=7)

    med_x0, med_y0 = 39.85, 44.7
    for m_i in range(5):
        c_m = REF_BLUE_CMAP(0.35 + 0.14 * m_i) if m_i < 4 else ACC_BURG
        ax.add_patch(Rectangle((med_x0 + m_i * 1.32, med_y0), 1.05, 2.65, facecolor=c_m, edgecolor="none", lw=0, zorder=4))

    ax.text(35.85, 42.2, "3,259-D → 192-D", ha="center", va="center", fontsize=FS_T3, color=SUB, zorder=6)
    ax.text(34.35, 37.6, "ChEMBL & DrugCentral · 25% OOF Swap", ha="center", va="center", fontsize=FS_T3, color=SUB, zorder=6)

    # =========================================================================
    # PANEL b: 3-Layer Isometric GLI-GINE + Non-Crossing Motif Pool + Cosine Distillation
    # =========================================================================
    ax.text(62.8, 59.42, "3-Layer GLI-GINE", ha="center", va="center", fontsize=FS_T2, fontweight="bold", color=INK, zorder=6)
    layer_ys = [41.3, 46.9, 52.5]
    for l_idx, ly in enumerate(layer_ys):
        tint = ["#F0F5FA", "#E4EEF8", "#D7E6F4"][l_idx]
        poly = Polygon(
            [(53.9, ly), (67.3, ly), (70.4, ly + 3.0), (57.0, ly + 3.0)],
            closed=True,
            facecolor=tint,
            edgecolor=ACC_BLUE,
            lw=0.9,
            zorder=3 + l_idx,
        )
        ax.add_patch(poly)
        nx = [57.6, 61.0, 64.6, 61.7]
        ny = [ly + 1.15, ly + 2.15, ly + 1.4, ly + 0.75]
        ax.plot([nx[0], nx[1], nx[2], nx[3], nx[0]], [ny[0], ny[1], ny[2], ny[3], ny[0]], color=ACC_BLUE, lw=0.75, zorder=7)
        for px, py in zip(nx, ny):
            ax.add_patch(Circle((px, py), 0.39, facecolor=ACC_BLUE, edgecolor="#FFFFFF", lw=0.35, zorder=8))

    # Central Global State Node g + True Bidirectional Arrowheads (Local -> Global & Global -> Local)
    ax.add_patch(Circle((74.2, 49.5), 1.95, facecolor=ACC_BURG, edgecolor="#FFFFFF", lw=0.95, zorder=8))
    ax.text(74.2, 49.5, "g", ha="center", va="center", fontsize=12.4, fontweight="bold", color="#FFFFFF", zorder=9)
    _draw_vec_arrow(ax, (68.7, 54.0), (74.2, 51.6), color=ACC_BURG, lw=1.25, rad=-0.30, ms=9.0, zorder=8)
    _draw_vec_arrow(ax, (74.2, 47.4), (68.6, 42.6), color=ACC_BLUE, lw=1.25, rad=-0.30, ls="--", ms=9.0, zorder=8)
    ax.text(64.2, 37.6, "Bidirectional Local ↔ Global (256-D)", ha="center", va="center", fontsize=FS_T3, color=SUB, zorder=6)

    # b2. Top-Right Graphic: Motif Context Pool Skyline -> ⊙ Gate (ZERO Crossing Arrows!)
    ax.text(87.2, 59.42, "Motif Pool (K×256)", ha="center", va="center", fontsize=FS_T2, fontweight="bold", color=ACC_SAGE, zorder=6)
    sky_x0, sky_y0 = 80.2, 53.1
    sky_h = [1.8, 3.9, 1.4, 3.5, 2.4, 1.6]
    for s_i, sh in enumerate(sky_h):
        c_s = ACC_BURG if sh > 3.2 else ACC_SAGE
        ax.add_patch(Rectangle((sky_x0 + s_i * 1.42, sky_y0), 1.02, sh, facecolor=c_s, edgecolor="none", lw=0, zorder=4))
    ax.plot([sky_x0 - 0.3, sky_x0 + 6 * 1.42], [sky_y0, sky_y0], color=SUB, lw=0.65, zorder=3)

    # Circuit multiplication gate cleanly to right of skyline; arrow from g routes BELOW skyline (0 crossings)
    ax.add_patch(Circle((94.1, 54.8), 1.32, facecolor="#FFFFFF", edgecolor=ACC_SAGE, lw=1.15, zorder=6))
    ax.text(94.1, 54.8, "⊙", ha="center", va="center", fontsize=11.8, fontweight="bold", color=ACC_SAGE, zorder=7)
    _draw_vec_arrow(ax, (89.0, 54.8), (92.6, 54.8), color=ACC_SAGE, lw=1.1, ms=8.5, zorder=7)
    _draw_vec_arrow(ax, (76.25, 49.9), (93.8, 53.35), color=ACC_SAGE, lw=1.1, rad=0.14, ms=8.5, zorder=7)

    # b3. Bottom-Right Graphic: Unit-Sphere Cosine Distillation fed directly from g
    _draw_vec_arrow(ax, (75.85, 48.2), (80.5, 44.8), color=ACC_BURG, lw=1.1, rad=0.15, ls=":", ms=8.0, zorder=7)
    ax.plot([81.0, 95.8], [41.2, 41.2], color=SUB, lw=0.8, zorder=3)
    ax.plot([81.0, 81.0], [41.2, 48.5], color=SUB, lw=0.8, zorder=3)
    ax.add_patch(Arc((81.0, 41.2), 13.6, 13.6, angle=0, theta1=0, theta2=90, edgecolor=PALETTE["hairline"], lw=1.05, ls="--", zorder=3))
    _draw_vec_arrow(ax, (81.0, 41.2), (87.2, 44.8), color=ACC_BLUE, lw=1.35, ms=8.8)
    _draw_vec_arrow(ax, (81.0, 41.2), (84.7, 47.3), color=ACC_BURG, lw=1.35, ms=8.8)
    _draw_bezier_arc(ax, (87.2, 44.95), (86.8, 46.5), (85.9, 47.1), (84.9, 47.35), ACC_BURG, lw=1.05, ls=":", zorder=7)
    ax.text(89.8, 48.3, "Cosine Distillation", ha="center", va="center", fontsize=FS_T2, fontweight="bold", color=ACC_BURG, zorder=6)
    ax.text(88.8, 37.6, r"$[\mathbf{g},\, \mathbf{h}_{\mathrm{fp}}] \rightarrow$ Mediators", ha="center", va="center", fontsize=FS_T3, color=SUB, zorder=6)

    # =========================================================================
    # PANEL c: Query r -> Spectral Prototypes -> Conditioning Rail -> 4 Uniform Experts + E1-E3 EMA Bank
    # =========================================================================
    # c1. Top Strip: Query r -> 32-D Spectral -> 32 Prototypes -> Relation r (96-D) (generous horizontal air!)
    ax.add_patch(FancyBboxPatch((1.7, 23.1), 6.9, 2.4, boxstyle="round,pad=0,rounding_size=0.35",
                                facecolor="#F6E9ED", edgecolor=ACC_BURG, lw=0.8, zorder=4))
    ax.text(5.15, 24.3, "Query r", ha="center", va="center", fontsize=FS_T3, fontweight="bold", color=ACC_BURG, zorder=6)
    _draw_vec_arrow(ax, (8.75, 24.3), (10.15, 24.3), color=ACC_BLUE, lw=1.1, ms=7.8, zorder=7)

    eig_x0, eig_y0 = 10.4, 23.1
    eig_h = [2.9, 2.3, 1.8, 1.4, 1.1, 0.85]
    for e_i, eh in enumerate(eig_h):
        ax.add_patch(Rectangle((eig_x0 + e_i * 0.86, eig_y0), 0.62, eh, facecolor=ACC_BLUE, edgecolor="none", lw=0, zorder=4))
    ax.text(12.6, 21.8, "32-D Spectral", ha="center", va="center", fontsize=FS_T3, color=SUB, zorder=6)
    _draw_vec_arrow(ax, (15.8, 24.3), (20.1, 24.3), color=ACC_BLUE, lw=1.1, ms=7.8, zorder=7)

    for p_i in range(5):
        c_p = ACC_BURG if p_i in (1, 3) else "#94A3B8"
        ax.add_patch(Circle((21.2 + p_i * 1.45, 24.3), 0.50, facecolor=c_p, edgecolor="#FFFFFF", lw=0.35, zorder=5))
    ax.text(24.5, 21.8, "32 Prototypes", ha="center", va="center", fontsize=FS_T3, color=SUB, zorder=6)
    _draw_vec_arrow(ax, (27.8, 24.3), (30.6, 24.3), color=ACC_BURG, lw=1.1, ms=7.8, zorder=7)

    ax.add_patch(FancyBboxPatch((30.8, 23.0), 16.4, 2.6, boxstyle="round,pad=0,rounding_size=0.35",
                                facecolor="#F7ECEF", edgecolor=ACC_BURG, lw=0.9, zorder=4))
    ax.text(39.0, 24.3, "Relation r (96-D)", ha="center", va="center", fontsize=FS_T2, fontweight="bold", color=ACC_BURG, zorder=6)

    # Explicit Horizontal Relation-Conditioning Rail Distributing r (96d) to All 4 Experts
    rail_y = 20.3
    ax.plot([39.1, 39.1], [22.95, rail_y], color=ACC_BURG, lw=1.0, zorder=6)
    ax.plot([6.85, 42.1], [rail_y, rail_y], color=ACC_BURG, lw=1.0, zorder=6)
    for ex_cx in [6.85, 18.6, 30.65, 42.1]:
        _draw_vec_arrow(ax, (ex_cx, rail_y), (ex_cx, 18.95), color=ACC_BURG, lw=0.95, ms=7.2, zorder=7)

    # c2. Four Minimalist Uniform Expert Cards (Calm white, thin neutral border, slender colored top bar)
    card_specs = [
        (1.8, 10.1, ACC_BLUE, "E1 Global"),
        (12.7, 11.8, ACC_SAGE, "E2 Partial OT"),
        (25.3, 10.7, ACC_BRNZ, "E3 PK/PD"),
        (36.8, 10.6, ACC_BLUE, "E4 KR-LOO"),
    ]
    for cx0, cw, c_top, c_title in card_specs:
        ax.add_patch(FancyBboxPatch((cx0, 7.5), cw, 11.3, boxstyle="round,pad=0,rounding_size=0.25",
                                    facecolor="#FFFFFF", edgecolor=CARD_EC, lw=0.75, zorder=3))
        ax.plot([cx0 + 0.3, cx0 + cw - 0.3], [18.72, 18.72], color=c_top, lw=1.9, solid_capstyle="butt", zorder=4)
        ax.text(cx0 + cw / 2.0, 17.35, c_title, ha="center", va="center", fontsize=FS_T2, fontweight="bold", color=INK, zorder=6)

    # Expert 1: Global Bilinear + FiLM Funnel
    bilin_poly = Polygon([(3.8, 15.4), (9.9, 15.4), (8.2, 10.6), (5.5, 10.6)],
                         closed=True, facecolor="#E6EFF8", edgecolor=ACC_BLUE, lw=0.95, zorder=4)
    ax.add_patch(bilin_poly)
    ax.text(6.85, 13.0, "FiLM", ha="center", va="center", fontsize=FS_T3, fontweight="bold", color=ACC_BLUE, zorder=6)
    ax.text(6.85, 8.8, "512-D", ha="center", va="center", fontsize=FS_T3, color=SUB, zorder=6)

    # Expert 2: Motif Partial-OT 4x4 Heatmap with Explicit Dashed Dustbin Divider + ∅ Marker
    ot_vals = [
        [0.92, 0.08, 0.05, 0.12],
        [0.06, 0.10, 0.08, 0.88],
        [0.05, 0.86, 0.10, 0.14],
        [0.10, 0.12, 0.85, 0.04],
    ]
    gx0, gy0, gcs = 15.6, 10.1, 1.48
    for r_i in range(4):
        for c_i in range(4):
            val = ot_vals[r_i][c_i]
            is_d = (r_i == 3 or c_i == 3)
            if r_i == 3 and c_i == 3:
                c_cell = "#F1F5F9"
            else:
                c_cell = REF_ROSE_CMAP(0.18 + 0.80 * val) if is_d else REF_CONTACT_CMAP(0.15 + 0.82 * val)
            ax.add_patch(Rectangle((gx0 + c_i * gcs, gy0 + (3 - r_i) * gcs), gcs - 0.12, gcs - 0.12,
                                   facecolor=c_cell, edgecolor="none", lw=0, zorder=5))
    # Dashed Dustbin divider isolating 3x3 motif coupling from 4th row & 4th column
    ax.plot([gx0 + 3 * gcs - 0.06, gx0 + 3 * gcs - 0.06], [gy0 - 0.1, gy0 + 4 * gcs - 0.05],
            color=ACC_BURG, lw=0.85, ls="--", zorder=6)
    ax.plot([gx0 - 0.1, gx0 + 4 * gcs - 0.05], [gy0 + gcs - 0.06, gy0 + gcs - 0.06],
            color=ACC_BURG, lw=0.85, ls="--", zorder=6)
    ax.text(gx0 + 3.45 * gcs, gy0 + 0.44 * gcs, "∅", ha="center", va="center", fontsize=FS_T3, color=SUB, zorder=7)
    ax.text(18.6, 8.8, "Dustbin + γ", ha="center", va="center", fontsize=FS_T3, fontweight="bold", color=ACC_BURG, zorder=6)

    # Expert 3: Asymmetric PK (e->s / s->e) + Symmetric PD (p<->p) with Explicit PK/PD Role Cues
    ly3 = [15.1, 13.0, 10.75]
    for idx3, y3 in enumerate(ly3):
        c3 = ACC_BRNZ if idx3 < 2 else ACC_BLUE
        ax.add_patch(Circle((29.2, y3), 0.62, facecolor=c3, edgecolor="#FFFFFF", lw=0.45, zorder=5))
        ax.add_patch(Circle((34.3, y3), 0.62, facecolor=c3, edgecolor="#FFFFFF", lw=0.45, zorder=5))
    _draw_vec_arrow(ax, (29.85, 14.9), (33.65, 13.15), color=ACC_BURG, lw=1.15, ms=7.2)
    _draw_vec_arrow(ax, (29.85, 13.15), (33.65, 14.9), color=ACC_BRNZ, lw=1.15, ms=7.2)
    ax.plot([29.85, 33.65], [10.75, 10.75], color=ACC_BLUE, lw=1.35, zorder=4)
    ax.text(27.0, 14.05, "PK", ha="center", va="center", fontsize=FS_T3, fontweight="bold", color=ACC_BRNZ, zorder=6)
    ax.text(27.0, 10.75, "PD", ha="center", va="center", fontsize=FS_T3, fontweight="bold", color=ACC_BLUE, zorder=6)
    ax.text(30.65, 8.8, "193-D Roles", ha="center", va="center", fontsize=FS_T3, color=SUB, zorder=6)

    # Expert 4: 5-View KR-LOO RKHS Propagation Star
    qx, qy = 39.2, 13.0
    nbr_pts = [(44.6, 15.3), (45.4, 13.0), (44.6, 10.7)]
    for np_x, np_y in nbr_pts:
        ax.plot([qx, np_x], [qy, np_y], color=ACC_BLUE, lw=1.1, zorder=4)
        ax.add_patch(Circle((np_x, np_y), 0.60, facecolor="#5B84AE", edgecolor="#FFFFFF", lw=0.35, zorder=5))
    ax.add_patch(Circle((qx, qy), 0.78, facecolor=ACC_BURG, edgecolor="#FFFFFF", lw=0.55, zorder=6))
    ax.text(42.1, 8.8, "5-View 61-D", ha="center", va="center", fontsize=FS_T3, color=SUB, zorder=6)

    # c3. Exact E1-E3 Calibration Hairline Bracket + 16-Drug EMA Bank (E4 Unbracketed!)
    br_y = 6.2
    ax.plot([6.85, 30.65], [br_y, br_y], color=ACC_BURG, lw=0.85, zorder=5)
    for bx in [6.85, 18.6, 30.65]:
        _draw_vec_arrow(ax, (bx, br_y), (bx, 7.42), color=ACC_BURG, lw=0.85, ms=6.2, zorder=6)
    ax.plot([12.4, 12.4], [4.75, br_y], color=ACC_BURG, lw=0.85, zorder=5)

    bk_x0, bk_y0 = 2.4, 2.7
    for b_i in range(16):
        c_b = ACC_BURG if b_i in (2, 10) else ("#7A98B6" if b_i % 2 == 0 else "#BCCBD9")
        ax.add_patch(Rectangle((bk_x0 + b_i * 1.26, bk_y0), 0.92, 1.95, facecolor=c_b, edgecolor="none", lw=0, zorder=4))
    ax.text(35.3, 3.68, "16-Drug EMA Bank (E1–E3)", ha="center", va="center", fontsize=FS_T3, fontweight="bold", color=ACC_BURG, zorder=6)

    # =========================================================================
    # PANEL d: Connected Splitter -> Labeled Soft Gate -> Analytical Sigmoid + 7-Term Loss
    # =========================================================================
    # d1. Top-Left: Borderless 40/30/30 Paired Endpoint Masking Bar
    ax.text(64.8, 26.2, "Paired Endpoint Masking", ha="center", va="center", fontsize=FS_T2, fontweight="bold", color=INK, zorder=6)
    mx0, my0, mw, mh = 53.6, 22.1, 22.4, 2.95
    segs_d = [(0.40, ACC_BLUE, "40% S0"), (0.30, ACC_SAGE, "30% S1"), (0.30, ACC_BRNZ, "30% S2")]
    cx = mx0
    for frac, col, lbl in segs_d:
        sw = mw * frac
        ax.add_patch(Rectangle((cx, my0), sw, mh, facecolor=col, edgecolor="none", lw=0, zorder=4))
        ax.text(cx + sw / 2.0, my0 + mh / 2.0, lbl, ha="center", va="center", fontsize=FS_T3, fontweight="bold", color="#FFFFFF", zorder=5)
        cx += sw

    # d2. Center-Left: Vertical Splitter Bus + Explicitly Labeled E1-E4 Rails -> Soft Gate -> +
    gate_ys = [18.8, 16.0, 13.2, 10.4]
    gate_cols = [ACC_BLUE, ACC_SAGE, ACC_BRNZ, ACC_BLUE]
    gate_lbls = ["E1", "E2", "E3", "E4"]
    bus_x = 53.3
    ax.plot([51.8, bus_x], [14.6, 14.6], color=ACC_BURG, lw=1.45, zorder=5)
    ax.plot([bus_x, bus_x], [gate_ys[-1], gate_ys[0]], color=ACC_BURG, lw=1.25, zorder=5)
    for gy, gc, glbl in zip(gate_ys, gate_cols, gate_lbls):
        ax.plot([bus_x, 60.4], [gy, gy], color=gc, lw=1.3, zorder=4)
        ax.text(56.6, gy + 0.80, glbl, ha="center", va="center", fontsize=FS_T3, fontweight="bold", color=gc, zorder=6)
        ax.add_patch(Circle((61.5, gy), 1.02, facecolor="#FFFFFF", edgecolor=gc, lw=1.05, zorder=5))
        ax.text(61.5, gy, "⊙", ha="center", va="center", fontsize=10.6, fontweight="bold", color=gc, zorder=6)
        ax.plot([62.55, 69.5], [gy, 14.6], color=gc, lw=1.1, zorder=4)
    ax.add_patch(Circle((70.9, 14.6), 1.75, facecolor=ACC_BURG, edgecolor="#FFFFFF", lw=0.95, zorder=6))
    ax.text(70.9, 14.6, "+", ha="center", va="center", fontsize=13.8, fontweight="bold", color="#FFFFFF", zorder=7)
    _draw_vec_arrow(ax, (64.8, 22.0), (61.8, 20.0), color=ACC_BURG, lw=1.05, ls="--", ms=8.0, zorder=7)
    ax.text(63.4, 8.2, "Soft Gate (w₁–w₄)", ha="center", va="center", fontsize=FS_T3, fontweight="bold", color=ACC_BURG, zorder=6)

    # d3. Right: Analytical Sigmoid Curve + Fixed Mathtext Prediction Label
    sx0, sy0, sw_ax, sh_ax = 79.6, 11.4, 16.9, 12.6
    ax.plot([sx0, sx0 + sw_ax], [sy0, sy0], color=SUB, lw=0.85, zorder=3)
    ax.plot([sx0, sx0], [sy0, sy0 + sh_ax], color=SUB, lw=0.85, zorder=3)
    ax.plot([sx0, sx0 + sw_ax], [sy0 + sh_ax * 0.5, sy0 + sh_ax * 0.5], color=PALETTE["hairline"], lw=0.75, ls=":", zorder=3)
    t_sig = np.linspace(-5.0, 5.0, 80)
    y_sig = 1.0 / (1.0 + np.exp(-t_sig))
    px_sig = sx0 + (t_sig + 5.0) / 10.0 * sw_ax
    py_sig = sy0 + 0.75 + y_sig * (sh_ax - 1.5)
    ax.plot(px_sig, py_sig, color=ACC_BLUE, lw=1.85, zorder=5)
    ax.add_patch(Circle((px_sig[56], py_sig[56]), 0.80, facecolor=ACC_BURG, edgecolor="#FFFFFF", lw=0.75, zorder=6))
    _draw_vec_arrow(ax, (72.7, 14.6), (79.1, 17.6), color=ACC_BURG, lw=1.35, ms=9.5)
    ax.text(88.0, 26.2, r"Prediction $\hat{y} = \sigma(\hat{\ell})$", ha="center", va="center",
            fontsize=FS_T2, fontweight="bold", color=ACC_BURG, zorder=6)
    ax.text(87.3, 9.5, "Symmetric Readout (TWOSIDES)", ha="center", va="center", fontsize=FS_T3, color=SUB, zorder=6)

    # d4. Bottom: Generously Padded 7-Term Unified Loss + Subtle Feedback Cue + Refined Param Badge
    lw_vals = [1.00, 0.12, 0.15, 0.18, 0.08, 0.03, 0.12]
    lw_cols = [ACC_BURG, ACC_BLUE, ACC_BRNZ, ACC_SAGE, "#64748B", ACC_BURG, ACC_BLUE]
    lx0, ly0 = 53.8, 4.05
    for l_i, (lv, lc) in enumerate(zip(lw_vals, lw_cols)):
        bh = 0.65 + 2.15 * (lv / 1.0)
        ax.add_patch(Rectangle((lx0 + l_i * 2.1, ly0), 1.52, bh, facecolor=lc, edgecolor="none", lw=0, zorder=4))
    ax.text(60.9, 2.55, "7-Term Unified Loss", ha="center", va="center", fontsize=FS_T3, fontweight="bold", color=INK, zorder=6)
    # Subtle dashed supervision feedback cue bowing cleanly UP-LEFT away from Symmetric Readout label
    _draw_vec_arrow(ax, (79.3, 11.4), (68.8, 5.5), color=PALETTE["slate_mid"], lw=0.95, rad=0.14, ls=":", ms=7.2, zorder=6)

    ax.add_patch(FancyBboxPatch((72.4, 2.45), 25.0, 3.55, boxstyle="round,pad=0,rounding_size=0.32",
                                facecolor="#F1F5FA", edgecolor="#94A3B8", lw=0.8, zorder=4))
    ax.text(84.9, 4.22, "16.12M · Zero Pretraining", ha="center", va="center", fontsize=FS_T3, fontweight="bold",
            color=ACC_BLUE, zorder=6)

    # =========================================================================
    # INTER-PANEL PLANAR Z-FLOW CONDUITS (4.6-UNIT CENTRAL GUTTER, ZERO CROSSINGS!)
    # =========================================================================
    # 1. a -> b (Top horizontal channel)
    _draw_vec_arrow(ax, (48.25, 50.6), (51.7, 50.6), color=ACC_BLUE, lw=1.7, ms=11.0)
    # 2. a -> c (Direct left-side dashed drop for 193-D mediators & 5-view inputs at x=15.0)
    _draw_vec_arrow(ax, (15.0, 34.85), (15.0, 30.38), color=ACC_BRNZ, lw=1.55, ls="--", ms=10.5)
    ax.text(16.2, 32.6, "193-D & 5-View", ha="left", va="center", fontsize=FS_T3, fontweight="bold", color=ACC_BRNZ, zorder=8)
    # 3. b -> c (Clean planar Z-turn through open central gutter y=32.0, entering c at x=37.7)
    ax.plot([75.0, 75.0, 37.7], [34.85, 32.0, 32.0], color=ACC_BLUE, lw=1.65, zorder=7)
    _draw_vec_arrow(ax, (37.7, 32.0), (37.7, 30.38), color=ACC_BLUE, lw=1.65, ms=10.5)
    ax.text(56.4, 33.45, r"$\mathbf{h}_a,\mathbf{h}_b$ (256-D) $\cdot$ $\mathbf{U}_a,\mathbf{U}_b$ ($K\times 256$)",
            ha="center", va="center", fontsize=FS_T3, fontweight="bold", color=ACC_BLUE,
            bbox=dict(boxstyle="round,pad=0.05", fc="#FFFFFF", ec="none", lw=0), zorder=9)
    # 4. c -> d (Bottom horizontal channel directly into Panel d vertical splitter bus)
    _draw_vec_arrow(ax, (48.25, 14.6), (51.75, 14.6), color=ACC_BURG, lw=1.7, ms=11.0)

    save_dual_format(fig, "fig1_model_architecture", dpi=350)


# ---------------------------------------------------------------------------
# Helpers for Single-Rounded Locked Statistics
# ---------------------------------------------------------------------------
def _exact_mean_std(metric_obj: dict) -> Tuple[float, float]:
    vals = metric_obj.get("values")
    if vals:
        arr = np.asarray(vals, dtype=float)
        return float(arr.mean()), float(arr.std(ddof=1))
    return float(metric_obj["mean"]), float(metric_obj["std"])


# ---------------------------------------------------------------------------
# FIGURE 2: SOTA Benchmark Comparison (9 Baselines vs. PharMOT-DDI, 2-Row Grid)
# Row 1: Panels A & B side-by-side | Row 2: Panel C spanning both columns
# ---------------------------------------------------------------------------
def build_fig2_sota_comparison(ms: dict) -> None:
    sota = ms["sota_baselines"]
    pm = ms["proposed_model_results"]

    # Order: 5 Inductive 2D/Motif GNNs -> 4 Transductive KG/DDI Graph -> PharMOT-DDI (bottom)
    order_names = [
        "SSI-DDI", "GMPNN-CS", "SA-DDI", "DSN-DDI", "MeTDDI",
        "SumGNN", "MRCGNN", "EmerGNN", "TIGER", "PharMOT-DDI",
    ]
    sota_by_name = {b["name"]: b for b in sota}

    def get_ms(model_name: str, task: str, metric: str) -> Tuple[float, float]:
        if model_name == "PharMOT-DDI":
            m, s = _exact_mean_std(pm[task]["test_metrics"][metric])
        else:
            m, s = _exact_mean_std(sota_by_name[model_name][task]["test_metrics"][metric])
        return m * 100.0, s * 100.0

    fig = plt.figure(figsize=(12.6, 8.35))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.24, 0.90], width_ratios=[1.0, 1.0], wspace=0.26, hspace=0.32)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    y = np.arange(len(order_names))[::-1]  # Top to bottom: SSI-DDI ... PharMOT-DDI at y=0
    bar_off = 0.205
    bar_h = 0.315

    # ---- Panel A: Warm-Start Accuracy (DrugBank S0 & TWOSIDES Top-200) ----
    s0_m, s0_s = zip(*[get_ms(n, "drugbank_warm", "accuracy") for n in order_names])
    tw_m, tw_s = zip(*[get_ms(n, "twosides_warm_pair_free", "accuracy") for n in order_names])

    c_s0 = [PALETTE["berry_dark"] if n == "PharMOT-DDI" else PALETTE["navy"] for n in order_names]
    c_tw = [PALETTE["berry"] if n == "PharMOT-DDI" else PALETTE["teal"] for n in order_names]

    ax_a.barh(
        y + bar_off, s0_m, height=bar_h, xerr=s0_s, color=c_s0,
        edgecolor="none", linewidth=0,
        error_kw=dict(elinewidth=0.8, ecolor="#425061", capthick=0.8, capsize=1.8),
        label="DrugBank Warm (S0)", zorder=3,
    )
    ax_a.barh(
        y - bar_off, tw_m, height=bar_h, xerr=tw_s, color=c_tw,
        edgecolor="none", linewidth=0,
        error_kw=dict(elinewidth=0.8, ecolor="#425061", capthick=0.8, capsize=1.8),
        label="TWOSIDES Top-200", zorder=3,
    )
    ax_a.axhline(4.5, color=PALETTE["hairline"], lw=0.9, ls="--", zorder=2)
    ax_a.axhline(0.5, color=PALETTE["berry_sub"], lw=1.2, ls="-", zorder=2)

    for yi, n, m1, s1, m2, s2 in zip(y, order_names, s0_m, s0_s, tw_m, tw_s):
        fw = "bold" if n == "PharMOT-DDI" else "normal"
        col1 = PALETTE["berry_dark"] if n == "PharMOT-DDI" else PALETTE["navy_dark"]
        col2 = PALETTE["berry_dark"] if n == "PharMOT-DDI" else PALETTE["teal_dark"]
        ax_a.text(m1 + s1 + 0.12, yi + bar_off, f"{m1:.2f}", ha="left", va="center", fontsize=6.9, fontweight=fw, color=col1)
        ax_a.text(m2 + s2 + 0.12, yi - bar_off, f"{m2:.2f}", ha="left", va="center", fontsize=6.9, fontweight=fw, color=col2)

    ax_a.set_yticks(y)
    ax_a.set_yticklabels(order_names, fontsize=8.4, fontweight="bold")
    ax_a.get_yticklabels()[-1].set_color(PALETTE["berry_dark"])
    ax_a.set_xlim(92.8, 99.85)
    ax_a.set_ylim(-0.65, 10.65)
    ax_a.set_xlabel("5-Fold Test Accuracy (%)", fontsize=9.4, fontweight="bold")
    clean_axes(ax_a, grid_axis="x")
    leg_a = ax_a.legend(
        loc="upper center", ncol=2, frameon=True, facecolor="#FFFFFF",
        edgecolor="#DCE2E8", framealpha=0.95, fontsize=7.6, columnspacing=1.0, handlelength=1.2
    )
    style_borderless_legend(leg_a)
    ax_a.set_title("A  Warm-Start Accuracy (S0 & TWOSIDES)", loc="left", fontweight="bold")

    # ---- Panel B: Cold-Start Accuracy (DrugBank S1 & S2) ----
    s1_m, s1_s = zip(*[get_ms(n, "drugbank_one_cold", "accuracy") for n in order_names])
    s2_m, s2_s = zip(*[get_ms(n, "drugbank_two_cold", "accuracy") for n in order_names])

    c_s1 = [PALETTE["berry_dark"] if n == "PharMOT-DDI" else PALETTE["navy"] for n in order_names]
    c_s2 = [PALETTE["berry"] if n == "PharMOT-DDI" else PALETTE["amber"] for n in order_names]

    ax_b.barh(
        y + bar_off, s1_m, height=bar_h, xerr=s1_s, color=c_s1,
        edgecolor="none", linewidth=0,
        error_kw=dict(elinewidth=0.8, ecolor="#425061", capthick=0.8, capsize=1.8),
        label="One-Cold (S1)", zorder=3,
    )
    ax_b.barh(
        y - bar_off, s2_m, height=bar_h, xerr=s2_s, color=c_s2,
        edgecolor="none", linewidth=0,
        error_kw=dict(elinewidth=0.8, ecolor="#425061", capthick=0.8, capsize=1.8),
        label="Two-Cold (S2)", zorder=3,
    )
    ax_b.axhline(4.5, color=PALETTE["hairline"], lw=0.9, ls="--", zorder=2)
    ax_b.axhline(0.5, color=PALETTE["berry_sub"], lw=1.2, ls="-", zorder=2)

    for yi, n, m1, s1, m2, s2 in zip(y, order_names, s1_m, s1_s, s2_m, s2_s):
        fw = "bold" if n == "PharMOT-DDI" else "normal"
        col1 = PALETTE["berry_dark"] if n == "PharMOT-DDI" else PALETTE["navy_dark"]
        col2 = PALETTE["berry_dark"] if n == "PharMOT-DDI" else PALETTE["amber_dark"]
        ax_b.text(m1 + s1 + 0.65, yi + bar_off, f"{m1:.2f}", ha="left", va="center", fontsize=6.9, fontweight=fw, color=col1)
        ax_b.text(m2 + s2 + 0.65, yi - bar_off, f"{m2:.2f}", ha="left", va="center", fontsize=6.9, fontweight=fw, color=col2)

    # Concise gain & regime callouts cleanly inside empty right space (y=1..4 is KG collapse 50-61%)
    ax_b.text(
        79.8, 3.20,
        "Transductive Collapse\n(50.2%–60.9% Acc)",
        ha="center", va="center", fontsize=7.5, fontweight="bold", color=PALETTE["purple_dark"],
        bbox=dict(boxstyle="round,pad=0.24", fc=PALETTE["purple_bg"], ec=PALETTE["purple"], lw=0.75),
        zorder=6,
    )
    ax_b.text(
        79.8, 1.55,
        "PharMOT-DDI Gain:\n+7.17% S1 | +8.43% S2\n(p < 0.001)",
        ha="center", va="center", fontsize=7.3, fontweight="bold", color=PALETTE["berry_dark"],
        bbox=dict(boxstyle="round,pad=0.22", fc=PALETTE["berry_bg"], ec=PALETTE["berry"], lw=0.8),
        zorder=6,
    )

    ax_b.set_yticks(y)
    ax_b.set_yticklabels(order_names, fontsize=8.4, fontweight="bold")
    ax_b.get_yticklabels()[-1].set_color(PALETTE["berry_dark"])
    ax_b.set_xlim(45.0, 91.5)
    ax_b.set_ylim(-0.65, 10.65)
    ax_b.set_xlabel("5-Fold Test Accuracy (%)", fontsize=9.4, fontweight="bold")
    clean_axes(ax_b, grid_axis="x")
    leg_b = ax_b.legend(
        loc="upper center", ncol=2, frameon=True, facecolor="#FFFFFF",
        edgecolor="#DCE2E8", framealpha=0.95, fontsize=7.6, columnspacing=1.0, handlelength=1.2
    )
    style_borderless_legend(leg_b)
    ax_b.set_title("B  Cold-Start Accuracy (DrugBank S1 & S2)", loc="left", fontweight="bold")

    # ---- Panel C (Full-Width Bottom Row): Cold-Start Ranking (Macro-AUC) vs. Calibration (F1) Plane ----
    ax_c.set_xlim(51.5, 95.5)
    ax_c.set_ylim(0.0, 95.0)

    ax_c.plot([50, 95], [50, 95], color=PALETTE["hairline"], lw=1.1, ls="--", zorder=1)
    ax_c.text(
        59.5, 61.8, "F1 = Macro-AUC",
        fontsize=7.7, color=PALETTE["slate_mid"],
        rotation=45, rotation_mode="anchor", transform_rotates_text=True,
        ha="center", va="bottom", zorder=2,
    )

    # Soft shaded collapse zone (high AUC vs crashed F1)
    ax_c.add_patch(Rectangle((52.0, 1.5), 31.2, 41.0, facecolor=PALETTE["purple_bg"], edgecolor="none", alpha=0.62, zorder=1))
    ax_c.text(
        62.2, 36.2, "KG Logit-Shift Collapse\n(High AUC, Low F1)",
        ha="center", va="center", fontsize=7.8, fontweight="bold", color=PALETTE["purple_dark"], zorder=3,
    )

    inductive_set = {"SSI-DDI", "GMPNN-CS", "SA-DDI", "DSN-DDI", "MeTDDI"}

    for n in order_names:
        auc1, _ = get_ms(n, "drugbank_one_cold", "macro_auc")
        f1_1, _ = get_ms(n, "drugbank_one_cold", "f1")
        auc2, _ = get_ms(n, "drugbank_two_cold", "macro_auc")
        f1_2, _ = get_ms(n, "drugbank_two_cold", "f1")

        if n == "PharMOT-DDI":
            col, ms1, ms2, z = PALETTE["berry_dark"], 8.2, 7.6, 7
            lw_link = 1.85
        elif n in inductive_set:
            col, ms1, ms2, z = PALETTE["navy"], 6.0, 5.6, 5
            lw_link = 0.95
        else:
            col, ms1, ms2, z = PALETTE["purple"], 6.0, 5.6, 5
            lw_link = 0.95

        ax_c.plot([auc1, auc2], [f1_1, f1_2], color=col, lw=lw_link, alpha=0.58, zorder=z - 1)
        ax_c.plot(auc1, f1_1, marker="o", ms=ms1, color=col, markeredgecolor="#FFFFFF", markeredgewidth=0.75, zorder=z)
        ax_c.plot(auc2, f1_2, marker="D", ms=ms2, color="#FFFFFF", markeredgecolor=col, markeredgewidth=1.45, zorder=z)

    # Crisp non-overlapping direct labels for key exemplars on spacious panoramic canvas
    p_auc1, _ = get_ms("PharMOT-DDI", "drugbank_one_cold", "macro_auc")
    p_f1_1, _ = get_ms("PharMOT-DDI", "drugbank_one_cold", "f1")
    p_auc2, _ = get_ms("PharMOT-DDI", "drugbank_two_cold", "macro_auc")
    p_f1_2, _ = get_ms("PharMOT-DDI", "drugbank_two_cold", "f1")

    ax_c.annotate(
        f"PharMOT-DDI (S1):  {p_auc1:.1f} / {p_f1_1:.1f}",
        xy=(p_auc1, p_f1_1), xytext=(84.6, 87.8),
        ha="center", va="center", fontsize=7.6, fontweight="bold", color=PALETTE["berry_dark"],
        bbox=dict(boxstyle="round,pad=0.22", fc=PALETTE["berry_bg"], ec=PALETTE["berry"], lw=0.85),
        arrowprops=dict(arrowstyle="-|>", color=PALETTE["berry_dark"], lw=1.0), zorder=8,
    )
    ax_c.annotate(
        f"PharMOT-DDI (S2):  {p_auc2:.1f} / {p_f1_2:.1f}",
        xy=(p_auc2, p_f1_2), xytext=(74.6, 77.2),
        ha="center", va="center", fontsize=7.5, fontweight="bold", color=PALETTE["berry_dark"],
        bbox=dict(boxstyle="round,pad=0.22", fc=PALETTE["berry_bg"], ec=PALETTE["berry"], lw=0.85),
        arrowprops=dict(arrowstyle="-|>", color=PALETTE["berry_dark"], lw=1.0), zorder=8,
    )
    ax_c.text(88.6, 62.5, "2D/Motif S1", ha="center", va="center", fontsize=7.8, fontweight="bold", color=PALETTE["navy_dark"], zorder=6)
    ax_c.text(73.2, 47.5, "2D/Motif S2", ha="center", va="center", fontsize=7.8, fontweight="bold", color=PALETTE["navy_dark"], zorder=6)
    ax_c.text(81.6, 37.8, "TIGER", ha="left", va="center", fontsize=7.7, fontweight="bold", color=PALETTE["purple_dark"], zorder=6)
    ax_c.text(77.7, 22.8, "EmerGNN", ha="left", va="center", fontsize=7.7, fontweight="bold", color=PALETTE["purple_dark"], zorder=6)
    ax_c.text(67.6, 5.5, "SumGNN / MRCGNN", ha="left", va="center", fontsize=7.6, fontweight="bold", color=PALETTE["purple_dark"], zorder=6)

    handles_c = [
        Line2D([0], [0], color="none", marker="o", ms=6.2, markerfacecolor=PALETTE["berry_dark"], markeredgecolor="none", label="PharMOT-DDI"),
        Line2D([0], [0], color="none", marker="o", ms=5.8, markerfacecolor=PALETTE["navy"], markeredgecolor="none", label="2D/Motif Baselines"),
        Line2D([0], [0], color="none", marker="o", ms=5.8, markerfacecolor=PALETTE["purple"], markeredgecolor="none", label="KG/DDI Baselines"),
        Line2D([0], [0], color="none", marker="o", ms=5.6, markerfacecolor="#526071", markeredgecolor="none", label="One-Cold (S1)"),
        Line2D([0], [0], color="none", marker="D", ms=5.2, markerfacecolor="#FFFFFF", markeredgecolor="#526071", markeredgewidth=1.35, label="Two-Cold (S2)"),
    ]
    ax_c.legend(
        handles=handles_c, loc="upper left", ncol=5, frameon=True,
        facecolor="#FFFFFF", edgecolor="#DCE2E8", framealpha=0.95,
        fontsize=7.4, handletextpad=0.35, columnspacing=1.1,
    )
    ax_c.set_xlabel("Macro-AUC (%)", fontsize=9.4, fontweight="bold")
    ax_c.set_ylabel("F1 Score (%)", fontsize=9.4, fontweight="bold")
    clean_axes(ax_c, grid_axis="both")
    ax_c.set_title("C  Cold-Start Ranking vs. Calibration Gap", loc="left", fontweight="bold")

    save_dual_format(fig, "fig2_sota_benchmark_comparison", dpi=300)


# ---------------------------------------------------------------------------
# FIGURE 3: Ablation Studies & Removing External Chemical Pretraining (2-Row)
# Row 1: Panels A & B side-by-side | Row 2: Panel C spanning both columns
# ---------------------------------------------------------------------------
def build_fig3_ablation_efficiency(ms: dict) -> None:
    pm_s1 = ms["proposed_model_results"]["drugbank_one_cold"]["test_metrics"]
    variants = ms["ablation_study_drugbank_one_cold"]["variants"]
    feat_vars = [v for v in variants if v["table_group"] == "table1_features"]
    mech_vars = [v for v in variants if v["table_group"] == "table2_mechanisms"]
    cmp = ms["v09_vs_v10_ablation_of_chemberta"]

    pm_acc, pm_acc_sd = _exact_mean_std(pm_s1["accuracy"])
    pm_mauc, _ = _exact_mean_std(pm_s1["macro_auc"])
    pm_acc_vals = np.asarray(pm_s1["accuracy"]["values"], dtype=float)

    fig = plt.figure(figsize=(12.6, 8.20))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.14, 0.92], width_ratios=[1.0, 1.0], wspace=0.46, hspace=0.35)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    # ---- Panel A: Feature Channel Ablations (C0-C4 + PharMOT-DDI) ----
    short_f = {
        "F0": "C0: Base 2D Graph Only",
        "F1": "C1: w/o Electronic, Bond & ADME",
        "F2": "C2: w/o Mediators & OOF (SMILES)",
        "F3": "C3: w/o KR-LOO & Gate Context",
        "F4": "C4: w/o Spectral Relation Prior",
    }
    labels_a = [short_f[v["code"]] for v in feat_vars] + ["PharMOT-DDI (Full)"]
    acc_a, sd_a, mauc_a, sig_a = [], [], [], []
    for v in feat_vars:
        tm = v["drugbank_one_cold"]["test_metrics"]
        m, s = _exact_mean_std(tm["accuracy"])
        ma, _ = _exact_mean_std(tm["macro_auc"])
        _, pval = stats.ttest_rel(pm_acc_vals, np.asarray(tm["accuracy"]["values"], dtype=float))
        acc_a.append(m * 100.0)
        sd_a.append(s * 100.0)
        mauc_a.append(ma * 100.0)
        sig_a.append("***" if (pval < 0.001 and m < pm_acc) else "")
    acc_a.append(pm_acc * 100.0)
    sd_a.append(pm_acc_sd * 100.0)
    mauc_a.append(pm_mauc * 100.0)
    sig_a.append("")

    ya = np.arange(len(labels_a))[::-1]
    cols_a = [PALETTE["navy"] if i < len(feat_vars) else PALETTE["berry"] for i in range(len(labels_a))]
    ax_a.barh(
        ya, acc_a, height=0.54, xerr=sd_a, color=cols_a, edgecolor="none", linewidth=0,
        error_kw=dict(elinewidth=0.85, ecolor="#425061", capthick=0.85, capsize=2.0),
        label="Accuracy (Bar ± SD)", zorder=3,
    )
    ax_a.plot(mauc_a, ya, color=PALETTE["teal_dark"], lw=1.4, ls="--", zorder=4)
    for yi, ma, is_full in zip(ya, mauc_a, [False] * len(feat_vars) + [True]):
        ax_a.plot(
            ma, yi, marker="D", ms=6.2 if is_full else 5.4,
            color=PALETTE["berry_dark"] if is_full else PALETTE["teal_dark"],
            markeredgecolor="#FFFFFF", markeredgewidth=0.7, zorder=5,
        )
        ax_a.text(ma + 0.55, yi, f"{ma:.2f}", ha="left", va="center", fontsize=7.3,
                  fontweight="bold" if is_full else "normal",
                  color=PALETTE["berry_dark"] if is_full else PALETTE["teal_dark"], zorder=6)

    for yi, m, s, star in zip(ya, acc_a, sd_a, sig_a):
        ax_a.text(m - s - 0.45, yi, f"{m:.2f}{star}", ha="right", va="center", fontsize=7.3,
                  fontweight="bold", color="#FFFFFF", zorder=6)

    ax_a.axvline(pm_acc * 100.0, color=PALETTE["berry"], lw=0.9, ls=":", alpha=0.8, zorder=2)
    ax_a.set_yticks(ya)
    ax_a.set_yticklabels(labels_a, fontsize=8.0, fontweight="bold")
    ax_a.get_yticklabels()[-1].set_color(PALETTE["berry_dark"])
    ax_a.set_xlim(67.5, 96.5)
    ax_a.set_ylim(-0.62, 6.32)
    ax_a.set_xlabel("DrugBank One-Cold (S1) Score (%)", fontsize=9.3, fontweight="bold")
    clean_axes(ax_a, grid_axis="x")
    h_a = [
        Rectangle((0, 0), 1, 1, facecolor=PALETTE["navy"], edgecolor="none", lw=0, label="Acc (Variant)"),
        Rectangle((0, 0), 1, 1, facecolor=PALETTE["berry"], edgecolor="none", lw=0, label="Acc (Full)"),
        Line2D([0], [0], color=PALETTE["teal_dark"], lw=1.3, ls="--", marker="D", ms=4.8, label="Macro-AUC"),
    ]
    leg_a = ax_a.legend(
        handles=h_a, loc="upper center", ncol=3, frameon=True, facecolor="#FFFFFF",
        edgecolor="#DCE2E8", framealpha=0.95, fontsize=6.9, handlelength=1.0, columnspacing=0.65, handletextpad=0.35
    )
    style_borderless_legend(leg_a)
    ax_a.set_title("A  Feature Channel Ablations (DrugBank S1)", loc="left", fontweight="bold")

    # ---- Panel B: Iso-Feature Mechanism Ablations (M1-M4 + PharMOT-DDI) ----
    short_m = {
        "M1": "M1: Standard GINE",
        "M2": "M2: Dense Cross-Attention",
        "M3": "M3: Concatenation MLP",
        "M4": "M4: Equal-Weight Sum",
    }
    labels_b = [short_m[v["code"]] for v in mech_vars] + ["PharMOT-DDI (Full)"]
    acc_b, sd_b, mauc_b, sig_b = [], [], [], []
    for v in mech_vars:
        tm = v["drugbank_one_cold"]["test_metrics"]
        m, s = _exact_mean_std(tm["accuracy"])
        ma, _ = _exact_mean_std(tm["macro_auc"])
        _, pval = stats.ttest_rel(pm_acc_vals, np.asarray(tm["accuracy"]["values"], dtype=float))
        acc_b.append(m * 100.0)
        sd_b.append(s * 100.0)
        mauc_b.append(ma * 100.0)
        sig_b.append("***" if (pval < 0.001 and m < pm_acc) else "")
    acc_b.append(pm_acc * 100.0)
    sd_b.append(pm_acc_sd * 100.0)
    mauc_b.append(pm_mauc * 100.0)
    sig_b.append("")

    yb = np.arange(len(labels_b))[::-1]
    cols_b = [PALETTE["amber"] if v["code"] == "M4" else PALETTE["navy"] for v in mech_vars] + [PALETTE["berry"]]
    ax_b.barh(
        yb, acc_b, height=0.52, xerr=sd_b, color=cols_b, edgecolor="none", linewidth=0,
        error_kw=dict(elinewidth=0.85, ecolor="#425061", capthick=0.85, capsize=2.0),
        zorder=3,
    )
    ax_b.plot(mauc_b, yb, color=PALETTE["teal_dark"], lw=1.4, ls="--", zorder=4)
    for yi, ma, is_full in zip(yb, mauc_b, [False] * len(mech_vars) + [True]):
        ax_b.plot(
            ma, yi, marker="D", ms=6.2 if is_full else 5.4,
            color=PALETTE["berry_dark"] if is_full else PALETTE["teal_dark"],
            markeredgecolor="#FFFFFF", markeredgewidth=0.7, zorder=5,
        )
        ax_b.text(ma + 0.75, yi, f"{ma:.2f}", ha="left", va="center", fontsize=7.3,
                  fontweight="bold" if is_full else "normal",
                  color=PALETTE["berry_dark"] if is_full else PALETTE["teal_dark"], zorder=6)

    for yi, m, s, star in zip(yb, acc_b, sd_b, sig_b):
        if m < 70.0:
            ax_b.text(m + s + 0.9, yi, f"{m:.2f}{star} (-17.5%)", ha="left", va="center",
                      fontsize=7.3, fontweight="bold", color=PALETTE["amber_dark"], zorder=6)
        else:
            ax_b.text(m - s - 0.60, yi, f"{m:.2f}", ha="right", va="center",
                      fontsize=7.4, fontweight="bold", color="#FFFFFF", zorder=6)

    # Clean top headroom badge aligned symmetrically with Panel A's legend (zero collision with M3/M4/89.52!)
    ax_b.text(
        78.0, 4.92,
        "M4 Collapse: F1 44.8% (-35.7%), BCE 1.15",
        ha="center", va="center", fontsize=7.2, fontweight="bold", color=PALETTE["amber_dark"],
        bbox=dict(boxstyle="round,pad=0.22", fc=PALETTE["amber_bg"], ec=PALETTE["amber"], lw=0.75),
        zorder=6,
    )
    ax_b.axvline(pm_acc * 100.0, color=PALETTE["berry"], lw=0.9, ls=":", alpha=0.8, zorder=2)
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels(labels_b, fontsize=8.0, fontweight="bold")
    ax_b.get_yticklabels()[-1].set_color(PALETTE["berry_dark"])
    ax_b.set_xlim(58.0, 98.2)
    ax_b.set_ylim(-0.62, 5.48)
    ax_b.set_xlabel("DrugBank One-Cold (S1) Score (%)", fontsize=9.3, fontweight="bold")
    clean_axes(ax_b, grid_axis="x")
    ax_b.set_title("B  Iso-Feature Mechanism Ablations (S1)", loc="left", fontweight="bold")

    # ---- Panel C (Full-Width Bottom Row): Removing External Chemical Pretraining ----
    c_tasks = [
        ("drugbank_warm", "DrugBank Warm (S0)"),
        ("twosides_warm_pair_free", "TWOSIDES Top-200"),
        ("drugbank_one_cold", "DrugBank S1"),
        ("drugbank_two_cold", "DrugBank S2"),
    ]
    xc = np.arange(len(c_tasks))
    cw = 0.34
    v09_acc = [cmp[t]["accuracy"]["v09_mean"] * 100.0 for t, _ in c_tasks]
    v09_sd = [cmp[t]["accuracy"]["v09_std"] * 100.0 for t, _ in c_tasks]
    v10_acc = [cmp[t]["accuracy"]["v10_mean"] * 100.0 for t, _ in c_tasks]
    v10_sd = [cmp[t]["accuracy"]["v10_std"] * 100.0 for t, _ in c_tasks]
    d_acc_exact = [round(a, 2) - round(b, 2) for a, b in zip(v10_acc, v09_acc)]
    d_acc_lbl = [f"+{d:.2f}%" for d in d_acc_exact]

    ax_c.bar(
        xc - cw / 2.0, v09_acc, width=cw * 0.90, yerr=v09_sd, color=PALETTE["navy"],
        edgecolor="none", linewidth=0,
        error_kw=dict(elinewidth=0.85, ecolor="#425061", capthick=0.85, capsize=2.0),
        label="ChemBERTa-77M Variant (16.51M + 3.4M Frozen)", zorder=3,
    )
    ax_c.bar(
        xc + cw / 2.0, v10_acc, width=cw * 0.90, yerr=v10_sd, color=PALETTE["berry"],
        edgecolor="none", linewidth=0,
        error_kw=dict(elinewidth=0.85, ecolor="#425061", capthick=0.85, capsize=2.0),
        label="PharMOT-DDI (16.12M, Zero Pretraining)", zorder=3,
    )

    for xi, a10, s10, dlbl in zip(xc, v10_acc, v10_sd, d_acc_lbl):
        ax_c.text(
            xi, a10 + s10 + 1.05, dlbl,
            ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=PALETTE["berry_dark"],
            bbox=dict(boxstyle="round,pad=0.18", fc=PALETTE["berry_bg"], ec=PALETTE["berry"], lw=0.75),
            zorder=6,
        )

    # Clean parameter-savings callout positioned in the open white sky above S1 & S2
    ax_c.text(
        2.56, 95.8,
        "~3.8M Fewer Params\n(Zero External Pretraining)",
        ha="center", va="center", fontsize=7.4, fontweight="bold", color=PALETTE["navy_dark"],
        bbox=dict(boxstyle="round,pad=0.25", fc=PALETTE["navy_bg"], ec=PALETTE["navy"], lw=0.75),
        zorder=6,
    )

    # Dedicated spacious right bay for exact ΔAcc & ΔF1 (pp) inset (ZERO overlap with bars or badges!)
    ax_c.set_xlim(-0.58, 5.55)
    ax_c.set_ylim(64.0, 113.5)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([lbl for _, lbl in c_tasks], fontsize=8.4, fontweight="bold")
    ax_c.set_yticks(range(65, 101, 5))
    ax_c.set_ylabel("5-Fold Test Accuracy (%)", fontsize=9.3, fontweight="bold")
    clean_axes(ax_c, grid_axis="y")
    leg_c = ax_c.legend(
        loc="upper left", ncol=2, frameon=True, facecolor="#FFFFFF",
        edgecolor="#DCE2E8", framealpha=0.95, fontsize=7.2, handlelength=1.05, columnspacing=0.95,
    )
    style_borderless_legend(leg_c)

    ax_ins = ax_c.inset_axes([0.688, 0.15, 0.296, 0.72])
    ix = np.arange(4)
    iw = 0.36
    da_pp = [cmp[t]["accuracy"]["delta_v10_minus_v09"] * 100.0 for t, _ in c_tasks]
    df_pp = [cmp[t]["f1"]["delta_v10_minus_v09"] * 100.0 for t, _ in c_tasks]
    ax_ins.bar(ix - iw / 2, da_pp, width=iw * 0.9, color=PALETTE["berry_dark"], edgecolor="none", linewidth=0, label="ΔAcc", zorder=3)
    ax_ins.bar(ix + iw / 2, df_pp, width=iw * 0.9, color=PALETTE["teal"], edgecolor="none", linewidth=0, label="ΔF1", zorder=3)
    ax_ins.set_xticks(ix)
    ax_ins.set_xticklabels(["S0", "TWOSIDES", "S1", "S2"], fontsize=7.1, fontweight="bold")
    ax_ins.set_ylim(0, 2.35)
    ax_ins.set_yticks([0, 0.5, 1.0, 1.5, 2.0])
    ax_ins.tick_params(axis="y", labelsize=7.2, length=2.5)
    ax_ins.set_ylabel("Gain Δ (pp)", fontsize=7.8, fontweight="bold", labelpad=4.0)
    ax_ins.set_title("Net Gain vs. ChemBERTa-77M", fontsize=7.8, fontweight="bold", color=PALETTE["slate_dark"], pad=5.0)
    ax_ins.set_facecolor("#FAFBFD")
    ax_ins.spines["top"].set_visible(False)
    ax_ins.spines["right"].set_visible(False)
    ax_ins.grid(axis="y", color=PALETTE["slate_light"], ls="--", lw=0.55)
    leg_ins = ax_ins.legend(loc="upper left", frameon=False, fontsize=7.2, handlelength=1.0, labelspacing=0.25)
    style_borderless_legend(leg_ins)
    ax_ins.text(3.18, df_pp[3] + 0.07, "+1.87", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=PALETTE["teal_dark"])
    ax_ins.text(2.94, da_pp[3] + 0.07, "+0.72", ha="right", va="bottom", fontsize=7.0, fontweight="bold", color=PALETTE["berry_dark"])

    ax_c.set_title("C  Removing External Chemical Pretraining", loc="left", fontweight="bold")

    save_dual_format(fig, "fig3_ablation_and_efficiency", dpi=300)


# ---------------------------------------------------------------------------
# FIGURE 4: Dataset Profile, OOF Coverage & 5-Fold Paradigm Consistency (2-Row)
# Row 1: Panels A & B side-by-side | Row 2: Panel C spanning both columns
# ---------------------------------------------------------------------------
def build_fig4_dataset_fold_profile(ms: dict) -> None:
    prof_db = ms["dataset_profiles"]["drugbank"]
    prof_tw = ms["dataset_profiles"]["twosides_top200"]
    pm = ms["proposed_model_results"]
    sota_map = {b["name"]: b for b in ms["sota_baselines"]}

    fig = plt.figure(figsize=(12.6, 8.20))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 0.98], width_ratios=[1.10, 0.90], wspace=0.26, hspace=0.35)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    # ---- Panel A: Long-Tail Interaction Frequency Profile ----
    db_counts = np.array(prof_db["relation_counts_sorted"], dtype=float)
    tw_counts = np.array(prof_tw["relation_counts_sorted"], dtype=float)
    db_ranks = np.arange(1, len(db_counts) + 1)
    tw_ranks = np.arange(1, len(tw_counts) + 1)

    ax_a.plot(db_ranks, db_counts, color=PALETTE["berry_dark"], lw=2.2, label="DrugBank (86 Directed)", zorder=4)
    ax_a.fill_between(db_ranks, 1.0, db_counts, color=PALETTE["berry"], alpha=0.16, lw=0, zorder=2)

    ax_a.plot(tw_ranks, tw_counts, color=PALETTE["teal_dark"], lw=2.2, label="TWOSIDES Top-200 (Undirected)", zorder=4)
    ax_a.fill_between(tw_ranks, 1.0, tw_counts, color=PALETTE["teal"], alpha=0.14, lw=0, zorder=2)

    db_med = int(np.floor(np.median(db_counts) + 0.5))
    tw_med = int(np.floor(np.median(tw_counts) + 0.5))
    ax_a.axhline(np.median(db_counts), color=PALETTE["berry"], lw=1.05, ls=":", alpha=0.9, zorder=3)
    ax_a.axhline(np.median(tw_counts), color=PALETTE["teal"], lw=1.05, ls=":", alpha=0.9, zorder=3)

    ax_a.text(
        86, 420,
        f"DrugBank: 6–60,751\nMedian: {db_med:,} (10,125× skew)",
        ha="left", va="center", fontsize=7.6, fontweight="bold", color=PALETTE["berry_dark"],
        bbox=dict(boxstyle="round,pad=0.24", fc=PALETTE["berry_bg"], ec=PALETTE["berry"], lw=0.8),
        zorder=6,
    )
    ax_a.text(
        86, 46000,
        f"TWOSIDES: 7,411–28,568\nMedian: {tw_med:,} (3.9× skew)",
        ha="left", va="center", fontsize=7.6, fontweight="bold", color=PALETTE["teal_dark"],
        bbox=dict(boxstyle="round,pad=0.24", fc=PALETTE["teal_bg"], ec=PALETTE["teal"], lw=0.8),
        zorder=6,
    )

    ax_a.set_yscale("log")
    ax_a.set_xlim(0, 205)
    ax_a.set_ylim(3, 1.8e5)
    ax_a.set_xlabel("Relation Frequency Rank", fontsize=9.4, fontweight="bold")
    ax_a.set_ylabel("Positive Triples per Relation (Log)", fontsize=9.4, fontweight="bold")
    clean_axes(ax_a, grid_axis="both")
    ax_a.legend(loc="lower left", frameon=True, facecolor="#FFFFFF", edgecolor="#DCE2E8", framealpha=0.95, fontsize=7.7)
    ax_a.set_title("A  Long-Tail Interaction Frequency Profile", loc="left", fontweight="bold")

    # ---- Panel B: Single-Drug Mediator Coverage & OOF Scope ----
    db_obs = float(prof_db["pharma_coverage_pct"])
    db_oof = 100.0 - db_obs
    tw_obs = float(prof_tw["pharma_coverage_pct"])
    tw_oof = 100.0 - tw_obs

    cats_b = [
        f"DrugBank\n(N = {prof_db['pharma_total']:,}, V = {prof_db['pharma_vocab']:,})",
        f"TWOSIDES Top-200\n(N = {prof_tw['pharma_total']:,}, V = {prof_tw['pharma_vocab']:,})",
    ]
    xb = np.arange(2)
    bw = 0.46
    obs_v = [db_obs, tw_obs]
    oof_v = [db_oof, tw_oof]
    obs_c = [prof_db["pharma_covered"], prof_tw["pharma_covered"]]
    oof_c = [prof_db["pharma_total"] - prof_db["pharma_covered"], prof_tw["pharma_total"] - prof_tw["pharma_covered"]]

    ax_b.bar(xb, obs_v, width=bw, color=PALETTE["teal"], edgecolor="none", linewidth=0, label="Annotated (ChEMBL / DrugCentral)", zorder=3)
    ax_b.bar(xb, oof_v, width=bw, bottom=obs_v, color=PALETTE["amber"], edgecolor="none", linewidth=0, label="5-Fold Ridge OOF Imputed", zorder=3)

    for i in range(2):
        ax_b.text(xb[i], obs_v[i] / 2.0, f"{obs_v[i]:.2f}%\n({obs_c[i]:,} drugs)",
                  ha="center", va="center", fontsize=8.2, fontweight="bold", color="#FFFFFF", zorder=5)
        if oof_v[i] >= 15.0:
            ax_b.text(xb[i], obs_v[i] + oof_v[i] / 2.0, f"{oof_v[i]:.2f}%\n({oof_c[i]:,} drugs)",
                      ha="center", va="center", fontsize=8.2, fontweight="bold", color="#FFFFFF", zorder=5)
        else:
            ax_b.text(xb[i], obs_v[i] + oof_v[i] / 2.0, f"{oof_v[i]:.2f}%",
                      ha="center", va="center", fontsize=7.8, fontweight="bold", color="#FFFFFF", zorder=5)

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(cats_b, fontsize=8.3, fontweight="bold")
    ax_b.set_ylabel("Single-Drug Coverage Share (%)", fontsize=9.4, fontweight="bold")
    ax_b.set_xlim(-0.55, 1.55)
    ax_b.set_ylim(0, 126)
    ax_b.set_yticks(range(0, 101, 20))
    clean_axes(ax_b, grid_axis="y")
    leg_b = ax_b.legend(loc="upper center", frameon=True, facecolor="#FFFFFF", edgecolor="#DCE2E8", framealpha=0.95, fontsize=7.6)
    style_borderless_legend(leg_b)
    ax_b.set_title("B  Single-Drug Mediator Coverage & Imputation", loc="left", fontweight="bold")

    # ---- Panel C (Full-Width Bottom Row): Five-Fold Consistency Across Paradigms ----
    regimes = [
        ("drugbank_warm", "DrugBank Warm (S0)", "MRCGNN"),
        ("twosides_warm_pair_free", "TWOSIDES Top-200", "MRCGNN"),
        ("drugbank_one_cold", "DrugBank One-Cold (S1)", "TIGER"),
        ("drugbank_two_cold", "DrugBank Two-Cold (S2)", "TIGER"),
    ]
    seg_starts = [0.0, 6.5, 13.0, 19.5]

    for idx_r, ((tkey, rlbl, kg_name), x0) in enumerate(zip(regimes, seg_starts)):
        xs = np.arange(5, dtype=float) + x0
        pm_v = np.array(pm[tkey]["test_metrics"]["accuracy"]["values"]) * 100.0
        dsn_v = np.array(sota_map["DSN-DDI"][tkey]["test_metrics"]["accuracy"]["values"]) * 100.0
        kg_v = np.array(sota_map[kg_name][tkey]["test_metrics"]["accuracy"]["values"]) * 100.0

        lbl_pm = "PharMOT-DDI (Ours)" if idx_r == 0 else None
        lbl_dsn = "DSN-DDI (Best 2D)" if idx_r == 0 else None
        lbl_kg = "MRCGNN / TIGER (Best KG)" if idx_r == 0 else None

        ax_c.fill_between(xs, dsn_v, pm_v, color=PALETTE["berry"], alpha=0.14, lw=0, zorder=2)
        ax_c.plot(xs, pm_v, color=PALETTE["berry_dark"], lw=2.2, marker="o", ms=5.4,
                  markerfacecolor=PALETTE["berry"], label=lbl_pm, zorder=5)
        ax_c.plot(xs, dsn_v, color=PALETTE["navy_dark"], lw=1.7, ls="--", marker="s", ms=4.8,
                  markerfacecolor=PALETTE["navy"], label=lbl_dsn, zorder=4)
        ax_c.plot(xs, kg_v, color=PALETTE["purple_dark"], lw=1.6, ls=":", marker="^", ms=5.0,
                  markerfacecolor=PALETTE["purple"], label=lbl_kg, zorder=4)

        if idx_r < 3:
            ax_c.axvline(x0 + 5.25, color=PALETTE["hairline"], lw=1.0, ls="-", zorder=1)
        ax_c.text(x0 + 2.0, 47.2, "Fold 1–5", ha="center", va="center", fontsize=7.6, color=PALETTE["slate_mid"])

    ax_c.set_xticks([x0 + 2.0 for x0 in seg_starts])
    ax_c.set_xticklabels([r[1] for r in regimes], fontsize=8.5, fontweight="bold")
    ax_c.set_xlim(-0.85, 24.35)
    ax_c.set_ylim(44.5, 103.5)
    ax_c.set_ylabel("Per-Fold Test Accuracy (%)", fontsize=9.4, fontweight="bold")
    clean_axes(ax_c, grid_axis="y")
    # Clean single-row horizontal legend inside spacious open bottom-left bay (under 94-99% S0 & TWOSIDES curves)
    leg_c = ax_c.legend(
        loc="lower left", bbox_to_anchor=(0.015, 0.22), ncol=3, frameon=True,
        facecolor="#FFFFFF", edgecolor="#DCE2E8", framealpha=0.95,
        fontsize=7.6, columnspacing=1.1, handlelength=1.8,
    )
    style_borderless_legend(leg_c)
    ax_c.text(
        18.25, 95.8,
        "5/5 Fold Dominance Across All 4 Benchmarks",
        ha="center", va="center", fontsize=7.8, fontweight="bold", color=PALETTE["berry_dark"],
        bbox=dict(boxstyle="round,pad=0.25", fc=PALETTE["berry_bg"], ec=PALETTE["berry"], lw=0.85),
        zorder=6,
    )
    ax_c.set_title("C  Five-Fold Consistency Across Paradigms", loc="left", fontweight="bold")

    save_dual_format(fig, "fig4_dataset_and_fold_profile", dpi=300)


# ---------------------------------------------------------------------------
# ZERO-EMPTY BREATHABLE LATEX BOOKTABS TABLES (100% LOCKED DATA)
# ---------------------------------------------------------------------------
def _fmt_pct(metric_obj: dict) -> str:
    m, s = _exact_mean_std(metric_obj)
    return f"{m * 100.0:.2f} $\\pm$ {s * 100.0:.2f}"


def _fmt_loss(metric_obj: dict) -> str:
    m, s = _exact_mean_std(metric_obj)
    return f"{m:.4f} $\\pm$ {s:.4f}"


def _tex_escape(s: str) -> str:
    return s.replace("&", r"\&")


def generate_latex_tables(ms: dict) -> None:
    pm = ms["proposed_model_results"]
    sota = ms["sota_baselines"]
    cmp = ms["v09_vs_v10_ablation_of_chemberta"]

    # ---- Table 1: Complete SOTA Comparison (9 Baselines + PharMOT-DDI at bottom of each panel) ----
    # Order: 5 2D/Motif GNNs -> 4 KG/DDI Graph -> PharMOT-DDI
    sota_order = ["SSI-DDI", "GMPNN-CS", "SA-DDI", "DSN-DDI", "MeTDDI", "SumGNN", "MRCGNN", "EmerGNN", "TIGER"]
    sota_map = {b["name"]: b for b in sota}
    metrics_t1 = ["accuracy", "f1", "macro_ap", "macro_auc"]

    def _build_t1_block(task_left: str, task_right: str, include_cites: bool) -> List[str]:
        # Precompute best and second-best per column across all 10 models
        best_val: Dict[Tuple[str, str], float] = {}
        second_val: Dict[Tuple[str, str], float] = {}
        for t in (task_left, task_right):
            for m in metrics_t1:
                vals = [round(_exact_mean_std(sota_map[n][t]["test_metrics"][m])[0] * 100.0, 2) for n in sota_order]
                vals.append(round(_exact_mean_std(pm[t]["test_metrics"][m])[0] * 100.0, 2))
                uniq = sorted(set(vals), reverse=True)
                best_val[(t, m)] = uniq[0]
                second_val[(t, m)] = uniq[1] if len(uniq) > 1 else uniq[0]

        def _fmt_ranked(mobj: dict, t: str, m: str) -> str:
            mv, sv = _exact_mean_std(mobj)
            mr = round(mv * 100.0, 2)
            raw = f"{mv * 100.0:.2f} $\\pm$ {sv * 100.0:.2f}"
            if mr == best_val[(t, m)]:
                return f"\\textbf{{{raw}}}"
            if mr == second_val[(t, m)]:
                return f"\\underline{{{raw}}}"
            return raw

        rows: List[str] = []
        for idx, name in enumerate(sota_order):
            b = sota_map[name]
            m_lbl = f"{name}~\\citep{{{b['cite_key']}}}" if include_cites else name
            c_left = [_fmt_ranked(b[task_left]["test_metrics"][m], task_left, m) for m in metrics_t1]
            c_right = [_fmt_ranked(b[task_right]["test_metrics"][m], task_right, m) for m in metrics_t1]
            rows.append(f"{m_lbl} & " + " & ".join(c_left + c_right) + r" \\")
            if idx == 4:
                rows.append(r"\addlinespace[2pt]")

        rows.append(r"\midrule")
        pm_left = [_fmt_ranked(pm[task_left]["test_metrics"][m], task_left, m) for m in metrics_t1]
        pm_right = [_fmt_ranked(pm[task_right]["test_metrics"][m], task_right, m) for m in metrics_t1]
        rows.append(r"\textbf{PharMOT-DDI (Ours)} & " + " & ".join(pm_left + pm_right) + r" \\")
        return rows

    t1_lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Benchmark performance comparison of \textbf{PharMOT-DDI} against nine cross-paradigm state-of-the-art baselines across DrugBank (Warm-Start S0, One-Cold S1, Two-Cold S2) and TWOSIDES Top-200 (Warm Pair-Free) under identical 5-fold cross-validation splits and negative-sampling protocols (mean $\pm$ SD, \%).}",
        r"\label{tab:main_sota}",
        r"\renewcommand{\arraystretch}{1.18}",
        r"\setlength{\aboverulesep}{2.5pt}",
        r"\setlength{\belowrulesep}{2.5pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccc@{\hspace{1.4em}}cccc}",
        r"\toprule",
        r"\multicolumn{9}{l}{\textit{Panel A: Warm-Start Benchmarks (DrugBank S0 and TWOSIDES Top-200 Pair-Free)}} \\",
        r"\addlinespace[2pt]",
        r"& \multicolumn{4}{c}{\textbf{DrugBank Warm-Start (S0)}} & \multicolumn{4}{c}{\textbf{TWOSIDES Top-200 (Pair-Free)}} \\",
        r"\cmidrule(lr){2-5} \cmidrule(lr){6-9}",
        r"\textbf{Method} & \textbf{Acc} & \textbf{F1} & \textbf{Macro-AP} & \textbf{Macro-AUC} & \textbf{Acc} & \textbf{F1} & \textbf{Macro-AP} & \textbf{Macro-AUC} \\",
        r"\midrule",
    ]
    t1_lines.extend(_build_t1_block("drugbank_warm", "twosides_warm_pair_free", include_cites=True))
    t1_lines.extend([
        r"\midrule\addlinespace[5pt]",
        r"\multicolumn{9}{l}{\textit{Panel B: Cold-Start Benchmarks (DrugBank One-Cold S1 and Two-Cold S2)}} \\",
        r"\addlinespace[2pt]",
        r"& \multicolumn{4}{c}{\textbf{DrugBank One-Cold (S1)}} & \multicolumn{4}{c}{\textbf{DrugBank Two-Cold (S2)}} \\",
        r"\cmidrule(lr){2-5} \cmidrule(lr){6-9}",
        r"\textbf{Method} & \textbf{Acc} & \textbf{F1} & \textbf{Macro-AP} & \textbf{Macro-AUC} & \textbf{Acc} & \textbf{F1} & \textbf{Macro-AP} & \textbf{Macro-AUC} \\",
        r"\midrule",
    ])
    t1_lines.extend(_build_t1_block("drugbank_one_cold", "drugbank_two_cold", include_cites=False))
    t1_lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\vspace{3pt}",
        r"\begin{minipage}{\textwidth}\footnotesize\textit{Notes:} \textbf{Bold} indicates the best score per column and \underline{underline} indicates the second-best score across all 10 models (5-fold mean $\pm$ SD in \%). Paired two-sided $t$-tests confirm statistically significant Accuracy gains for PharMOT-DDI over every competing baseline across all four tasks ($p \le 0.0115$ on TWOSIDES, $p \le 0.0039$ on DrugBank S0, and $p < 0.001$ on DrugBank S1 and S2).\end{minipage}",
        r"\end{table}",
    ])
    (FIG_DIR / "table1_main_sota.tex").write_text("\n".join(t1_lines) + "\n", encoding="utf-8")

    # ---- Table 2: Feature Channel Ablations (DrugBank S1, Honest Statistical-Tie Bolding) ----
    pm_s1 = pm["drugbank_one_cold"]["test_metrics"]
    pm_s1_acc_vals = np.asarray(pm_s1["accuracy"]["values"], dtype=float)
    pm_s1_acc_m, _ = _exact_mean_std(pm_s1["accuracy"])
    variants = ms["ablation_study_drugbank_one_cold"]["variants"]
    feat_vars = [v for v in variants if v["table_group"] == "table1_features"]
    mech_vars = [v for v in variants if v["table_group"] == "table2_mechanisms"]

    feat_code_map = {"F0": "C0", "F1": "C1", "F2": "C2", "F3": "C3", "F4": "C4"}
    feat_paper_names = {
        "F0": "Base 2D Graph Only",
        "F1": "w/o Electronic, Bond & ADME",
        "F2": "w/o Mediators & OOF (SMILES)",
        "F3": "w/o KR-LOO & Gate Context",
        "F4": "w/o Spectral Relation Prior",
    }
    mech_paper_names = {
        "M1": "Standard GINE (w/o Global--Local Interaction)",
        "M2": "Dense Cross-Attention (w/o Dustbin Partial OT)",
        "M3": "Concatenation MLP (w/o Directed PK/PD Roles)",
        "M4": "Equal-Weight Sum (w/o Soft Gate & EMA Calibration)",
    }

    t2_lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Feature channel ablation study on DrugBank One-Cold (S1, 5-fold cross-validation, mean $\pm$ SD). Metrics are reported in \% except BCE Loss.}",
        r"\label{tab:ablation_features}",
        r"\renewcommand{\arraystretch}{1.18}",
        r"\setlength{\aboverulesep}{2.5pt}",
        r"\setlength{\belowrulesep}{2.5pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"\textbf{Code} & \textbf{Variant} & \textbf{Acc (\%)} & \textbf{$\Delta$Acc} & \textbf{F1 (\%)} & \textbf{Macro-AP (\%)} & \textbf{Micro-AP (\%)} & \textbf{Macro-AUC (\%)} & \textbf{BCE Loss} \\",
        r"\midrule",
    ]
    for v in feat_vars:
        tm = v["drugbank_one_cold"]["test_metrics"]
        va_m, _ = _exact_mean_std(tm["accuracy"])
        dacc = (va_m - pm_s1_acc_m) * 100.0
        _, pval = stats.ttest_rel(pm_s1_acc_vals, np.asarray(tm["accuracy"]["values"], dtype=float))
        star = "^{***}" if (pval < 0.001 and dacc < 0) else ""
        disp_code = feat_code_map.get(v["code"], v["code"])
        t2_lines.append(
            f"{disp_code} & {_tex_escape(feat_paper_names.get(v['code'], v['paper_name']))} & {_fmt_pct(tm['accuracy'])} & "
            f"${dacc:+.2f}{star}$ & {_fmt_pct(tm['f1'])} & {_fmt_pct(tm['macro_ap'])} & "
            f"{_fmt_pct(tm['micro_ap'])} & {_fmt_pct(tm['macro_auc'])} & {_fmt_loss(tm['loss'])} \\\\"
        )
    # Full PharMOT-DDI at bottom: bold Macro-AP, Micro-AP, Macro-AUC; do NOT bold non-significant Acc/F1/Loss ties!
    t2_lines.extend([
        r"\midrule",
        f"\\textbf{{Full}} & \\textbf{{PharMOT-DDI (Ours)}} & {_fmt_pct(pm_s1['accuracy'])} & $0.00$ & "
        f"{_fmt_pct(pm_s1['f1'])} & \\textbf{{{_fmt_pct(pm_s1['macro_ap'])}}} & "
        f"\\textbf{{{_fmt_pct(pm_s1['micro_ap'])}}} & \\textbf{{{_fmt_pct(pm_s1['macro_auc'])}}} & "
        f"{_fmt_loss(pm_s1['loss'])} \\\\",
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\vspace{3pt}",
        r"\begin{minipage}{\textwidth}\footnotesize\textit{Notes:} $\Delta$Acc denotes percentage-point change relative to full PharMOT-DDI ($^{***}$ paired two-sided $t$-test $p < 0.001$). Fixed-threshold Acc, F1, and Loss differences for C1 and C4 are statistically indistinguishable noise ties ($p > 0.30$) and are intentionally left unbolded; \textbf{bold} highlights full-model optimality on threshold-free Macro-AP, Micro-AP, and Macro-AUC.\end{minipage}",
        r"\end{table}",
    ])
    (FIG_DIR / "table2_ablation_features.tex").write_text("\n".join(t2_lines) + "\n", encoding="utf-8")

    # ---- Table 3: Iso-Feature Mechanism Ablations (DrugBank S1, Honest Statistical-Tie Bolding) ----
    t3_lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Iso-feature mechanism replacement ablation study on DrugBank One-Cold (S1, 5-fold cross-validation, mean $\pm$ SD). All variants consume identical multi-modal input features to isolate architectural inductive bias.}",
        r"\label{tab:ablation_mechanisms}",
        r"\renewcommand{\arraystretch}{1.18}",
        r"\setlength{\aboverulesep}{2.5pt}",
        r"\setlength{\belowrulesep}{2.5pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"\textbf{Code} & \textbf{Variant} & \textbf{Acc (\%)} & \textbf{$\Delta$Acc} & \textbf{F1 (\%)} & \textbf{Macro-AP (\%)} & \textbf{Micro-AP (\%)} & \textbf{Macro-AUC (\%)} & \textbf{BCE Loss} \\",
        r"\midrule",
    ]
    for v in mech_vars:
        tm = v["drugbank_one_cold"]["test_metrics"]
        va_m, _ = _exact_mean_std(tm["accuracy"])
        dacc = (va_m - pm_s1_acc_m) * 100.0
        _, pval = stats.ttest_rel(pm_s1_acc_vals, np.asarray(tm["accuracy"]["values"], dtype=float))
        star = "^{***}" if (pval < 0.001 and dacc < 0) else ""
        t3_lines.append(
            f"{v['code']} & {_tex_escape(mech_paper_names.get(v['code'], v['paper_name']))} & {_fmt_pct(tm['accuracy'])} & "
            f"${dacc:+.2f}{star}$ & {_fmt_pct(tm['f1'])} & {_fmt_pct(tm['macro_ap'])} & "
            f"{_fmt_pct(tm['micro_ap'])} & {_fmt_pct(tm['macro_auc'])} & {_fmt_loss(tm['loss'])} \\\\"
        )
    # Full PharMOT-DDI at bottom: bold Macro-AUC & Loss; leave non-significant M1-M3 ties unbolded!
    t3_lines.extend([
        r"\midrule",
        f"\\textbf{{Full}} & \\textbf{{PharMOT-DDI (Ours)}} & {_fmt_pct(pm_s1['accuracy'])} & $0.00$ & "
        f"{_fmt_pct(pm_s1['f1'])} & {_fmt_pct(pm_s1['macro_ap'])} & "
        f"{_fmt_pct(pm_s1['micro_ap'])} & \\textbf{{{_fmt_pct(pm_s1['macro_auc'])}}} & "
        f"\\textbf{{{_fmt_loss(pm_s1['loss'])}}} \\\\",
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\vspace{3pt}",
        r"\begin{minipage}{\textwidth}\footnotesize\textit{Notes:} $\Delta$Acc denotes percentage-point change relative to full PharMOT-DDI ($^{***}$ paired two-sided $t$-test $p < 0.001$; M4 also drops $-35.73$ pp in F1 and $+0.7140$ in BCE Loss). Differences among M1--M3 and full PharMOT-DDI on fixed-threshold Acc/F1 are statistically indistinguishable ($p \ge 0.37$) and left unbolded; \textbf{bold} marks full-model optimality on Macro-AUC and BCE Loss.\end{minipage}",
        r"\end{table}",
    ])
    (FIG_DIR / "table3_ablation_mechanisms.tex").write_text("\n".join(t3_lines) + "\n", encoding="utf-8")

    # ---- Table 4: Per-Fold Breakdown of PharMOT-DDI + ChemBERTa-77M Variant & Delta ----
    t4_lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Complete 5-fold per-fold test breakdown of \textbf{PharMOT-DDI} (16.12M trainable parameters, zero external pretraining) across all four benchmarks alongside the \textbf{ChemBERTa-77M Variant} (16.51M trainable + $\sim$3.4M frozen parameters) and net gain ($\Delta$).}",
        r"\label{tab:per_fold_breakdown}",
        r"\renewcommand{\arraystretch}{1.16}",
        r"\setlength{\aboverulesep}{2.5pt}",
        r"\setlength{\belowrulesep}{2.5pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"\textbf{Benchmark / Fold} & \textbf{Best Epoch} & \textbf{Acc (\%)} & \textbf{F1 (\%)} & \textbf{Macro-AP (\%)} & \textbf{Micro-AP (\%)} & \textbf{Macro-AUC (\%)} & \textbf{BCE Loss} \\",
        r"\midrule",
    ]
    task_meta = [
        ("drugbank_warm", "DrugBank Warm-Start (S0)"),
        ("drugbank_one_cold", "DrugBank One-Cold (S1)"),
        ("drugbank_two_cold", "DrugBank Two-Cold (S2)"),
        ("twosides_warm_pair_free", "TWOSIDES Top-200 (Pair-Free)"),
    ]
    for t_idx, (tkey, ttitle) in enumerate(task_meta):
        t4_lines.append(f"\\multicolumn{{8}}{{l}}{{\\textit{{{ttitle}}}}} \\\\")
        bdata = pm[tkey]
        for fr in bdata["fold_results"]:
            t4_lines.append(
                f"\\quad Fold {fr['fold']} & {fr['best_epoch']} & "
                f"{fr['accuracy'] * 100.0:.2f} & {fr['f1'] * 100.0:.2f} & "
                f"{fr['macro_ap'] * 100.0:.2f} & {fr['micro_ap'] * 100.0:.2f} & "
                f"{fr['macro_auc'] * 100.0:.2f} & {fr['loss']:.4f} \\\\"
            )
        sm = bdata["test_metrics"]
        eps = [fr["best_epoch"] for fr in bdata["fold_results"]]
        ep_str = f"{eps[0]}" if len(set(eps)) == 1 else f"{min(eps)}--{max(eps)}"
        c = cmp[tkey]

        def _v09_pct(mkey: str) -> str:
            return f"{c[mkey]['v09_mean'] * 100.0:.2f} $\\pm$ {c[mkey]['v09_std'] * 100.0:.2f}"

        def _d_pct(mkey: str) -> str:
            v10_r = round(_exact_mean_std(sm[mkey])[0] * 100.0, 2)
            v09_r = round(c[mkey]["v09_mean"] * 100.0, 2)
            return f"${v10_r - v09_r:+.2f}$"

        d_loss = _exact_mean_std(sm["loss"])[0] - c["loss"]["v09_mean"]
        t4_lines.extend([
            f"\\quad ChemBERTa-77M Variant (Mean $\\pm$ SD) & -- & {_v09_pct('accuracy')} & {_v09_pct('f1')} & "
            f"{_v09_pct('macro_ap')} & {_v09_pct('micro_ap')} & {_v09_pct('macro_auc')} & "
            f"{c['loss']['v09_mean']:.4f} $\\pm$ {c['loss']['v09_std']:.4f} \\\\",
            f"\\quad \\textbf{{PharMOT-DDI (Mean $\\pm$ SD)}} & \\textbf{{{ep_str}}} & "
            f"\\textbf{{{_fmt_pct(sm['accuracy'])}}} & \\textbf{{{_fmt_pct(sm['f1'])}}} & "
            f"\\textbf{{{_fmt_pct(sm['macro_ap'])}}} & \\textbf{{{_fmt_pct(sm['micro_ap'])}}} & "
            f"\\textbf{{{_fmt_pct(sm['macro_auc'])}}} & \\textbf{{{_fmt_loss(sm['loss'])}}} \\\\",
            f"\\quad $\\Delta$ (PharMOT-DDI $-$ ChemBERTa-77M) & -- & {_d_pct('accuracy')} & {_d_pct('f1')} & "
            f"{_d_pct('macro_ap')} & {_d_pct('micro_ap')} & {_d_pct('macro_auc')} & ${d_loss:+.4f}$ \\\\",
        ])
        if t_idx < len(task_meta) - 1:
            t4_lines.append(r"\midrule")

    t4_lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\vspace{3pt}",
        r"\begin{minipage}{\textwidth}\footnotesize\textit{Notes:} All metrics except BCE Loss are reported in \%. Removing frozen ChemBERTa-77M-MTR reduces parameter overhead by $\sim$3.8M total parameters (0.39M trainable + $\sim$3.4M frozen) while improving Accuracy and F1 across all four benchmarks, with the largest cold-start gains on DrugBank S2 ($+0.72$ pp Acc, $+1.87$ pp F1, $-0.0344$ Loss).\end{minipage}",
        r"\end{table}",
    ])
    # Wait: replace '--' in Best Ep. column of ChemBERTa/Delta rows with 'N/A' or '\textemdash' so ZERO '--' placeholders exist!
    t4_str = "\n".join(t4_lines).replace(" & -- & ", r" & \textemdash{} & ") + "\n"
    (FIG_DIR / "table4_per_fold_breakdown.tex").write_text(t4_str, encoding="utf-8")
    print("[SAVED] table1_main_sota.tex, table2_ablation_features.tex, table3_ablation_mechanisms.tex, table4_per_fold_breakdown.tex")


def _fmt_hu(val: float, dec: int = 3, signed: bool = False) -> str:
    """Standard half-up decimal formatting (avoids Python banker's rounding drift)."""
    factor = 10 ** dec
    sgn = -1 if val < 0 else 1
    rounded = sgn * (int(np.floor(abs(val) * factor + 0.5)) / factor)
    fmt = f"{{:{'+' if signed else ''}.{dec}f}}"
    return fmt.format(rounded)


# ---------------------------------------------------------------------------
# FIGURE 5: Global Mechanistic Interpretability Across 177,944 Held-Out Pairs
# ---------------------------------------------------------------------------
def build_fig5_mechanistic_interpretability(interp: dict) -> None:
    reg = interp["regime_interpretability"]
    r_keys = ["warm", "one_cold", "two_cold"]
    r_labels = ["Warm\n(S0)", "One-Cold\n(S1)", "Two-Cold\n(S2)"]

    fig, (ax_a, ax_b, ax_c) = plt.subplots(
        1, 3, figsize=(15.4, 4.75), gridspec_kw={"width_ratios": [0.98, 1.05, 1.07], "wspace": 0.35}
    )

    # ---- Panel A: Expert Share & Calibration Offset Across Regimes ----
    xa = np.arange(3)
    bw = 0.43
    e_names = ["E1 Global", "E2 Partial OT", "E3 PK/PD Role", "E4 5-View KR-LOO"]
    e_cols = [PALETTE["navy"], PALETTE["teal"], PALETTE["amber"], PALETTE["berry"]]
    shares = np.array([reg[k]["expert_share_mean"] for k in r_keys], dtype=float) * 100.0  # (3, 4)

    bottom = np.zeros(3)
    for ei in range(4):
        vals = shares[:, ei]
        ax_a.bar(
            xa, vals, width=bw, bottom=bottom, color=e_cols[ei],
            edgecolor="none", linewidth=0, label=e_names[ei], zorder=3,
        )
        for ri in range(3):
            y_mid = bottom[ri] + vals[ri] / 2.0
            fs_lbl = 6.9 if vals[ri] < 10.0 else 7.6
            ax_a.text(
                xa[ri], y_mid, f"{_fmt_hu(vals[ri], 1)}%",
                ha="center", va="center", fontsize=fs_lbl, fontweight="bold", color="#FFFFFF", zorder=5,
            )
        bottom += vals

    # Borderless understated endpoint calibration offset text cleanly above each bar
    for ri, rk in enumerate(r_keys):
        d_ep = reg[rk]["ep_shift_mean"]
        c_txt = PALETTE["navy_dark"] if d_ep >= 0 else PALETTE["berry_dark"]
        ax_a.text(
            xa[ri], 103.8, rf"$\delta_{{\mathrm{{ep}}}} = {_fmt_hu(d_ep, 3, signed=True)}$",
            ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=c_txt, zorder=6,
        )

    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(r_labels, fontsize=8.5, fontweight="bold")
    ax_a.set_ylabel("Mean |Logit| Contribution Share (%)", fontsize=9.1, fontweight="bold")
    ax_a.set_xlim(-0.62, 2.62)
    ax_a.set_ylim(0, 134.0)
    ax_a.set_yticks(range(0, 101, 20))
    clean_axes(ax_a, grid_axis="y")
    leg_a = ax_a.legend(
        loc="upper center", ncol=2, frameon=True, facecolor="#FFFFFF",
        edgecolor="#E2E8F0", framealpha=0.95, fontsize=7.2, columnspacing=0.9, handlelength=1.05,
    )
    style_borderless_legend(leg_a)
    ax_a.set_title("A  Expert Share & Calibration", loc="left", fontweight="bold")

    # ---- Panel B: Partial-OT Concentration Gate (gamma) & Dustbin Rejection Mass ----
    xb = np.arange(3)
    bar_w_b = 0.138
    # Explicit central gap separating (gamma+, gamma-) from (Dustbin+, Dustbin-) inside each regime
    offs_b = [-0.295, -0.118, 0.118, 0.295]
    g_pos = [reg[k]["gamma_pos_mean"] for k in r_keys]
    g_neg = [reg[k]["gamma_neg_mean"] for k in r_keys]
    d_pos = [reg[k]["dust_frac_pos_mean"] for k in r_keys]
    d_neg = [reg[k]["dust_frac_neg_mean"] for k in r_keys]

    series_b = [
        (offs_b[0], g_pos, PALETTE["berry_dark"], r"$\bar{\gamma}_+$ (Positive)"),
        (offs_b[1], g_neg, PALETTE["silver"], r"$\bar{\gamma}_-$ (Negative)"),
        (offs_b[2], d_pos, PALETTE["teal"], "Dustbin Mass (Positive)"),
        (offs_b[3], d_neg, PALETTE["amber"], "Dustbin Mass (Negative)"),
    ]
    b_halo = [pe.withStroke(linewidth=2.0, foreground="#FFFFFF")]
    for idx_s, (off, vals, col, lbl) in enumerate(series_b):
        bars = ax_b.bar(xb + off, vals, width=bar_w_b, color=col, edgecolor="none", linewidth=0, label=lbl, zorder=3)
        x_nudge = 0.016 if idx_s == 1 else (-0.012 if idx_s == 2 else 0.0)
        for bar, v in zip(bars, vals):
            ax_b.text(
                bar.get_x() + bar.get_width() / 2.0 + x_nudge,
                v + 0.018,
                _fmt_hu(v, 3),
                ha="center", va="bottom", fontsize=6.4, fontweight="bold",
                color=PALETTE["slate_mid"] if col == PALETTE["silver"] else col,
                path_effects=b_halo,
                zorder=5,
            )

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(r_labels, fontsize=8.5, fontweight="bold")
    ax_b.set_ylabel("Mean Score / Fraction (0–1)", fontsize=9.1, fontweight="bold")
    ax_b.set_xlim(-0.58, 2.58)
    ax_b.set_ylim(0, 1.18)
    ax_b.set_yticks(np.arange(0.0, 1.01, 0.2))
    clean_axes(ax_b, grid_axis="y")
    leg_b = ax_b.legend(
        loc="upper center", ncol=2, frameon=True, facecolor="#FFFFFF",
        edgecolor="#E2E8F0", framealpha=0.95, fontsize=6.8, columnspacing=0.65, handlelength=1.0,
    )
    style_borderless_legend(leg_b)
    ax_b.set_title("B  Partial OT Concentration & Dustbin Mass", loc="left", fontweight="bold")

    # ---- Panel C: Directed PK Asymmetry vs. Symmetric PD Separation ----
    xc = np.arange(3)
    bar_w_c = 0.145
    # Explicit central gap separating PK pair from PD pair inside each regime
    offs_c = [-0.285, -0.125, 0.125, 0.285]
    pk_on_pk = [reg[k]["pk_role_asym_pk_mean"] for k in r_keys]
    pk_on_pd = [reg[k]["pk_role_asym_pd_mean"] for k in r_keys]
    pd_on_pd = [reg[k]["pd_role_mag_pd_mean"] for k in r_keys]
    pd_on_pk = [reg[k]["pd_role_mag_pk_mean"] for k in r_keys]

    series_c = [
        (offs_c[0], pk_on_pk, PALETTE["amber"], r"$|\mathrm{PK}_{\mathrm{fwd}}-\mathrm{PK}_{\mathrm{rev}}|$ (PK classes)"),
        (offs_c[1], pk_on_pd, PALETTE["silver"], r"$|\mathrm{PK}_{\mathrm{fwd}}-\mathrm{PK}_{\mathrm{rev}}|$ (PD classes)"),
        (offs_c[2], pd_on_pd, PALETTE["berry"], r"$|\mathrm{PD}_{\mathrm{sym}}|$ (PD classes)"),
        (offs_c[3], pd_on_pk, PALETTE["navy"], r"$|\mathrm{PD}_{\mathrm{sym}}|$ (PK classes)"),
    ]
    for off, vals, col, lbl in series_c:
        bars = ax_c.bar(xc + off, vals, width=bar_w_c, color=col, edgecolor="none", linewidth=0, label=lbl, zorder=3)
        for bar, v in zip(bars, vals):
            ax_c.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 0.055,
                f"{v:.2f}",
                ha="center", va="bottom", fontsize=6.6, fontweight="bold",
                color=PALETTE["slate_mid"] if col == PALETTE["silver"] else col,
                zorder=5,
            )

    # Borderless understated enrichment ratio callouts (zero heavy boxes!)
    for ri in range(3):
        r_pk = pk_on_pk[ri] / pk_on_pd[ri]
        r_pd = pd_on_pd[ri] / pd_on_pk[ri]
        y_pk = max(pk_on_pk[ri], pk_on_pd[ri]) + 0.31
        y_pd = max(pd_on_pd[ri], pd_on_pk[ri]) + 0.31
        ax_c.text(
            xc[ri] - 0.205, y_pk, f"{r_pk:.2f}×",
            ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=PALETTE["amber_dark"], zorder=6,
        )
        ax_c.text(
            xc[ri] + 0.205, y_pd, f"{r_pd:.2f}×",
            ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=PALETTE["berry_dark"], zorder=6,
        )

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(r_labels, fontsize=8.5, fontweight="bold")
    ax_c.set_ylabel("Mean Expert 3 Bilinear Magnitude", fontsize=9.1, fontweight="bold")
    ax_c.set_xlim(-0.58, 2.58)
    ax_c.set_ylim(0, 4.35)
    ax_c.set_yticks([0.0, 1.0, 2.0, 3.0])
    clean_axes(ax_c, grid_axis="y")
    leg_c = ax_c.legend(
        loc="upper center", ncol=2, frameon=True, facecolor="#FFFFFF",
        edgecolor="#E2E8F0", framealpha=0.95, fontsize=6.3, columnspacing=0.55, handlelength=0.95,
    )
    style_borderless_legend(leg_c)
    ax_c.set_title("C  Directed PK Asymmetry vs. Symmetric PD", loc="left", fontweight="bold")

    save_dual_format(fig, "fig5_mechanistic_interpretability", dpi=300)


# ---------------------------------------------------------------------------
# 3D PHONG-SHADED MOLECULAR & PHARMACOPHORE COMPLEX RENDERER (FIGURES 6-8)
# ---------------------------------------------------------------------------
# Refined open crystallographic ball-and-stick radii (30-35% sleeker than heavy space-filling bubbles)
ATOM_RADII_A: Dict[str, float] = {
    "C": 0.30, "N": 0.30, "O": 0.29, "F": 0.28, "Cl": 0.35, "S": 0.34, "P": 0.34, "Br": 0.36,
}

# Human-readable medicinal chemistry motif names (ZERO raw SMILES or code shorthand in plots!)
MOTIF_NAMES_BY_CASE: Dict[str, Tuple[List[str], List[str]]] = {
    "one_cold__Ciprofloxacin_Haloperidol": (
        ["C3-Carboxyl", "Fluoroquinolone", "N1-Cyclopropyl", "C7-Piperazine"],
        ["4-OH-Piperidine", "Butyrophenone", "4-Fluorophenyl", "4-Chlorophenyl"],
    ),
    "one_cold__Rifampin_Lovastatin": (
        ["C27-Methoxy", "Ansamycin Core", "C25-Ester", "C25-Acetyl"],
        ["Decalin Core", "Ethylene Link", "δ-Lactone Ring", "Ester Oxygen", "2-Methylbutyryl"],
    ),
    "two_cold__Fentanyl_Metoprolol": (
        ["Propionyl", "Anilide N", "Piperidine Core", "Phenethyl Link", "Phenethyl Ph", "Anilide Ph"],
        ["Methoxy Tail", "Ethyl Spacer", "Phenoxy Ring", "Ether Oxygen", "Hydroxypropyl", "Secondary Amine", "Isopropyl Tail"],
    ),
}


def _canonicalize_3d(coords_raw: Sequence[Sequence[float]]) -> Tuple[np.ndarray, Tuple[float, float, float]]:
    """Centers 3D MMFF94 coordinates and aligns principal axes via SVD (longest X, mid Y, thin Z)."""
    pts = np.asarray(coords_raw, dtype=float)
    pts = pts - pts.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(pts, full_matrices=False)
    aligned = pts @ vt.T
    # Ensure deterministic orientation (right-handed & consistent sign)
    if np.linalg.det(vt) < 0:
        aligned[:, 2] *= -1.0
    if aligned[:, 0].max() < abs(aligned[:, 0].min()):
        aligned[:, 0] *= -1.0
        aligned[:, 1] *= -1.0
    spans = tuple(float(aligned[:, ax_i].max() - aligned[:, ax_i].min()) for ax_i in range(3))
    return aligned, spans


def _project_3d(
    pts: np.ndarray,
    elev_deg: float = 22.0,
    azim_deg: float = -34.0,
    focal: float = 42.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Projects 3D world coordinates (N,3) through a right-handed perspective camera."""
    az = np.deg2rad(azim_deg)
    el = np.deg2rad(elev_deg)
    # Rotate around Z (azimuth)
    rz = np.array([[np.cos(az), -np.sin(az), 0.0],
                   [np.sin(az),  np.cos(az), 0.0],
                   [0.0,         0.0,        1.0]])
    # Rotate around X (elevation: looking from +Y/-Y tilted by elev)
    # Map world (X right, Y depth, Z up) -> camera (xc=X, yc=Z*cos(el)+Y*sin(el), zc=-Y*cos(el)+Z*sin(el))
    p1 = pts @ rz.T
    xc = p1[:, 0]
    yc = p1[:, 2] * np.cos(el) - p1[:, 1] * np.sin(el)
    zc = p1[:, 1] * np.cos(el) + p1[:, 2] * np.sin(el)
    scale = focal / np.maximum(focal - zc, 4.0)
    return xc * scale, yc * scale, zc, scale


def _blend_rgb(rgb: Tuple[float, float, float], target: Tuple[float, float, float], alpha: float) -> Tuple[float, float, float]:
    return tuple(float(rgb[i] * (1.0 - alpha) + target[i] * alpha) for i in range(3))


def _draw_phong_sphere(
    ax: plt.Axes,
    u: float,
    v: float,
    r: float,
    base_rgb: Tuple[float, float, float],
    fog: float,
    elem_label: str = "",
    zorder: float = 5.0,
) -> None:
    """Draws a 4-layer glossy Phong-shaded 3D sphere with depth cueing."""
    fog_rgb = (0.965, 0.975, 0.988)
    c_main = _blend_rgb(base_rgb, fog_rgb, fog)
    c_dark = tuple(max(0.0, c * 0.68) for c in c_main)
    c_mid = _blend_rgb(c_main, (1.0, 1.0, 1.0), 0.34)
    c_hi = _blend_rgb(c_main, (1.0, 1.0, 1.0), 0.80)

    ax.add_patch(Circle((u, v), r, facecolor=c_dark, edgecolor=tuple(max(0.0, c * 0.48) for c in c_main), lw=0.28, zorder=zorder))
    ax.add_patch(Circle((u - 0.13 * r, v + 0.13 * r), 0.84 * r, facecolor=c_main, edgecolor="none", lw=0, zorder=zorder + 0.01))
    ax.add_patch(Circle((u - 0.24 * r, v + 0.24 * r), 0.50 * r, facecolor=c_mid, edgecolor="none", lw=0, zorder=zorder + 0.02))
    ax.add_patch(Circle((u - 0.31 * r, v + 0.32 * r), 0.22 * r, facecolor=c_hi, edgecolor="none", lw=0, alpha=0.88, zorder=zorder + 0.03))
    if elem_label in ("N", "O", "F", "Cl", "S") and r >= 0.24:
        lum = 0.299 * c_main[0] + 0.587 * c_main[1] + 0.114 * c_main[2]
        tcol = "#FFFFFF" if lum < 0.62 else PALETTE["slate_dark"]
        ax.text(u, v - 0.02 * r, elem_label, ha="center", va="center", fontsize=4.8 if r < 0.30 else 5.3,
                fontweight="bold", color=tcol, zorder=zorder + 0.04)


def _draw_3d_bond(
    ax: plt.Axes,
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    order: float,
    half_w: float,
    tube_rgb: Tuple[float, float, float],
    fog: float,
    zorder: float,
) -> None:
    """Draws a 3D lit cylindrical covalent bond tube (single, double, or aromatic)."""
    u1, v1 = p1
    u2, v2 = p2
    du, dv = u2 - u1, v2 - v1
    dist = np.hypot(du, dv)
    if dist < 1e-4:
        return
    nx, ny = -dv / dist, du / dist
    fog_rgb = (0.965, 0.975, 0.988)
    c_body = _blend_rgb(tube_rgb, fog_rgb, fog)
    c_edge = tuple(max(0.0, c * 0.65) for c in c_body)
    c_spec = _blend_rgb(c_body, (1.0, 1.0, 1.0), 0.45)

    def _tube(off: float, hw: float, alpha_t: float = 1.0) -> None:
        ox, oy = nx * off, ny * off
        q_outer = [
            (u1 + ox - nx * hw, v1 + oy - ny * hw),
            (u2 + ox - nx * hw, v2 + oy - ny * hw),
            (u2 + ox + nx * hw, v2 + oy + ny * hw),
            (u1 + ox + nx * hw, v1 + oy + ny * hw),
        ]
        ax.add_patch(Polygon(q_outer, closed=True, facecolor=c_edge, edgecolor="none", alpha=alpha_t, zorder=zorder))
        hw_i = hw * 0.48
        shift = hw * 0.16
        q_spec = [
            (u1 + ox + nx * (shift - hw_i), v1 + oy + ny * (shift - hw_i)),
            (u2 + ox + nx * (shift - hw_i), v2 + oy + ny * (shift - hw_i)),
            (u2 + ox + nx * (shift + hw_i), v2 + oy + ny * (shift + hw_i)),
            (u1 + ox + nx * (shift + hw_i), v1 + oy + ny * (shift + hw_i)),
        ]
        ax.add_patch(Polygon(q_spec, closed=True, facecolor=c_spec, edgecolor="none", alpha=alpha_t * 0.85, zorder=zorder + 0.005))

    if order >= 1.85:
        _tube(-half_w * 0.68, half_w * 0.58)
        _tube(half_w * 0.68, half_w * 0.58)
    elif order >= 1.35:
        _tube(-half_w * 0.52, half_w * 0.64)
        _tube(half_w * 0.62, half_w * 0.42, alpha_t=0.58)
    else:
        _tube(0.0, half_w * 0.86)


def _motif_color_for_side(ret: float, ret_min: float, ret_max: float, is_drug_a: bool, force_dust: bool = False) -> Tuple[str, str]:
    """Maps real motif retention to harmonized 5-Family academic surface + atom hues."""
    if force_dust or ret < 0.45:
        return PALETTE["silver"], "#7A8796"
    norm = (ret - ret_min) / max(ret_max - ret_min, 0.04)
    if is_drug_a:
        if norm >= 0.60:
            return PALETTE["berry_rich"], PALETTE["berry"]
        return PALETTE["navy"], PALETTE["navy_mid"]
    else:
        if norm >= 0.60:
            return PALETTE["teal_dark"], PALETTE["teal"]
        return PALETTE["cerulean"], PALETTE["seafoam"]


def _render_3d_complex_panel(
    ax: plt.Axes,
    case: dict,
    motif_names_a: List[str],
    motif_names_b: List[str],
    is_directed_pk: bool,
    elev: float = 24.0,
    azim: float = -30.0,
) -> None:
    """Renders Hero Panel A: airy crystallographic 3D ball-and-stick molecules + selective soft pharmacophore halos + 3 clean OT arcs."""
    coords_a, span_a = _canonicalize_3d(case["drug_a_3d"]["coords_3d"])
    coords_b, span_b = _canonicalize_3d(case["drug_b_3d"]["coords_3d"])

    # Gentle uniform scaling so both molecules sit cleanly with generous white breathing space
    scale_a = min(0.88, 10.6 / max(span_a[0], 1.0))
    scale_b = min(0.88, 10.6 / max(span_b[0], 1.0))
    pts_a = coords_a * scale_a
    pts_b = coords_b * scale_b

    # Slight 3D tilt so rings open cleanly toward the isometric camera
    theta_y = np.deg2rad(16.0)
    ry_a = np.array([[np.cos(theta_y), 0, np.sin(theta_y)], [0, 1, 0], [-np.sin(theta_y), 0, np.cos(theta_y)]])
    ry_b = np.array([[np.cos(-theta_y), 0, np.sin(-theta_y)], [0, 1, 0], [-np.sin(-theta_y), 0, np.cos(-theta_y)]])
    pts_a = pts_a @ ry_a.T
    pts_b = pts_b @ ry_b.T

    # Wide central separation between Drug A (left) and Drug B (right) for open uncluttered composition
    shift_a = np.array([-(pts_a[:, 0].max() + 3.4), -0.35, 0.25])
    shift_b = np.array([-(pts_b[:, 0].min() - 3.4), 0.35, 0.25])
    pts_a = pts_a + shift_a
    pts_b = pts_b + shift_b
    mid_x = 0.5 * (pts_a[:, 0].min() + pts_b[:, 0].max())
    pts_a[:, 0] -= mid_x
    pts_b[:, 0] -= mid_x

    all_pts = np.vstack([pts_a, pts_b])
    z_floor = float(all_pts[:, 2].min()) - 2.35

    # 1. Whisper-Light 3D Isometric Perspective Floor Plane + Minimal Grid
    fx0, fx1 = float(all_pts[:, 0].min()) - 2.4, float(all_pts[:, 0].max()) + 2.4
    fy0, fy1 = float(all_pts[:, 1].min()) - 3.2, float(all_pts[:, 1].max()) + 3.2
    corners_3d = np.array([[fx0, fy0, z_floor], [fx1, fy0, z_floor], [fx1, fy1, z_floor], [fx0, fy1, z_floor]])
    cu, cv, _, _ = _project_3d(corners_3d, elev_deg=elev, azim_deg=azim)
    ax.add_patch(Polygon(list(zip(cu, cv)), closed=True, facecolor="#FAFCFE", edgecolor="#E6ECF3", lw=0.60, zorder=1))
    for gx in np.linspace(fx0, fx1, 6):
        lu, lv, _, _ = _project_3d(np.array([[gx, fy0, z_floor], [gx, fy1, z_floor]]), elev_deg=elev, azim_deg=azim)
        ax.plot(lu, lv, color="#E8EEF5", lw=0.45, alpha=0.75, zorder=1.1)
    for gy in np.linspace(fy0, fy1, 4):
        lu, lv, _, _ = _project_3d(np.array([[fx0, gy, z_floor], [fx1, gy, z_floor]]), elev_deg=elev, azim_deg=azim)
        ax.plot(lu, lv, color="#E8EEF5", lw=0.45, alpha=0.75, zorder=1.1)

    # 2. Delicate, Ultra-Soft Ground Shadows
    for pts_mol, sc_m in [(pts_a, scale_a), (pts_b, scale_b)]:
        sh_pts = pts_mol.copy()
        sh_pts[:, 2] = z_floor
        su, sv, _, ss = _project_3d(sh_pts, elev_deg=elev, azim_deg=azim)
        for u_s, v_s, sc_s in zip(su, sv, ss):
            rad_s = 0.42 * sc_s * (0.75 + 0.25 * sc_m)
            ax.add_patch(Ellipse((u_s, v_s), rad_s * 1.60, rad_s * 0.68, facecolor="#94A3B8", edgecolor="none", alpha=0.085, zorder=1.5))

    # 3. Select Motifs First so ONLY Highlighted Pharmacophore / Dustbin Motifs Receive One Gentle Halo
    motifs_a = case["drug_a_motifs"]
    motifs_b = case["drug_b_motifs"]
    rets_a = [m["retention"] for m in motifs_a]
    rets_b = [m["retention"] for m in motifs_b]
    min_ra, max_ra = min(rets_a), max(rets_a)
    min_rb, max_rb = min(rets_b), max(rets_b)

    def _pick_motifs(motifs_list: List[dict], names_list: List[str]) -> List[Tuple[int, str, dict]]:
        min_heavy = 3 if sum(m["num_atoms"] >= 3 for m in motifs_list) >= 3 else 2
        idxs = sorted(range(len(motifs_list)), key=lambda k: (motifs_list[k]["num_atoms"] >= min_heavy, motifs_list[k]["retention"]), reverse=True)
        low_i = min(range(len(motifs_list)), key=lambda k: motifs_list[k]["retention"])
        picked = []
        for k in idxs:
            if k not in picked:
                picked.append(k)
            if len(picked) == 2:
                break
        if low_i not in picked:
            picked.append(low_i)
        elif len(idxs) > 2:
            for k in idxs:
                if k not in picked:
                    picked.append(k)
                    break
        return [(k, names_list[k], motifs_list[k]) for k in picked[:3]]

    picked_a = _pick_motifs(motifs_a, motif_names_a)
    picked_b = _pick_motifs(motifs_b, motif_names_b)

    # Selective single soft halo: ONLY compact highlighted motifs (num_atoms <= 16) so huge scaffolds stay crystal open!
    halo_atoms_a = set()
    for _, _, m in picked_a:
        if m["num_atoms"] <= 16:
            halo_atoms_a.update(m["atoms"])
    halo_atoms_b = set()
    for _, _, m in picked_b:
        if m["num_atoms"] <= 16:
            halo_atoms_b.update(m["atoms"])

    atom_motif_a = {ai: m for m in motifs_a for ai in m["atoms"]}
    atom_motif_b = {bi: m for m in motifs_b for bi in m["atoms"]}

    ua, va, za, sa = _project_3d(pts_a, elev_deg=elev, azim_deg=azim)
    ub, vb, zb, sb = _project_3d(pts_b, elev_deg=elev, azim_deg=azim)
    z_all = np.concatenate([za, zb])
    z_min, z_max = float(z_all.min()), float(z_all.max())
    z_span = max(z_max - z_min, 1e-3)

    # Unified Z-sorted render queue (crisp slender sticks + smaller glossy spheres + selective single subtle halo)
    queue = []
    for side_idx, (pts_m, u_m, v_m, z_m, s_m, d3d, amap, halo_set, rmin, rmax) in enumerate([
        (pts_a, ua, va, za, sa, case["drug_a_3d"], atom_motif_a, halo_atoms_a, min_ra, max_ra),
        (pts_b, ub, vb, zb, sb, case["drug_b_3d"], atom_motif_b, halo_atoms_b, min_rb, max_rb),
    ]):
        is_a = (side_idx == 0)
        elems = d3d["elements"]
        n_at = len(elems)
        rad_mult = 0.78 if n_at > 40 else 0.96
        bond_mult = 0.74 if n_at > 40 else 0.92

        # ONE ultra-soft subtle translucent halo ONLY on highlighted compact pharmacophore/dustbin atoms
        for i in range(n_at):
            if i not in halo_set:
                continue
            m_info = amap.get(i)
            ret = m_info["retention"] if m_info else 0.5
            surf_hex, _ = _motif_color_for_side(ret, rmin, rmax, is_a, force_dust=(ret < 0.45))
            r_atom = ATOM_RADII_A.get(elems[i], 0.30) * s_m[i] * rad_mult
            queue.append((z_m[i] - 0.55, "halo", (u_m[i], v_m[i], r_atom * 2.05, to_rgba(surf_hex)[:3], 0.135 if n_at <= 40 else 0.105)))

        # Crisp slender 3D covalent bond sticks
        for i, j, order in d3d["bonds"]:
            zm = 0.5 * (z_m[i] + z_m[j]) - 0.08
            fog = 0.20 * (1.0 - (zm - z_min) / z_span)
            mi = amap.get(i)
            ret_i = mi["retention"] if mi else 0.5
            _, ahex = _motif_color_for_side(ret_i, rmin, rmax, is_a, force_dust=(ret_i < 0.45))
            tube_rgb = _blend_rgb(to_rgba(ahex)[:3], (0.34, 0.40, 0.47), 0.58)
            hw = 0.105 * 0.5 * (s_m[i] + s_m[j]) * bond_mult
            queue.append((zm, "bond", ((u_m[i], v_m[i]), (u_m[j], v_m[j]), order, hw, tube_rgb, fog)))

        # Sleek Glossy Phong-shaded 3D atoms
        for i in range(n_at):
            fog = 0.20 * (1.0 - (z_m[i] - z_min) / z_span)
            mi = amap.get(i)
            ret_i = mi["retention"] if mi else 0.5
            _, atom_hex = _motif_color_for_side(ret_i, rmin, rmax, is_a, force_dust=(ret_i < 0.45))
            el = elems[i]
            if el == "O":
                base_rgb = to_rgba(PALETTE["berry_rich"])[:3]
            elif el == "N":
                base_rgb = to_rgba(PALETTE["navy_deep"])[:3]
            elif el in ("F", "Cl"):
                base_rgb = to_rgba(PALETTE["teal_dark"])[:3]
            else:
                base_rgb = to_rgba(atom_hex)[:3]
            r_atom = ATOM_RADII_A.get(el, 0.30) * s_m[i] * rad_mult
            queue.append((z_m[i], "atom", (u_m[i], v_m[i], r_atom, base_rgb, fog, el if n_at <= 35 else "")))

    queue.sort(key=lambda item: item[0])
    z_base = 2.0
    for idx_q, (_, kind, pl) in enumerate(queue):
        zo = z_base + idx_q * 0.004
        if kind == "halo":
            uh, vh, rh, rgb_h, al_h = pl
            ax.add_patch(Circle((uh, vh), rh, facecolor=rgb_h, edgecolor="none", alpha=al_h, zorder=zo))
        elif kind == "bond":
            _draw_3d_bond(ax, *pl, zorder=zo)
        elif kind == "atom":
            _draw_phong_sphere(ax, *pl, zorder=zo)

    # 4. Top 3 Cleanest Gracefully Spaced 3D Partial-OT Flux Bridges
    ot = np.asarray(case["ot_plan"], dtype=float)
    cent_a_3d = [pts_a[m["atoms"]].mean(axis=0) for m in motifs_a]
    cent_b_3d = [pts_b[m["atoms"]].mean(axis=0) for m in motifs_b]
    cent_a_2d = [_project_3d(c[None, :], elev_deg=elev, azim_deg=azim)[:2] for c in cent_a_3d]
    cent_b_2d = [_project_3d(c[None, :], elev_deg=elev, azim_deg=azim)[:2] for c in cent_b_3d]

    pairs = []
    for i in range(ot.shape[0]):
        for j in range(ot.shape[1]):
            size_bonus = 1.0 + 0.015 * min(motifs_a[i]["num_atoms"], 6) + 0.015 * min(motifs_b[j]["num_atoms"], 6)
            pairs.append((ot[i, j] * size_bonus, ot[i, j], i, j))
    pairs.sort(reverse=True)
    selected_bridges = []
    used_a, used_b = {}, {}
    for _, mass, i, j in pairs:
        if used_a.get(i, 0) < 2 and used_b.get(j, 0) < 2:
            selected_bridges.append((mass, i, j))
            used_a[i] = used_a.get(i, 0) + 1
            used_b[j] = used_b.get(j, 0) + 1
        if len(selected_bridges) >= 3:
            break

    max_m = max(b[0] for b in selected_bridges) if selected_bridges else 1.0
    z_top = z_base + len(queue) * 0.004 + 1.0
    for b_idx, (mass, i, j) in enumerate(selected_bridges):
        p0 = cent_a_3d[i]
        p3 = cent_b_3d[j]
        z_arch = max(p0[2], p3[2]) + 1.9 + 0.72 * b_idx
        p1 = np.array([p0[0] * 0.65 + p3[0] * 0.35, p0[1] * 0.65 + p3[1] * 0.35 - 0.55, z_arch])
        p2 = np.array([p0[0] * 0.35 + p3[0] * 0.65, p0[1] * 0.35 + p3[1] * 0.65 - 0.55, z_arch])
        t = np.linspace(0.0, 1.0, 44)[:, None]
        curve_3d = ((1 - t) ** 3) * p0 + 3 * ((1 - t) ** 2) * t * p1 + 3 * (1 - t) * (t ** 2) * p2 + (t ** 3) * p3
        bu, bv, _, _ = _project_3d(curve_3d, elev_deg=elev, azim_deg=azim)
        rel_w = 0.60 + 0.40 * (mass / max_m)
        ax.plot(bu, bv, color=PALETTE["amber"], lw=3.0 * rel_w, alpha=0.14, solid_capstyle="round", zorder=z_top)
        ax.plot(bu, bv, color=PALETTE["amber_dark"], lw=1.35 * rel_w, alpha=0.84, solid_capstyle="round", zorder=z_top + 0.1)
        if is_directed_pk:
            mid_k = 24
            arr = FancyArrowPatch(
                (bu[mid_k - 2], bv[mid_k - 2]), (bu[mid_k + 2], bv[mid_k + 2]),
                arrowstyle="-|>,head_length=0.32,head_width=0.20", mutation_scale=10.5,
                color=PALETTE["berry_dark"], lw=1.25, zorder=z_top + 0.2,
            )
            ax.add_patch(arr)

    # 5. Generous Airy Perimeter + Clean Borderless Callout Typography (ZERO heavy box borders!)
    u_all = np.concatenate([ua, ub])
    v_all = np.concatenate([va, vb])
    u_min, u_max = float(u_all.min()), float(u_all.max())
    v_min, v_max = float(v_all.min()), float(v_all.max())
    u_pad = max((u_max - u_min) * 0.14, 3.0)
    v_pad_top = max((v_max - v_min) * 0.48, 4.6)
    v_pad_bot = max((v_max - v_min) * 0.46, 4.4)
    ax.set_xlim(u_min - u_pad, u_max + u_pad)
    ax.set_ylim(v_min - v_pad_bot, v_max + v_pad_top)
    ax.set_aspect("equal", adjustable="box")

    x_lo, x_hi = ax.get_xlim()
    y_lo, y_hi = ax.get_ylim()
    x_mid = 0.5 * (x_lo + x_hi)
    dx_a = x_hi - x_lo
    dy_a = y_hi - y_lo

    # Lightweight borderless identity headers + centered OT Flux label
    tag_a = "Seen" if case["drug_a_seen"] else "Unseen"
    tag_b = "Seen" if case["drug_b_seen"] else "Unseen"
    ax.text(
        x_lo + 0.015 * dx_a, y_hi - 0.045 * dy_a,
        f"{case['drug_a_name']} ({tag_a})",
        ha="left", va="center", fontsize=8.1, fontweight="bold", color=PALETTE["berry_dark"],
        bbox=dict(boxstyle="round,pad=0.22", fc=PALETTE["berry_bg"], ec="none", lw=0), zorder=z_top + 2,
    )
    ax.text(
        x_hi - 0.015 * dx_a, y_hi - 0.045 * dy_a,
        f"{case['drug_b_name']} ({tag_b})",
        ha="right", va="center", fontsize=8.1, fontweight="bold", color=PALETTE["teal_dark"],
        bbox=dict(boxstyle="round,pad=0.22", fc=PALETTE["teal_bg"], ec="none", lw=0), zorder=z_top + 2,
    )
    ax.text(
        x_mid, y_hi - 0.045 * dy_a,
        f"OT Flux (γ = {case['gamma']:.3f})",
        ha="center", va="center", fontsize=7.4, fontweight="bold", color=PALETTE["amber_dark"], zorder=z_top + 2,
    )

    # Clean borderless motif callouts on widely separated perimeter rails (zero box borders, zero stem crossings!)
    slots_a = [
        (x_lo + 0.165 * dx_a, y_hi - 0.135 * dy_a),
        (x_lo + 0.145 * dx_a, y_lo + 0.130 * dy_a),
        (x_lo + 0.295 * dx_a, y_lo + 0.038 * dy_a),
    ]
    slots_b = [
        (x_hi - 0.155 * dx_a, y_hi - 0.135 * dy_a),
        (x_hi - 0.345 * dx_a, y_lo + 0.125 * dy_a),
        (x_hi - 0.135 * dx_a, y_lo + 0.038 * dy_a),
    ]
    txt_halo = [pe.withStroke(linewidth=2.2, foreground="#FFFFFF")]
    for is_a, picked, slots, cents_2d in [
        (True, picked_a, slots_a, cent_a_2d),
        (False, picked_b, slots_b, cent_b_2d),
    ]:
        picked_by_v = sorted(picked, key=lambda item: float(cents_2d[item[0]][1][0]), reverse=True)
        top_item = picked_by_v[:1]
        bot_items = sorted(picked_by_v[1:], key=lambda item: float(cents_2d[item[0]][0][0]))
        picked_sorted = top_item + bot_items
        for (mi, mname, minfo), (tx, ty) in zip(picked_sorted, slots):
            cu_m, cv_m = float(cents_2d[mi][0][0]), float(cents_2d[mi][1][0])
            ret_pct = minfo["retention"] * 100.0
            if ret_pct < 45.0:
                lbl_txt = f"{mname} (Dustbin {100.0 - ret_pct:.1f}%)"
                tcol, lcol = PALETTE["slate_mid"], "#94A3B8"
            else:
                lbl_txt = f"{mname} ({ret_pct:.1f}%)"
                tcol = PALETTE["berry_dark"] if is_a else PALETTE["teal_dark"]
                lcol = PALETTE["berry"] if is_a else PALETTE["teal"]
            ax.annotate(
                lbl_txt,
                xy=(cu_m, cv_m),
                xytext=(tx, ty),
                ha="center", va="center",
                fontsize=7.0, fontweight="bold", color=tcol,
                path_effects=txt_halo,
                arrowprops=dict(arrowstyle="-", color=lcol, lw=0.72, alpha=0.82, shrinkA=3, shrinkB=2.5),
                zorder=z_top + 2.5,
            )
            ax.add_patch(Circle((cu_m, cv_m), 0.13, facecolor=tcol, edgecolor="#FFFFFF", lw=0.45, zorder=z_top + 2.6))

    ax.axis("off")


def _draw_axis_triad(ax: plt.Axes, origin: Tuple[float, float], length: float, elev: float, azim: float, zorder: float = 15) -> None:
    """Draws a crisp 2D orthogonal in-plane coordinate triad (X/Z for Side View, X/Y for Top-Down View) with clean origin dot."""
    ox, oy = origin
    if elev < 45.0:
        # Side View (XZ plane): X right, Z up
        in_plane = [("X", 1.0, 0.0, PALETTE["navy_dark"]), ("Z", 0.0, 1.0, PALETTE["berry_dark"])]
    else:
        # Top-Down View (XY plane): X right, Y down (right-handed camera from +Z)
        in_plane = [("X", 1.0, 0.0, PALETTE["navy_dark"]), ("Y", 0.0, -1.0, PALETTE["teal_dark"])]
    for lbl, dx, dy, col in in_plane:
        ax.annotate(
            "", xy=(ox + dx * length, oy + dy * length), xytext=(ox, oy),
            arrowprops=dict(arrowstyle="-|>,head_length=0.25,head_width=0.15", color=col, lw=0.95), zorder=zorder,
        )
        ax.text(ox + dx * length * 1.32, oy + dy * length * 1.32, lbl, ha="center", va="center",
                fontsize=6.2, fontweight="bold", color=col, zorder=zorder + 0.1)
    ax.add_patch(Circle((ox, oy), 0.11, facecolor="#FFFFFF", edgecolor=PALETTE["slate_dark"], lw=0.75, zorder=zorder + 0.2))


def _render_3d_electrostatic_panel(ax: plt.Axes, case: dict) -> None:
    """Renders Panel B: Two airy orthogonal 90°-rotated 3D Gasteiger electrostatic views (Side XZ + Top XY) with consistent ball-and-stick proportions."""
    coords_a, span_a = _canonicalize_3d(case["drug_a_3d"]["coords_3d"])
    coords_b, span_b = _canonicalize_3d(case["drug_b_3d"]["coords_3d"])
    q_a = np.asarray(case["drug_a_3d"]["gasteiger_charges"], dtype=float)
    q_b = np.asarray(case["drug_b_3d"]["gasteiger_charges"], dtype=float)
    q_lim = 0.42

    scale_a = min(0.95, 9.8 / max(span_a[0], 1.0))
    scale_b = min(0.95, 9.8 / max(span_b[0], 1.0))
    pa = coords_a * scale_a
    pb = coords_b * scale_b

    ax.set_xlim(-14.2, 14.2)
    ax.set_ylim(-9.4, 8.8)
    ax.set_aspect("equal", adjustable="box")

    # Whisper-light cards with generous vertical separation & colorbar margin
    ax.add_patch(FancyBboxPatch((-13.7, 1.05), 27.4, 7.45, boxstyle="round,pad=0,rounding_size=0.42",
                                facecolor="#FCFDFF", edgecolor="#E2E8F0", lw=0.68, zorder=0.5))
    ax.add_patch(FancyBboxPatch((-13.7, -7.15), 27.4, 7.45, boxstyle="round,pad=0,rounding_size=0.42",
                                facecolor="#FCFDFF", edgecolor="#E2E8F0", lw=0.68, zorder=0.5))
    ax.plot([0.0, 0.0], [1.55, 7.95], color="#E8EEF5", lw=0.7, ls="--", zorder=0.8)
    ax.plot([0.0, 0.0], [-6.65, -0.25], color="#E8EEF5", lw=0.7, ls="--", zorder=0.8)

    view_specs = [
        ("Side View (XZ, 90°)", 8.0, 0.0, 4.70, 7.82),
        ("Top-Down View (XY, 0°)", 84.0, 0.0, -3.50, -0.35),
    ]
    for v_lbl, elev, azim, y_center, y_title in view_specs:
        ax.text(-13.0, y_title, v_lbl, ha="left", va="center", fontsize=7.5, fontweight="bold", color=PALETTE["navy_dark"], zorder=12)
        triad_y = (y_center - 1.95) if elev < 45.0 else (y_center - 1.35)
        _draw_axis_triad(ax, (12.0, triad_y), 1.02, elev, azim, zorder=12)

        for pts_m, d3d, q_arr, x_center, span_m, mname in [
            (pa, case["drug_a_3d"], q_a, -6.7, span_a, case["drug_a_name"]),
            (pb, case["drug_b_3d"], q_b, 6.25, span_b, case["drug_b_name"]),
        ]:
            u, v, z, sc = _project_3d(pts_m, elev_deg=elev, azim_deg=azim, focal=48.0)
            uw = max(u.max() - u.min(), 1.0)
            vh = max(v.max() - v.min(), 1.0)
            # Airy padding inside each half-card so molecules breathe freely
            fit_s = min(9.2 / uw, 3.65 / vh, 0.96)
            u_c = (u - 0.5 * (u.min() + u.max())) * fit_s + x_center
            v_c = (v - 0.5 * (v.min() + v.max())) * fit_s + y_center
            z_min, z_max = float(z.min()), float(z.max())
            z_sp = max(z_max - z_min, 1e-3)
            elems = d3d["elements"]
            n_at = len(elems)

            # Bounded consistent crystallographic ball-and-stick radii (eliminates bloated small-drug vs tiny macrocycle contrast!)
            sphere_scale = (0.76 if n_at > 40 else 0.88) * fit_s
            bond_hw = float(np.clip(0.088 * sphere_scale, 0.048, 0.078))

            q_items = []
            for i, j, order in d3d["bonds"]:
                zm = 0.5 * (z[i] + z[j]) - 0.08
                fog = 0.16 * (1.0 - (zm - z_min) / z_sp)
                q_items.append((zm, "bond", ((u_c[i], v_c[i]), (u_c[j], v_c[j]), order, bond_hw, (0.46, 0.52, 0.60), fog)))
            for i in range(n_at):
                fog = 0.16 * (1.0 - (z[i] - z_min) / z_sp)
                qn = float(np.clip((q_arr[i] + q_lim) / (2.0 * q_lim), 0.0, 1.0))
                col_rgb = REF_ELECTRO_CMAP(qn)[:3]
                r_at = float(np.clip(ATOM_RADII_A.get(elems[i], 0.30) * sc[i] * sphere_scale, 0.145, 0.275))
                q_items.append((z[i], "atom", (u_c[i], v_c[i], r_at, col_rgb, fog, "")))
            q_items.sort(key=lambda it: it[0])
            for k_q, (_, knd, pl) in enumerate(q_items):
                zo = 2.0 + k_q * 0.005
                if knd == "bond":
                    _draw_3d_bond(ax, *pl, zorder=zo)
                else:
                    _draw_phong_sphere(ax, *pl, zorder=zo)

            if elev < 45.0:
                ax.text(x_center, 1.65, f"{mname} ({span_m[0]:.1f} × {span_m[2]:.1f} Å)",
                        ha="center", va="center", fontsize=6.9, fontweight="bold", color=PALETTE["slate_mid"], zorder=12)
            else:
                ax.text(x_center, -6.55, f"{mname} ({span_m[0]:.1f} × {span_m[1]:.1f} Å)",
                        ha="center", va="center", fontsize=6.9, fontweight="bold", color=PALETTE["slate_mid"], zorder=12)

    # Compact horizontal Gasteiger Electrostatic Colorbar with generous top/bottom whitespace
    cb_x0, cb_y0, cb_w, cb_h = -7.6, -8.55, 15.2, 0.56
    n_cb = 64
    for ci in range(n_cb):
        fc_c = REF_ELECTRO_CMAP(ci / (n_cb - 1))
        ax.add_patch(Rectangle((cb_x0 + ci * (cb_w / n_cb), cb_y0), cb_w / n_cb + 0.03, cb_h,
                               facecolor=fc_c, edgecolor="none", lw=0, zorder=8))
    ax.add_patch(Rectangle((cb_x0, cb_y0), cb_w, cb_h, facecolor="none", edgecolor="#94A3B8", lw=0.55, zorder=9))
    ax.text(cb_x0 - 0.35, cb_y0 + cb_h / 2.0, "δ- (-0.4e)", ha="right", va="center", fontsize=6.8, fontweight="bold", color=PALETTE["berry_dark"], zorder=10)
    ax.text(cb_x0 + cb_w + 0.35, cb_y0 + cb_h / 2.0, "δ+ (+0.4e)", ha="left", va="center", fontsize=6.8, fontweight="bold", color=PALETTE["navy_deep"], zorder=10)
    ax.text(0.0, cb_y0 - 0.38, "3D Gasteiger Electrostatic Charge q (e)", ha="center", va="top", fontsize=6.9, fontweight="bold", color=PALETTE["slate_dark"], zorder=10)
    ax.axis("off")


def build_3d_case_study_figure(
    case_key: str,
    case: dict,
    stem: str,
    title_a: str,
    is_directed_pk: bool,
) -> None:
    """Builds a spacious, airy 2x2 multi-angle 3D case-study figure (fig6, fig7, or fig8)."""
    motif_names_a, motif_names_b = MOTIF_NAMES_BY_CASE[case_key]

    fig = plt.figure(figsize=(15.0, 9.25))
    gs_outer = fig.add_gridspec(2, 1, height_ratios=[1.12, 1.0], hspace=0.35)
    gs_top = gs_outer[0].subgridspec(1, 2, width_ratios=[1.14, 1.0], wspace=0.22)
    gs_bot = gs_outer[1].subgridspec(1, 2, width_ratios=[1.07, 1.02], wspace=0.33)

    ax_a = fig.add_subplot(gs_top[0, 0])
    ax_b = fig.add_subplot(gs_top[0, 1])
    ax_c = fig.add_subplot(gs_bot[0, 0])
    gs_d = gs_bot[0, 1].subgridspec(1, 2, width_ratios=[1.22, 1.0], wspace=0.62)
    ax_d1 = fig.add_subplot(gs_d[0, 0])
    ax_d2 = fig.add_subplot(gs_d[0, 1])

    # ---- Panel A: Hero 3D Isometric Perspective Complex & Partial-OT Flux ----
    _render_3d_complex_panel(ax_a, case, motif_names_a, motif_names_b, is_directed_pk=is_directed_pk)
    ax_a.set_title(title_a, loc="left", fontweight="bold")

    # ---- Panel B: Multi-Angle 3D Electrostatic & Steric Views (Side XZ & Top XY) ----
    _render_3d_electrostatic_panel(ax_b, case)
    ax_b.set_title("B  Multi-Angle 3D Electrostatic Views (XZ & XY)", loc="left", fontweight="bold")

    # ---- Panel C: Exact (K_a + 1) x (K_b + 1) Partial-OT Plan with Explicit Whitespace Gap for Dustbin ----
    ot = np.asarray(case["ot_plan"], dtype=float)
    da = np.asarray(case["ot_dust_a"], dtype=float)
    db = np.asarray(case["ot_dust_b"], dtype=float)
    ka, kb = ot.shape

    ot_max = max(float(ot.max()), 1e-4)
    ot_min = float(ot.min()) * 0.75
    dust_max = max(float(max(da.max(), db.max())), 0.05)

    # Explicit 0.34-cell whitespace channel cleanly isolating Dustbin A column & Dustbin B row
    dust_gap = 0.34
    tile_sz = 0.90  # Crisp 0.10 white grout around every cell
    half_t = tile_sz / 2.0
    x_dust = kb + dust_gap
    y_dust = ka + dust_gap

    ax_c.set_xlim(-0.55, x_dust + 0.55)
    ax_c.set_ylim(y_dust + 0.55, -0.55)

    fs_cell = 6.5 if kb >= 6 else 7.3
    for i in range(ka):
        for j in range(kb):
            norm_v = (ot[i, j] - ot_min) / max(ot_max - ot_min, 1e-4)
            col = REF_CONTACT_CMAP(0.12 + 0.85 * np.clip(norm_v, 0.0, 1.0))
            ax_c.add_patch(Rectangle((j - half_t, i - half_t), tile_sz, tile_sz, facecolor=col, edgecolor="none", lw=0, zorder=2))
            lum = 0.299 * col[0] + 0.587 * col[1] + 0.114 * col[2]
            ax_c.text(j, i, f"{ot[i, j]:.3f}", ha="center", va="center", fontsize=fs_cell,
                      fontweight="bold" if ot[i, j] >= ot_max * 0.92 else "normal",
                      color="#FFFFFF" if lum < 0.58 else PALETTE["slate_mid"], zorder=4)
        # Dustbin A column (x = x_dust)
        dn = np.clip(da[i] / dust_max, 0.0, 1.0)
        dcol = REF_ROSE_CMAP(0.14 + 0.82 * dn)
        ax_c.add_patch(Rectangle((x_dust - half_t, i - half_t), tile_sz, tile_sz, facecolor=dcol, edgecolor="none", lw=0, zorder=2))
        lum_d = 0.299 * dcol[0] + 0.587 * dcol[1] + 0.114 * dcol[2]
        ax_c.text(x_dust, i, f"{da[i]:.3f}", ha="center", va="center", fontsize=fs_cell,
                  fontweight="bold" if da[i] >= dust_max * 0.70 else "normal",
                  color="#FFFFFF" if lum_d < 0.58 else PALETTE["berry_dark"], zorder=4)

    for j in range(kb):
        dn = np.clip(db[j] / dust_max, 0.0, 1.0)
        dcol = REF_ROSE_CMAP(0.14 + 0.82 * dn)
        ax_c.add_patch(Rectangle((j - half_t, y_dust - half_t), tile_sz, tile_sz, facecolor=dcol, edgecolor="none", lw=0, zorder=2))
        lum_d = 0.299 * dcol[0] + 0.587 * dcol[1] + 0.114 * dcol[2]
        ax_c.text(j, y_dust, f"{db[j]:.3f}", ha="center", va="center", fontsize=fs_cell,
                  fontweight="bold" if db[j] >= dust_max * 0.70 else "normal",
                  color="#FFFFFF" if lum_d < 0.58 else PALETTE["berry_dark"], zorder=4)

    # Neutral corner cell (Dustbin x Dustbin)
    ax_c.add_patch(Rectangle((x_dust - half_t, y_dust - half_t), tile_sz, tile_sz, facecolor="#F3F6FA", edgecolor="none", lw=0, zorder=2))
    ax_c.text(x_dust, y_dust, "—", ha="center", va="center", fontsize=8.0, color=PALETTE["slate_mid"], zorder=4)

    ax_c.set_xticks(list(range(kb)) + [x_dust])
    rot_x = 58 if kb >= 6 else (44 if kb == 5 else 26)
    fs_x = 6.5 if kb >= 6 else 7.6
    ax_c.set_xticklabels(motif_names_b + ["Dustbin"], fontsize=fs_x, fontweight="bold",
                         rotation=rot_x, ha="right", rotation_mode="anchor")
    ax_c.set_yticks(list(range(ka)) + [y_dust])
    ax_c.set_yticklabels(motif_names_a + ["Dustbin"], fontsize=7.2 if ka >= 6 else 7.8, fontweight="bold")
    ax_c.get_xticklabels()[-1].set_color(PALETTE["berry_dark"])
    ax_c.get_yticklabels()[-1].set_color(PALETTE["berry_dark"])
    for sp in ax_c.spines.values():
        sp.set_visible(False)
    ax_c.tick_params(length=0, pad=4.0)
    ax_c.set_xlabel(f"{case['drug_b_name']} Motifs (Total Dustbin: {case['dust_frac']*100:.1f}%)", fontsize=8.4, fontweight="bold", labelpad=5.0)
    ax_c.set_ylabel(f"{case['drug_a_name']} Motifs", fontsize=8.4, fontweight="bold", labelpad=5.0)
    ax_c.set_title("C  Partial OT Transport Plan & Dustbin Mass", loc="left", fontweight="bold")

    # ---- Panel D1 (Left): Airy Forward vs. Reversed Probability Bars ----
    models_d = ["TIGER", "MRCGNN", "MeTDDI", "SA-DDI", "DSN-DDI", "PharMOT-DDI"]
    preds = case["sota_fold1_preds"]
    fwd_p = [preds[m]["prob"] for m in models_d[:-1]] + [case["pharmot_prob"]]
    rev_p = [preds[m]["rev_prob"] for m in models_d[:-1]] + [case["pharmot_rev_prob"]]

    yd = np.arange(len(models_d))
    bar_h_d = 0.28
    bar_off_d = 0.165  # Clean 0.05 slit between Fwd & Rev bars + generous gap between models
    c_fwd = [PALETTE["navy"] for _ in models_d[:-1]] + [PALETTE["berry_dark"]]
    c_rev = [PALETTE["seafoam"] for _ in models_d[:-1]] + [PALETTE["berry"]]

    ax_d1.barh(yd + bar_off_d, fwd_p, height=bar_h_d, color=c_fwd, edgecolor="none", linewidth=0, label="Forward (A→B)", zorder=3)
    ax_d1.barh(yd - bar_off_d, rev_p, height=bar_h_d, color=c_rev, edgecolor="none", linewidth=0, label="Reverse (B→A)", zorder=3)
    ax_d1.axvline(0.50, color=PALETTE["slate_mid"], lw=0.95, ls="--", alpha=0.80, zorder=2)

    white_halo = [pe.withStroke(linewidth=2.8, foreground="#FFFFFF")]
    for yi, mname, pf, pr in zip(yd, models_d, fwd_p, rev_p):
        fw = "bold" if mname == "PharMOT-DDI" else "normal"
        cf = PALETTE["berry_dark"] if mname == "PharMOT-DDI" else PALETTE["navy_dark"]
        cr = PALETTE["berry_dark"] if mname == "PharMOT-DDI" else PALETTE["teal_dark"]
        ax_d1.text(pf + 0.028, yi + bar_off_d, f"{pf:.3f}", ha="left", va="center", fontsize=6.7, fontweight=fw, color=cf, path_effects=white_halo, zorder=5)
        ax_d1.text(pr + 0.028, yi - bar_off_d, f"{pr:.3f}", ha="left", va="center", fontsize=6.7, fontweight=fw, color=cr, path_effects=white_halo, zorder=5)

    ax_d1.set_yticks(yd)
    ax_d1.set_yticklabels(models_d, fontsize=7.9, fontweight="bold")
    ax_d1.get_yticklabels()[-1].set_color(PALETTE["berry_dark"])
    ax_d1.set_xlim(0.0, 1.25)
    ax_d1.set_ylim(-0.65, 6.45)
    ax_d1.set_xticks([0.0, 0.5, 1.0])
    ax_d1.set_xlabel("Predicted Probability", fontsize=8.4, fontweight="bold", labelpad=5.0)
    clean_axes(ax_d1, grid_axis="x")
    leg_d1 = ax_d1.legend(
        loc="upper center", ncol=2, frameon=True, facecolor="#FFFFFF",
        edgecolor="#E2E8F0", framealpha=0.95, fontsize=6.3, handlelength=0.85, columnspacing=0.45, handletextpad=0.35,
    )
    style_borderless_legend(leg_d1)
    ax_d1.set_title("D  Directionality, Baselines & Expert Logits", loc="left", fontweight="bold")

    # ---- Panel D2 (Right): Airy 4-Expert Logit Breakdown + Clean Borderless Role Header ----
    ec = case["expert_contrib"]
    rb = case["pkpd_role_bilin"]
    e_lbls = [r"$b_r + \delta_{\mathrm{ep}}$", "E4 KR-LOO", "E3 PK/PD", "E2 Partial OT", "E1 Global"]
    e_vals = [
        ec["rel_bias"] + ec["ep_shift"],
        ec["E4_kr_loo_nbr"],
        ec["E3_pkpd_role"],
        ec["E2_partial_ot"],
        ec["E1_global"],
    ]
    ye = np.arange(len(e_lbls))
    e_cols_d = [
        PALETTE["silver"] if v < 0 else (PALETTE["berry"] if lbl in ("E1 Global", "E4 KR-LOO") else PALETTE["teal"])
        for lbl, v in zip(e_lbls, e_vals)
    ]
    ax_d2.barh(ye, e_vals, height=0.44, color=e_cols_d, edgecolor="none", linewidth=0, zorder=3)
    ax_d2.plot([0.0, 0.0], [-0.55, 4.55], color=PALETTE["slate_dark"], lw=0.85, zorder=4)

    vmin_e = min(min(e_vals) - 1.35, -1.35)
    vmax_e = max(max(e_vals) + 1.25, 1.75)
    for yi, v in zip(ye, e_vals):
        if v >= 0:
            ax_d2.text(v + 0.09, yi, f"{v:+.2f}", ha="left", va="center", fontsize=6.9, fontweight="bold", color=PALETTE["slate_dark"])
        else:
            ax_d2.text(v - 0.09, yi, f"{v:+.2f}", ha="right", va="center", fontsize=6.9, fontweight="bold", color=PALETTE["slate_mid"])

    # Clean borderless role subtitle sitting calmly in generous top headroom
    if is_directed_pk:
        d_log = case["pharmot_logit"] - case["pharmot_rev_logit"]
        role_txt = f"Δlogit={d_log:+.2f} | PK {rb['pk_fwd']:.2f}/{rb['pk_rev']:.2f}"
    else:
        role_txt = f"PD={rb['pd']:+.2f} | PK {rb['pk_fwd']:.2f}/{rb['pk_rev']:.2f}"
    ax_d2.text(
        0.44 * vmin_e + 0.56 * vmax_e, 5.20, role_txt,
        ha="center", va="center", fontsize=6.8, fontweight="bold", color=PALETTE["amber_dark"], zorder=6,
    )

    ax_d2.set_yticks(ye)
    ax_d2.set_yticklabels(e_lbls, fontsize=7.6, fontweight="bold")
    ax_d2.set_xlim(vmin_e, vmax_e)
    ax_d2.set_ylim(-0.72, 5.85)
    ax_d2.set_xlabel("Logit Contribution", fontsize=8.4, fontweight="bold", labelpad=5.0)
    clean_axes(ax_d2, grid_axis="x")

    save_dual_format(fig, stem, dpi=300)


# ---------------------------------------------------------------------------
# TABLE 5: Held-Out Cold-Start Clinical Case Study Summary (All 4 Cases)
# ---------------------------------------------------------------------------
def generate_table5_case_studies(interp: dict) -> None:
    ccs = interp["clinical_case_studies"]
    case_specs = [
        (
            "one_cold__Ciprofloxacin_Haloperidol",
            r"Ciprofloxacin $\leftrightarrow$ Haloperidol (S1)",
            "Symmetric PD: QTc / hERG",
        ),
        (
            "one_cold__Rifampin_Lovastatin",
            r"Rifampin $\rightarrow$ Lovastatin (S1)",
            "Directed PK: CYP3A4 induction",
        ),
        (
            "one_cold__Rifampin_Haloperidol",
            r"Rifampin $\rightarrow$ Haloperidol (S1)",
            "Directed PK: CYP3A4 induction",
        ),
        (
            "two_cold__Fentanyl_Metoprolol",
            r"Fentanyl $\leftrightarrow$ Metoprolol (S2)",
            "Symmetric PD: Bradycardia",
        ),
    ]

    t5_lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Held-out Fold-1 cold-start clinical case studies comparing \textbf{PharMOT-DDI} against five representative state-of-the-art baselines spanning substructure GNNs, motif transformers, and KG/DDI graph models.}",
        r"\label{tab:case_studies}",
        r"\renewcommand{\arraystretch}{1.18}",
        r"\setlength{\aboverulesep}{2.5pt}",
        r"\setlength{\belowrulesep}{2.5pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"\textbf{Drug Pair \& Regime} & \textbf{Clinical Mechanism} & \textbf{PharMOT-DDI (Forward / Reverse)} & \textbf{$\gamma$ / Dustbin (\%)} & \textbf{DSN-DDI} & \textbf{SA-DDI} & \textbf{MeTDDI} & \textbf{MRCGNN} & \textbf{TIGER} \\",
        r"\midrule",
    ]
    for ck, pair_tex, mech_tex in case_specs:
        cs = ccs[ck]
        sp = cs["sota_fold1_preds"]
        t5_lines.append(
            f"{pair_tex} & {mech_tex} & "
            f"{cs['pharmot_prob']:.3f} / {cs['pharmot_rev_prob']:.3f} & "
            f"{cs['gamma']:.3f} / {cs['dust_frac']*100:.1f}\\% & "
            f"{sp['DSN-DDI']['prob']:.3f} & {sp['SA-DDI']['prob']:.3f} & "
            f"{sp['MeTDDI']['prob']:.3f} & {sp['MRCGNN']['prob']:.3f} & {sp['TIGER']['prob']:.3f} \\\\"
        )

    t5_lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\vspace{3pt}",
        r"\begin{minipage}{\textwidth}\footnotesize\textit{Notes:} All four pairs are held-out Fold-1 positive interactions involving one unseen drug (S1: Haloperidol, Lovastatin) or two mutually unseen drugs (S2: Fentanyl and Metoprolol). Baseline columns list Fold-1 forward probabilities ($p \ge 0.50$ indicates positive recall); PharMOT-DDI is the only framework to recover all four cold-start clinical mechanisms with correct symmetric PD parity and asymmetric PK perpetrator--victim directionality.\end{minipage}",
        r"\end{table}",
    ])
    (FIG_DIR / "table5_case_studies.tex").write_text("\n".join(t5_lines) + "\n", encoding="utf-8")
    print("[SAVED] table5_case_studies.tex")


# ---------------------------------------------------------------------------
# GRAPHICAL ABSTRACT (Information Fusion — Original 2.5:1 Pictorial Summary)
# Exact 10.0 x 4.0 in (3000 x 1200 px at 300 DPI >= 1328 x 531 px), <= 55 Spans
# ---------------------------------------------------------------------------
def build_graphical_abstract(ms: dict, interp: dict) -> None:
    """Renders an original 3-act Information Fusion Graphical Abstract (2.5:1 landscape, 100% locked data)."""
    fig = plt.figure(figsize=(10.0, 4.0), facecolor="#FFFFFF")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 40.0)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

    ACC_BLUE = PALETTE["navy_dark"]   # #2B4C7E
    ACC_BURG = PALETTE["berry_dark"]  # #8F3D4F
    ACC_TEAL = PALETTE["teal_dark"]   # #2D6B64
    ACC_BRNZ = PALETTE["amber_muted"] # #8C6740
    ACC_PURP = PALETTE["purple_dark"] # #5E468A
    INK = PALETTE["slate_dark"]
    SUB = PALETTE["slate_mid"]
    BORDER = "#D6DFE9"

    # 3 Spacious Mist-White Story Columns (Pure White Outer Canvas)
    cols_spec = [
        (1.0, 28.6, "1  Heterogeneous Sources", ACC_BLUE),
        (32.0, 36.2, "2  PharMOT-DDI Adaptive Fusion", ACC_BURG),
        (70.6, 28.4, "3  Gains & 3D Attribution", ACC_TEAL),
    ]
    for cx0, cw, ctitle, cacc in cols_spec:
        ax.add_patch(FancyBboxPatch((cx0, 1.0), cw, 38.0, boxstyle="round,pad=0,rounding_size=0.45",
                                    facecolor="#FAFBFD", edgecolor=BORDER, lw=0.75, zorder=1))
        ax.plot([cx0 + 0.55, cx0 + cw - 0.55], [38.88, 38.88], color=cacc, lw=2.1, solid_capstyle="butt", zorder=3)
        ax.text(cx0 + 1.25, 36.75, ctitle, ha="left", va="center", fontsize=9.8, fontweight="bold", color=cacc, zorder=5)

    # Inter-column horizontal story arrows
    _draw_vec_arrow(ax, (29.75, 22.8), (31.85, 22.8), color=ACC_BLUE, lw=1.85, ms=11.0, zorder=8)
    _draw_vec_arrow(ax, (68.35, 22.8), (70.45, 22.8), color=ACC_BURG, lw=1.85, ms=11.0, zorder=8)

    # =========================================================================
    # COLUMN 1: Heterogeneous Single-Drug Sources & Cold-Start Fracture
    # =========================================================================
    src_y = [28.4, 21.8, 15.2]
    src_meta = [
        ("Electronic & Motif Graphs", "Drug pair (a, b) · BRICS", ACC_BLUE),
        ("Single-Drug Mediators", "ChEMBL / DrugCentral + OOF", ACC_BRNZ),
        ("Fold-Restricted Topology", "Query relation r (zero leakage)", ACC_PURP),
    ]
    for sy, (stitle, ssub, scol) in zip(src_y, src_meta):
        ax.add_patch(FancyBboxPatch((2.1, sy), 26.4, 5.4, boxstyle="round,pad=0,rounding_size=0.35",
                                    facecolor="#FFFFFF", edgecolor="#E2E8F0", lw=0.65, zorder=2))
        ax.plot([2.25, 2.25], [sy + 0.45, sy + 4.95], color=scol, lw=2.0, solid_capstyle="round", zorder=3)
        ax.text(10.5, sy + 3.55, stitle, ha="left", va="center", fontsize=8.0, fontweight="bold", color=INK, zorder=5)
        ax.text(10.5, sy + 1.55, ssub, ha="left", va="center", fontsize=6.9, color=SUB, zorder=5)

    # Row 1 Icon: Mini Electronic Aromatic Ring + BRICS Cleavage
    ang6 = np.linspace(0, 2 * np.pi, 7)[:-1] + np.pi / 6
    hx = 4.9 + 1.38 * np.cos(ang6)
    hy = 31.1 + 1.38 * np.sin(ang6)
    for k in range(6):
        ax.plot([hx[k], hx[(k + 1) % 6]], [hy[k], hy[(k + 1) % 6]], color=INK, lw=0.85, zorder=4)
    ax.plot([6.8, 6.8], [29.4, 32.8], color=ACC_BURG, lw=0.85, ls=":", zorder=5)
    ax.plot([hx[0], 7.8], [hy[0], 31.6], color=ACC_BURG, lw=1.05, zorder=4)
    ax.plot([7.8, 8.9, 7.8], [31.6, 30.8, 30.0], color=INK, lw=0.85, zorder=4)
    for k in range(6):
        c_at = ACC_BURG if k == 2 else ACC_BLUE
        ax.add_patch(Circle((hx[k], hy[k]), 0.36, facecolor=c_at, edgecolor="#FFFFFF", lw=0.35, zorder=6))
    for px, py, pc in [(7.8, 31.6, ACC_TEAL), (8.9, 30.8, ACC_BURG), (7.8, 30.0, ACC_TEAL)]:
        ax.add_patch(Circle((px, py), 0.36, facecolor=pc, edgecolor="#FFFFFF", lw=0.35, zorder=6))

    # Row 2 Icon: Borderless Bioactivity Mediator Spectrum + Ridge OOF
    bh_src = [1.4, 2.7, 1.9, 3.2, 2.3, 1.6, 2.8]
    for bi, bh in enumerate(bh_src):
        bc = ACC_BURG if bi == 5 else (ACC_BLUE if bi < 4 else ACC_BRNZ)
        ax.add_patch(Rectangle((3.15 + bi * 0.88, 22.85), 0.62, bh, facecolor=bc, edgecolor="none", lw=0, zorder=4))
    ax.plot([3.0, 9.3], [22.85, 22.85], color=SUB, lw=0.6, zorder=3)

    # Row 3 Icon: Sparse Multi-Relational Graph + Isolated Cold Drug (deg = 0)
    g_pts = [(3.8, 19.1), (5.8, 19.3), (4.6, 17.1), (6.6, 16.9)]
    for i1, i2 in [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3)]:
        ax.plot([g_pts[i1][0], g_pts[i2][0]], [g_pts[i1][1], g_pts[i2][1]], color="#94A3B8", lw=0.85, zorder=3)
    for px, py in g_pts:
        ax.add_patch(Circle((px, py), 0.44, facecolor=PALETTE["navy"], edgecolor="#FFFFFF", lw=0.35, zorder=5))
    ax.plot([6.6, 8.7], [17.7, 18.2], color=ACC_BURG, lw=0.95, ls="--", zorder=4)
    ax.add_patch(Circle((8.7, 18.2), 0.52, facecolor=ACC_BURG, edgecolor="#FFFFFF", lw=0.45, zorder=6))

    # Bottom Problem Card: Cold-Start Logit Collapse (Locked KG Collapse Curve)
    ax.add_patch(FancyBboxPatch((2.1, 2.2), 26.4, 11.4, boxstyle="round,pad=0,rounding_size=0.35",
                                facecolor="#FCF5F6", edgecolor="#E6C9D0", lw=0.72, zorder=2))
    ax.text(15.3, 12.15, "Cold-Start Fracture (Unseen Degree → 0)", ha="center", va="center",
            fontsize=7.6, fontweight="bold", color=ACC_BURG, zorder=5)
    # Mini axes showing KG baseline collapse vs PharMOT-DDI resilience (S0 -> S1 -> S2)
    ax_x0, ax_y0, ax_w, ax_h = 4.2, 4.6, 11.4, 5.8
    ax.plot([ax_x0, ax_x0 + ax_w], [ax_y0, ax_y0], color=SUB, lw=0.7, zorder=3)
    ax.plot([ax_x0, ax_x0], [ax_y0, ax_y0 + ax_h], color=SUB, lw=0.7, zorder=3)
    xs_m = [ax_x0 + 1.2, ax_x0 + 5.7, ax_x0 + 10.2]
    # Map Acc 45..100% cleanly onto y in [ax_y0+0.3, ax_y0+ax_h-0.2]
    def _ymap(v_pct: float) -> float:
        return ax_y0 + 0.35 + ((v_pct - 45.0) / 55.0) * (ax_h - 0.65)
    kg_y = [_ymap(98.26), _ymap(51.11), _ymap(50.21)]  # MRCGNN locked collapse
    pm_y = [_ymap(98.48), _ymap(81.58), _ymap(72.75)]  # PharMOT-DDI locked trajectory
    ax.plot(xs_m, kg_y, color=ACC_PURP, lw=1.45, ls="--", marker="s", ms=3.2, zorder=5)
    ax.plot(xs_m, pm_y, color=ACC_BURG, lw=1.65, marker="o", ms=3.5, zorder=6)
    for xm, sl in zip(xs_m, ["S0", "S1", "S2"]):
        ax.text(xm, ax_y0 - 1.15, sl, ha="center", va="center", fontsize=6.6, fontweight="bold", color=SUB, zorder=5)
    ax.text(17.1, 8.85, "PharMOT-DDI", ha="left", va="center", fontsize=7.2, fontweight="bold", color=ACC_BURG, zorder=5)
    ax.text(17.1, 6.75, "KG Baselines", ha="left", va="center", fontsize=7.2, fontweight="bold", color=ACC_PURP, zorder=5)
    ax.text(17.1, 4.75, "Logit-shift crash", ha="left", va="center", fontsize=6.7, color=SUB, zorder=5)

    # =========================================================================
    # COLUMN 2: PharMOT-DDI Adaptive Multi-Expert Fusion Core
    # =========================================================================
    exp_ys = [28.4, 21.8, 15.2, 8.6]
    exp_meta = [
        ("E1 Global Bilinear", ACC_BLUE),
        ("E2 Dustbin Partial OT", ACC_TEAL),
        ("E3 PK / PD Roles", ACC_BRNZ),
        ("E4 5-View KR-LOO", ACC_PURP),
    ]
    for ey, (etitle, ecol) in zip(exp_ys, exp_meta):
        ax.add_patch(FancyBboxPatch((33.0, ey), 18.6, 5.4, boxstyle="round,pad=0,rounding_size=0.32",
                                    facecolor="#FFFFFF", edgecolor="#DCE4EE", lw=0.68, zorder=2))
        ax.plot([33.15, 33.15], [ey + 0.45, ey + 4.95], color=ecol, lw=2.1, solid_capstyle="round", zorder=3)
        ax.text(38.75, ey + 2.70, etitle, ha="left", va="center", fontsize=7.5, fontweight="bold", color=INK, zorder=5)

    # E1 Icon: Mini FiLM Trapezoid Funnel
    ax.add_patch(Polygon([(34.2, 32.7), (37.8, 32.7), (36.9, 29.5), (35.1, 29.5)],
                         closed=True, facecolor="#E4EEF7", edgecolor=ACC_BLUE, lw=0.85, zorder=4))

    # E2 Icon: Mini 3x3 Transport Matrix + Separated Dustbin Row/Col
    mx0, my0, mcs = 34.15, 22.65, 0.82
    m_vals = [[0.92, 0.10, 0.08], [0.08, 0.14, 0.86], [0.10, 0.84, 0.12]]
    for ri in range(3):
        for ci in range(3):
            c_c = REF_CONTACT_CMAP(0.16 + 0.80 * m_vals[ri][ci])
            ax.add_patch(Rectangle((mx0 + ci * mcs, my0 + (3 - ri) * mcs + 0.16), mcs - 0.10, mcs - 0.10,
                                   facecolor=c_c, edgecolor="none", lw=0, zorder=4))
    for k_d in range(3):
        ax.add_patch(Rectangle((mx0 + 3 * mcs + 0.20, my0 + (3 - k_d) * mcs + 0.16), mcs - 0.10, mcs - 0.10,
                               facecolor=REF_ROSE_CMAP(0.28 + 0.55 * (k_d == 0)), edgecolor="none", lw=0, zorder=4))
        ax.add_patch(Rectangle((mx0 + k_d * mcs, my0), mcs - 0.10, mcs - 0.10,
                               facecolor=REF_ROSE_CMAP(0.25 + 0.45 * (k_d == 2)), edgecolor="none", lw=0, zorder=4))
    ax.add_patch(Rectangle((mx0 + 3 * mcs + 0.20, my0), mcs - 0.10, mcs - 0.10, facecolor="#EEF2F6", edgecolor="none", lw=0, zorder=4))

    # E3 Icon: Crossed Directed PK Arrows + Symmetric PD Bar
    for y_r, cr in [(19.5, ACC_BRNZ), (17.9, ACC_BRNZ), (16.3, ACC_BLUE)]:
        ax.add_patch(Circle((34.65, y_r), 0.34, facecolor=cr, edgecolor="#FFFFFF", lw=0.3, zorder=5))
        ax.add_patch(Circle((37.45, y_r), 0.34, facecolor=cr, edgecolor="#FFFFFF", lw=0.3, zorder=5))
    _draw_vec_arrow(ax, (35.00, 19.35), (37.10, 18.05), color=ACC_BURG, lw=0.95, ms=5.8, zorder=4)
    _draw_vec_arrow(ax, (35.00, 18.05), (37.10, 19.35), color=ACC_BRNZ, lw=0.95, ms=5.8, zorder=4)
    ax.plot([35.00, 37.10], [16.3, 16.3], color=ACC_BLUE, lw=1.1, zorder=4)

    # E4 Icon: RKHS Query-to-Neighbor Star
    ax.plot([34.65, 37.35], [11.3, 12.8], color=ACC_PURP, lw=0.9, zorder=3)
    ax.plot([34.65, 37.75], [11.3, 11.3], color=ACC_PURP, lw=0.9, zorder=3)
    ax.plot([34.65, 37.35], [11.3, 9.8], color=ACC_PURP, lw=0.9, zorder=3)
    for nx, ny in [(37.35, 12.8), (37.75, 11.3), (37.35, 9.8)]:
        ax.add_patch(Circle((nx, ny), 0.34, facecolor=PALETTE["purple"], edgecolor="#FFFFFF", lw=0.3, zorder=5))
    ax.add_patch(Circle((34.65, 11.3), 0.45, facecolor=ACC_BURG, edgecolor="#FFFFFF", lw=0.4, zorder=6))

    # Converging Cubic Bezier Streams from E1-E4 -> Central Soft-Gate Core
    gate_cx, gate_cy = 58.2, 22.8
    for ey, (_, ecol) in zip(exp_ys, exp_meta):
        y_src = ey + 2.7
        _draw_bezier_arc(ax, (51.65, y_src), (53.8, y_src), (54.2, gate_cy), (gate_cx - 3.25, gate_cy),
                         color=ecol, lw=1.35, zorder=4)

    # Central Soft-Gate Emblem (Concentric Aura + Deep Burgundy Core)
    ax.add_patch(Circle((gate_cx, gate_cy), 4.25, facecolor="#F5E4E8", edgecolor="none", zorder=5))
    ax.add_patch(Circle((gate_cx, gate_cy), 3.20, facecolor=ACC_BURG, edgecolor="#FFFFFF", lw=1.1, zorder=6))
    ax.text(gate_cx, gate_cy + 0.90, "Soft Gate", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#FFFFFF", zorder=7)
    ax.text(gate_cx, gate_cy - 1.00, "S0 / S1 / S2", ha="center", va="center", fontsize=6.5, fontweight="bold", color="#F7E4E8", zorder=7)

    # Miniature Sigmoid Prediction Node at Right of Column 2
    sig_cx, sig_cy = 65.1, 22.8
    _draw_vec_arrow(ax, (gate_cx + 3.30, gate_cy), (sig_cx - 2.25, sig_cy), color=ACC_BURG, lw=1.35, ms=8.2, zorder=7)
    ax.add_patch(Circle((sig_cx, sig_cy), 2.15, facecolor="#FFFFFF", edgecolor=ACC_BLUE, lw=0.95, zorder=6))
    ts = np.linspace(-4.2, 4.2, 36)
    ys_s = 1.0 / (1.0 + np.exp(-ts))
    ax.plot(sig_cx - 1.28 + (ts + 4.2) / 8.4 * 2.56, sig_cy - 1.15 + ys_s * 2.3, color=ACC_BLUE, lw=1.35, zorder=7)
    ax.add_patch(Circle((sig_cx + 0.52, sig_cy + 0.62), 0.32, facecolor=ACC_BURG, edgecolor="#FFFFFF", lw=0.4, zorder=8))
    ax.text(sig_cx, sig_cy + 3.55, r"$\hat{y}=\sigma(\hat{\ell})$", ha="center", va="center",
            fontsize=8.3, fontweight="bold", color=ACC_BURG, zorder=7)

    # 16-Drug EMA Calibration Strip Beneath Soft Gate (Explicitly Calibrating E1-E3)
    ema_x0, ema_y0 = 53.9, 13.0
    for bi in range(12):
        bc = ACC_BURG if bi in (2, 8) else ("#7A98B6" if bi % 2 == 0 else "#C4D1DF")
        ax.add_patch(Rectangle((ema_x0 + bi * 0.74, ema_y0), 0.52, 1.65, facecolor=bc, edgecolor="none", lw=0, zorder=4))
    _draw_vec_arrow(ax, (gate_cx, ema_y0 + 1.85), (gate_cx, gate_cy - 3.40), color=ACC_BURG, lw=1.1, ls="--", ms=7.5, zorder=6)
    ax.text(59.8, 10.6, "16-Drug EMA Calibration", ha="center", va="center", fontsize=7.1, fontweight="bold", color=ACC_BURG, zorder=6)

    # Zero-Pretraining Footer Pill
    ax.add_patch(FancyBboxPatch((34.4, 2.2), 31.8, 3.8, boxstyle="round,pad=0,rounding_size=0.35",
                                facecolor="#EEF4FA", edgecolor="#B8C8DC", lw=0.75, zorder=3))
    ax.text(50.3, 4.1, "Zero External Pretraining · 16.12M Parameters", ha="center", va="center",
            fontsize=7.6, fontweight="bold", color=ACC_BLUE, zorder=5)

    # =========================================================================
    # COLUMN 3: Locked 5-Fold Cold-Start Gains & Real 3D Mechanistic Preview
    # =========================================================================
    # Top Card: Borderless Horizontal Bar Chart (100% Locked DrugBank S1 & S2 Accuracy)
    pm = ms["proposed_model_results"]
    sota_map = {b["name"]: b for b in ms["sota_baselines"]}
    s1_pm = _exact_mean_std(pm["drugbank_one_cold"]["test_metrics"]["accuracy"])[0] * 100.0
    s1_best = _exact_mean_std(sota_map["DSN-DDI"]["drugbank_one_cold"]["test_metrics"]["accuracy"])[0] * 100.0
    s2_pm = _exact_mean_std(pm["drugbank_two_cold"]["test_metrics"]["accuracy"])[0] * 100.0
    s2_best = _exact_mean_std(sota_map["SSI-DDI"]["drugbank_two_cold"]["test_metrics"]["accuracy"])[0] * 100.0

    ax.add_patch(FancyBboxPatch((71.8, 19.8), 26.0, 14.2, boxstyle="round,pad=0,rounding_size=0.35",
                                facecolor="#FFFFFF", edgecolor="#E2E8F0", lw=0.68, zorder=2))
    ax.text(84.8, 32.55, "5-Fold Cold-Start Accuracy (%)", ha="center", va="center", fontsize=7.9, fontweight="bold", color=INK, zorder=5)

    # Manual crisp borderless bars in canvas coordinates (0..100% honest scale -> width = 13.8 units)
    bx0, bw_max = 78.6, 13.8
    bar_rows = [
        ("One-Cold\n(S1)", 29.0, s1_pm, s1_best, s1_pm - s1_best),
        ("Two-Cold\n(S2)", 24.0, s2_pm, s2_best, s2_pm - s2_best),
    ]
    ax.plot([bx0, bx0], [22.1, 31.1], color=SUB, lw=0.7, zorder=3)
    for rlbl, yc, v_pm, v_bs, dv in bar_rows:
        ax.text(bx0 - 0.65, yc, rlbl, ha="right", va="center", fontsize=6.9, fontweight="bold", color=INK, zorder=5)
        w_pm = (v_pm / 100.0) * bw_max
        w_bs = (v_bs / 100.0) * bw_max
        # PharMOT-DDI bar (top, Berry Burgundy) — 100% borderless!
        ax.add_patch(Rectangle((bx0, yc + 0.18), w_pm, 1.32, facecolor=PALETTE["berry_dark"], edgecolor="none", lw=0, zorder=4))
        # Best Baseline bar (bottom, Oxford Steel Blue) — 100% borderless!
        ax.add_patch(Rectangle((bx0, yc - 1.42), w_bs, 1.32, facecolor=PALETTE["navy"], edgecolor="none", lw=0, zorder=4))
        ax.text(bx0 + w_pm - 0.35, yc + 0.84, f"{_fmt_hu(v_pm, 1)}%", ha="right", va="center", fontsize=6.4, fontweight="bold", color="#FFFFFF", zorder=6)
        ax.text(bx0 + w_bs - 0.35, yc - 0.76, f"{_fmt_hu(v_bs, 1)}%", ha="right", va="center", fontsize=6.4, fontweight="bold", color="#FFFFFF", zorder=6)
        ax.text(bx0 + w_pm + 0.45, yc + 0.84, f"+{_fmt_hu(dv, 1)} pp", ha="left", va="center", fontsize=6.8, fontweight="bold", color=ACC_BURG, zorder=6)

    # Compact inline borderless legend inside top card bottom (generous air below S2 bar)
    ax.add_patch(Rectangle((75.8, 20.65), 1.3, 0.76, facecolor=PALETTE["berry_dark"], edgecolor="none", lw=0, zorder=4))
    ax.text(77.5, 21.03, "PharMOT-DDI", ha="left", va="center", fontsize=6.6, fontweight="bold", color=ACC_BURG, zorder=5)
    ax.add_patch(Rectangle((86.2, 20.65), 1.3, 0.76, facecolor=PALETTE["navy"], edgecolor="none", lw=0, zorder=4))
    ax.text(87.9, 21.03, "Best Baseline", ha="left", va="center", fontsize=6.6, fontweight="bold", color=ACC_BLUE, zorder=5)

    # Bottom Card: Real 3D Molecular Pharmacophore Preview (Ciprofloxacin <-> Haloperidol)
    ax.add_patch(FancyBboxPatch((71.8, 2.2), 26.0, 16.4, boxstyle="round,pad=0,rounding_size=0.35",
                                facecolor="#FFFFFF", edgecolor="#E2E8F0", lw=0.68, zorder=2))
    ax.text(84.8, 17.25, "3D Pharmacophore & Role Attribution", ha="center", va="center",
            fontsize=7.7, fontweight="bold", color=ACC_TEAL, zorder=5)

    case_ga = interp["clinical_case_studies"]["one_cold__Ciprofloxacin_Haloperidol"]
    ca_raw, span_a = _canonicalize_3d(case_ga["drug_a_3d"]["coords_3d"])
    cb_raw, span_b = _canonicalize_3d(case_ga["drug_b_3d"]["coords_3d"])
    sc_a = 8.4 / max(span_a[0], 1.0)
    sc_b = 9.0 / max(span_b[0], 1.0)
    pa3 = ca_raw * sc_a
    pb3 = cb_raw * sc_b
    # Separate left & right inside mini 3D stage (x in [73.4..96.4], y in [6.4..14.6])
    pa3 = pa3 + np.array([-(pa3[:, 0].max() + 1.8), 0.0, 0.0])
    pb3 = pb3 + np.array([-(pb3[:, 0].min() - 1.8), 0.0, 0.0])
    mx3 = 0.5 * (pa3[:, 0].min() + pb3[:, 0].max())
    pa3[:, 0] -= mx3
    pb3[:, 0] -= mx3

    ua, va, za, sa = _project_3d(pa3, elev_deg=22.0, azim_deg=-26.0, focal=55.0)
    ub, vb, zb, sb = _project_3d(pb3, elev_deg=22.0, azim_deg=-26.0, focal=55.0)
    u_all = np.concatenate([ua, ub])
    v_all = np.concatenate([va, vb])
    fit_ga = min(21.4 / max(u_all.max() - u_all.min(), 1.0), 6.2 / max(v_all.max() - v_all.min(), 1.0))
    uc_mid, vc_mid = 0.5 * (u_all.min() + u_all.max()), 0.5 * (v_all.min() + v_all.max())
    ua_s = (ua - uc_mid) * fit_ga + 84.8
    va_s = (va - vc_mid) * fit_ga + 11.15
    ub_s = (ub - uc_mid) * fit_ga + 84.8
    vb_s = (vb - vc_mid) * fit_ga + 11.15

    # Soft perspective elliptical floor pad
    ax.add_patch(Ellipse((84.8, 9.25), 22.0, 4.1, facecolor="#F4F8FC", edgecolor="#E6EDF5", lw=0.5, zorder=2.5))

    ma_map = {ai: m for m in case_ga["drug_a_motifs"] for ai in m["atoms"]}
    mb_map = {bi: m for m in case_ga["drug_b_motifs"] for bi in m["atoms"]}
    z_all = np.concatenate([za, zb])
    z_min, z_sp = float(z_all.min()), max(float(z_all.max() - z_all.min()), 1e-3)

    q_ga = []
    for is_a, u_m, v_m, z_m, s_m, d3d, amap in [
        (True, ua_s, va_s, za, sa, case_ga["drug_a_3d"], ma_map),
        (False, ub_s, vb_s, zb, sb, case_ga["drug_b_3d"], mb_map),
    ]:
        elems = d3d["elements"]
        for i in range(len(elems)):
            ret = amap[i]["retention"] if i in amap else 0.5
            if ret > 0.72 or ret < 0.45:
                shx = PALETTE["silver"] if ret < 0.45 else (PALETTE["berry_rich"] if is_a else PALETTE["teal_dark"])
                q_ga.append((z_m[i] - 0.5, "halo", (u_m[i], v_m[i], 0.72, to_rgba(shx)[:3], 0.14)))
        for i, j, order in d3d["bonds"]:
            zm = 0.5 * (z_m[i] + z_m[j]) - 0.08
            fog = 0.16 * (1.0 - (zm - z_min) / z_sp)
            q_ga.append((zm, "bond", ((u_m[i], v_m[i]), (u_m[j], v_m[j]), order, 0.125, (0.44, 0.50, 0.58), fog)))
        for i in range(len(elems)):
            fog = 0.16 * (1.0 - (z_m[i] - z_min) / z_sp)
            ret = amap[i]["retention"] if i in amap else 0.5
            el = elems[i]
            if el == "O":
                rgb = to_rgba(PALETTE["berry_rich"])[:3]
            elif el == "N":
                rgb = to_rgba(PALETTE["navy_deep"])[:3]
            elif el in ("F", "Cl"):
                rgb = to_rgba(PALETTE["teal_dark"])[:3]
            else:
                _, ahx = _motif_color_for_side(ret, 0.22, 0.99, is_a, force_dust=(ret < 0.45))
                rgb = to_rgba(ahx)[:3]
            r_s = ATOM_RADII_A.get(el, 0.30) * 1.15 * s_m[i]
            q_ga.append((z_m[i], "atom", (u_m[i], v_m[i], r_s, rgb, fog, "")))

    q_ga.sort(key=lambda it: it[0])
    for k_i, (_, knd, pl) in enumerate(q_ga):
        zo = 3.0 + k_i * 0.005
        if knd == "halo":
            ax.add_patch(Circle((pl[0], pl[1]), pl[2], facecolor=pl[3], edgecolor="none", alpha=pl[4], zorder=zo))
        elif knd == "bond":
            _draw_3d_bond(ax, *pl, zorder=zo)
        else:
            _draw_phong_sphere(ax, *pl, zorder=zo)

    # Two sleek golden-amber Partial-OT arcs connecting active pharmacophores
    ca_m3 = [np.array([ua_s[m["atoms"]].mean(), va_s[m["atoms"]].mean()]) for m in case_ga["drug_a_motifs"]]
    cb_m3 = [np.array([ub_s[m["atoms"]].mean(), vb_s[m["atoms"]].mean()]) for m in case_ga["drug_b_motifs"]]
    for (ia, ib, h_arc) in [(3, 2, 3.6), (2, 3, 2.5)]:
        p0, p3 = ca_m3[ia], cb_m3[ib]
        c1 = np.array([p0[0] * 0.65 + p3[0] * 0.35, max(p0[1], p3[1]) + h_arc])
        c2 = np.array([p0[0] * 0.35 + p3[0] * 0.65, max(p0[1], p3[1]) + h_arc])
        _draw_bezier_arc(ax, tuple(p0), tuple(c1), tuple(c2), tuple(p3), PALETTE["amber_dark"], lw=1.25, zorder=9)

    ax.text(84.8, 5.45, "Ciprofloxacin (Seen) ↔ Haloperidol (Unseen)", ha="center", va="center",
            fontsize=6.7, fontweight="bold", color=INK, zorder=10)
    ax.text(84.8, 3.55, "Dustbin Rejects Inert Scaffold · 1.48–1.85× PK/PD", ha="center", va="center",
            fontsize=6.5, color=SUB, zorder=10)

    # Apply borderless + 5-Family Reference Palette enforcer and save exact 3000 x 1200 px (300 DPI)
    enforce_borderless_morandi(fig, max_sat=0.68)
    pdf_path = FIG_DIR / "graphical_abstract.pdf"
    png_path = FIG_DIR / "graphical_abstract.png"
    fig.savefig(pdf_path, format="pdf", facecolor="white")
    fig.savefig(png_path, format="png", dpi=300, facecolor="white")
    plt.close(fig)
    print(f"[SAVED] {pdf_path.name} & {png_path.name} (exact 10.0 x 4.0 in / 3000 x 1200 px)")


def purge_stale_files() -> None:
    """Removes stale generated figures/tables from FIG_DIR and stale fig*.{pdf,png} from flat manuscript dir (NEVER touches main.tex)."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    MANUSCRIPT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    for p in list(FIG_DIR.iterdir()):
        if p.is_file() and p.suffix.lower() in {".pdf", ".png", ".tex"}:
            p.unlink()
    for p in list(MANUSCRIPT_FIG_DIR.iterdir()):
        if p.is_file() and p.name.startswith("fig") and p.suffix.lower() in {".pdf", ".png"}:
            p.unlink()
    stale_subdir = MANUSCRIPT_FIG_DIR / "figures"
    if stale_subdir.exists() and stale_subdir.is_dir():
        shutil.rmtree(stale_subdir)


def sync_figures_to_manuscript() -> None:
    """Copies ONLY .pdf and .png figures flat into research/05_manuscript/ (beside main.tex, zero subfolder)."""
    MANUSCRIPT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    synced = []
    for p in sorted(FIG_DIR.iterdir()):
        if p.is_file() and p.suffix.lower() in {".pdf", ".png"}:
            shutil.copy2(p, MANUSCRIPT_FIG_DIR / p.name)
            synced.append(p.name)
    print(f"[SYNCED] {len(synced)} figure files flat to {MANUSCRIPT_FIG_DIR}: {synced}")


def main() -> None:
    purge_stale_files()
    apply_morandi_rcparams()

    if not LOCKED_FACTS_PATH.exists():
        raise FileNotFoundError(f"Missing locked facts file: {LOCKED_FACTS_PATH}")
    locked = json.loads(LOCKED_FACTS_PATH.read_text(encoding="utf-8"))
    ms = locked["metrics_data"]["metrics_summary.json"]
    interp = locked["metrics_data"]["interpretability_and_cases.json"]
    ccs = interp["clinical_case_studies"]

    build_fig1_architecture()
    build_fig2_sota_comparison(ms)
    build_fig3_ablation_efficiency(ms)
    build_fig4_dataset_fold_profile(ms)
    build_fig5_mechanistic_interpretability(interp)
    build_3d_case_study_figure(
        "one_cold__Ciprofloxacin_Haloperidol",
        ccs["one_cold__Ciprofloxacin_Haloperidol"],
        "fig6_3d_case_qtc_herg",
        "A  3D Complex & Partial OT Flux: Ciprofloxacin ↔ Haloperidol",
        is_directed_pk=False,
    )
    build_3d_case_study_figure(
        "one_cold__Rifampin_Lovastatin",
        ccs["one_cold__Rifampin_Lovastatin"],
        "fig7_3d_case_pk_induction",
        "A  3D Complex & Partial OT Flux: Rifampin → Lovastatin",
        is_directed_pk=True,
    )
    build_3d_case_study_figure(
        "two_cold__Fentanyl_Metoprolol",
        ccs["two_cold__Fentanyl_Metoprolol"],
        "fig8_3d_case_twocold_bradycardia",
        "A  3D Complex & Partial OT Flux: Fentanyl ↔ Metoprolol (S2)",
        is_directed_pk=False,
    )

    generate_latex_tables(ms)
    generate_table5_case_studies(interp)
    sync_figures_to_manuscript()
    print("[DONE] All 8 PharMOT-DDI figures (including 3D case studies) and 5 LaTeX tables generated successfully.")


if __name__ == "__main__":
    main()
