"""
High-Resolution Engineering Diagrams & Interactive Charts
=========================================================
Programmatically renders crisp, publication-quality (300 DPI) technical
schematics and dimensionless crippling charts for Niu, Needham, and Gerard
methods, with live operating-point overlays.
"""

from __future__ import annotations

import io
import math
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.path import Path
from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter
import numpy as np

from solver import (
    GERARD_GRAPH,
    NEEDHAM_GRAPH,
    NIU_CHART_DATA,
    GerardResult,
    NeedhamResult,
    NiuResult,
    interpolate_log_log,
)

# Consistent aerospace engineering palette on pure white canvas
BG_COLOR = "#FFFFFF"
INK_DARK = "#1A2530"
INK_MUTED = "#4A5568"
GRID_MAJOR = "#CBD5E1"
GRID_MINOR = "#E9EEF5"
DIM_COLOR = "#8C4A19"      # Crisp drafting brown/amber for dimension lines
ACCENT_BLUE = "#1565C0"
ACCENT_TEAL = "#00838F"
ACCENT_RED = "#C62828"
ACCENT_GREEN = "#2E7D32"
FILL_SECTION = "#F1F5F9"
HATCH_EDGE = "#334155"


def _apply_base_style():
    plt.rcParams.update({
        "figure.facecolor": BG_COLOR,
        "axes.facecolor": BG_COLOR,
        "savefig.facecolor": BG_COLOR,
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "stix",
        "axes.edgecolor": INK_DARK,
        "axes.linewidth": 1.1,
    })


def fig_to_png_bytes(fig: plt.Figure, dpi: int = 300) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def _draw_dim_h(
    ax: plt.Axes,
    x1: float,
    x2: float,
    y_dim: float,
    y_ext1: float,
    y_ext2: float,
    label: str,
    text_offset: float = 0.22,
    fontsize: float = 11,
):
    """Horizontal engineering dimension line with extension lines and arrows."""
    sgn = 1.0 if y_dim >= max(y_ext1, y_ext2) else -1.0
    overshoot = 0.14 * sgn
    gap = 0.06 * sgn
    ax.plot([x1, x1], [y_ext1 + gap, y_dim + overshoot], color=DIM_COLOR, lw=1.0)
    ax.plot([x2, x2], [y_ext2 + gap, y_dim + overshoot], color=DIM_COLOR, lw=1.0)
    ax.annotate(
        "",
        xy=(x2, y_dim),
        xytext=(x1, y_dim),
        arrowprops=dict(arrowstyle="<|-|>", color=DIM_COLOR, lw=1.1, mutation_scale=10),
    )
    ax.text(
        0.5 * (x1 + x2),
        y_dim + text_offset,
        label,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold",
        color=INK_DARK,
    )


def _draw_dim_v(
    ax: plt.Axes,
    x_dim: float,
    y1: float,
    y2: float,
    x_ext1: float,
    x_ext2: float,
    label: str,
    text_offset: float = -0.30,
    fontsize: float = 11,
):
    """Vertical engineering dimension line with extension lines and arrows."""
    sgn = -1.0 if x_dim <= min(x_ext1, x_ext2) else 1.0
    overshoot = 0.14 * sgn
    gap = 0.06 * sgn
    ax.plot([x_ext1 + gap, x_dim + overshoot], [y1, y1], color=DIM_COLOR, lw=1.0)
    ax.plot([x_ext2 + gap, x_dim + overshoot], [y2, y2], color=DIM_COLOR, lw=1.0)
    ax.annotate(
        "",
        xy=(x_dim, y2),
        xytext=(x_dim, y1),
        arrowprops=dict(arrowstyle="<|-|>", color=DIM_COLOR, lw=1.1, mutation_scale=10),
    )
    ax.text(
        x_dim + text_offset,
        0.5 * (y1 + y2),
        label,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold",
        color=INK_DARK,
    )


def _draw_thickness_v(
    ax: plt.Axes,
    x: float,
    y_bot: float,
    y_top: float,
    label: str,
    elbow_dx: float = 0.40,
    elbow_dy: float = -0.35,
    fontsize: float = 10.5,
):
    """Vertical thickness arrows pointing inward with a crisp bent leader."""
    arr_len = 0.42
    ax.annotate(
        "",
        xy=(x, y_top),
        xytext=(x, y_top + arr_len),
        arrowprops=dict(arrowstyle="-|>", color=DIM_COLOR, lw=1.05, mutation_scale=9),
    )
    ax.annotate(
        "",
        xy=(x, y_bot),
        xytext=(x, y_bot - arr_len),
        arrowprops=dict(arrowstyle="-|>", color=DIM_COLOR, lw=1.05, mutation_scale=9),
    )
    if elbow_dy < 0:
        y_start = y_bot - arr_len * 0.65
    else:
        y_start = y_top + arr_len * 0.65
    y_end = y_start + elbow_dy
    ax.plot([x, x, x + elbow_dx], [y_start, y_end, y_end], color=DIM_COLOR, lw=1.0)
    ha = "left" if elbow_dx >= 0 else "right"
    pad = 0.08 if elbow_dx >= 0 else -0.08
    ax.text(
        x + elbow_dx + pad,
        y_end,
        label,
        ha=ha,
        va="center",
        fontsize=fontsize,
        fontweight="bold",
        color=INK_DARK,
    )


def _draw_thickness_h(
    ax: plt.Axes,
    y: float,
    x_left: float,
    x_right: float,
    label: str,
    label_side: str = "right",
    fontsize: float = 10.5,
):
    """Horizontal thickness arrows pointing inward."""
    arr_len = 0.42
    ax.annotate(
        "",
        xy=(x_left, y),
        xytext=(x_left - arr_len, y),
        arrowprops=dict(arrowstyle="-|>", color=DIM_COLOR, lw=1.05, mutation_scale=9),
    )
    ax.annotate(
        "",
        xy=(x_right, y),
        xytext=(x_right + arr_len, y),
        arrowprops=dict(arrowstyle="-|>", color=DIM_COLOR, lw=1.05, mutation_scale=9),
    )
    if label_side == "right":
        ax.text(
            x_right + arr_len + 0.12,
            y,
            label,
            ha="left",
            va="center",
            fontsize=fontsize,
            fontweight="bold",
            color=INK_DARK,
        )
    else:
        ax.text(
            x_left - arr_len - 0.12,
            y,
            label,
            ha="right",
            va="center",
            fontsize=fontsize,
            fontweight="bold",
            color=INK_DARK,
        )


# =============================================================================
# 1. NIU SEGMENT BREAKDOWN GUIDE (replaces breakdown.png)
# =============================================================================

def draw_niu_breakdown() -> plt.Figure:
    """High-resolution recreation of Niu typical Extruded & Formed segment breakdown."""
    _apply_base_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 5.0))

    # --- LEFT PANEL: EXTRUDED SECTION ---
    ax1.set_aspect("equal")
    ax1.axis("off")

    # Geometry (arbitrary clean engineering units)
    t1, t2, t3, t4, t5 = 0.42, 0.18, 0.22, 0.22, 0.26
    x_web = 3.20
    y_top = 5.40
    y_bot = 0.0
    x_left = 0.65
    x_right = 6.10
    x_lip = 0.80
    y_lip_top = 1.15

    # Build smooth extruded polygon with small inner fillets
    r_f = 0.25
    r_sm = 0.16
    pts = [
        (x_left, y_top),
        (x_right, y_top),
        (x_right, y_top - t2),
        (x_web + t3 / 2 + r_sm, y_top - t2),
    ]
    # Fillet 1: top-right web junction
    ang = np.linspace(math.pi / 2, math.pi, 12)
    for a in ang:
        pts.append((x_web + t3 / 2 + r_sm + r_sm * math.cos(a), y_top - t2 - r_sm + r_sm * math.sin(a)))
    pts.append((x_web + t3 / 2, y_bot))
    pts.append((x_lip, y_bot))
    pts.append((x_lip, y_lip_top))
    pts.append((x_lip + t4, y_lip_top))
    # Inner bottom-left fillet
    ang = np.linspace(math.pi, 1.5 * math.pi, 10)
    for a in ang:
        pts.append((x_lip + t4 + r_sm + r_sm * math.cos(a), y_bot + t5 + r_sm + r_sm * math.sin(a)))
    # Inner bottom-right fillet
    ang = np.linspace(1.5 * math.pi, 2.0 * math.pi, 10)
    for a in ang:
        pts.append((x_web - t3 / 2 - r_f + r_f * math.cos(a), y_bot + t5 + r_f + r_f * math.sin(a)))
    # Inner top-left fillet
    ang = np.linspace(0.0, math.pi / 2, 12)
    for a in ang:
        pts.append((x_web - t3 / 2 - r_f + r_f * math.cos(a), y_top - t1 - r_f + r_f * math.sin(a)))
    pts.append((x_left, y_top - t1))

    poly = patches.Polygon(pts, closed=True, facecolor=FILL_SECTION, edgecolor=INK_DARK, lw=1.35)
    ax1.add_patch(poly)

    # Dashed mid-plane centerlines (Niu convention)
    y_c_top = y_top - t2 / 2.0
    y_c_bot = y_bot + t5 / 2.0
    x_c_lip = x_lip + t4 / 2.0
    ax1.plot([x_left, x_right], [y_c_top, y_c_top], color=INK_DARK, ls=(0, (6, 4)), lw=0.9)
    ax1.plot([x_web, x_web], [y_c_bot, y_c_top], color=INK_DARK, ls=(0, (6, 4)), lw=0.9)
    ax1.plot([x_c_lip, x_web], [y_c_bot, y_c_bot], color=INK_DARK, ls=(0, (6, 4)), lw=0.9)
    ax1.plot([x_c_lip, x_c_lip], [y_c_bot, y_lip_top], color=INK_DARK, ls=(0, (6, 4)), lw=0.9)

    # Dimensions b1..b5
    _draw_dim_h(ax1, x_left, x_web, y_top + 0.65, y_top, y_top, r"$b_1$", text_offset=0.28)
    _draw_dim_h(ax1, x_web, x_right, y_top + 0.65, y_top, y_top, r"$b_2$", text_offset=0.28)
    _draw_dim_v(ax1, -0.52, y_c_bot, y_c_top, x_c_lip, x_left, r"$b_3$", text_offset=-0.32)
    _draw_dim_v(ax1, 0.15, y_c_bot, y_lip_top, x_lip, x_lip, r"$b_4$", text_offset=-0.26)
    _draw_dim_h(ax1, x_c_lip, x_web, -0.75, y_bot, y_bot, r"$b_5$", text_offset=-0.30)

    # Thickness dimensions t1..t5
    _draw_thickness_v(ax1, 1.35, y_top - t1, y_top, r"$t_1$", elbow_dx=0.35, elbow_dy=-0.40)
    _draw_thickness_v(ax1, 5.45, y_top - t2, y_top, r"$t_2$", elbow_dx=0.30, elbow_dy=-0.42)
    _draw_thickness_h(ax1, 3.25, x_web - t3 / 2, x_web + t3 / 2, r"$t_3$", label_side="right")
    _draw_thickness_h(ax1, 0.92, x_lip, x_lip + t4, r"$t_4$", label_side="right")
    _draw_thickness_v(ax1, 1.85, y_bot, y_bot + t5, r"$t_5$", elbow_dx=0.30, elbow_dy=0.35)

    # Edge condition callouts
    ax1.plot([4.80, 5.20, 6.90], [y_top - t2, 3.90, 3.90], color=INK_DARK, lw=1.1)
    ax1.text(6.05, 4.02, "1 edge free", ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=ACCENT_BLUE)

    ax1.plot([x_web + t3 / 2, 4.30, 6.20], [2.25, 1.25, 1.25], color=INK_DARK, lw=1.1)
    ax1.text(5.25, 1.37, "No edge free", ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=ACCENT_TEAL)

    ax1.text(3.3, -1.65, "Extruded Section", ha="center", va="center", fontsize=13, fontweight="bold", color=INK_DARK)
    ax1.set_xlim(-1.18, 7.15)
    ax1.set_ylim(-2.05, 6.65)

    # --- RIGHT PANEL: FORMED SHEET SECTION ---
    ax2.set_aspect("equal")
    ax2.axis("off")

    t_f = 0.24
    r_mid = 0.65
    # Centerline path of formed lipped-Z:
    # Bottom flange from (0.6, 0.4) to (2.7, 0.4), 90 deg bend up to vertical web at x=3.35,
    # up to y=4.65, 90 deg bend right to top flange at y=5.30, across to x=4.65,
    # 90 deg bend down to lip at x=5.30 ending at y=4.25
    cl_pts = []
    # Segment 1: bottom flange
    for x in np.linspace(0.60, 2.70, 15):
        cl_pts.append((x, 0.40))
    # Bend 1: center (2.70, 1.05), -90 to 0 deg
    for a in np.linspace(-math.pi / 2, 0.0, 20):
        cl_pts.append((2.70 + r_mid * math.cos(a), 1.05 + r_mid * math.sin(a)))
    # Segment 2: vertical web
    for y in np.linspace(1.05, 4.55, 20):
        cl_pts.append((3.35, y))
    # Bend 2: center (4.00, 4.55), 180 to 90 deg
    for a in np.linspace(math.pi, math.pi / 2, 20):
        cl_pts.append((4.00 + r_mid * math.cos(a), 4.55 + r_mid * math.sin(a)))
    # Segment 3: top flange
    for x in np.linspace(4.00, 4.65, 10):
        cl_pts.append((x, 5.20))
    # Bend 3: center (4.65, 4.55), 90 to 0 deg
    for a in np.linspace(math.pi / 2, 0.0, 20):
        cl_pts.append((4.65 + r_mid * math.cos(a), 4.55 + r_mid * math.sin(a)))
    # Segment 4: lip
    for y in np.linspace(4.55, 4.15, 8):
        cl_pts.append((5.30, y))

    cl = np.array(cl_pts)
    # Compute smooth normals for offset thick shell
    diffs = np.gradient(cl, axis=0)
    norms = np.hypot(diffs[:, 0], diffs[:, 1])[:, None]
    tang = diffs / np.maximum(norms, 1e-9)
    normal = np.column_stack([-tang[:, 1], tang[:, 0]])
    outer = cl + normal * (t_f / 2.0)
    inner = cl - normal * (t_f / 2.0)
    shell_poly = np.vstack([outer, inner[::-1]])

    ax2.add_patch(patches.Polygon(shell_poly, closed=True, facecolor=FILL_SECTION, edgecolor=INK_DARK, lw=1.35))
    ax2.plot(cl[:, 0], cl[:, 1], color=INK_DARK, ls=(0, (6, 4)), lw=0.9)

    # Dimensions for formed section (outer-mold / centerline convention as in Niu)
    _draw_dim_h(ax2, 0.60, 3.35, -0.55, 0.40 - t_f / 2, 0.40, r"$b_1$", text_offset=-0.30)
    _draw_dim_v(ax2, -0.15, 0.40, 5.20, 0.60, 4.00, r"$b_2$", text_offset=-0.32)
    _draw_dim_h(ax2, 3.35, 5.30, 5.95, 5.20, 5.20, r"$b_3$", text_offset=0.28)
    _draw_dim_v(ax2, 6.05, 4.15, 5.20, 5.30, 4.65, r"$b_4$", text_offset=0.30)
    _draw_thickness_h(ax2, 2.80, 3.35 - t_f / 2, 3.35 + t_f / 2, r"$t$", label_side="right")

    ax2.text(3.15, -1.65, "Formed Sheet Section", ha="center", va="center", fontsize=13, fontweight="bold", color=INK_DARK)
    ax2.set_xlim(-0.85, 6.95)
    ax2.set_ylim(-2.05, 6.65)

    fig.tight_layout(pad=0.8)
    return fig


# =============================================================================
# 2. NIU CRIPPLING CHARTS (replaces chart_extruded.png & chart_formed.png)
# =============================================================================

def _draw_niu_inset_sections(ax: plt.Axes):
    """Draw crisp inset cross-section sketches showing b, t, t/2 and edge types."""
    ax.set_aspect("equal")
    ax.axis("off")

    # Top inset: Angle (One edge free)
    t = 0.22
    angle_pts = [
        (0.0, 3.6), (1.75, 3.6), (1.75, 5.35), (1.75 - t, 5.35),
        (1.75 - t, 3.6 + t + 0.12), (1.75 - t - 0.12, 3.6 + t), (0.0, 3.6 + t)
    ]
    ax.add_patch(patches.Polygon(angle_pts, closed=True, facecolor="#E2E8F0", edgecolor=INK_DARK, lw=1.15, hatch="///"))
    ax.annotate("One edge free", xy=(0.75, 3.82), xytext=(0.45, 5.65),
                fontsize=8.5, fontweight="bold", color=ACCENT_BLUE, ha="center",
                arrowprops=dict(arrowstyle="-|>", color=INK_DARK, lw=0.85))
    ax.annotate("", xy=(1.53, 4.60), xytext=(0.95, 5.48),
                arrowprops=dict(arrowstyle="-|>", color=INK_DARK, lw=0.85))
    # Dimension b on angle
    ax.plot([0.0, 0.0], [3.55, 3.10], color=DIM_COLOR, lw=0.9)
    ax.plot([1.75 - t / 2, 1.75 - t / 2], [3.55, 3.10], color=DIM_COLOR, lw=0.9)
    ax.annotate("", xy=(1.75 - t / 2, 3.22), xytext=(0.0, 3.22),
                arrowprops=dict(arrowstyle="<|-|>", color=DIM_COLOR, lw=0.95, mutation_scale=8))
    ax.text(0.82, 2.93, r"$b$", ha="center", va="center", fontsize=9.5, fontweight="bold", color=INK_DARK)
    ax.annotate("", xy=(1.75, 4.92), xytext=(2.12, 4.92),
                arrowprops=dict(arrowstyle="-|>", color=DIM_COLOR, lw=0.9, mutation_scale=7))
    ax.annotate("", xy=(1.75 - t, 4.92), xytext=(1.75 - t - 0.34, 4.92),
                arrowprops=dict(arrowstyle="-|>", color=DIM_COLOR, lw=0.9, mutation_scale=7))
    ax.text(2.18, 4.92, r"$t$", ha="left", va="center", fontsize=9.2, fontweight="bold", color=INK_DARK)
    ax.plot([1.75 - t / 2, 2.08], [4.28, 4.28], color=DIM_COLOR, lw=0.85, ls="--")
    ax.text(2.14, 4.28, r"$t/2$", ha="left", va="center", fontsize=8.8, fontweight="bold", color=DIM_COLOR)

    # Bottom inset: Channel (One edge free flanges + No edge free web)
    y0 = 0.65
    w_ch = 2.60
    h_ch = 1.25
    ch_pts = [
        (0.0, y0 + h_ch), (t, y0 + h_ch), (t, y0 + t),
        (w_ch - t, y0 + t), (w_ch - t, y0 + h_ch), (w_ch, y0 + h_ch),
        (w_ch, y0), (0.0, y0)
    ]
    ax.add_patch(patches.Polygon(ch_pts, closed=True, facecolor="#E2E8F0", edgecolor=INK_DARK, lw=1.15, hatch="///"))
    ax.annotate("One edge free", xy=(0.12, y0 + 1.05), xytext=(1.30, y0 + 1.80),
                fontsize=8.5, fontweight="bold", color=ACCENT_BLUE, ha="center",
                arrowprops=dict(arrowstyle="-|>", color=INK_DARK, lw=0.85))
    ax.annotate("", xy=(w_ch - 0.12, y0 + 1.05), xytext=(1.70, y0 + 1.65),
                arrowprops=dict(arrowstyle="-|>", color=INK_DARK, lw=0.85))
    # Dimension b on web (centerline to centerline)
    ax.plot([t / 2, t / 2], [y0 - 0.05, y0 - 0.48], color=DIM_COLOR, lw=0.9)
    ax.plot([w_ch - t / 2, w_ch - t / 2], [y0 - 0.05, y0 - 0.48], color=DIM_COLOR, lw=0.9)
    ax.annotate("", xy=(w_ch - t / 2, y0 - 0.36), xytext=(t / 2, y0 - 0.36),
                arrowprops=dict(arrowstyle="<|-|>", color=DIM_COLOR, lw=0.95, mutation_scale=8))
    ax.text(w_ch / 2, y0 - 0.62, r"$b$ (No edge free)", ha="center", va="center", fontsize=8.8, fontweight="bold", color=ACCENT_TEAL)
    ax.set_xlim(-0.30, 3.05)
    ax.set_ylim(-0.30, 6.05)


def draw_niu_chart(
    form: str = "Extrusion",
    niu_result: Optional[NiuResult] = None,
) -> plt.Figure:
    """
    Generate crisp high-resolution Niu crippling chart (Extrusion or Sheet & Plate)
    with optional live segment points overlaid.
    """
    _apply_base_style()
    fig = plt.figure(figsize=(10.6, 5.8))
    gs = fig.add_gridspec(1, 2, width_ratios=[3.3, 1.15], wspace=0.06)
    ax = fig.add_subplot(gs[0])
    ax_ins = fig.add_subplot(gs[1])

    is_ext = "Extrusion" in form
    mats = [m for m, d in NIU_CHART_DATA.items() if (d["form"] == "Extrusion") == is_ext]
    palette = {
        "1": "#1565C0",
        "2": "#C62828",
        "3": "#2E7D32",
    }

    selected_mat = niu_result.material if niu_result is not None else None

    for mat in mats:
        d = NIU_CHART_DATA[mat]
        cid = d["curve_id"]
        col = palette.get(cid, INK_DARK)
        is_sel = (selected_mat is None) or (mat == selected_mat)
        alpha = 1.0 if is_sel else 0.28
        lw_main = 2.3 if is_sel else 1.2

        for edge_name, ls in [("No Edge Free", "-"), ("One Edge Free", "--")]:
            c = d[edge_name]
            x1, y1 = c["p1"]
            x2, y2 = c["p2"]
            # Horizontal plateau from x=5 to x1
            ax.plot([5.0, x1], [y1, y1], color=col, ls="-", lw=lw_main * 0.85, alpha=alpha * 0.85)
            # Sloped line in log-log
            xs = np.geomspace(x1, x2, 80)
            ys = [interpolate_log_log(x, (x1, y1), (x2, y2)) for x in xs]
            ax.plot(xs, ys, color=col, ls=ls, lw=lw_main, alpha=alpha)

            # Badge on curve
            xm = math.sqrt(x1 * x2) * (0.85 if edge_name == "One Edge Free" else 1.05)
            ym = interpolate_log_log(xm, (x1, y1), (x2, y2))
            if is_sel or selected_mat is None:
                ax.text(
                    xm, ym, cid,
                    fontsize=8.5, fontweight="bold", color="white",
                    ha="center", va="center",
                    bbox=dict(boxstyle="circle,pad=0.18", facecolor=col, edgecolor="white", lw=0.8),
                    zorder=5,
                )

    # Overlay live calculated segments
    if niu_result is not None:
        # User Fcy cutoff line
        ax.axhline(
            niu_result.fcy, color=INK_DARK, ls=":", lw=1.3, alpha=0.75,
            label=f"User $F_{{cy}}$ = {niu_result.fcy:.1f} ksi",
        )
        for seg in niu_result.segments:
            mk = "o" if seg.edge == "No Edge Free" else "s"
            pt_col = ACCENT_TEAL if seg.edge == "No Edge Free" else "#D84315"
            x_plot = max(5.0, min(seg.bt, 320.0))
            ax.plot([x_plot, x_plot], [4.5, seg.fcc], color=pt_col, ls=":", lw=1.0, alpha=0.65)
            ax.plot([5.0, x_plot], [seg.fcc, seg.fcc], color=pt_col, ls=":", lw=1.0, alpha=0.65)
            ax.scatter([x_plot], [seg.fcc], s=68, marker=mk, facecolor=pt_col, edgecolor="white", lw=1.3, zorder=8)
            ax.annotate(
                f"Seg #{seg.index}\n({seg.bt:.1f}, {seg.fcc:.1f})",
                xy=(x_plot, seg.fcc),
                xytext=(8, 8 if seg.index % 2 == 1 else -22),
                textcoords="offset points",
                fontsize=8.2,
                fontweight="bold",
                color=pt_col,
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor=pt_col, alpha=0.92, lw=0.9),
                zorder=9,
            )

    ax.set_xscale("log")
    ax.set_yscale("log")
    x_max = 320 if is_ext else 220
    ax.set_xlim(5, x_max)
    ax.set_ylim(5, 95)

    xt = [5, 10, 20, 30, 40, 50, 60, 80, 100, 150, 200, 300] if is_ext else [5, 10, 20, 30, 40, 50, 60, 80, 100, 150, 200]
    yt = [5, 7, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90]
    ax.xaxis.set_major_locator(FixedLocator(xt))
    ax.xaxis.set_major_formatter(FixedFormatter([str(v) for v in xt]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(FixedLocator(yt))
    ax.yaxis.set_major_formatter(FixedFormatter([str(v) for v in yt]))
    ax.yaxis.set_minor_formatter(NullFormatter())

    ax.grid(True, which="major", color=GRID_MAJOR, lw=0.85)
    ax.grid(True, which="minor", color=GRID_MINOR, lw=0.45)

    ax.set_xlabel(r"Element Slenderness Ratio, $b / t$", fontsize=11.5, fontweight="bold", color=INK_DARK, labelpad=8)
    ax.set_ylabel(r"Crippling Stress, $F_{cc}$ (ksi)", fontsize=11.5, fontweight="bold", color=INK_DARK, labelpad=8)
    title = (
        "Niu Method — Aluminum Extrusion Alloys (Fig. 5.3.2)"
        if is_ext
        else "Niu Method — Aluminum Sheet & Plate Alloys (Fig. 5.3.3)"
    )
    ax.set_title(title, fontsize=12.5, fontweight="bold", color=INK_DARK, pad=10)

    # Custom clean legend
    handles = [
        plt.Line2D([0], [0], color=INK_DARK, lw=2.0, ls="-", label="No Edge Free (solid)"),
        plt.Line2D([0], [0], color=INK_DARK, lw=2.0, ls="--", label="One Edge Free (dashed)"),
    ]
    for mat in mats:
        cid = NIU_CHART_DATA[mat]["curve_id"]
        short_name = mat.replace(" Extrusion", "").replace(" Sheet and Plates", "")
        handles.append(
            plt.Line2D([0], [0], color=palette[cid], lw=3.0, label=f"({cid}) {short_name}")
        )
    if niu_result is not None:
        handles.append(plt.Line2D([0], [0], color=INK_DARK, lw=1.3, ls=":", label=f"User Fcy = {niu_result.fcy:.1f} ksi"))
    ax.legend(handles=handles, loc="lower left", frameon=True, facecolor="white", edgecolor=GRID_MAJOR, fontsize=8.8)

    _draw_niu_inset_sections(ax_ins)
    fig.tight_layout(pad=0.6)
    return fig


# =============================================================================
# 3. NEEDHAM ANGLE UNITS GUIDE (replaces needham_guide.png)
# =============================================================================

def draw_needham_guide() -> plt.Figure:
    """High-resolution recreation of Needham Basic Angle Units decomposition guide."""
    _apply_base_style()
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8))
    t = 0.14
    r_m = 0.32

    def _draw_thick_path(ax, cl_pts):
        cl = np.array(cl_pts)
        diffs = np.gradient(cl, axis=0)
        norms = np.hypot(diffs[:, 0], diffs[:, 1])[:, None]
        tang = diffs / np.maximum(norms, 1e-9)
        normal = np.column_stack([-tang[:, 1], tang[:, 0]])
        outer = cl + normal * (t / 2.0)
        inner = cl - normal * (t / 2.0)
        poly = np.vstack([outer, inner[::-1]])
        ax.add_patch(patches.Polygon(poly, closed=True, facecolor=FILL_SECTION, edgecolor=INK_DARK, lw=1.3))
        ax.plot(cl[:, 0], cl[:, 1], color=INK_MUTED, ls=(0, (5, 3)), lw=0.75)

    # --- Panel 1: Basic Angle Unit (Two Edges Free) ---
    ax = axes[0]
    ax.set_aspect("equal")
    ax.axis("off")
    pts = []
    for y in np.linspace(0.0, 1.50 - r_m, 12):
        pts.append((0.0, y))
    for a in np.linspace(math.pi, math.pi / 2, 16):
        pts.append((r_m + r_m * math.cos(a), 1.50 - r_m + r_m * math.sin(a)))
    for x in np.linspace(r_m, 2.00, 14):
        pts.append((x, 1.50))
    _draw_thick_path(ax, pts)

    # Extend mid-plane centerlines subtly to their intersection (0.0, 1.50)
    ax.plot([0.0, 0.0], [1.50 - r_m, 1.50], color=INK_MUTED, ls=(0, (3, 2)), lw=0.75, alpha=0.85)
    ax.plot([0.0, r_m], [1.50, 1.50], color=INK_MUTED, ls=(0, (3, 2)), lw=0.75, alpha=0.85)
    # Dimensions a and b measured from free leg ends to the mid-plane (centerline) of the mating leg
    _draw_dim_h(ax, 0.0, 2.00, 2.10, 1.50, 1.50 + t / 2, r"$b$", text_offset=0.22, fontsize=11.5)
    _draw_dim_v(ax, -0.58, 0.0, 1.50, -t / 2, 0.0, r"$a$", text_offset=-0.25, fontsize=11.5)
    _draw_thickness_v(ax, 1.68, 1.50 - t / 2, 1.50 + t / 2, r"$t$", elbow_dx=0.28, elbow_dy=-0.25, fontsize=10.5)
    ax.text(0.85, -0.52, "Basic Angle Unit\nTwo Edges Free", ha="center", va="top",
            fontsize=10.8, fontweight="bold", color=INK_DARK)
    ax.set_xlim(-1.05, 2.55)
    ax.set_ylim(-1.15, 2.55)

    # --- Panel 2: Channel -> Two Angle Units (One Edge Free) ---
    ax = axes[1]
    ax.set_aspect("equal")
    ax.axis("off")
    pts = []
    for y in np.linspace(0.0, 1.50 - r_m, 10):
        pts.append((0.0, y))
    for a in np.linspace(math.pi, math.pi / 2, 14):
        pts.append((r_m + r_m * math.cos(a), 1.50 - r_m + r_m * math.sin(a)))
    for x in np.linspace(r_m, 3.00 - r_m, 16):
        pts.append((x, 1.50))
    for a in np.linspace(math.pi / 2, 0.0, 14):
        pts.append((3.00 - r_m + r_m * math.cos(a), 1.50 - r_m + r_m * math.sin(a)))
    for y in np.linspace(1.50 - r_m, 0.0, 10):
        pts.append((3.00, y))
    _draw_thick_path(ax, pts)

    # Center split line
    ax.plot([1.50, 1.50], [1.10, 1.92], color=ACCENT_RED, ls=(0, (6, 3, 2, 3)), lw=1.25)
    ax.annotate("Angle unit", xy=(0.12, 1.46), xytext=(-0.35, 2.15),
                ha="center", fontsize=9.8, fontweight="bold", color=ACCENT_BLUE,
                arrowprops=dict(arrowstyle="-|>", color=ACCENT_BLUE, lw=1.0))
    ax.annotate("Angle unit", xy=(2.88, 1.46), xytext=(3.35, 2.15),
                ha="center", fontsize=9.8, fontweight="bold", color=ACCENT_BLUE,
                arrowprops=dict(arrowstyle="-|>", color=ACCENT_BLUE, lw=1.0))
    ax.text(1.50, -0.52, "Basic Angle Unit\nOne Edge Free", ha="center", va="top",
            fontsize=10.8, fontweight="bold", color=INK_DARK)
    ax.set_xlim(-0.85, 3.85)
    ax.set_ylim(-1.15, 2.55)

    # --- Panel 3: Closed Box -> 4 Angle Units (No Edge Free) ---
    ax = axes[2]
    ax.set_aspect("equal")
    ax.axis("off")
    w_box, h_box = 2.40, 1.55
    x0, y0 = -w_box / 2, 0.75 - h_box / 2
    outer_box = patches.FancyBboxPatch(
        (x0, y0), w_box, h_box,
        boxstyle="round,pad=0,rounding_size=0.38",
        facecolor=FILL_SECTION, edgecolor=INK_DARK, lw=1.35,
    )
    inner_box = patches.FancyBboxPatch(
        (x0 + t, y0 + t), w_box - 2 * t, h_box - 2 * t,
        boxstyle="round,pad=0,rounding_size=0.24",
        facecolor=BG_COLOR, edgecolor=INK_DARK, lw=1.2,
    )
    ax.add_patch(outer_box)
    ax.add_patch(inner_box)

    # Vertical and horizontal symmetry split lines
    ax.plot([0.0, 0.0], [y0 - 0.35, y0 + h_box + 0.40], color=ACCENT_RED, ls=(0, (6, 3, 2, 3)), lw=1.2)
    ax.plot([x0 - 0.45, x0 + w_box + 0.45], [0.75, 0.75], color=ACCENT_RED, ls=(0, (6, 3, 2, 3)), lw=1.2)
    ax.annotate("4 such\nangle units", xy=(w_box / 2 - 0.14, y0 + h_box - 0.12), xytext=(1.55, 2.08),
                ha="center", fontsize=9.8, fontweight="bold", color=ACCENT_TEAL,
                arrowprops=dict(arrowstyle="-|>", color=ACCENT_TEAL, lw=1.0))
    ax.text(0.0, -0.52, "Basic Angle Unit\nNo Edge Free", ha="center", va="top",
            fontsize=10.8, fontweight="bold", color=INK_DARK)
    ax.set_xlim(-1.95, 2.25)
    ax.set_ylim(-1.15, 2.55)

    fig.tight_layout(pad=0.6)
    return fig


# =============================================================================
# 4. NEEDHAM DIMENSIONLESS CHART (replaces needham_graph.png)
# =============================================================================

def draw_needham_chart(needham_result: Optional[NeedhamResult] = None) -> plt.Figure:
    """High-resolution recreation of Needham dimensionless crippling stress chart."""
    _apply_base_style()
    fig, ax = plt.subplots(figsize=(9.2, 6.4))

    curve_styles = {
        "No Edge Free": {"color": ACCENT_TEAL, "ls": "-", "lw": 2.1},
        "One Edge Free": {"color": ACCENT_BLUE, "ls": "-", "lw": 2.1},
        "Two Edges Free": {"color": ACCENT_RED, "ls": "-", "lw": 2.1},
    }

    for name, pts in NEEDHAM_GRAPH.items():
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        st = curve_styles[name]
        ax.plot(xs, ys, color=st["color"], ls=st["ls"], lw=st["lw"], label=name, zorder=4)

    # Classic alloy cutoff reference lines on Bruhn Fig. C7.2
    ax.plot([0.0, 7.5], [0.0815, 0.0815], color=INK_DARK, lw=1.35)
    ax.text(8.3, 0.0815, "75S-T6 CLAD", fontsize=9.2, fontweight="bold", va="center", color=INK_DARK)

    ax.plot([0.0, 10.2], [0.0652, 0.0652], color=INK_MUTED, lw=1.25, ls="--")
    ax.text(11.0, 0.0652, "24S-T3", fontsize=9.2, fontweight="bold", va="center", color=INK_MUTED)

    # Leader callouts pointing to the three curves around x=30..36
    callouts = [
        ("No Edge Free", 30.4, 0.0283, (46.0, 0.0365), ACCENT_TEAL),
        ("One Edge Free", 32.0, 0.0256, (46.0, 0.0315), ACCENT_BLUE),
        ("Two Edges Free", 34.0, 0.0228, (46.0, 0.0265), ACCENT_RED),
    ]
    for label, x_pt, y_pt, xy_txt, col in callouts:
        ax.annotate(
            label.upper(),
            xy=(x_pt, y_pt),
            xytext=xy_txt,
            fontsize=8.6,
            fontweight="bold",
            color=col,
            va="center",
            arrowprops=dict(arrowstyle="-|>", color=col, lw=1.05, connectionstyle="angle,angleA=0,angleB=45,rad=2"),
        )

    # Live user operating points & user yield cut-off line
    if needham_result is not None:
        user_y_cut = math.sqrt(needham_result.fcy / needham_result.E)
        if 0.005 <= user_y_cut <= 0.09:
            ax.axhline(user_y_cut, color=ACCENT_GREEN, ls=":", lw=1.4, zorder=3)
            y_lbl_pos = user_y_cut - 0.0022 if user_y_cut > 0.075 else user_y_cut + 0.0016
            va_pos = "top" if user_y_cut > 0.075 else "bottom"
            ax.text(
                19.5, y_lbl_pos,
                rf"User $F_{{cy}}$ limit ($\sqrt{{F_{{cy}}/E}} = {user_y_cut:.4f}$)",
                ha="left", va=va_pos, fontsize=8.4, fontweight="bold", color=ACCENT_GREEN,
                bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor=ACCENT_GREEN, alpha=0.94, lw=0.8),
                zorder=6,
            )
        for u in needham_result.units:
            col = curve_styles[u.edge]["color"]
            x_plot = min(u.bp_t, 80.0)
            y_plot = u.fcc_graph / math.sqrt(needham_result.fcy * needham_result.E)
            ax.plot([x_plot, x_plot], [0, y_plot], color=col, ls=":", lw=1.0, alpha=0.7)
            ax.plot([0, x_plot], [y_plot, y_plot], color=col, ls=":", lw=1.0, alpha=0.7)
            ax.scatter([x_plot], [y_plot], s=72, facecolor=col, edgecolor="white", lw=1.4, zorder=8)
            ax.annotate(
                f"Unit #{u.index}\n(b'/t={u.bp_t:.1f})",
                xy=(x_plot, y_plot),
                xytext=(8, 8 if u.index % 2 == 1 else -24),
                textcoords="offset points",
                fontsize=8.3,
                fontweight="bold",
                color=col,
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=col, alpha=0.92, lw=0.85),
                zorder=9,
            )

    ax.set_xlim(0, 80)
    ax.set_ylim(0, 0.09)
    ax.set_xticks(np.arange(0, 85, 10))
    ax.set_xticks(np.arange(0, 82.5, 5), minor=True)
    ax.set_yticks(np.arange(0, 0.095, 0.01))
    ax.set_yticks(np.arange(0, 0.092, 0.005), minor=True)
    ax.grid(True, which="major", color=GRID_MAJOR, lw=0.9)
    ax.grid(True, which="minor", color=GRID_MINOR, lw=0.55)

    ax.set_xlabel(r"Effective Slenderness Ratio, $\dfrac{b'}{t} = \dfrac{a + b}{2t}$", fontsize=12, fontweight="bold", color=INK_DARK, labelpad=8)
    ax.set_ylabel(r"Dimensionless Crippling Stress, $\dfrac{F_{cc}}{\sqrt{F_{cy}\,E}}$", fontsize=12, fontweight="bold", color=INK_DARK, labelpad=8)
    ax.set_title("Needham Dimensionless Crippling Curve (Bruhn Fig. C7.2)", fontsize=13, fontweight="bold", color=INK_DARK, pad=10)

    # Crisp Inset Angle Sketch in upper-right white box
    ax_in = ax.inset_axes([0.50, 0.56, 0.45, 0.39])
    ax_in.set_facecolor("white")
    for sp in ax_in.spines.values():
        sp.set_edgecolor(GRID_MAJOR)
        sp.set_linewidth(1.0)
    ax_in.set_xticks([])
    ax_in.set_yticks([])
    ax_in.set_aspect("equal")

    # Draw angle inset (flipped vertical leg on left, horizontal leg to right, like Bruhn C7.2)
    t_in = 0.14
    r_in = 0.30
    pts_in = []
    for y in np.linspace(1.65, r_in, 12):
        pts_in.append((0.0, y))
    for a in np.linspace(math.pi, 1.5 * math.pi, 16):
        pts_in.append((r_in + r_in * math.cos(a), r_in + r_in * math.sin(a)))
    for x in np.linspace(r_in, 2.35, 16):
        pts_in.append((x, 0.0))
    cl = np.array(pts_in)
    diffs = np.gradient(cl, axis=0)
    norms = np.hypot(diffs[:, 0], diffs[:, 1])[:, None]
    tang = diffs / np.maximum(norms, 1e-9)
    normal = np.column_stack([-tang[:, 1], tang[:, 0]])
    poly = np.vstack([cl + normal * (t_in / 2), (cl - normal * (t_in / 2))[::-1]])
    ax_in.add_patch(patches.Polygon(poly, closed=True, facecolor=FILL_SECTION, edgecolor=INK_DARK, lw=1.2))
    # Mid-plane centerline & subtle corner projection to (0.0, 0.0)
    ax_in.plot(cl[:, 0], cl[:, 1], color=INK_MUTED, ls=(0, (4, 2.5)), lw=0.7)
    ax_in.plot([0.0, 0.0], [0.0, r_in], color=INK_MUTED, ls=(0, (3, 2)), lw=0.7, alpha=0.85)
    ax_in.plot([0.0, r_in], [0.0, 0.0], color=INK_MUTED, ls=(0, (3, 2)), lw=0.7, alpha=0.85)
    # Bend radius center crosshair
    ax_in.plot([r_in - 0.12, r_in + 0.12], [r_in, r_in], color=INK_MUTED, lw=0.8)
    ax_in.plot([r_in, r_in], [r_in - 0.12, r_in + 0.12], color=INK_MUTED, lw=0.8)
    # Dimensions a and b measured from free leg ends to the mid-plane (centerline) of the mating leg
    _draw_dim_v(ax_in, -0.58, 0.0, 1.65, 0.0, -t_in / 2, r"$a$", text_offset=-0.24, fontsize=10.5)
    _draw_dim_h(ax_in, 0.0, 2.35, -0.55, 0.0, -t_in / 2, r"$b$", text_offset=-0.24, fontsize=10.5)
    _draw_thickness_h(ax_in, 1.30, -t_in / 2, t_in / 2, r"$t$", label_side="right", fontsize=10)
    ax_in.set_xlim(-1.10, 2.70)
    ax_in.set_ylim(-1.00, 1.95)

    return fig


# =============================================================================
# 5. GERARD g-FACTOR CUTTING GUIDE (replaces gerard_g_guide.png)
# =============================================================================

def draw_gerard_g_guide() -> plt.Figure:
    """High-resolution recreation of Gerard g-factor cutting guide (Bruhn Fig. C7.6)."""
    _apply_base_style()
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.8))
    fig.subplots_adjust(hspace=0.45, wspace=0.20, top=0.88, bottom=0.05)

    # Row group banners
    fig.text(
        0.5, 0.94, "DISTORTED UNLOADED EDGES  (Bruhn Fig. C7.7)",
        ha="center", va="center", fontsize=12.5, fontweight="bold", color=ACCENT_BLUE,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#EFF6FF", edgecolor="#BFDBFE", lw=1.0),
    )
    fig.text(
        0.5, 0.47, "STRAIGHT UNLOADED EDGES  (Bruhn Fig. C7.8)",
        ha="center", va="center", fontsize=12.5, fontweight="bold", color=ACCENT_TEAL,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ECFEFF", edgecolor="#A5F3FC", lw=1.0),
    )

    lw_sec = 4.2

    def _setup(ax, title, footer):
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_xlim(-2.2, 2.2)
        ax.set_ylim(-2.1, 1.8)
        ax.text(0, 1.55, title, ha="center", va="center", fontsize=11.5, fontweight="bold", color=INK_DARK)
        ax.text(0, -1.65, footer, ha="center", va="center", fontsize=9.8, color=INK_DARK,
                linespacing=1.35, fontweight="medium")

    # 1. Angle
    ax = axes[0, 0]
    _setup(ax, "ANGLE", "Basic Section\n2 Flanges + 0 Cuts\n$g = 2$")
    ax.plot([-0.9, -0.9, 1.0], [1.0, -0.8, -0.8], color=INK_DARK, lw=lw_sec, solid_capstyle="butt")

    # 2. Plate
    ax = axes[0, 1]
    _setup(ax, "PLATE", "1 Cut + 2 Flanges\n$g = 3$")
    ax.plot([-1.15, 1.15], [0.1, 0.1], color=INK_DARK, lw=lw_sec)
    # Simple-support triangles + hatched walls
    for sgn in [-1, 1]:
        x_end = sgn * 1.15
        x_wall = sgn * 1.48
        tri = patches.Polygon([(x_end, 0.1), (x_wall, 0.30), (x_wall, -0.10)],
                              closed=True, facecolor="white", edgecolor=INK_DARK, lw=1.1)
        ax.add_patch(tri)
        ax.plot([x_wall, x_wall], [-0.45, 0.65], color=INK_DARK, lw=1.3)
        for hy in np.linspace(-0.35, 0.55, 6):
            ax.plot([x_wall, x_wall + sgn * 0.22], [hy, hy - 0.16], color=INK_MUTED, lw=0.8)
    # Center cut line
    ax.plot([0, 0], [-0.45, 0.65], color=ACCENT_RED, ls="--", lw=1.5)
    ax.text(0, -0.72, "CUT", ha="center", va="center", fontsize=9.2, fontweight="bold", color=ACCENT_RED)

    # 3. Tube
    ax = axes[0, 2]
    _setup(ax, "SQUARE / RECT. TUBE", "4 Cuts + 8 Flanges\n$g = 12$")
    sq = patches.Rectangle((-0.9, -0.8), 1.8, 1.8, facecolor="none", edgecolor=INK_DARK, lw=lw_sec)
    ax.add_patch(sq)
    for (x1, y1, x2, y2) in [
        (0, 0.72, 0, 1.28), (0, -1.08, 0, -0.52),
        (-1.18, 0.1, -0.62, 0.1), (0.62, 0.1, 1.18, 0.1),
    ]:
        ax.plot([x1, x2], [y1, y2], color=ACCENT_RED, ls="--", lw=1.45)
    ax.text(0, 0.1, "4 CUTS", ha="center", va="center", fontsize=9.2, fontweight="bold", color=ACCENT_RED)

    # 4. T-Section
    ax = axes[1, 0]
    _setup(ax, "T-SECTION", "Basic Section\n3 Flanges + 0 Cuts\n$g = 3$")
    ax.plot([-1.0, 1.0], [0.85, 0.85], color=INK_DARK, lw=lw_sec)
    ax.plot([0.0, 0.0], [0.85, -0.85], color=INK_DARK, lw=lw_sec)

    # 5. Cruciform
    ax = axes[1, 1]
    _setup(ax, "CRUCIFORM", "0 Cuts + 4 Flanges\n$g = 4$")
    ax.plot([-1.0, 1.0], [0.05, 0.05], color=INK_DARK, lw=lw_sec)
    ax.plot([0.0, 0.0], [-0.85, 0.95], color=INK_DARK, lw=lw_sec)

    # 6. H-Section
    ax = axes[1, 2]
    _setup(ax, "H-SECTION", "1 Cut + 6 Flanges\n$g = 7$")
    ax.plot([-0.95, 0.95], [0.85, 0.85], color=INK_DARK, lw=lw_sec)
    ax.plot([-0.95, 0.95], [-0.85, -0.85], color=INK_DARK, lw=lw_sec)
    ax.plot([0.0, 0.0], [-0.85, 0.85], color=INK_DARK, lw=lw_sec)
    ax.plot([-0.80, 0.80], [0.0, 0.0], color=ACCENT_RED, ls="--", lw=1.5)
    ax.text(1.18, 0.0, "CUT", ha="left", va="center", fontsize=9.2, fontweight="bold", color=ACCENT_RED)

    return fig


# =============================================================================
# 6. GERARD LOG-LOG CHARTS (replaces gerard_graph_*.png)
# =============================================================================

def draw_gerard_chart(
    case_key: str,
    gerard_result: Optional[GerardResult] = None,
) -> plt.Figure:
    """
    High-resolution vector-grade recreation of Bruhn Fig. C7.7 (Distorted),
    Fig. C7.8 (Straight), and Fig. C7.9 (Two-Corner) with live operating point.
    """
    _apply_base_style()
    fig, ax = plt.subplots(figsize=(9.2, 5.6))

    meta = {
        "Distorted": {
            "title": "Bruhn Fig. C7.7 — Distorted Unloaded Edges",
            "box_title": "Fig. C7.7\nAngles, Tubes, V-Groove Plates\n& Multi-Corner Sections",
            "eq_tex": r"$\dfrac{F_{cs}}{F_{cy}} = 0.56\left[\dfrac{gt^2}{A}\left(\dfrac{E}{F_{cy}}\right)^{1/2}\right]^{0.85}$",
            "xlabel": r"$\left(\dfrac{A}{g\,t^2}\right)\left(\dfrac{F_{cy}}{E_c}\right)^{1/2}$",
            "xlim": (0.1, 10.0),
            "xticks": [0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5, 2, 3, 4, 5, 7, 10],
            "color": ACCENT_BLUE,
        },
        "Straight": {
            "title": "Bruhn Fig. C7.8 — Straight Unloaded Edges",
            "box_title": "Fig. C7.8\nPlates, Tees, Cruciform\n& H-Sections",
            "eq_tex": r"$\dfrac{F_{cs}}{F_{cy}} = 0.67\left[\dfrac{gt^2}{A}\left(\dfrac{E}{F_{cy}}\right)^{1/2}\right]^{0.40}$",
            "xlabel": r"$\left(\dfrac{A}{g\,t^2}\right)\left(\dfrac{F_{cy}}{E_c}\right)^{1/2}$",
            "xlim": (0.1, 10.0),
            "xticks": [0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5, 2, 3, 4, 5, 7, 10],
            "color": ACCENT_TEAL,
        },
        "Two-Corner": {
            "title": "Bruhn Fig. C7.9 — Two-Corner Sections (Zee, J, Channels)",
            "box_title": "Fig. C7.9\n2-Corner Sections:\nZee, J & Channel Sections",
            "eq_tex": r"$\dfrac{F_{cs}}{F_{cy}} = 3.2\left[\dfrac{t^2}{A}\left(\dfrac{E_c}{F_{cy}}\right)^{1/3}\right]^{0.75}$",
            "xlabel": r"$\left(\dfrac{A}{t^2}\right)\left(\dfrac{F_{cy}}{E_c}\right)^{1/3}$",
            "xlim": (1.0, 100.0),
            "xticks": [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 15, 20, 30, 40, 50, 70, 100],
            "color": "#6A1B9A",
        },
    }[case_key]

    p1 = GERARD_GRAPH[case_key]["p1"]
    p2 = GERARD_GRAPH[case_key]["p2"]
    xs = np.geomspace(p1[0], p2[0], 120)
    ys = [interpolate_log_log(x, p1, p2) for x in xs]

    ax.plot(xs, ys, color=meta["color"], lw=2.5, label="Bruhn Empirical Curve", zorder=4)

    # Overlay live result if available
    if gerard_result is not None and gerard_result.case_key == case_key:
        xc = gerard_result.x_param
        yg = gerard_result.y_graph_ratio
        yf = gerard_result.y_formula_ratio
        y_cut = gerard_result.cutoff_factor

        # Cut-off horizontal line (Table C7.1)
        ax.axhline(
            y_cut, color=ACCENT_RED, ls="--", lw=1.6, zorder=5,
            label=f"Table C7.1 Cut-off ({y_cut:.1f} $F_{{cy}}$)",
        )
        ax.text(
            meta["xlim"][0] * 1.08, y_cut * 1.04,
            f"Cut-off = {y_cut:.1f} $F_{{cy}}$ ({gerard_result.fcc_max_cutoff:.1f} ksi)",
            fontsize=8.8, fontweight="bold", color=ACCENT_RED, va="bottom",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFF5F5", edgecolor="#FECACA", lw=0.8),
        )

        # Operating point
        if meta["xlim"][0] * 0.5 <= xc <= meta["xlim"][1] * 2.0:
            x_clamp = max(meta["xlim"][0], min(xc, meta["xlim"][1]))
            y_eff = min(yg, yf, y_cut)
            ax.plot([x_clamp, x_clamp], [0.09, max(yg, y_eff)], color=ACCENT_GREEN, ls=":", lw=1.4, zorder=6)
            ax.plot([meta["xlim"][0], x_clamp], [y_eff, y_eff], color=ACCENT_GREEN, ls=":", lw=1.4, zorder=6)
            ax.scatter([x_clamp], [yg], s=85, facecolor=ACCENT_GREEN, edgecolor="white", lw=1.5, zorder=8,
                       label=f"Operating Point (X={xc:.2f})")
            # Smart offset to avoid overlapping upper-right formula info box
            log_pos = (math.log10(x_clamp) - math.log10(meta["xlim"][0])) / (
                math.log10(meta["xlim"][1]) - math.log10(meta["xlim"][0])
            )
            if log_pos > 0.42 and yg > 0.32:
                txt_off = (-140, -56)
            elif yg > 0.75:
                txt_off = (16, -48)
            else:
                txt_off = (16, 16)
            ax.annotate(
                f"X = {xc:.2f}\nFcc/Fcy = {yg:.3f}\nRec. Fcc = {gerard_result.fcc_recommended:.1f} ksi",
                xy=(x_clamp, yg),
                xytext=txt_off,
                textcoords="offset points",
                fontsize=8.8,
                fontweight="bold",
                color=ACCENT_GREEN,
                bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor=ACCENT_GREEN, lw=1.15, alpha=0.96),
                arrowprops=dict(arrowstyle="-|>", color=ACCENT_GREEN, lw=1.15),
                zorder=9,
            )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*meta["xlim"])
    ax.set_ylim(0.1, 1.75)

    yt = [0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5]
    ax.xaxis.set_major_locator(FixedLocator(meta["xticks"]))
    ax.xaxis.set_major_formatter(FixedFormatter([f"{v:g}" for v in meta["xticks"]]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(FixedLocator(yt))
    ax.yaxis.set_major_formatter(FixedFormatter([f"{v:g}" for v in yt]))
    ax.yaxis.set_minor_formatter(NullFormatter())

    ax.grid(True, which="major", color=GRID_MAJOR, lw=0.9)
    ax.grid(True, which="minor", color=GRID_MINOR, lw=0.5)

    ax.set_xlabel(meta["xlabel"], fontsize=12, fontweight="bold", color=INK_DARK, labelpad=8)
    ax.set_ylabel(r"$\dfrac{F_{cs}}{F_{cy}}$", fontsize=13, fontweight="bold", color=INK_DARK, labelpad=8)
    ax.set_title(meta["title"], fontsize=12.5, fontweight="bold", color=INK_DARK, pad=10)

    # Clean Formula & Cut-off Info Box in upper right
    info_text = f"{meta['box_title']}\n\n{meta['eq_tex']}\n\nSee Table C7.1 for Cut-off Values"
    ax.text(
        0.97, 0.95, info_text,
        transform=ax.transAxes,
        ha="right", va="top",
        fontsize=9.3,
        color=INK_DARK,
        bbox=dict(boxstyle="round,pad=0.55", facecolor="#FFFFFF", edgecolor=GRID_MAJOR, lw=1.1, alpha=0.96),
        zorder=7,
    )
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor=GRID_MAJOR, fontsize=9.0)

    fig.tight_layout(pad=0.6)
    return fig
