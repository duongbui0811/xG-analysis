"""Shared plotting helpers: one consistent style + the schematic zone pitch map.

Colour roles (validated reference palette, light mode):
  sequential (magnitude)  -> single blue ramp, light -> dark
  categorical (identity)  -> fixed order blue, orange, aqua (never cycled)
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, Rectangle

from .codebook import LOCATION
from .config import PATHS

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
MUTED = "#b9b8b2"
CAT = ["#2a78d6", "#eb6834", "#1baf7a"]  # slots 1-3: safe for all-pairs use
BLUE_RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
             "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", BLUE_RAMP)


def set_style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": 10, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "xtick.color": INK_2, "ytick.color": INK_2, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "legend.frameon": False, "legend.fontsize": 9, "font.size": 10, "figure.dpi": 110,
    })


def save(fig, name: str):
    path = PATHS["figures"] / name
    fig.savefig(path, dpi=160, bbox_inches="tight")
    return path


def text_color_for(value, vmin, vmax):
    """Dark ink on light cells, white on dark cells."""
    t = (value - vmin) / (vmax - vmin + 1e-12)
    return "white" if t > 0.55 else INK


# ---------------------------------------------------------------- zone pitch map
# SCHEMATIC layout of the categorical `location` zones on the attacking half.
# Units ~ metres; goal line at y=0, halfway line at y=52.5, pitch width 68.
# The dataset has NO x/y coordinates - these rectangles only place each category
# where it sits on a real pitch, for readability.
PEN_X0, PEN_X1, PEN_D = 13.84, 54.16, 16.5
SIX_X0, SIX_X1, SIX_D = 24.84, 43.16, 5.5
ZONE_RECTS = {  # code: list of (x0, y0, width, height)
    10: [(SIX_X0, 0, 5.5, SIX_D)],                       # Left side of six yard box
    13: [(SIX_X0 + 5.5, 0, 7.32, SIX_D)],                # Very close range
    12: [(SIX_X1 - 5.5, 0, 5.5, SIX_D)],                 # Right side of six yard box
    3:  [(SIX_X0, SIX_D, SIX_X1 - SIX_X0, PEN_D - SIX_D)],   # Centre of the box
    7:  [(PEN_X0, 0, SIX_X0 - PEN_X0, 6.0)],             # Difficult angle on the left
    9:  [(PEN_X0, 6.0, SIX_X0 - PEN_X0, PEN_D - 6.0)],   # Left side of the box
    8:  [(SIX_X1, 0, PEN_X1 - SIX_X1, 6.0)],             # Difficult angle on the right
    11: [(SIX_X1, 6.0, PEN_X1 - SIX_X1, PEN_D - 6.0)],   # Right side of the box
    15: [(PEN_X0, PEN_D, PEN_X1 - PEN_X0, 27 - PEN_D)],  # Outside the box
    6:  [(0, 0, PEN_X0, 27), (PEN_X1, 0, 68 - PEN_X1, 27)],  # Difficult angle and long range
    16: [(0, 27, 68, 32 - 27)],                          # Long range
    17: [(0, 32, 68, 36.6 - 32)],                        # More than 35 yards
    18: [(0, 36.6, 68, 52.5 - 36.6)],                    # More than 40 yards
}
PENALTY_SPOT = (34, 11.6, 2.4)  # centre x, y, radius (drawn as a circle on top)
SHORT = {3: "Centre\nof box", 6: "Difficult angle\n& long range", 7: "Diff. angle\nleft",
         8: "Diff. angle\nright", 9: "Left side\nof box", 10: "L six-\nyard", 11: "Right side\nof box",
         12: "R six-\nyard", 13: "Very\nclose", 14: "Pen.", 15: "Outside the box",
         16: "Long range", 17: "More than 35 yards", 18: "More than 40 yards"}


def zone_pitch_map(values: dict, labels: dict, title: str, cbar_label: str,
                   vmin=None, vmax=None, note: str = "", ax=None):
    """Fill each location zone by `values[code]`; write `labels[code]` inside it."""
    set_style()
    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=(7.2, 6.6))
    vals = [v for v in values.values() if v is not None and not np.isnan(v)]
    vmin = min(vals) if vmin is None else vmin
    vmax = max(vals) if vmax is None else vmax
    norm = plt.Normalize(vmin, vmax)

    one_line = {3, 16, 17}  # thin bands / zone shared with the penalty circle: single text line
    for code, rects in ZONE_RECTS.items():
        v = values.get(code, np.nan)
        face = SEQ_CMAP(norm(v)) if not np.isnan(v) else "#efeeea"
        tc = text_color_for(v, vmin, vmax) if not np.isnan(v) else INK_2
        small = code in (10, 12, 13, 7, 8)
        lab = labels.get(code, "")
        for (x0, y0, w, h) in rects:  # zone 6 has two rectangles (both wings): label both
            ax.add_patch(Rectangle((x0, y0), w, h, facecolor=face, edgecolor=SURFACE, linewidth=2))
            if code == 3:  # two short lines in the strip above the penalty circle
                txt, ty = f"Centre of box\n{lab.replace(chr(10), ' ')}", y0 + 1.75
            elif code in one_line:
                txt = f"{SHORT[code].replace(chr(10), ' ')}  ·  {lab.replace(chr(10), ' ')}"
                ty = y0 + h / 2
            else:
                txt, ty = f"{SHORT[code]}\n{lab}", y0 + h / 2
            ax.text(x0 + w / 2, ty, txt, ha="center", va="center",
                    fontsize=6.3 if small else (7.2 if code in one_line else 8), color=tc,
                    linespacing=1.15)
    # penalty spot drawn on top of "Centre of the box"
    cx, cy, r = PENALTY_SPOT
    v = values.get(14, np.nan)
    face = SEQ_CMAP(norm(v)) if not np.isnan(v) else "#efeeea"
    ax.add_patch(Circle((cx, cy), r, facecolor=face, edgecolor=INK_2, linewidth=1, zorder=3))
    ax.text(cx, cy, f"P\n{labels.get(14, '')}", ha="center", va="center", fontsize=6,
            color=text_color_for(v, vmin, vmax) if not np.isnan(v) else INK_2, zorder=4)

    # pitch lines (recessive)
    ax.plot([PEN_X0, PEN_X0, PEN_X1, PEN_X1], [0, PEN_D, PEN_D, 0], color=INK_2, lw=0.8)
    ax.plot([SIX_X0, SIX_X0, SIX_X1, SIX_X1], [0, SIX_D, SIX_D, 0], color=INK_2, lw=0.8)
    ax.plot([30.34, 37.66], [0, 0], color=INK, lw=4, solid_capstyle="butt")  # goal mouth
    ax.plot([0, 68, 68, 0, 0], [0, 0, 52.5, 52.5, 0], color=INK_2, lw=0.8)
    ax.text(34, -1.6, "GOAL", ha="center", va="top", fontsize=8, color=INK_2)
    ax.text(34, 53.2, "halfway line", ha="center", va="top", fontsize=7.5, color=INK_2)

    ax.set_xlim(-1, 69); ax.set_ylim(56.5, -5)  # goal at top
    ax.set_aspect("equal"); ax.axis("off"); ax.grid(False)
    ax.set_title(title, loc="left")
    sm = plt.cm.ScalarMappable(cmap=SEQ_CMAP, norm=norm)
    cb = plt.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label(cbar_label, color=INK_2); cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8, colors=INK_2)
    foot = "Schematic: `location` is a categorical zone, NOT an x/y coordinate. " + note
    ax.text(0, 59.0, foot, fontsize=7.5, color=INK_2, va="top", wrap=True)
    return fig, ax


def location_label(code) -> str:
    return LOCATION.get(int(code), str(code))
