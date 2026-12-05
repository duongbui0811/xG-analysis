"""Figures for step 7 (TreeSHAP). SHAP values are in log-odds; red = raises xG, blue = lowers."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from ..codebook import ASSIST_METHOD, BODYPART, LOCATION, SITUATION
from ..config import RANDOM_STATE
from ..features import feature_columns
from ..viz import CAT, INK, INK_2, MUTED, SEQ_CMAP, SURFACE, save, set_style

POS, NEG, MID = "#e34948", "#2a78d6", "#f0efec"
DIV_CMAP = LinearSegmentedColormap.from_list("div_blue_red", [NEG, MID, POS])
GROUP_COLOR = {"Shot geometry": CAT[0], "Build-up / situation": CAT[1], "Match pressure / context": CAT[2]}
STATE_COLOR = {"trailing": CAT[0], "drawing": CAT[1], "leading": CAT[2]}
SHORT_LOC = {3: "Centre of box", 6: "Diff. angle & long range", 7: "Diff. angle left", 8: "Diff. angle right",
             9: "Left side of box", 10: "Left six-yard", 11: "Right side of box", 12: "Right six-yard",
             13: "Very close range", 15: "Outside the box", 16: "Long range", 17: "> 35 yards", 18: "> 40 yards"}
FEATURE_LABEL = {"location": "location (zone)", "bodypart": "bodypart", "situation": "situation",
                 "assist_method": "assist_method", "fast_break": "fast_break", "match_state": "match_state",
                 "time": "time (minute)", "is_home": "is_home", "league": "league"}


def _loc_order(test, phi):
    j = feature_columns().index("location")
    m = pd.Series(phi[:, j]).groupby(test.location.astype(int).values).mean()
    return list(m.sort_values(ascending=False).index)


def importance_plot(imp: pd.DataFrame, grp: pd.DataFrame, name="rq3_shap_importance.png"):
    set_style()
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    t = imp.iloc[::-1]
    ax.barh([FEATURE_LABEL[f] for f in t.feature], t.mean_abs_shap, color=[GROUP_COLOR[g] for g in t.group],
            height=0.62)
    for yv, (v, s) in enumerate(zip(t.mean_abs_shap, t.share)):
        ax.text(v, yv, f"  {v:.3f}  ({s:.0%})", va="center", fontsize=8.5, color=INK)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in GROUP_COLOR.values()]
    labels = [f"{g}: {grp.set_index('group').share[g]:.0%}" for g in GROUP_COLOR]
    ax.legend(handles, labels, loc="lower right", title="Share of total mean |SHAP|", title_fontsize=8.5)
    ax.set_xlabel("Mean |SHAP value| (log-odds), test season 2016/17")
    ax.set_xlim(0, t.mean_abs_shap.max() * 1.3)
    ax.grid(axis="y", visible=False)
    ax.set_title("Global feature importance of the xG model (TreeSHAP)")
    fig.tight_layout()
    return save(fig, name)


def shap_beeswarm(X: pd.DataFrame, phi, name="rq3_shap_beeswarm.png", n=6000):
    """One row per feature: each dot = one shot's SHAP value. Colour shows the feature value only
    where it is ordered (time, binary flags); categorical features are grey (see dependence plots)."""
    set_style()
    feats = feature_columns()
    order = np.argsort(np.abs(phi).mean(0))
    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.choice(len(X), size=min(n, len(X)), replace=False)
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for row, j in enumerate(order):
        f = feats[j]
        v = phi[idx, j]
        yj = row + rng.uniform(-0.32, 0.32, len(idx))
        if f == "time":
            c = SEQ_CMAP(X[f].to_numpy()[idx] / 100)
        elif f in ("fast_break", "is_home"):
            c = np.where(X[f].to_numpy()[idx] == 1, CAT[1], MUTED)
        else:
            c = MUTED
        ax.scatter(v, yj, s=4, c=c, alpha=0.55, linewidths=0, rasterized=True)
    ax.axvline(0, color=INK_2, lw=0.8)
    ax.set_yticks(range(len(order)), [FEATURE_LABEL[feats[j]] for j in order])
    ax.set_xlabel("SHAP value (log-odds): right = raises xG, left = lowers xG")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"SHAP value of every shot, by feature ({len(idx):,} random test shots)")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.text(0.01, 0.01, "Colour: time - light = early, dark = late  |  fast_break / is_home - orange = 1, grey = 0  |  "
             "categorical features in grey: their levels have no order (see dependence plots)",
             ha="left", va="bottom", fontsize=7.8, color=INK_2)
    return save(fig, name)


def _strip_by_colour(ax, xpos, values, colours, offsets, rng, s=5):
    for (key, col), off in zip(colours.items(), offsets):
        v = values.get(key)
        if v is None or len(v) == 0:
            continue
        ax.scatter(xpos + off + rng.uniform(-0.09, 0.09, len(v)), v, s=s, color=col, alpha=0.35,
                   linewidths=0, rasterized=True)
        ax.plot([xpos + off - 0.12, xpos + off + 0.12], [np.mean(v)] * 2, color=INK, lw=1.6, zorder=4)


def dependence_location(test, phi, name="rq3_dependence_location_state.png", n=12000):
    set_style()
    j = feature_columns().index("location")
    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.choice(len(test), size=min(n, len(test)), replace=False)
    loc = test.location.astype(int).to_numpy()[idx]
    st = test.match_state.astype(str).to_numpy()[idx]
    v = phi[idx, j]
    order = _loc_order(test, phi)
    fig, ax = plt.subplots(figsize=(12, 4.8))
    for x, z in enumerate(order):
        vals = {s: v[(loc == z) & (st == s)] for s in STATE_COLOR}
        _strip_by_colour(ax, x, vals, STATE_COLOR, (-0.27, 0, 0.27), rng)
    ax.axhline(0, color=INK_2, lw=0.8)
    ax.set_xticks(range(len(order)), [SHORT_LOC[z] for z in order], rotation=30, ha="right")
    ax.set_ylabel("SHAP of location (log-odds)")
    ax.grid(axis="x", visible=False)
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=s) for s, c in STATE_COLOR.items()]
    handles.append(plt.Line2D([], [], color=INK, lw=1.6, label="mean"))
    ax.legend(handles=handles, title="match_state", loc="upper right", ncol=4)
    ax.set_title("Dependence: SHAP of location, coloured by match_state (test, 12,000 shots)")
    fig.tight_layout()
    return save(fig, name)


ZONE3 = {13: "Six-yard box", 10: "Six-yard box", 12: "Six-yard box", 3: "Other inside box", 9: "Other inside box",
         11: "Other inside box", 7: "Other inside box", 8: "Other inside box", 15: "Outside box / long range",
         6: "Outside box / long range", 16: "Outside box / long range", 17: "Outside box / long range",
         18: "Outside box / long range"}
ZONE3_COLOR = {"Six-yard box": CAT[0], "Other inside box": CAT[1], "Outside box / long range": CAT[2]}


def dependence_bodypart(test, phi, name="rq3_dependence_bodypart_location.png"):
    set_style()
    j = feature_columns().index("bodypart")
    rng = np.random.default_rng(RANDOM_STATE)
    bp = test.bodypart.astype(int).to_numpy()
    zg = test.location.astype(int).map(ZONE3).to_numpy()
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for x, b in enumerate([1, 2, 3]):
        vals = {z: phi[(bp == b) & (zg == z), j] for z in ZONE3_COLOR}
        vals = {k: (rng.choice(v, 2500, replace=False) if len(v) > 2500 else v) for k, v in vals.items()}
        _strip_by_colour(ax, x, vals, ZONE3_COLOR, (-0.27, 0, 0.27), rng)
    ax.axhline(0, color=INK_2, lw=0.8)
    ax.set_xticks(range(3), [BODYPART[b] for b in (1, 2, 3)])
    ax.set_ylabel("SHAP of bodypart (log-odds)")
    ax.grid(axis="x", visible=False)
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=z) for z, c in ZONE3_COLOR.items()]
    handles.append(plt.Line2D([], [], color=INK, lw=1.6, label="mean"))
    ax.legend(handles=handles, title="zone", loc="lower left")
    ax.set_title("Dependence: SHAP of bodypart, coloured by zone (test)")
    fig.tight_layout()
    return save(fig, name)


def interaction_matrix_plot(im: pd.DataFrame, name="rq3_shap_interaction_matrix.png"):
    set_style()
    m = im.to_numpy().copy()
    n = len(m)
    off = m.copy()
    np.fill_diagonal(off, np.nan)
    fig, ax = plt.subplots(figsize=(7.6, 6.4))
    vmax = np.nanmax(off)
    img = ax.imshow(off, cmap=SEQ_CMAP, vmin=0, vmax=vmax)
    for i in range(n):
        for k in range(n):
            if i == k:
                ax.add_patch(plt.Rectangle((k - .5, i - .5), 1, 1, color="#efeeea"))
                ax.text(k, i, "main\n" + f"{m[i, k]:.2f}", ha="center", va="center", fontsize=6.5, color=INK_2)
            else:
                ax.text(k, i, f"{m[i, k]:.3f}", ha="center", va="center", fontsize=7,
                        color="white" if m[i, k] > 0.55 * vmax else INK)
    labels = [FEATURE_LABEL[f].split(" (")[0] for f in im.index]
    ax.set_xticks(range(n), labels, rotation=40, ha="right")
    ax.set_yticks(range(n), labels)
    ax.grid(False)
    cb = plt.colorbar(img, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("mean |interaction SHAP| (log-odds, pair total)", color=INK_2)
    cb.outline.set_visible(False)
    ax.set_title("Pairwise SHAP interaction strength (test)")
    fig.tight_layout()
    return save(fig, name)


def interaction_heatmaps(pairs: dict, order=None, name="rq3_interaction_heatmaps.png"):
    """location x {match_state, bodypart, fast_break}: mean interaction SHAP (log-odds).
    Red = this combination raises xG MORE than the two main effects add up to; blue = less.
    Cells with < 30 shots are blank."""
    set_style()
    specs = [("location_x_match_state", "x match_state", ["trailing", "drawing", "leading"], None),
             ("location_x_bodypart", "x bodypart", ["1", "2", "3"], BODYPART),
             ("location_x_fast_break", "x fast_break", ["0", "1"], {0: "no", 1: "fast break"})]
    mats = []
    for key, _, cols, _ in specs:
        m = pairs[key][0].copy()
        m.columns = m.columns.astype(str)
        mats.append(m.reindex(columns=cols))
    order = list(order) if order is not None else list(mats[0].index)
    vabs = max(np.nanmax(np.abs(m.to_numpy())) for m in mats)
    norm = TwoSlopeNorm(vcenter=0, vmin=-vabs, vmax=vabs)
    fig, axes = plt.subplots(1, 3, figsize=(13, 6.2), gridspec_kw={"width_ratios": [3, 3, 2]})
    for ax, (key, title, cols, lab), m in zip(axes, specs, mats):
        m = m.reindex(order)
        a = m.to_numpy(dtype=float)
        img = ax.imshow(np.ma.masked_invalid(a), cmap=DIV_CMAP, norm=norm, aspect="auto")
        for i in range(a.shape[0]):
            for k in range(a.shape[1]):
                txt = "n<30" if np.isnan(a[i, k]) else f"{a[i, k]:+.2f}"
                ax.text(k, i, txt, ha="center", va="center", fontsize=7.5,
                        color=INK_2 if np.isnan(a[i, k]) else ("white" if abs(a[i, k]) > 0.6 * vabs else INK))
        ax.set_xticks(range(len(cols)), [lab[int(c)] if lab else c for c in cols])
        ax.set_yticks(range(len(order)), [SHORT_LOC[int(z)] for z in order] if ax is axes[0] else [])
        ax.set_title("location " + title, fontsize=10.5)
        ax.grid(False)
        ax.set_facecolor("#efeeea")
    cb = fig.colorbar(img, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label("mean interaction SHAP (log-odds)\nred = combination raises xG beyond main effects", color=INK_2)
    cb.outline.set_visible(False)
    fig.suptitle("Where do the interactions sit? (test season; zones ordered by their main effect)",
                 x=0.01, ha="left", fontsize=11, color=INK)
    return save(fig, name)


def state_gap_plot(gap: pd.DataFrame, name="rq3_state_gap_by_zone.png"):
    """xG of the same shots if the match-state terms were 'trailing' / 'drawing' / 'leading'."""
    set_style()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 3.9), gridspec_kw={"width_ratios": [3, 2]})
    y = np.arange(len(gap))[::-1]
    for s, c in STATE_COLOR.items():
        a1.scatter(gap[f"xg_if_{s}"], y, s=55, color=c, label=s, zorder=3, edgecolor="white", linewidth=1.2)
    a1.hlines(y, gap.xg_if_trailing, gap.xg_if_leading, color=MUTED, lw=2, zorder=1)
    a1.set_yticks(y, gap.index)
    a1.set_xscale("log")
    a1.set_xticks([0.02, 0.05, 0.1, 0.2, 0.4], ["0.02", "0.05", "0.10", "0.20", "0.40"])
    a1.set_xlabel("Mean xG of the zone's shots (log scale)")
    a1.legend(title="if match_state =", loc="lower right")
    a1.set_title("Same shots, different score state")
    a1.grid(axis="y", visible=False)
    a2.barh(y, gap.relative_gap * 100, color=CAT[2], height=0.55)
    for yv, (r, d) in zip(y, zip(gap.relative_gap, gap.xg_gap_lead_vs_trail)):
        a2.text(r * 100, yv, f"  +{r:.0%}  (+{d * 100:.1f} pts)", va="center", fontsize=8.5, color=INK)
    a2.set_yticks(y, [])
    a2.set_xlim(0, gap.relative_gap.max() * 100 * 1.6)
    a2.set_xlabel("Leading vs trailing: relative xG gain (%)")
    a2.set_title("Size of the gap")
    a2.grid(axis="y", visible=False)
    fig.tight_layout()
    return save(fig, name)


def _value_label(test, i, f):
    v = test[f].iloc[i]
    if f == "location":
        return SHORT_LOC.get(int(v), v)
    if f == "bodypart":
        return BODYPART[int(v)]
    if f == "situation":
        return SITUATION[int(v)]
    if f == "assist_method":
        return ASSIST_METHOD[int(v)]
    if f in ("fast_break", "is_home"):
        return "yes" if int(v) == 1 else "no"
    if f == "time":
        return f"{int(v)}'"
    return str(v)


def waterfalls(test, phi, base, examples: dict, name="rq3_waterfalls.png"):
    """Log-odds waterfall: start at the base value (average shot), add each feature's SHAP."""
    set_style()
    feats = feature_columns()
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.4))
    for ax, (title, i) in zip(axes.ravel(), examples.items()):
        contrib = phi[i]
        order = np.argsort(-np.abs(contrib))
        pos = base
        for row, j in enumerate(order):
            c = contrib[j]
            ax.barh(row, c, left=pos, color=POS if c > 0 else NEG, height=0.62)
            ax.text(max(pos, pos + c) + 0.03, row, f"{c:+.2f}", va="center", fontsize=8, color=INK)
            pos += c
        ax.set_yticks(range(len(order)), [f"{feats[j]} = {_value_label(test, i, feats[j])}" for j in order],
                      fontsize=8.5)
        ax.invert_yaxis()
        ax.axvline(base, color=INK_2, lw=0.9, ls="--")
        ax.axvline(pos, color=INK, lw=1.2)
        xg0, xg = 1 / (1 + np.exp(-base)), 1 / (1 + np.exp(-pos))
        goal = "GOAL" if int(test.is_goal.iloc[i]) == 1 else "no goal"
        ax.set_title(f"{title}\nxG = {xg:.3f}   (average shot {xg0:.3f})  -  actual: {goal}", fontsize=9.8)
        ax.set_xlabel("log-odds")
        ax.grid(axis="y", visible=False)
        lo = min(base, base + np.minimum.accumulate(np.cumsum(contrib[order])).min())
        hi = max(base, base + np.maximum.accumulate(np.cumsum(contrib[order])).max())
        ax.set_xlim(lo - 0.5, hi + 0.6)
    fig.suptitle("Waterfall: how each feature moves a real test shot away from the average shot "
                 "(red = raises xG, blue = lowers)", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    return save(fig, name)
