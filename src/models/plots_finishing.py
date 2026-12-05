"""Figures for step 8 (finishing re-rated with out-of-fold xG)."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..viz import CAT, INK, INK_2, MUTED, save, set_style

VERDICT_STYLE = {
    "n.s.": dict(color=MUTED, label="CI contains 0 (not distinguishable from xG)", s=10, alpha=0.55, zorder=2),
    "over": dict(color=CAT[0], label="Scores MORE than xG (95% CI > 0)", s=22, alpha=0.95, zorder=3),
    "under": dict(color=CAT[1], label="Scores LESS than xG (95% CI < 0)", s=22, alpha=0.95, zorder=3),
}


# hand-placed label offsets (points) where neighbours would collide
NUDGE = {"gonzalo higuain": (-6, 6), "zlatan ibrahimovic": (6, -6), "Borussia Dortmund": (-6, 6),
         "Napoli": (6, -7), "Real Madrid": (-6, -4),
         # crowded corner near the origin: labels pulled out with a thin leader line
         "cedric barbosa": (12, 100), "jesus navas": (40, 24), "bostjan cesar": (75, 16),
         "roberto trashorras": (85, 5)}
LEADER = 20   # offsets longer than this (points) get a leader line


def _title(name: str) -> str:
    fix = {"Fc": "FC", "Sc": "SC", "Ac": "AC", "As": "AS", "Psg": "PSG"}
    return " ".join(fix.get(w.capitalize(), w.capitalize()) for w in str(name).split())


def _scatter(ax, t, label_names, name_col):
    for v in ["n.s.", "over", "under"]:
        st = VERDICT_STYLE[v]
        d = t[t.verdict == v]
        ax.scatter(d.xg, d.goals, s=st["s"], color=st["color"], alpha=st["alpha"], zorder=st["zorder"],
                   edgecolor="white", linewidth=0.4, label=f"{st['label']}: {len(d)}")
    m = max(t.xg.max(), t.goals.max()) * 1.05
    ax.plot([0, m], [0, m], color=INK_2, lw=1, ls="--", zorder=1)
    ax.text(m * 0.97, m * 0.93, "goals = xG", ha="right", va="top", fontsize=8.5, color=INK_2, rotation=0)
    ax.set_xlim(0, m)
    ax.set_ylim(0, m)
    for _, r in t[t[name_col].isin(label_names)].iterrows():
        dx = -6 if r.goals > r.xg else 6
        dx, dy = NUDGE.get(r[name_col], (dx, 0))
        far = abs(dx) > LEADER or abs(dy) > LEADER
        ax.annotate(_title(r[name_col]), (r.xg, r.goals), xytext=(dx, dy), textcoords="offset points",
                    ha="right" if dx < 0 else "left", va="center", fontsize=7.8, color=INK,
                    arrowprops=dict(arrowstyle="-", color=INK_2, lw=0.6, shrinkA=1, shrinkB=3) if far else None)
    ax.set_xlabel("Expected goals (out-of-fold xG, non-penalty)")
    ax.set_ylabel("Actual non-penalty goals")


def goals_vs_xg(players: pd.DataFrame, teams: pd.DataFrame, name="rq3_goals_vs_xg.png"):
    set_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.2))
    lab_p = set(players.nlargest(7, "goals").player) | set(players.nlargest(4, "z").player) \
        | set(players.nsmallest(3, "z").player)
    _scatter(axes[0], players, lab_p, "player")
    axes[0].set_title(f"Players with >= 50 shots (n = {len(players)}), 2012-2017 pooled")
    lab_t = set(teams.nlargest(5, "goals").event_team) | set(teams.nlargest(3, "z").event_team) \
        | set(teams.nsmallest(3, "z").event_team)
    _scatter(axes[1], teams, lab_t, "event_team")
    axes[1].set_title(f"Teams (n = {len(teams)}), 2012-2017 pooled")
    for ax in axes:
        ax.legend(loc="upper left", fontsize=8.3, markerscale=1.4)
    fig.tight_layout()
    return save(fig, name)


def top_scorers_plot(tops: pd.DataFrame, name="rq3_top_scorers.png"):
    """Top-20 scorers: goals minus xG with bootstrap 95% CI (dot = point estimate)."""
    set_style()
    t = tops.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9.5, 7.2))
    for i, r in t.iterrows():
        st = VERDICT_STYLE[r.verdict]
        c = INK_2 if r.verdict == "n.s." else st["color"]
        ax.hlines(i, r.ci_lo, r.ci_hi, color=c, lw=2, alpha=0.6 if r.verdict == "n.s." else 0.9)
        ax.scatter(r.g_minus_xg, i, s=48, color=c, zorder=3, edgecolor="white", linewidth=1.2)
    ax.axvline(0, color=INK_2, lw=1, ls="--")
    ax.set_yticks(range(len(t)), [f"{_title(p)}  ({g} G / {x:.1f} xG)" for p, g, x in zip(t.player, t.goals, t.xg)],
                  fontsize=8.6)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Goals minus xG (bootstrap 95% CI)")
    ax.set_title("Top 20 non-penalty scorers 2012-2017: how much is finishing above xG?")
    handles = [plt.Line2D([], [], color=VERDICT_STYLE[v]["color"] if v != "n.s." else INK_2, marker="o", lw=2)
               for v in ["over", "under", "n.s."]]
    ax.legend(handles, ["CI > 0", "CI < 0", "CI contains 0"], loc="lower right")
    fig.tight_layout()
    return save(fig, name)


def funnel_plot(players: pd.DataFrame, name="rq3_finishing_funnel.png"):
    """G - xG per 100 shots vs number of shots. Grey band = 95% range expected from pure chance
    for a player with the median xG per shot: small samples swing widely without any skill."""
    set_style()
    fig, ax = plt.subplots(figsize=(10, 5.6))
    for v in ["n.s.", "over", "under"]:
        st = VERDICT_STYLE[v]
        d = players[players.verdict == v]
        ax.scatter(d.shots, d.g_minus_xg_per100, s=st["s"], color=st["color"], alpha=st["alpha"],
                   zorder=st["zorder"], edgecolor="white", linewidth=0.4, label=f"{st['label']}: {len(d)}")
    p = players.xg_per_shot.median()
    n = np.geomspace(players.shots.min(), players.shots.max(), 200)
    band = 196 * np.sqrt(p * (1 - p) / n)
    ax.fill_between(n, -band, band, color=MUTED, alpha=0.18, lw=0, zorder=0,
                    label=f"95% chance range (xG/shot = {p:.3f})")
    ax.axhline(0, color=INK_2, lw=1, ls="--")
    ax.set_xscale("log")
    ax.set_xticks([50, 100, 200, 500, 1000], ["50", "100", "200", "500", "1000"])
    for _, r in pd.concat([players.nlargest(4, "z"), players.nsmallest(3, "z"),
                           players.nlargest(3, "shots")]).drop_duplicates("player").iterrows():
        ax.annotate(_title(r.player), (r.shots, r.g_minus_xg_per100), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=7.8, color=INK)
    ax.set_xlabel("Shots (log scale)")
    ax.set_ylabel("Goals minus xG per 100 shots")
    ax.set_title("Finishing residual shrinks towards 0 as the sample grows")
    ax.legend(loc="upper right", fontsize=8.3)
    fig.tight_layout()
    return save(fig, name)


def stability_plot(pairs: pd.DataFrame, stab: pd.DataFrame, name="rq3_finishing_stability.png"):
    """Season t vs season t+1 for the same player: shot quality persists, finishing above xG barely."""
    set_style()
    titles = {"xg_per_shot": "xG per shot (shot quality)", "conversion": "Goals per shot (raw conversion)",
              "g_minus_xg_per_shot": "(Goals - xG) per shot (finishing)"}
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.7))
    s = stab.set_index("metric")
    for ax, (m, ttl) in zip(axes, titles.items()):
        x, y = pairs[f"{m}_t"], pairs[f"{m}_t1"]
        ax.scatter(x, y, s=9, color=CAT[0], alpha=0.35, edgecolor="none")
        b, a = np.polyfit(x, y, 1)
        xs = np.linspace(x.min(), x.max(), 50)
        ax.plot(xs, a + b * xs, color=CAT[1], lw=2)
        r = s.loc[m]
        txt = f"r = {r.pearson_r:.2f} [{r.ci_lo:.2f}; {r.ci_hi:.2f}]"
        if m == "g_minus_xg_per_shot":
            txt += f"\nno-skill simulation: r = {r.null_r_mean:.2f}\n[{r.null_r_lo:.2f}; {r.null_r_hi:.2f}]"
        ax.text(0.03, 0.97, txt, transform=ax.transAxes, va="top", fontsize=8.8, color=INK,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=MUTED, lw=0.6))
        ax.set_title(ttl, fontsize=10.5)
        ax.set_xlabel("Season t")
    axes[0].set_ylabel("Season t + 1")
    fig.suptitle(f"Same player, consecutive seasons (>= 20 shots in both; n = {len(pairs)} pairs)",
                 x=0.01, ha="left", fontsize=11, color=INK_2)
    fig.tight_layout()
    return save(fig, name)
