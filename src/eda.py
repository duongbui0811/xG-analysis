"""Step 3 / RQ1: descriptive statistics - empirical shot frequencies and raw conversion rates
by pitch zone and match context, with Wilson CIs, chi-square + Cramer's V, cross-tabs and a
first look at confounding (location mix differs by match state). No model is fitted here
except a plain logistic regression used only to show the location-adjusted state effect."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import chi2_contingency

from .codebook import (ASSIST_METHOD, BODYPART, LOC_NOT_RECORDED, LOC_PENALTY, LOCATION,
                       SITUATION, SITUATION_FREE_KICK)
from .config import PATHS

Z95 = 1.959964

# Ordered by distance / difficulty, used for grouping and for sorting tables.
LOCATION_GROUP = {13: "Six-yard box", 10: "Six-yard box", 12: "Six-yard box",
                  3: "Centre of box", 9: "Side of box", 11: "Side of box",
                  7: "Difficult angle", 8: "Difficult angle",
                  15: "Outside box", 6: "Long range", 16: "Long range", 17: "Long range",
                  18: "Long range", 14: "Penalty spot"}
GROUP_ORDER = ["Six-yard box", "Centre of box", "Side of box", "Difficult angle", "Outside box",
               "Long range"]
STATE_ORDER = ["trailing", "drawing", "leading"]
TIME_ORDER = ["0-15", "16-30", "31-45+", "46-60", "61-75", "76-90+"]
LEAGUE_NAME = {"D1": "Bundesliga", "E0": "Premier League", "F1": "Ligue 1", "I1": "Serie A",
               "SP1": "La Liga"}

# variable -> (label map or None, display order or None)
CONTEXT_VARS = {
    "match_state": (None, STATE_ORDER),
    "play_pattern": (None, ["open_play", "set_piece", "fast_break"]),
    "situation": (SITUATION, None),
    "bodypart": (BODYPART, None),
    "assist_method": (ASSIST_METHOD, None),
    "is_home": ({0: "Away", 1: "Home"}, None),
    "time_bin": (None, TIME_ORDER),
    "league": (LEAGUE_NAME, None),
    "location": (LOCATION, None),
    "location_group": (None, GROUP_ORDER),
}


# ------------------------------------------------------------------ data
def load_eda_data():
    """Model set (no penalties / direct free kicks) for context analysis, and all real shots.
    The zone map uses all shots EXCEPT direct free kicks: their goals carry no zone (location 19),
    so keeping only their misses would bias the 'Outside the box' rate downwards."""
    feats = pd.read_parquet(PATHS["processed"] / "shots_features.parquet")
    shots = pd.read_parquet(PATHS["processed"] / "shots.parquet")
    for d in (feats, shots):
        d["location_group"] = d.location.map(LOCATION_GROUP)
    return feats, shots


# ------------------------------------------------------------------ statistics
def wilson_ci(k, n, z=Z95):
    """Wilson score interval for a binomial proportion (works well near 0 and 1)."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = np.where(n > 0, k / np.maximum(n, 1), np.nan)
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return centre - half, centre + half


def rate_table(df: pd.DataFrame, by: str, label_map=None, order=None) -> pd.DataFrame:
    """shots, share of shots, goals, conversion rate and Wilson 95% CI per level of `by`."""
    t = df.groupby(by, observed=True).is_goal.agg(shots="size", goals="sum").reset_index()
    t["share"] = t.shots / t.shots.sum()
    t["rate"] = t.goals / t.shots
    t["ci_low"], t["ci_high"] = wilson_ci(t.goals, t.shots)
    t["label"] = t[by].map(label_map) if label_map else t[by].astype(str)
    if order is not None:
        t = t.set_index(by).loc[[o for o in order if o in set(t[by])]].reset_index()
    else:
        t = t.sort_values("rate", ascending=False)
    return t.rename(columns={by: "level"}).assign(variable=by)[
        ["variable", "level", "label", "shots", "share", "goals", "rate", "ci_low", "ci_high"]]


def all_rates(df: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([rate_table(df, v, *CONTEXT_VARS[v]) for v in CONTEXT_VARS], ignore_index=True)


def cramers_v(table: np.ndarray, chi2: float) -> float:
    n = table.sum()
    r, c = table.shape
    return float(np.sqrt(chi2 / (n * (min(r, c) - 1))))


def chi2_tests(df: pd.DataFrame, variables=None) -> pd.DataFrame:
    """Chi-square test of independence goal vs each variable, with Cramer's V (effect size).
    With n > 200k almost everything is 'significant', so read V, not p."""
    variables = variables or ["location", "location_group", "bodypart", "assist_method",
                              "situation", "play_pattern", "match_state", "time_bin", "league",
                              "is_home"]
    rows = []
    for v in variables:
        tab = pd.crosstab(df[v], df.is_goal).to_numpy()
        chi2, p, dof, _ = chi2_contingency(tab, correction=False)
        rows.append({"variable": v, "n": int(tab.sum()), "levels": tab.shape[0], "chi2": chi2,
                     "dof": dof, "p_value": p, "cramers_v": cramers_v(tab, chi2)})
    out = pd.DataFrame(rows).sort_values("cramers_v", ascending=False)
    out["strength"] = pd.cut(out.cramers_v, [0, 0.05, 0.1, 0.3, 1],
                             labels=["negligible", "weak", "moderate", "strong"])
    return out.reset_index(drop=True)


def crosstab_rates(df: pd.DataFrame, row: str, col: str, min_n: int = 100):
    """Conversion-rate matrix row x col, its shot-count matrix, and rate with cells n<min_n masked."""
    g = df.groupby([row, col], observed=True).is_goal.agg(["size", "mean"])
    n = g["size"].unstack(col)
    rate = g["mean"].unstack(col)
    return rate, n, rate.where(n >= min_n)


def location_mix_by_state(df: pd.DataFrame) -> pd.DataFrame:
    """Share of each match state's shots taken from each location group (rows sum to 1)."""
    t = pd.crosstab(df.match_state, df.location_group, normalize="index")
    return t.loc[STATE_ORDER, GROUP_ORDER]


def standardized_rates(df: pd.DataFrame, by: str = "match_state", strata: str = "location") -> pd.DataFrame:
    """Direct standardisation: the conversion rate each group WOULD have if it shot from the
    overall location mix. crude - adjusted = the part of the raw gap explained by shot location."""
    overall_mix = df[strata].value_counts(normalize=True)
    rates = df.groupby([by, strata], observed=True).is_goal.mean().unstack(strata)
    rows = []
    for lvl, r in rates.iterrows():
        w = overall_mix[r.dropna().index]
        rows.append({"level": lvl, "shots": int((df[by] == lvl).sum()),
                     "crude_rate": df.loc[df[by] == lvl, "is_goal"].mean(),
                     "location_adjusted_rate": float((r.dropna() * w).sum() / w.sum())})
    out = pd.DataFrame(rows).set_index("level")
    out = out.loc[[o for o in STATE_ORDER if o in out.index]] if by == "match_state" else out
    out["gap_explained_by_location"] = out.crude_rate - out.location_adjusted_rate
    return out.reset_index()


def adjusted_odds_ratios(df: pd.DataFrame, focus: str = "match_state", ref: str = "drawing") -> pd.DataFrame:
    """Logistic regression is_goal ~ focus + location (+ bodypart): odds ratios of `focus` before
    and after adjusting for shot geometry. Descriptive only - the real model comes in RQ2."""
    d = df.copy()
    d["location"] = d.location.astype(str)
    d["bodypart"] = d.bodypart.astype(str)
    term = f"C({focus}, Treatment('{ref}'))"
    rows = []
    for name, rhs in [("crude", term), ("adj_location", f"{term} + C(location)"),
                      ("adj_location_bodypart", f"{term} + C(location) + C(bodypart)"),
                      ("adj_location_bodypart_fastbreak",
                       f"{term} + C(location) + C(bodypart) + C(fast_break)")]:
        fit = smf.logit(f"is_goal ~ {rhs}", data=d).fit(disp=0)
        ci = fit.conf_int()
        for k in fit.params.index:
            if k.startswith(term):
                lvl = k.split("[T.")[1].rstrip("]")
                rows.append({"model": name, "level": lvl, "odds_ratio": np.exp(fit.params[k]),
                             "or_low": np.exp(ci.loc[k, 0]), "or_high": np.exp(ci.loc[k, 1]),
                             "p_value": fit.pvalues[k]})
    return pd.DataFrame(rows)


def special_set_pieces(shots: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
    """Penalties and direct free kicks (kept out of the model) vs the modelled shots."""
    groups = {"Penalty": shots[shots.location == LOC_PENALTY],
              "Direct free kick": shots[shots.situation == SITUATION_FREE_KICK],
              "Modelled shots (open play, corners, other set pieces)": feats,
              "All real shots": shots}
    rows = []
    for name, d in groups.items():
        lo, hi = wilson_ci(d.is_goal.sum(), len(d))
        rows.append({"shot_type": name, "shots": len(d), "share_of_all": len(d) / len(shots),
                     "goals": int(d.is_goal.sum()), "rate": d.is_goal.mean(),
                     "ci_low": float(lo), "ci_high": float(hi)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ run all
def run_eda(save: bool = True) -> dict:
    feats, shots = load_eda_data()
    zone_shots = shots[shots.situation != SITUATION_FREE_KICK]
    assert not (zone_shots.location == LOC_NOT_RECORDED).any()
    res = {
        "zone_all": rate_table(zone_shots, "location", LOCATION),     # incl. penalties, no DFK
        "special": special_set_pieces(shots, feats),
        "rates": all_rates(feats),                                    # npxG set
        "chi2": chi2_tests(feats),
        "mix_by_state": location_mix_by_state(feats),
        "standardized_state": standardized_rates(feats, "match_state", "location"),
        "adjusted_or_state": adjusted_odds_ratios(feats, "match_state", "drawing"),
        "overall": {"shots_all": len(shots), "goals_all": int(shots.is_goal.sum()),
                    "rate_all": shots.is_goal.mean(), "shots_np": len(feats),
                    "goals_np": int(feats.is_goal.sum()), "rate_np": feats.is_goal.mean()},
    }
    for row, col in [("location", "match_state"), ("location", "bodypart"),
                     ("location", "fast_break"), ("location_group", "match_state")]:
        res[f"x_{row}_{col}"] = crosstab_rates(feats, row, col)
    if save:
        t = PATHS["tables"]
        res["rates"].to_csv(t / "rq1_rates.csv", index=False)
        res["zone_all"].to_csv(t / "rq1_zone_rates.csv", index=False)
        res["special"].to_csv(t / "rq1_shot_types.csv", index=False)
        res["chi2"].to_csv(t / "rq1_chi2.csv", index=False)
        res["mix_by_state"].to_csv(t / "rq1_location_mix_by_state.csv")
        res["standardized_state"].to_csv(t / "rq1_state_standardized.csv", index=False)
        res["adjusted_or_state"].to_csv(t / "rq1_state_adjusted_or.csv", index=False)
        for key in ["x_location_match_state", "x_location_bodypart"]:
            rate, n, _ = res[key]
            rate.rename(index=LOCATION).to_csv(t / f"rq1_{key[2:]}_rate.csv")
            n.rename(index=LOCATION).to_csv(t / f"rq1_{key[2:]}_n.csv")
    return res


# ------------------------------------------------------------------ figures
def make_figures(res: dict) -> list:
    """All RQ1 figures -> report/figures/rq1_*.png. Returns the saved paths."""
    import matplotlib.pyplot as plt
    from . import viz
    viz.set_style()
    out = []

    # 1-2. zone pitch maps (all real shots except direct free kicks; penalty spot shown)
    z = res["zone_all"].set_index("level")
    share = (z.share * 100).to_dict()
    fig, _ = viz.zone_pitch_map(
        share, {k: (f"{v:.1f}%" if k == 14 else f"{v:.1f}%\n(n={z.shots[k]:,})")
                for k, v in share.items()},
        "RQ1 · Where shots are taken: share of shots by zone", "% of shots",
        note=f"n = {z.shots.sum():,} shots (incl. {z.shots.get(14, 0):,} penalties = P, "
             "excl. direct free kicks).")
    out.append(viz.save(fig, "rq1_zone_shots.png")); plt.close(fig)
    rate = (z.rate * 100).to_dict()
    fig, _ = viz.zone_pitch_map(
        rate, {k: f"{v:.1f}%" for k, v in rate.items()},
        "RQ1 · Raw conversion rate (goals / shots) by zone", "conversion %", vmin=0, vmax=55,
        note=f"Colour capped at 55%: penalty spot (P) = {rate.get(14, float('nan')):.1f}%.")
    out.append(viz.save(fig, "rq1_zone_conversion.png")); plt.close(fig)

    # 3. context rates with Wilson CI (small multiples, one hue, overall reference line)
    rates, overall = res["rates"], res["overall"]["rate_np"]
    panels = [("match_state", "Match state"), ("play_pattern", "Play pattern"),
              ("situation", "Situation"), ("bodypart", "Body part"),
              ("assist_method", "Assist method"), ("is_home", "Home / away")]
    fig, axes = plt.subplots(2, 3, figsize=(14, 6.8))
    for ax, (var, title) in zip(axes.flat, panels):
        d = rates[rates.variable == var].iloc[::-1]
        y = np.arange(len(d))
        ax.errorbar(d.rate * 100, y, xerr=[(d.rate - d.ci_low) * 100, (d.ci_high - d.rate) * 100],
                    fmt="o", color=viz.CAT[0], ecolor=viz.CAT[0], elinewidth=2, capsize=0, ms=7)
        ax.axvline(overall * 100, color=viz.INK_2, lw=1, ls="--")
        ax.set_yticks(y, [f"{l}  (n={n:,})" for l, n in zip(d.label, d.shots)])
        ax.set_title(title); ax.set_xlabel("conversion % (95% Wilson CI)")
        ax.grid(axis="y", visible=False)
        for xi, yi in zip(d.rate * 100, y):
            ax.text(xi, yi + 0.18, f"{xi:.1f}%", ha="center", va="bottom", fontsize=8, color=viz.INK)
        ax.set_ylim(-0.6, len(d) - 0.25)
        lo, hi = ax.get_xlim(); ax.set_xlim(min(lo, overall * 100 - 1), hi + 1)
    fig.suptitle(f"RQ1 · Raw conversion by match context  (dashed line = overall {overall*100:.2f}%, "
                 f"n = {res['overall']['shots_np']:,} modelled shots)", x=0.01, ha="left",
                 fontsize=12, fontweight="bold", color=viz.INK)
    fig.tight_layout()
    out.append(viz.save(fig, "rq1_context_rates.png")); plt.close(fig)

    # 4-5. heatmaps location x match_state, location x bodypart
    zone_order = [o for o in res["zone_all"].level.tolist() if o != 14]  # sorted by rate
    for key, cols, col_labels, fname, title in [
        ("x_location_match_state", STATE_ORDER, STATE_ORDER, "rq1_location_x_state.png",
         "RQ1 · Conversion % by zone × match state"),
        ("x_location_bodypart", [1, 2, 3], ["right foot", "left foot", "head"],
         "rq1_location_x_bodypart.png", "RQ1 · Conversion % by zone × body part")]:
        rate_m, n_m, masked = res[key]
        order = [o for o in zone_order if o in rate_m.index]
        M = masked.reindex(index=order, columns=cols) * 100
        N = n_m.reindex(index=order, columns=cols)
        fig, ax = plt.subplots(figsize=(7.6, 7.2))
        im = ax.imshow(M.to_numpy(dtype=float), cmap=viz.SEQ_CMAP, vmin=0, vmax=55, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v, n = M.iat[i, j], N.iat[i, j]
                n = 0 if pd.isna(n) else int(n)
                if pd.isna(v):
                    ax.text(j, i, f"n={n}\n(too few)", ha="center", va="center", fontsize=7,
                            color=viz.INK_2)
                else:
                    ax.text(j, i, f"{v:.1f}%\nn={n:,}", ha="center", va="center", fontsize=7.5,
                            color=viz.text_color_for(v, 0, 55))
        ax.set_xticks(range(len(cols)), col_labels)
        ax.set_yticks(range(len(order)), [viz.location_label(o) for o in order])
        ax.grid(False); ax.set_title(title, pad=18)
        for sp in ax.spines.values():
            sp.set_visible(False)
        cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.outline.set_visible(False)
        cb.set_label("conversion %", color=viz.INK_2)
        ax.text(0, 1.01, "Zones sorted by overall conversion. Cells with < 100 shots left blank.",
                transform=ax.transAxes, fontsize=8, color=viz.INK_2)
        fig.tight_layout()
        out.append(viz.save(fig, fname)); plt.close(fig)

    # 6. confounding: location mix by state + crude vs location-adjusted rate
    mix, std = res["mix_by_state"], res["standardized_state"]
    ramp = [viz.BLUE_RAMP[i] for i in (12, 10, 8, 6, 4, 2)]  # ordinal: nearest goal = darkest
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw={"width_ratios": [1.6, 1]})
    left = np.zeros(len(mix))
    for k, (g, c) in enumerate(zip(GROUP_ORDER, ramp)):
        w = mix[g].to_numpy() * 100
        a1.barh(STATE_ORDER, w, left=left, color=c, edgecolor=viz.SURFACE, linewidth=2, label=g)
        for yi, (l, wi) in enumerate(zip(left, w)):
            if wi >= 5:
                a1.text(l + wi / 2, yi, f"{wi:.0f}%", ha="center", va="center", fontsize=8,
                        color="white" if k < 3 else viz.INK)
        left += w
    a1.set_xlim(0, 100); a1.set_xlabel("% of the state's shots"); a1.grid(axis="y", visible=False)
    a1.set_title("Where each match state shoots from")
    a1.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, -0.2), fontsize=8, handlelength=1)
    y = np.arange(len(std))
    a2.plot(std.crude_rate * 100, y, "o", color=viz.CAT[0], ms=8, label="raw (crude) rate")
    a2.plot(std.location_adjusted_rate * 100, y, "D", color=viz.CAT[1], ms=7,
            label="rate if shooting from the overall zone mix")
    for yi, (c, a) in enumerate(zip(std.crude_rate * 100, std.location_adjusted_rate * 100)):
        a2.plot([c, a], [yi, yi], color=viz.MUTED, lw=2, zorder=0)
        a2.text(max(c, a) + 0.3, yi, f"{c:.1f}% → {a:.1f}%", va="center", fontsize=8, color=viz.INK)
    a2.set_yticks(y, std.level); a2.set_xlabel("conversion %"); a2.grid(axis="y", visible=False)
    lo = min(std.crude_rate.min(), std.location_adjusted_rate.min()) * 100
    hi = max(std.crude_rate.max(), std.location_adjusted_rate.max()) * 100
    a2.set_xlim(lo - 1, hi + 3); a2.set_title("Raw vs zone-standardised conversion")
    a2.legend(loc="upper left", bbox_to_anchor=(0, -0.2), ncol=1, fontsize=8)
    fig.suptitle("RQ1 · Is the match-state gap just a shot-location effect?", x=0.01, ha="left",
                 fontsize=12, fontweight="bold", color=viz.INK)
    fig.tight_layout()
    out.append(viz.save(fig, "rq1_confounding_state.png")); plt.close(fig)

    # 7. time bin & league: volume and rate as separate panels (never a dual axis)
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 6.6))
    for row, (var, title) in enumerate([("time_bin", "Match period (minutes)"), ("league", "League")]):
        d = rates[rates.variable == var]
        if var == "league":
            d = d.sort_values("shots", ascending=False)
        x = np.arange(len(d))
        axes[row, 0].bar(x, d.shots, color=viz.CAT[0], width=0.6)
        axes[row, 0].set_xticks(x, d.label); axes[row, 0].set_title(f"{title}: number of shots")
        for xi, n, sh in zip(x, d.shots, d.share):
            axes[row, 0].text(xi, n, f"{n:,}\n({sh*100:.1f}%)", ha="center", va="bottom", fontsize=7.5)
        axes[row, 0].set_ylim(0, d.shots.max() * 1.25); axes[row, 0].grid(axis="x", visible=False)
        axes[row, 1].errorbar(x, d.rate * 100, yerr=[(d.rate - d.ci_low) * 100, (d.ci_high - d.rate) * 100],
                              fmt="o", color=viz.CAT[0], elinewidth=2, ms=7)
        axes[row, 1].axhline(overall * 100, color=viz.INK_2, lw=1, ls="--")
        for xi, r in zip(x, d.rate * 100):
            axes[row, 1].text(xi + 0.12, r, f"{r:.1f}%", va="center", fontsize=8)
        axes[row, 1].set_xticks(x, d.label); axes[row, 1].set_title(f"{title}: conversion % (95% CI)")
        axes[row, 1].grid(axis="x", visible=False)
    fig.tight_layout()
    out.append(viz.save(fig, "rq1_time_league.png")); plt.close(fig)
    return out
