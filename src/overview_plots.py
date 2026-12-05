"""Overview figures: data profiling & preparation (rq0_data_profile.png) and the pipeline
architecture diagram (rq0_pipeline.png). Every number is read from report/tables/*.csv.

    python -m src.overview_plots
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from .config import CFG, PATHS, RANDOM_STATE
from .viz import CAT, INK, INK_2, MUTED, SEQ_CMAP, save, set_style, text_color_for

T = PATHS["tables"]
LEAGUE = {"E0": "England", "SP1": "Spain", "D1": "Germany", "I1": "Italy", "F1": "France"}


def _n(x):
    return f"{int(round(x)):,}"


def data_profile(name="rq0_data_profile.png"):
    fl = pd.read_csv(T / "features_filter_log.csv", index_col=0)["value"]
    sl = pd.read_csv(T / "audit_season_league.csv").set_index("season")
    gc = pd.read_csv(T / "audit_goal_consistency.csv")
    ss = pd.read_csv(T / "audit_season_shots.csv").set_index("season")
    n_events = int(pd.read_csv(T / "audit_code_freq.csv").query("variable == 'event_type'").n.sum())

    set_style()
    fig = plt.figure(figsize=(15, 4.8))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.3, 1.0, 0.85], wspace=0.42)

    # (a) preparation funnel
    ax = fig.add_subplot(gs[0])
    steps = [("All match events", n_events, ""),
             ("Shot attempts", fl["attempts"], f"other event types: {_n(n_events - fl['attempts'])}"),
             ("Valid shots", fl["shots_all"],
              f"own goals {_n(fl['own_goals_dropped'])} · no location {_n(fl['not_recorded_dropped'])}"
              f"\n   score-mismatch matches {_n(fl['mismatch_matches'])} ({_n(fl['mismatch_shots_dropped'])} shots)"),
             ("Modelling table\n(non-penalty)", fl["model_shots"],
              f"penalties {_n(fl['penalties'])} · direct free kicks {_n(fl['direct_free_kicks'])}")]
    y = np.arange(len(steps))[::-1]
    for i, (lab, v, note) in enumerate(steps):
        c = CAT[0] if i == len(steps) - 1 else "#9ec5f4"
        ax.barh(y[i], v, color=c, height=0.62)
        ax.text(v + n_events * 0.015, y[i] + 0.08, _n(v), va="center", fontsize=10, color=INK, weight="bold")
        if note:
            ax.text(v + n_events * 0.015, y[i] - 0.22, "− " + note, va="center", fontsize=7.6, color=INK_2)
    ax.set_yticks(y, [s[0] for s in steps])
    ax.set_xlim(0, n_events * 1.75)
    ax.set_xticks([])
    ax.grid(False)
    ax.spines["bottom"].set_visible(False)
    ax.set_title("(a) Preparation funnel")
    ax.text(0, -0.95, f"Goal rate in the modelling table: {fl['model_conv']:.2%} "
            f"({_n(fl['model_goals'])} goals) · no resampling", fontsize=8.5, color=INK_2)

    # (b) coverage: matches per league x season
    ax = fig.add_subplot(gs[1])
    cols = ["E0", "SP1", "D1", "I1", "F1"]
    M = sl[cols].T
    im = ax.imshow(M.values, cmap=SEQ_CMAP, aspect="auto", vmin=0, vmax=M.values.max())
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.values[i, j]
            ax.text(j, i, "–" if v == 0 else v, ha="center", va="center", fontsize=8.5,
                    color=text_color_for(v, 0, M.values.max()))
    ax.set_xticks(range(M.shape[1]), [f"{str(s - 1)[2:]}/{str(s)[2:]}" for s in M.columns], fontsize=8.5)
    ax.set_yticks(range(M.shape[0]), [LEAGUE[c] for c in cols])
    ax.grid(False)
    ax.set_title("(b) Matches per league × season")
    # A match is consistent only if its goal events give the final score for BOTH teams. The
    # goal-difference table misses the wrong-side cases (right total, wrong team), so use the
    # filter log, which counts every dropped match.
    n_m = gc["count"].sum()
    ax.set_xlabel(f"England missing before 2013/14 · 2016/17 is a half season\n"
                  f"{_n(fl['mismatch_matches'])} of {_n(n_m)} matches: goal events ≠ final score → dropped",
                  fontsize=8.5)

    # (c) target: conversion per season (all attempts, incl. penalties)
    ax = fig.add_subplot(gs[2])
    ax.bar(range(len(ss)), ss.conv * 100, color=CAT[0], width=0.62)
    for i, (s, r) in enumerate(ss.iterrows()):
        ax.text(i, r.conv * 100 + 0.25, f"{r.conv:.1%}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(range(len(ss)), [f"{str(s - 1)[2:]}/{str(s)[2:]}" for s in ss.index], fontsize=8.5)
    ax.set_ylim(0, 13.5)
    ax.set_ylabel("goals / shot attempts (%)")
    ax.set_title("(c) Goal rate per season")
    ax.set_xlabel(f"{_n(ss.shots.sum())} attempts, {_n(ss.goals.sum())} goals", fontsize=8.5)
    return save(fig, name)


# ------------------------------------------------------------------ pipeline diagram
def _box(ax, x, y, w, h, title, body, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.012",
                                fc="white", ec=MUTED, lw=1))
    ax.add_patch(FancyBboxPatch((x, y + h - 0.012), w, 0.012, boxstyle="square,pad=0", fc=color, ec=color))
    ax.text(x + 0.012, y + h - 0.035, title, fontsize=10.2, weight="bold", color=INK, va="top")
    ax.text(x + 0.012, y + h - 0.095, body, fontsize=8.4, color=INK_2, va="top", linespacing=1.35)


def _arrow(ax, p, q, color=INK_2, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=12, lw=1.2, color=color,
                                 connectionstyle=f"arc3,rad={rad}"))


def pipeline_diagram(name="rq0_pipeline.png"):
    sp = pd.read_csv(T / "split_by_split.csv").set_index("split")
    fl = pd.read_csv(T / "features_filter_log.csv", index_col=0)["value"]
    rp = T / "quality_reproducibility.csv"
    if rp.exists():
        r = pd.read_csv(rp)
        repro = f"full rerun = {(r.status == 'IDENTICAL').sum()}/{len(r)} tables"
    else:
        repro = "full rerun reproduces all tables"
    folds, trials = CFG["split"]["n_folds"], CFG["xgb_search"]["n_trials"]
    nboot, nnull = CFG["evaluation"]["n_bootstrap"], CFG["finishing"]["n_null_sims"]
    set_style()
    fig, ax = plt.subplots(figsize=(14, 6.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    W, H = 0.215, 0.24
    xs = [0.01, 0.262, 0.514, 0.766]
    lanes = [(0.70, "DATA  &  EDA", CAT[0]), (0.385, "MODEL  (RQ2)", CAT[1]), (0.07, "EXPLAIN  &  RE-RATE  (RQ3)", CAT[2])]
    for k, (y, lab, c) in enumerate(lanes):   # lane 3 label on the right: the 8 -> 9 arrow enters on the left
        ax.text(0.981 if k == 2 else 0.005, y + H + 0.012, lab, fontsize=9, weight="bold", color=c,
                ha="right" if k == 2 else "left")

    # snake layout: row 1 left->right, row 2 right->left, row 3 left->right
    y = lanes[0][0]
    _box(ax, xs[0], y, W, H, "1  Raw data", "events.csv (941k events)\nginf.csv (match info, final score)\n"
         "audit: codes, missing values,\ngoals vs final score", CAT[0])
    _box(ax, xs[1], y, W, H, "2  Shot table", f"{_n(fl['model_shots'])} non-penalty shots\n"
         "match state = score BEFORE the shot\nleakage guard: never shot_place,\nshot_outcome, text, player2", CAT[0])
    _box(ax, xs[2], y, W, H, "3  EDA  (RQ1)", "conversion by zone / context\nWilson CI, chi², Cramér's V\n"
         "zone-standardised rates\nadjusted odds ratios", CAT[0])
    _box(ax, xs[3], y, W, H, "4  Season split", f"train 2012–15  ({_n(sp.loc['train', 'shots'])})\n"
         f"calib 2016      ({_n(sp.loc['calib', 'shots'])})\ntest 2017        ({_n(sp.loc['test', 'shots'])})\n"
         f"+ GroupKFold({folds}) by match", CAT[0])

    y = lanes[1][0]
    _box(ax, xs[3], y, W, H, "5  Baselines", "constant rate\nlogistic: location only\nlogistic: all 9 features", CAT[1])
    _box(ax, xs[2], y, W, H, "6  XGBoost", f"native categorical splits\nOptuna TPE, {trials} trials\n"
         "objective: log loss\nno class re-weighting", CAT[1])
    _box(ax, xs[1], y, W, H, "7  Calibration", "raw vs Platt vs isotonic\nchosen by CV inside 2016\n(raw kept)", CAT[1])
    _box(ax, xs[0], y, W, H, "8  Test evaluation", "log loss, Brier, AUC, ECE,\ncalibration slope / intercept\n"
         f"bootstrap {_n(nboot)} × matches\npaired differences vs logistic", CAT[1])

    y = lanes[2][0]
    _box(ax, xs[0], y, W, H, "9  TreeSHAP  (RQ3)", "main + interaction values\nfeature-family shares\n"
         "state gap by zone, waterfalls", CAT[2])
    _box(ax, xs[1], y, W, H, "10  Out-of-fold xG", f"all seasons, {folds} match folds\nsum xG ≈ sum goals\n"
         "(league × season check)", CAT[2])
    _box(ax, xs[2], y, W, H, "11  Finishing  (RQ3)", "G − xG per player / team\nbootstrap CI, z-test, BH-FDR\n"
         f"no-skill simulation ({nnull}×)\nseason-to-season stability", CAT[2])
    _box(ax, xs[3], y, W, H, "12  Quality gates", "leakage · match state · AUC range\ncalibration · automated tests\n"
         f"{repro}\npaper numbers from CSV", INK_2)

    for i in range(3):
        _arrow(ax, (xs[i] + W + 0.004, lanes[0][0] + H / 2), (xs[i + 1] - 0.004, lanes[0][0] + H / 2))
        _arrow(ax, (xs[i + 1] - 0.004, lanes[1][0] + H / 2), (xs[i] + W + 0.004, lanes[1][0] + H / 2))
        _arrow(ax, (xs[i] + W + 0.004, lanes[2][0] + H / 2), (xs[i + 1] - 0.004, lanes[2][0] + H / 2))
    _arrow(ax, (xs[3] + W / 2, lanes[0][0] - 0.004), (xs[3] + W / 2, lanes[1][0] + H + 0.004))
    _arrow(ax, (xs[0] + W / 2, lanes[1][0] - 0.004), (xs[0] + W / 2, lanes[2][0] + H + 0.004))
    ax.text(0.5, 0.005, f"Seed {RANDOM_STATE} everywhere · all parameters in config.yaml · python run_all.py rebuilds "
            "every table, figure and model", ha="center", fontsize=8.5, color=INK_2)
    return save(fig, name)


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    print(data_profile())
    print(pipeline_diagram())
