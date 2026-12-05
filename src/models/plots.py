"""Figures for step 5 (model training / CV comparison)."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..viz import CAT, INK, INK_2, MUTED, save, set_style

MODEL_LABEL = {"constant": "Constant rate\n(no information)", "logreg_location": "Logistic:\nlocation only",
               "logreg": "Logistic:\nall features", "xgboost": "XGBoost\n(tuned)"}


def cv_comparison(folds: pd.DataFrame, name="rq2_cv_comparison.png"):
    """Three panels (different scales -> no shared axis): log loss, Brier skill, ROC-AUC.
    Dot = mean over 5 folds, thin bar = min-max over folds."""
    set_style()
    order = list(MODEL_LABEL)
    panels = [("log_loss", "Log loss (lower is better)"), ("bss", "Brier skill score (higher is better)"),
              ("roc_auc", "ROC-AUC (higher is better)")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    ypos = np.arange(len(order))[::-1]
    for ax, (col, title) in zip(axes, panels):
        g = folds.groupby("model")[col]
        mean, lo, hi = g.mean().loc[order], g.min().loc[order], g.max().loc[order]
        colors = [CAT[1] if m == "xgboost" else CAT[0] for m in order]
        ax.hlines(ypos, lo, hi, color=MUTED, lw=2)
        ax.scatter(mean, ypos, s=60, color=colors, zorder=3, edgecolor="white", linewidth=1.5)
        for yv, m in zip(ypos, mean):
            ax.annotate(f"{0.0 if abs(m) < 5e-5 else m:.4f}", (m, yv), xytext=(0, 9), textcoords="offset points",
                        ha="center", fontsize=8.5, color=INK)
        ax.set_title(title, fontsize=10.5)
        ax.grid(axis="y", visible=False)
        pad = (mean.max() - mean.min()) * 0.15 + 1e-4
        ax.set_xlim(mean.min() - pad, mean.max() + pad)
    axes[0].set_yticks(ypos, [MODEL_LABEL[m] for m in order])
    axes[0].set_ylim(-0.6, len(order) - 0.4)
    fig.suptitle("5-fold GroupKFold CV on train seasons 2012-2015 (dot = mean, bar = fold min-max)",
                 x=0.01, ha="left", fontsize=11, color=INK_2)
    fig.tight_layout()
    return save(fig, name)


# step 6: logistic baseline = neutral dashed reference; XGB variants = validated categorical slots 1-3
VARIANT_STYLE = {
    "logreg": dict(color=INK_2, ls="--", marker="s", label="Logistic (baseline)"),
    "xgb_raw": dict(color=CAT[0], ls="-", marker="o", label="XGBoost raw"),
    "xgb_platt": dict(color=CAT[1], ls="-", marker="^", label="XGBoost + Platt"),
    "xgb_isotonic": dict(color=CAT[2], ls="-", marker="D", label="XGBoost + Isotonic"),
}


def reliability_diagram(rel: pd.DataFrame, preds: dict, name="rq2_reliability.png"):
    """Top: observed goal rate vs mean predicted xG per equal-mass bin (full range | zoom on the
    low-xG region that holds most shots). Bottom: distribution of predicted xG (raw XGBoost)."""
    set_style()
    fig = plt.figure(figsize=(12, 7.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[3, 1.1], hspace=0.08, wspace=0.18)
    for col, (lim, title) in enumerate([(0.75, "Full range"), (0.20, "Zoom: xG < 0.20 (91% of test shots)")]):
        ax = fig.add_subplot(gs[0, col])
        hx = fig.add_subplot(gs[1, col], sharex=ax)
        ax.plot([0, lim], [0, lim], color=MUTED, lw=1, zorder=1)
        for m, st in VARIANT_STYLE.items():
            r = rel[rel.model == m]
            r = r[r.mean_pred <= lim * 1.02]
            ax.plot(r.mean_pred, r.obs_rate, color=st["color"], ls=st["ls"], lw=1.6, marker=st["marker"],
                    ms=5.5, mec="white", mew=1, label=st["label"], zorder=3)
            if m == "xgb_raw":
                ax.vlines(r.mean_pred, r.ci_low, r.ci_high, color=st["color"], lw=1, alpha=0.6, zorder=2)
        ax.set_xlim(0, lim); ax.set_ylim(0, lim)
        ax.set_title(title, fontsize=10.5)
        ax.set_ylabel("Observed goal rate (test)" if col == 0 else "")
        ax.tick_params(labelbottom=False)
        if col == 0:
            ax.legend(loc="upper left")
            ax.text(lim * 0.97, lim * 0.05, "below diagonal = over-predicts\nabove = under-predicts",
                    ha="right", va="bottom", fontsize=8, color=INK_2)
        p = np.asarray(preds["xgb_raw"])
        hx.hist(p[p <= lim], bins=60, color=CAT[0], alpha=0.85)
        hx.set_xlabel("Predicted xG (mean of bin)")
        hx.set_ylabel("Shots" if col == 0 else "")
        hx.grid(axis="x", visible=False)
    fig.suptitle("Reliability on the test season 2016/17 - 15 equal-size bins (vertical bars = 95% Wilson CI, raw XGBoost); "
                 "histogram = raw XGBoost xG", x=0.01, ha="left", fontsize=10, color=INK_2)
    return save(fig, name)


def roc_pr_curves(y, preds: dict, name="rq2_roc_pr.png"):
    from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
    set_style()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6))
    for m, st in VARIANT_STYLE.items():
        p = preds[m]
        fpr, tpr, _ = roc_curve(y, p)
        a1.plot(fpr, tpr, color=st["color"], ls=st["ls"], lw=1.6,
                label=f"{st['label']}  AUC {roc_auc_score(y, p):.3f}")
        pr, rc, _ = precision_recall_curve(y, p)
        a2.plot(rc, pr, color=st["color"], ls=st["ls"], lw=1.6,
                label=f"{st['label']}  AP {average_precision_score(y, p):.3f}")
    a1.plot([0, 1], [0, 1], color=MUTED, lw=1)
    a1.set_xlabel("False positive rate"); a1.set_ylabel("True positive rate")
    a1.set_title("ROC curve (test 2016/17)"); a1.legend(loc="lower right")
    a1.text(0.02, 0.97, "Raw and Platt curves coincide: Platt is a monotone\n"
            "re-scaling, so the ranking of shots is unchanged",
            va="top", fontsize=8, color=INK_2)
    a2.axhline(np.mean(y), color=MUTED, lw=1)
    a2.text(0.99, np.mean(y) + 0.025, f"base rate {np.mean(y):.3f}", ha="right", fontsize=8, color=INK_2)
    a2.set_xlabel("Recall"); a2.set_ylabel("Precision")
    a2.set_title("Precision-recall curve (test 2016/17)"); a2.legend(loc="upper right")
    for a in (a1, a2):
        a.set_xlim(0, 1); a.set_ylim(0, 1)
    fig.tight_layout()
    return save(fig, name)


def optuna_history(trials: pd.DataFrame, name="rq2_optuna_history.png"):
    set_style()
    fig, ax = plt.subplots(figsize=(8, 3.8))
    c = trials[trials.state == "COMPLETE"]
    pr = trials[trials.state == "PRUNED"]
    lo, hi = c.value.min(), c.value.quantile(0.9)
    top = hi + (hi - lo) * 0.15
    shown = c[c.value <= top]
    ax.scatter(shown.number, shown.value, s=22, color=CAT[0], zorder=3,
               label="completed trial (mean CV log loss)")
    off = len(c) - len(shown)
    if len(pr) or off:
        xs = list(pr.number) + list(c[c.value > top].number)
        ax.scatter(xs, [top] * len(xs), s=22, marker="x", color=MUTED, zorder=3,
                   label="pruned / off-scale trial (drawn at top edge)")
    best = c.set_index("number").value.reindex(trials.number).cummin().ffill()
    ax.step(best.index, best.values, where="post", color=CAT[1], lw=2, label="best so far")
    ax.set_xlabel("Optuna trial")
    ax.set_ylabel("Mean log loss over 5 folds")
    ax.set_ylim(lo - (hi - lo) * 0.08, top + (hi - lo) * 0.1)
    ax.set_title("XGBoost hyper-parameter search (TPE, seed 42)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    return save(fig, name)
