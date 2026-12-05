"""Probabilistic metrics (step 5) + calibration diagnostics and test-set evaluation (step 6)."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from .config import CFG, PATHS, RANDOM_STATE

EPS = 1e-15
Z95 = 1.959964


# ---------------------------------------------------------------- point metrics
def metrics(y, p, base_rate: float | None = None) -> dict:
    """log loss, Brier, Brier skill score (vs a constant = base_rate, default the mean of y),
    ROC-AUC, PR-AUC, mean predicted vs observed rate."""
    y = np.asarray(y).astype(int)
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    br = y.mean() if base_rate is None else base_rate
    brier = brier_score_loss(y, p)
    brier_ref = brier_score_loss(y, np.full_like(p, br))
    return {"n": len(y), "log_loss": log_loss(y, p), "brier": brier, "bss": 1 - brier / brier_ref,
            "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "mean_pred": p.mean(), "obs_rate": y.mean()}


def summarise_folds(fold_metrics: pd.DataFrame, by: str = "model") -> pd.DataFrame:
    """mean ± std over folds for every metric column."""
    cols = ["log_loss", "brier", "bss", "roc_auc", "pr_auc"]
    g = fold_metrics.groupby(by, sort=False)[cols]
    out = g.mean().add_suffix("_mean").join(g.std().add_suffix("_std"))
    return out[[f"{c}_{s}" for c in cols for s in ("mean", "std")]]


def _equal_mass_bins(p, n_bins):
    """Bin id per shot: sort by p and cut into n_bins groups of (almost) equal size.
    Works with ties (isotonic outputs are step functions), unlike quantile edges."""
    order = np.argsort(p, kind="stable")
    b = np.empty(len(p), dtype=int)
    for k, idx in enumerate(np.array_split(order, n_bins)):
        b[idx] = k
    return b


def ece(y, p, n_bins: int | None = None) -> float:
    """Expected calibration error with equal-mass bins: sum_b (n_b/N) * |mean p_b - mean y_b|."""
    n_bins = n_bins or CFG["calibration"]["n_bins_ece"]
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    b = _equal_mass_bins(p, n_bins)
    n = np.bincount(b, minlength=n_bins)
    gap = np.abs(np.bincount(b, p, n_bins) - np.bincount(b, y, n_bins))  # = n_b * |mean diff|
    return float(gap.sum() / n.sum())


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _newton_logistic(y, X, offset=None, iters=50):
    """Tiny IRLS for logistic regression (used thousands of times in the bootstrap)."""
    beta = np.zeros(X.shape[1])
    off = 0 if offset is None else offset
    for _ in range(iters):
        eta = X @ beta + off
        mu = 1 / (1 + np.exp(-eta))
        w = mu * (1 - mu)
        step = np.linalg.solve(X.T @ (X * w[:, None]) + 1e-10 * np.eye(X.shape[1]), X.T @ (y - mu))
        beta += step
        if np.abs(step).max() < 1e-8:
            break
    return beta


def calibration_slope_intercept(y, p) -> tuple[float, float]:
    """slope: b in logit P(y) = a + b*logit(p)  (1 = perfect; < 1 = predictions too extreme).
    intercept: calibration-in-the-large, a in logit P(y) = a + 1*logit(p) (0 = perfect;
    > 0 = model under-predicts on average)."""
    y = np.asarray(y, dtype=float)
    lp = _logit(np.asarray(p, dtype=float))
    slope = _newton_logistic(y, np.column_stack([np.ones_like(lp), lp]))[1]
    citl = _newton_logistic(y, np.ones((len(lp), 1)), offset=lp)[0]
    return float(slope), float(citl)


def full_metrics(y, p) -> dict:
    m = metrics(y, p)
    slope, citl = calibration_slope_intercept(y, p)
    m.update(ece=ece(y, p), cal_slope=slope, cal_intercept=citl,
             sum_xg=float(np.sum(p)), goals=int(np.sum(y)))
    m["xg_minus_goals_pct"] = (m["sum_xg"] - m["goals"]) / m["goals"]
    return m


# ---------------------------------------------------------------- bootstrap by match
BOOT_METRICS = ["log_loss", "brier", "bss", "roc_auc", "pr_auc", "ece", "cal_slope", "cal_intercept"]


def _boot_metrics(y, p) -> dict:
    m = metrics(y, p)
    slope, citl = calibration_slope_intercept(y, p)
    return {"log_loss": m["log_loss"], "brier": m["brier"], "bss": m["bss"], "roc_auc": m["roc_auc"],
            "pr_auc": m["pr_auc"], "ece": ece(y, p), "cal_slope": slope, "cal_intercept": citl}


def bootstrap_by_match(y, preds: dict, groups, n_boot: int | None = None,
                       seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Resample MATCHES with replacement (shots of one match stay together - they are not
    independent). Returns one row per (replicate, model) with every metric."""
    n_boot = n_boot or CFG["evaluation"]["n_bootstrap"]
    y = np.asarray(y)
    codes, uniq = pd.factorize(np.asarray(groups))
    order = np.argsort(codes, kind="stable")
    starts = np.searchsorted(codes[order], np.arange(len(uniq)))
    ends = np.append(starts[1:], len(order))
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = order[np.concatenate([np.arange(starts[g], ends[g]) for g in pick])]
        for name, p in preds.items():
            rows.append({"rep": r, "model": name, **_boot_metrics(y[idx], np.asarray(p)[idx])})
    return pd.DataFrame(rows)


def ci_table(point: pd.DataFrame, boot: pd.DataFrame) -> pd.DataFrame:
    """Point estimate + 2.5 / 97.5 percentiles of the bootstrap for every model x metric."""
    q = boot.groupby("model")[BOOT_METRICS].quantile([0.025, 0.975]).unstack()
    rows = []
    for model in point.index:
        for met in BOOT_METRICS:
            rows.append({"model": model, "metric": met, "estimate": point.loc[model, met],
                         "ci_low": q.loc[model, (met, 0.025)], "ci_high": q.loc[model, (met, 0.975)]})
    return pd.DataFrame(rows)


def paired_diff_table(boot: pd.DataFrame, point: pd.DataFrame, pairs) -> pd.DataFrame:
    """Difference A - B per metric, CI from the SAME bootstrap replicates (paired)."""
    w = boot.set_index(["rep", "model"])[BOOT_METRICS]
    rows = []
    for a, b in pairs:
        d = w.xs(a, level="model") - w.xs(b, level="model")
        for met in BOOT_METRICS:
            lo, hi = d[met].quantile([0.025, 0.975])
            rows.append({"comparison": f"{a} - {b}", "metric": met,
                         "diff": point.loc[a, met] - point.loc[b, met], "ci_low": lo, "ci_high": hi,
                         "ci_excludes_0": bool(lo > 0 or hi < 0)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- tables
def wilson(k, n):
    k, n = np.asarray(k, float), np.asarray(n, float)
    ph = k / n
    den = 1 + Z95 ** 2 / n
    c = (ph + Z95 ** 2 / (2 * n)) / den
    h = Z95 * np.sqrt(ph * (1 - ph) / n + Z95 ** 2 / (4 * n ** 2)) / den
    return c - h, c + h


def reliability_table(y, p, n_bins: int | None = None) -> pd.DataFrame:
    n_bins = n_bins or CFG["calibration"]["n_bins_reliability"]
    y, p = np.asarray(y), np.asarray(p)
    b = _equal_mass_bins(p, n_bins)
    t = pd.DataFrame({"bin": b, "p": p, "y": y}).groupby("bin").agg(
        n=("y", "size"), mean_pred=("p", "mean"), obs_rate=("y", "mean"), goals=("y", "sum"),
        p_min=("p", "min"), p_max=("p", "max"))
    t["ci_low"], t["ci_high"] = wilson(t.goals, t.n)
    return t


def xg_bin_table(y, preds: dict, edges=None) -> pd.DataFrame:
    """Risk bands of PREDICTED xG: shots, share, mean xG, actual rate (Wilson CI), gap."""
    edges = edges or CFG["evaluation"]["xg_bins"]
    labels = [f"[{a:.2f}, {b:.2f})" if b < 1 else f"[{a:.2f}, 1.00]" for a, b in zip(edges[:-1], edges[1:])]
    y = np.asarray(y)
    rows = []
    for name, p in preds.items():
        band = pd.cut(p, edges, labels=labels, right=False, include_lowest=True)
        band = band.fillna(labels[-1]) if (np.asarray(p) >= 1).any() else band
        g = pd.DataFrame({"band": band, "p": p, "y": y}).groupby("band", observed=False)
        t = g.agg(shots=("y", "size"), mean_xg=("p", "mean"), obs_rate=("y", "mean"),
                  goals=("y", "sum"), sum_xg=("p", "sum"))
        t["share"] = t.shots / t.shots.sum()
        t["gap_xg_minus_obs"] = t.mean_xg - t.obs_rate
        t["ci_low"], t["ci_high"] = wilson(t.goals, t.shots.clip(lower=1))
        t["obs_in_ci_of_xg"] = (t.mean_xg >= t.ci_low) & (t.mean_xg <= t.ci_high)
        rows.append(t.reset_index().assign(model=name))
    cols = ["model", "band", "shots", "share", "mean_xg", "obs_rate", "ci_low", "ci_high",
            "gap_xg_minus_obs", "obs_in_ci_of_xg", "sum_xg", "goals"]
    return pd.concat(rows, ignore_index=True)[cols]


def totals_by(df: pd.DataFrame, pred_cols: dict, by: str) -> pd.DataFrame:
    """Sum of xG vs goals per group (e.g. league) for each model."""
    out = df.groupby(by).agg(shots=("is_goal", "size"), goals=("is_goal", "sum"))
    for name, col in pred_cols.items():
        s = df.groupby(by)[col].sum()
        out[f"xg_{name}"] = s
        out[f"diff_pct_{name}"] = (s - out.goals) / out.goals
    return out


# ---------------------------------------------------------------- step 6 driver
MODEL_ORDER = ["logreg", "xgb_raw", "xgb_platt", "xgb_isotonic"]


def run_step6(save: bool = True, n_boot: int | None = None) -> dict:
    from .models.calibrate import fit_calibrators
    from .models.common import load_model_data, xy
    from .models.xgb_model import load_logreg, load_xgb

    cal = fit_calibrators(save=save)
    df = load_model_data()
    test = df[df.split == "test"].reset_index(drop=True)
    X, y = xy(test)
    p_raw = load_xgb().predict_proba(X)[:, 1]
    preds = {"logreg": load_logreg().predict_proba(X)[:, 1], "xgb_raw": p_raw,
             "xgb_platt": cal["fitted"]["platt"].predict(p_raw),
             "xgb_isotonic": cal["fitted"]["isotonic"].predict(p_raw)}

    point = pd.DataFrame({k: full_metrics(y, p) for k, p in preds.items()}).T.loc[MODEL_ORDER]
    boot = bootstrap_by_match(y, preds, test.id_odsp, n_boot=n_boot)
    ci = ci_table(point, boot)
    pairs = [("xgb_raw", "logreg"), (f"xgb_{cal['chosen']}" if cal["chosen"] != "raw" else "xgb_raw", "logreg"),
             ("xgb_platt", "xgb_raw"), ("xgb_isotonic", "xgb_raw"), ("xgb_isotonic", "xgb_platt")]
    pairs = list(dict.fromkeys(pairs))
    diffs = paired_diff_table(boot, point, pairs)
    rel = pd.concat([reliability_table(y, p).reset_index().assign(model=k) for k, p in preds.items()],
                    ignore_index=True)
    bins = xg_bin_table(y, preds)
    for k, p in preds.items():
        test[f"xg_{k}"] = p
    cols = {k: f"xg_{k}" for k in preds}
    by_league = totals_by(test, cols, "league")
    league_metrics = pd.DataFrame(
        [{"league": lg, "model": k, **{m: v for m, v in full_metrics(g.is_goal, g[c]).items()
                                       if m in ("n", "log_loss", "roc_auc", "ece", "cal_intercept", "xg_minus_goals_pct")}}
         for lg, g in test.groupby("league") for k, c in cols.items()])

    res ={"calib": cal, "test": test, "preds": preds, "y": y, "point": point, "boot": boot, "ci": ci,
           "diffs": diffs, "reliability": rel, "xg_bins": bins, "by_league": by_league,
           "league_metrics": league_metrics}
    if save:
        T = PATHS["tables"]
        point.to_csv(T / "rq2_test_metrics.csv")
        ci.to_csv(T / "rq2_test_metrics_ci.csv", index=False)
        diffs.to_csv(T / "rq2_test_paired_diffs.csv", index=False)
        rel.to_csv(T / "rq2_reliability_bins.csv", index=False)
        bins.to_csv(T / "rq2_xg_bins.csv", index=False)
        by_league.to_csv(T / "rq2_test_totals_by_league.csv")
        league_metrics.to_csv(T / "rq2_test_metrics_by_league.csv", index=False)
        cal["cv_summary"].to_csv(T / "rq2_calibrator_choice.csv")
        test[["id_event", "id_odsp", "season", "league", "player", "event_team", "is_goal"]
             + list(cols.values())].to_parquet(PATHS["processed"] / "xg_test.parquet", index=False)
    return res


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", None)
    r = run_step6()
    print(r["calib"]["cv_summary"].round(5), "\nchosen:", r["calib"]["chosen"])
    print(r["point"].astype(float).round(4))
    print(r["diffs"].round(5))
    print(r["xg_bins"].round(4))
    print(r["by_league"].round(4))
