"""Step 8 / RQ3 part 2: re-rate player and team finishing with xG.

xG used here = OUT-OF-FOLD predictions over ALL six seasons: GroupKFold(5) by match over the
whole model table, the final XGBoost hyper-parameters (models/xgb_params.json) refitted on 4/5
of the matches, predicting the held-out 1/5. Every shot therefore gets an xG from a model that
never saw its match. The chosen calibrator (step 6) is applied on top (it is `raw` -> identity).

The model table excludes penalties and direct free kicks (step 2.3), so all numbers are
NON-PENALTY, NON-DIRECT-FREE-KICK goals vs xG.

Main quantity: goals - xG (G - xG). For each player / team:
  * shot-level bootstrap (n = 2000) 95% CI of G - xG; "over" / "under" only if the CI excludes 0;
  * a normal-approximation z-test of H0 "finishes exactly at xG" (Var = sum p(1-p)) with
    Benjamini-Hochberg FDR across entities;
  * a NULL SIMULATION (goals drawn as Bernoulli(xG) for every shot) -> how many entities the
    same CI rule would flag if nobody had any finishing skill (false-positive baseline).
Plus: rank comparison (Spearman), year-to-year stability, and a sensitivity analysis with xG
re-centred inside every league x season (removes the league-season level bias seen in step 6).
"""
import json

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

from .config import CFG, PATHS, RANDOM_STATE
from .models.calibrate import chosen_calibrator, load_calibrator
from .models.common import load_model_data, xy
from .models.xgb_model import PARAMS_FILE, make_xgb

FCFG = CFG["finishing"]
OOF_FILE = PATHS["processed"] / "xg_oof_all.parquet"
Z95 = stats.norm.ppf(0.975)


# --------------------------------------------------------------------------- 1. OOF xG
def _recentre(p, goals) -> np.ndarray:
    """Shift log-odds by one constant so that sum(p) == goals (keeps probabilities valid)."""
    lo = np.log(p / (1 - p))
    c = brentq(lambda c: (1 / (1 + np.exp(-(lo + c)))).sum() - goals, -3, 3)
    return 1 / (1 + np.exp(-(lo + c)))


def compute_oof(save: bool = True) -> pd.DataFrame:
    df = load_model_data()
    X, y = xy(df)
    params = json.loads(PARAMS_FILE.read_text())
    gkf = GroupKFold(n_splits=CFG["split"]["n_folds"], shuffle=True, random_state=RANDOM_STATE)
    oof = np.full(len(y), np.nan)
    fold = np.full(len(y), -1)
    for k, (tr, va) in enumerate(gkf.split(X, y, groups=df.id_odsp)):
        m = make_xgb(params).fit(X.iloc[tr], y[tr])
        oof[va] = m.predict_proba(X.iloc[va])[:, 1]
        fold[va] = k
    assert not np.isnan(oof).any()
    oof = load_calibrator(chosen_calibrator()).predict(oof)
    out = df[["id_event", "id_odsp", "season", "league", "split", "player", "event_team", "is_goal"]].copy()
    out["league"] = out.league.astype(str)
    out["oof_fold"] = fold
    out["xg"] = oof
    out["xg_adj"] = np.nan
    for _, idx in out.groupby(["league", "season"]).groups.items():
        out.loc[idx, "xg_adj"] = _recentre(out.loc[idx, "xg"].to_numpy(), out.loc[idx, "is_goal"].sum())
    if save:
        out.to_parquet(OOF_FILE, index=False)
    return out


def load_oof() -> pd.DataFrame:
    return pd.read_parquet(OOF_FILE)


def oof_quality(oof: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Overall OOF metrics (by split, to compare with step 5-6) + totals by league x season."""
    rows = []
    for name, g in [("all", oof)] + list(oof.groupby("split")):
        rows.append({"subset": name, "shots": len(g), "goals": int(g.is_goal.sum()), "xg": g.xg.sum(),
                     "xg_minus_goals_pct": g.xg.sum() / g.is_goal.sum() - 1,
                     "log_loss": log_loss(g.is_goal, g.xg), "roc_auc": roc_auc_score(g.is_goal, g.xg)})
    q = pd.DataFrame(rows)
    ls = oof.groupby(["league", "season"]).agg(shots=("is_goal", "size"), goals=("is_goal", "sum"),
                                                xg=("xg", "sum")).reset_index()
    ls["xg_minus_goals_pct"] = ls.xg / ls.goals - 1
    return q, ls


# --------------------------------------------------------------------------- 2. entity tables
def _boot_ci(d: np.ndarray, rng, n_boot: int) -> tuple[float, float]:
    """Shot-level bootstrap of sum(d) where d = goal - xG for each shot."""
    s = np.empty(n_boot)
    step = max(1, 2_000_000 // len(d))          # bound memory: chunks of <= 2M draws
    for a in range(0, n_boot, step):
        b = min(n_boot, a + step)
        s[a:b] = d[rng.integers(0, len(d), (b - a, len(d)))].sum(1)
    return tuple(np.quantile(s, [0.025, 0.975]))


def _bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg q-values."""
    n = len(p)
    o = np.argsort(p)
    q = p[o] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[o] = np.minimum(q, 1)
    return out


def entity_table(oof: pd.DataFrame, key: str, min_shots: int, xg_col: str = "xg",
                 n_boot: int | None = None, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """One row per player / team with >= min_shots shots (all seasons pooled)."""
    n_boot = n_boot or FCFG["n_bootstrap"]
    df = oof.dropna(subset=[key])
    df = df.assign(d=df.is_goal - df[xg_col], v=df[xg_col] * (1 - df[xg_col]))
    g = df.groupby(key)
    t = g.agg(shots=("is_goal", "size"), goals=("is_goal", "sum"), xg=(xg_col, "sum"), var=("v", "sum"),
              seasons=("season", "nunique"))
    if key == "player":
        t["team"] = g.event_team.agg(lambda s: s.value_counts().index[0])     # main team
        t["n_teams"] = g.event_team.nunique()
    t["league"] = g.league.agg(lambda s: s.value_counts().index[0])
    t = t[t.shots >= min_shots].copy()
    t["g_minus_xg"] = t.goals - t.xg
    t["g_over_xg"] = t.goals / t.xg
    t["g_minus_xg_per100"] = 100 * t.g_minus_xg / t.shots
    t["conversion"] = t.goals / t.shots
    t["xg_per_shot"] = t.xg / t.shots
    rng = np.random.default_rng(seed)
    lo, hi = [], []
    groups = df.groupby(key).d.apply(np.asarray)
    for k in t.index:                                   # sorted index -> reproducible draws
        a, b = _boot_ci(groups[k], rng, n_boot)
        lo.append(a)
        hi.append(b)
    t["ci_lo"], t["ci_hi"] = lo, hi
    t["verdict"] = np.select([t.ci_lo > 0, t.ci_hi < 0], ["over", "under"], "n.s.")
    t["z"] = t.g_minus_xg / np.sqrt(t["var"])
    t["p_value"] = 2 * stats.norm.sf(t.z.abs())
    t["verdict_z"] = np.select([t.z > Z95, t.z < -Z95], ["over", "under"], "n.s.")
    t["q_value_bh"] = _bh(t.p_value.to_numpy())
    t["fdr_sig"] = t.q_value_bh < FCFG["fdr_alpha"]
    t["rank_goals"] = t.goals.rank(ascending=False, method="min").astype(int)
    t["rank_xg"] = t.xg.rank(ascending=False, method="min").astype(int)
    t["rank_g_minus_xg"] = t.g_minus_xg.rank(ascending=False, method="min").astype(int)
    t["rank_change"] = t.rank_goals - t.rank_g_minus_xg    # > 0 = moves UP once xG is used
    return t.drop(columns="var").sort_values("g_minus_xg", ascending=False).reset_index()


def null_flags(oof: pd.DataFrame, key: str, min_shots: int, n_sims: int | None = None,
               seed: int = RANDOM_STATE) -> pd.DataFrame:
    """If every shot were scored with probability exactly xG (no finishing skill), how many
    entities would the step's rule call over / under? Uses the normal form of the shot-level
    bootstrap CI (sum d +- 1.96 * sqrt(n * var(d))), checked against the real bootstrap below."""
    n_sims = n_sims or FCFG["n_null_sims"]
    df = oof.dropna(subset=[key])
    keep = df.groupby(key)[key].transform("size") >= min_shots
    df = df[keep]
    codes, _ = pd.factorize(df[key])
    p = df.xg.to_numpy()
    n = np.bincount(codes)
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_sims):
        yv = (rng.random(len(p)) < p).astype(float)
        d = yv - p
        s1, s2 = np.bincount(codes, d), np.bincount(codes, d * d)
        half = Z95 * np.sqrt(np.maximum(s2 - s1 ** 2 / n, 0))
        z = s1 / np.sqrt(np.bincount(codes, p * (1 - p)))
        q = _bh(2 * stats.norm.sf(np.abs(z)))
        rows.append({"sim": s, "over": int((s1 > half).sum()), "under": int((s1 < -half).sum()),
                     "over_z": int((z > Z95).sum()), "under_z": int((z < -Z95).sum()),
                     "fdr_sig": int((q < FCFG["fdr_alpha"]).sum())})
    return pd.DataFrame(rows)


def normal_ci_flags(oof: pd.DataFrame, t: pd.DataFrame, key: str) -> pd.Series:
    """Real-data verdict with the normal-form CI (to check it matches the bootstrap verdict)."""
    df = oof[oof[key].isin(t[key])]
    d = df.is_goal - df.xg
    g = d.groupby(df[key])
    half = Z95 * np.sqrt(g.size() * g.var(ddof=0))
    s = g.sum()
    v = pd.Series(np.select([s > half, s < -half], ["over", "under"], "n.s."), index=s.index)
    return v.reindex(t[key]).to_numpy()


def verdict_summary(t: pd.DataFrame, null: pd.DataFrame, entity: str) -> pd.DataFrame:
    rows = []
    for col, real in [("over", (t.verdict == "over").sum()), ("under", (t.verdict == "under").sum()),
                      ("over_z", (t.verdict_z == "over").sum()), ("under_z", (t.verdict_z == "under").sum()),
                      ("fdr_sig", t.fdr_sig.sum())]:
        rows.append({"entity": entity, "n_entities": len(t), "flag": col, "observed": int(real),
                     "null_mean": null[col].mean(), "null_p95": null[col].quantile(0.95),
                     "null_max": int(null[col].max()),
                     "p_excess": (null[col] >= real).mean()})   # share of null runs with >= observed
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- 3. ranks
def rank_correlations(t: pd.DataFrame, entity: str) -> pd.DataFrame:
    pairs = [("goals", "xg"), ("goals", "g_minus_xg"), ("goals", "g_minus_xg_per100"),
             ("conversion", "g_minus_xg_per100"), ("shots", "g_minus_xg_per100"), ("xg_per_shot", "conversion")]
    rows = []
    for a, b in pairs:
        r, p = stats.spearmanr(t[a], t[b])
        rows.append({"entity": entity, "a": a, "b": b, "spearman": r, "p_value": p, "n": len(t)})
    return pd.DataFrame(rows)


def top_scorers(t: pd.DataFrame, k: int = 20) -> pd.DataFrame:
    cols = ["player", "team", "shots", "goals", "xg", "g_minus_xg", "ci_lo", "ci_hi", "verdict", "conversion",
            "xg_per_shot", "rank_goals", "rank_xg", "rank_g_minus_xg", "rank_change"]
    return t.sort_values(["goals", "xg"], ascending=False).head(k)[cols].reset_index(drop=True)


# --------------------------------------------------------------------------- 4. stability
def _fisher_ci(r, n):
    z, se = np.arctanh(r), 1 / np.sqrt(n - 3)
    return np.tanh(z - Z95 * se), np.tanh(z + Z95 * se)


def season_pairs(oof: pd.DataFrame, key: str, min_shots: int, goal_col: str = "is_goal") -> pd.DataFrame:
    """Per entity x season metrics, joined season t with season t+1 (both >= min_shots)."""
    df = oof.dropna(subset=[key])
    s = df.groupby([key, "season"]).agg(shots=(goal_col, "size"), goals=(goal_col, "sum"), xg=("xg", "sum"))
    s = s[s.shots >= min_shots].reset_index()
    s["xg_per_shot"] = s.xg / s.shots
    s["conversion"] = s.goals / s.shots
    s["g_minus_xg_per_shot"] = (s.goals - s.xg) / s.shots
    nxt = s.assign(season=s.season - 1)
    return s.merge(nxt, on=[key, "season"], suffixes=("_t", "_t1"))


STAB_METRICS = ["xg_per_shot", "conversion", "g_minus_xg_per_shot"]


def stability(oof: pd.DataFrame, key: str, min_shots: int, n_sims: int | None = None,
              seed: int = RANDOM_STATE) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Year-to-year Pearson r of each metric + the same r when goals are simulated from xG
    (no skill): if the real r for G - xG per shot is inside the null range, finishing above /
    below xG does not persist -> mostly noise."""
    n_sims = n_sims or FCFG["n_null_sims"] // 2
    pairs = season_pairs(oof, key, min_shots)
    rows = []
    for m in STAB_METRICS:
        r = np.corrcoef(pairs[f"{m}_t"], pairs[f"{m}_t1"])[0, 1]
        lo, hi = _fisher_ci(r, len(pairs))
        rows.append({"entity": key, "metric": m, "n_pairs": len(pairs), "pearson_r": r, "ci_lo": lo, "ci_hi": hi,
                     "spearman": stats.spearmanr(pairs[f"{m}_t"], pairs[f"{m}_t1"])[0]})
    out = pd.DataFrame(rows)
    rng = np.random.default_rng(seed)
    null_r = []
    sim = oof.dropna(subset=[key]).copy()
    for _ in range(n_sims):
        sim["y_sim"] = (rng.random(len(sim)) < sim.xg.to_numpy()).astype(int)
        p = season_pairs(sim, key, min_shots, goal_col="y_sim")
        null_r.append(np.corrcoef(p.g_minus_xg_per_shot_t, p.g_minus_xg_per_shot_t1)[0, 1])
    null_r = np.array(null_r)
    out["null_r_mean"] = np.where(out.metric == "g_minus_xg_per_shot", null_r.mean(), np.nan)
    out["null_r_lo"] = np.where(out.metric == "g_minus_xg_per_shot", np.quantile(null_r, 0.025), np.nan)
    out["null_r_hi"] = np.where(out.metric == "g_minus_xg_per_shot", np.quantile(null_r, 0.975), np.nan)
    return out, pairs


# --------------------------------------------------------------------------- 5. sensitivity
def sensitivity_adjusted(oof, players, teams) -> pd.DataFrame:
    """Same tables with xG re-centred inside each league x season (sum xG = goals there)."""
    rows = []
    for ent, key, mins, base in [("player", "player", FCFG["min_shots_player"], players),
                                 ("team", "event_team", FCFG["min_shots_team"], teams)]:
        adj = entity_table(oof, key, mins, xg_col="xg_adj").set_index(key).loc[base[key]]
        rows.append({"entity": ent, "n": len(base),
                     "spearman_g_minus_xg_raw_vs_adj": stats.spearmanr(base.g_minus_xg, adj.g_minus_xg)[0],
                     "mean_abs_change": np.abs(base.g_minus_xg.to_numpy() - adj.g_minus_xg.to_numpy()).mean(),
                     "over_raw": int((base.verdict == "over").sum()), "over_adj": int((adj.verdict == "over").sum()),
                     "under_raw": int((base.verdict == "under").sum()),
                     "under_adj": int((adj.verdict == "under").sum()),
                     "verdict_agreement": (base.verdict.to_numpy() == adj.verdict.to_numpy()).mean()})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- run
def run_step8(save: bool = True, recompute: bool = False) -> dict:
    from .models import plots_finishing as pf
    oof = compute_oof(save) if (recompute or not OOF_FILE.exists()) else load_oof()
    q, ls = oof_quality(oof)
    players = entity_table(oof, "player", FCFG["min_shots_player"])
    teams = entity_table(oof, "event_team", FCFG["min_shots_team"])
    players["verdict_normal"] = normal_ci_flags(oof, players, "player")
    teams["verdict_normal"] = normal_ci_flags(oof, teams, "event_team")
    null_p = null_flags(oof, "player", FCFG["min_shots_player"])
    null_t = null_flags(oof, "event_team", FCFG["min_shots_team"])
    verdicts = pd.concat([verdict_summary(players, null_p, "player"), verdict_summary(teams, null_t, "team")])
    ranks = pd.concat([rank_correlations(players, "player"), rank_correlations(teams, "team")])
    tops = top_scorers(players)
    stab_p, pairs_p = stability(oof, "player", FCFG["min_shots_season"])
    stab_t, pairs_t = stability(oof, "event_team", FCFG["min_shots_team"])
    stab = pd.concat([stab_p, stab_t])
    sens = sensitivity_adjusted(oof, players, teams)
    res = dict(oof=oof, quality=q, league_season=ls, players=players, teams=teams, verdicts=verdicts,
               ranks=ranks, top_scorers=tops, stability=stab, pairs_player=pairs_p, pairs_team=pairs_t,
               sensitivity=sens, null_players=null_p, null_teams=null_t)
    if save:
        T = PATHS["tables"]
        q.to_csv(T / "rq3_oof_quality.csv", index=False)
        ls.to_csv(T / "rq3_oof_league_season.csv", index=False)
        players.to_csv(T / "rq3_player_finishing.csv", index=False)
        teams.to_csv(T / "rq3_team_finishing.csv", index=False)
        verdicts.to_csv(T / "rq3_finishing_verdicts.csv", index=False)
        ranks.to_csv(T / "rq3_rank_correlation.csv", index=False)
        tops.to_csv(T / "rq3_top_scorers.csv", index=False)
        stab.to_csv(T / "rq3_finishing_stability.csv", index=False)
        sens.to_csv(T / "rq3_finishing_sensitivity.csv", index=False)
        pf.goals_vs_xg(players, teams)
        pf.top_scorers_plot(tops)
        pf.stability_plot(pairs_p, stab_p)
        pf.funnel_plot(players)
    return res


if __name__ == "__main__":
    import sys
    r = run_step8(recompute="--recompute" in sys.argv)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print(r["quality"].round(4), "\n")
    print(r["league_season"].xg_minus_goals_pct.describe().round(4), "\n")
    print(r["verdicts"].round(3), "\n")
    print(r["ranks"].round(3), "\n")
    print(r["top_scorers"].round(2), "\n")
    print(r["stability"].round(3), "\n")
    print(r["sensitivity"].round(3), "\n")
    print("bootstrap vs normal CI verdict agreement: players",
          (r["players"].verdict == r["players"].verdict_normal).mean(),
          "teams", (r["teams"].verdict == r["teams"].verdict_normal).mean())
    print(r["teams"].head(8).round(2))
    print(r["teams"].tail(5).round(2))
    print(r["players"].head(10).round(2))
    print(r["players"].tail(10).round(2))
