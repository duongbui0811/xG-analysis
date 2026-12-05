"""Step 7 / RQ3: TreeSHAP explanation of the final xG model (XGBoost raw = predict_xg default).

SHAP values are in LOG-ODDS: f(x) = base + sum_j phi_j  and  xG = sigmoid(f(x)).
Main SHAP values come from shap.TreeExplainer. Interaction values come from XGBoost's own
exact TreeSHAP (pred_interactions=True), which is the same algorithm and supports categorical
splits natively; the two are checked to agree on a sample.
The model uses native categoricals, so each feature (e.g. `location`) has ONE SHAP value per
shot - no dummy columns to merge.
"""
import numpy as np
import pandas as pd
import shap
import xgboost as xgb

from .codebook import ASSIST_METHOD, BODYPART, LOCATION, SITUATION
from .config import PATHS
from .features import feature_columns
from .models.common import load_model_data, xy
from .models.xgb_model import load_xgb

SHAP_FILE = PATHS["processed"] / "shap_test.npz"

# feature families for the "shot geometry vs match pressure" question
GROUPS = {
    "Shot geometry": ["location", "bodypart"],
    "Build-up / situation": ["situation", "assist_method", "fast_break"],
    "Match pressure / context": ["match_state", "time", "is_home", "league"],
}
FEATURE_GROUP = {f: g for g, fs in GROUPS.items() for f in fs}
ZONE_GROUP = {13: "Six-yard box", 10: "Six-yard box", 12: "Six-yard box", 3: "Centre of box",
              9: "Side of box / angle", 11: "Side of box / angle", 7: "Side of box / angle",
              8: "Side of box / angle", 15: "Outside box", 6: "Long range", 16: "Long range",
              17: "Long range", 18: "Long range"}
ZONE_GROUP_ORDER = ["Six-yard box", "Centre of box", "Side of box / angle", "Outside box", "Long range"]
STATE_ORDER = ["trailing", "drawing", "leading"]


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def compute_shap(save: bool = True, check_n: int = 300) -> dict:
    """SHAP main values + interaction values on the TEST season (out-of-sample shots)."""
    df = load_model_data()
    test = df[df.split == "test"].reset_index(drop=True)
    X, y = xy(test)
    model = load_xgb()
    explainer = shap.TreeExplainer(model)
    phi = explainer.shap_values(X)
    base = float(np.atleast_1d(explainer.expected_value)[0])
    booster = model.get_booster()
    dm = xgb.DMatrix(X, enable_categorical=True)
    inter = booster.predict(dm, pred_interactions=True)[:, :-1, :-1]
    margin = booster.predict(dm, output_margin=True)
    # checks: additivity, interactions sum to main effects, shap == native on a sample
    assert np.abs(base + phi.sum(1) - margin).max() < 1e-4
    assert np.abs(inter.sum(2) - phi).max() < 1e-4
    native = booster.predict(xgb.DMatrix(X.iloc[:check_n], enable_categorical=True), pred_contribs=True)
    assert np.abs(native[:, :-1] - phi[:check_n]).max() < 1e-4
    if save:
        np.savez_compressed(SHAP_FILE, phi=phi, inter=inter, base=base, margin=margin,
                            id_event=test.id_event.to_numpy())
    return {"test": test, "X": X, "y": y, "phi": phi, "inter": inter, "base": base, "margin": margin}


def load_shap() -> dict:
    z = np.load(SHAP_FILE, allow_pickle=True)
    df = load_model_data()
    test = df[df.split == "test"].reset_index(drop=True)
    assert (test.id_event.to_numpy() == z["id_event"]).all()
    X, y = xy(test)
    return {"test": test, "X": X, "y": y, "phi": z["phi"], "inter": z["inter"], "base": float(z["base"]),
            "margin": z["margin"]}


# ---------------------------------------------------------------- tables
def importance_table(phi) -> pd.DataFrame:
    feats = feature_columns()
    t = pd.DataFrame({"feature": feats, "mean_abs_shap": np.abs(phi).mean(0)})
    t["group"] = t.feature.map(FEATURE_GROUP)
    t["share"] = t.mean_abs_shap / t.mean_abs_shap.sum()
    return t.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def group_table(phi) -> pd.DataFrame:
    """Per family: mean |sum of the family's SHAP| (signed sum within the family, then abs),
    plus the sum of per-feature mean |SHAP|."""
    feats = feature_columns()
    rows = []
    for g, fs in GROUPS.items():
        idx = [feats.index(f) for f in fs]
        rows.append({"group": g, "features": ", ".join(fs),
                     "mean_abs_group_shap": np.abs(phi[:, idx].sum(1)).mean(),
                     "sum_feature_mean_abs": np.abs(phi[:, idx]).mean(0).sum()})
    t = pd.DataFrame(rows)
    t["share"] = t.sum_feature_mean_abs / t.sum_feature_mean_abs.sum()
    return t


def interaction_matrix(inter) -> pd.DataFrame:
    """mean |phi_ij| ; off-diagonal cells reported as the pair total (phi_ij + phi_ji = 2*phi_ij)."""
    feats = feature_columns()
    m = np.abs(inter).mean(0)
    off = ~np.eye(len(feats), dtype=bool)
    m[off] *= 2
    return pd.DataFrame(m, index=feats, columns=feats)


def interaction_share(inter) -> dict:
    feats = feature_columns()
    main = np.abs(inter[:, range(len(feats)), range(len(feats))]).sum(1).mean()
    tot_inter = (np.abs(inter).sum((1, 2)) - np.abs(inter[:, range(len(feats)), range(len(feats))]).sum(1)).mean()
    return {"mean_abs_main_total": main, "mean_abs_interaction_total": tot_inter,
            "interaction_share": tot_inter / (main + tot_inter)}


def pair_interaction_table(test, inter, a: str, b: str, min_n: int = 30) -> pd.DataFrame:
    """Mean pair interaction (phi_ab + phi_ba, log-odds) per (level of a, level of b)."""
    feats = feature_columns()
    i, j = feats.index(a), feats.index(b)
    val = inter[:, i, j] + inter[:, j, i]
    d = pd.DataFrame({a: test[a].astype(str).values if a != "location" else test[a].astype(int).values,
                      b: test[b].astype(str).values if b != "location" else test[b].astype(int).values,
                      "v": val})
    g = d.groupby([a, b]).v.agg(["mean", "size"])
    g.loc[g["size"] < min_n, "mean"] = np.nan
    return g["mean"].unstack(), g["size"].unstack()


def state_gap_by_zone(test, phi, inter, base) -> pd.DataFrame:
    """Leading-vs-trailing gap per zone group, in log-odds and in xG points.
    For every shot we compute its xG with the match-state terms (main + location interaction)
    swapped to the average 'leading' and 'trailing' values of its zone group."""
    feats = feature_columns()
    i_s, i_l = feats.index("match_state"), feats.index("location")
    eff = inter[:, i_s, i_s] + inter[:, i_s, i_l] + inter[:, i_l, i_s]
    margin = base + phi.sum(1)
    d = pd.DataFrame({"zone_group": test.location.astype(int).map(ZONE_GROUP).values,
                      "state": test.match_state.astype(str).values, "eff": eff, "margin": margin})
    mean_eff = d.groupby(["zone_group", "state"]).eff.mean().unstack()[STATE_ORDER]
    rows = []
    for zg, g in d.groupby("zone_group"):
        neutral = g.margin - g.eff  # margin without the state terms
        x_lead = sigmoid(neutral + mean_eff.loc[zg, "leading"]).mean()
        x_trail = sigmoid(neutral + mean_eff.loc[zg, "trailing"]).mean()
        x_draw = sigmoid(neutral + mean_eff.loc[zg, "drawing"]).mean()
        rows.append({"zone_group": zg, "shots": len(g),
                     "eff_trailing": mean_eff.loc[zg, "trailing"], "eff_drawing": mean_eff.loc[zg, "drawing"],
                     "eff_leading": mean_eff.loc[zg, "leading"],
                     "logodds_gap_lead_vs_trail": mean_eff.loc[zg, "leading"] - mean_eff.loc[zg, "trailing"],
                     "xg_if_trailing": x_trail, "xg_if_drawing": x_draw, "xg_if_leading": x_lead,
                     "xg_gap_lead_vs_trail": x_lead - x_trail,
                     "relative_gap": (x_lead - x_trail) / x_trail})
    return pd.DataFrame(rows).set_index("zone_group").loc[ZONE_GROUP_ORDER]


def level_effects(test, phi, feature: str) -> pd.DataFrame:
    """Mean SHAP (log-odds) of a categorical feature per level, with count."""
    feats = feature_columns()
    j = feats.index(feature)
    lab = {"location": LOCATION, "bodypart": BODYPART, "situation": SITUATION,
           "assist_method": ASSIST_METHOD}.get(feature)
    key = test[feature].astype(int) if lab else test[feature].astype(str)
    t = pd.DataFrame({"level": key.values, "shap": phi[:, j]}).groupby("level").shap.agg(["mean", "std", "size"])
    if lab:
        t.insert(0, "label", t.index.map(lab))
    return t.sort_values("mean")


def pick_examples(test, phi, base) -> dict:
    """Real test shots for the waterfall plots (first match by id order -> reproducible)."""
    s = test.assign(xg=sigmoid(base + phi.sum(1)))
    loc, bp, st = s.location.astype(int), s.bodypart.astype(int), s.match_state.astype(str)
    cand = {
        "Header, very close range, trailing": (loc == 13) & (bp == 3) & (st == "trailing"),
        "Long-range shot (outside the box), leading": (loc == 15) & (bp != 3) & (st == "leading")
                                                      & (s.fast_break == 0),
        "Fast break 1v1: through ball, centre of box": (s.fast_break == 1) & (s.assist_method.astype(int) == 4)
                                                       & (loc == 3),
        "Right foot, centre of box, open play, drawing": (loc == 3) & (bp == 1) & (st == "drawing")
                                                         & (s.situation.astype(int) == 1) & (s.fast_break == 0),
    }
    out = {}
    for name, mask in cand.items():
        sub = s[mask]
        # the shot closest to the median xG of its scenario: typical, not cherry-picked
        i = (sub.xg - sub.xg.median()).abs().sort_values(kind="stable").index[0]
        out[name] = int(i)
    return out


def run_step7(save: bool = True, recompute: bool = False) -> dict:
    from .models.plots_shap import (dependence_bodypart, dependence_location, importance_plot,
                                    interaction_heatmaps, interaction_matrix_plot, shap_beeswarm,
                                    state_gap_plot, waterfalls)
    r = compute_shap(save=save) if (recompute or not SHAP_FILE.exists()) else load_shap()
    test, phi, inter, base = r["test"], r["phi"], r["inter"], r["base"]
    imp = importance_table(phi)
    grp = group_table(phi)
    im = interaction_matrix(inter)
    ish = interaction_share(inter)
    pairs = {f"location_x_{b}": pair_interaction_table(test, inter, "location", b)
             for b in ["match_state", "bodypart", "fast_break"]}
    gap = state_gap_by_zone(test, phi, inter, base)
    loc_eff = level_effects(test, phi, "location")
    ex = pick_examples(test, phi, base)
    res = {**r, "importance": imp, "groups": grp, "inter_matrix": im, "inter_share": ish, "pairs": pairs,
           "state_gap": gap, "location_effects": loc_eff, "examples": ex}
    figs = [importance_plot(imp, grp), shap_beeswarm(r["X"], phi), dependence_location(test, phi),
            dependence_bodypart(test, phi), interaction_matrix_plot(im),
            interaction_heatmaps(pairs, order=loc_eff.sort_values("mean", ascending=False).index),
            state_gap_plot(gap), waterfalls(test, phi, base, ex)]
    res["figures"] = figs
    if save:
        T = PATHS["tables"]
        imp.to_csv(T / "rq3_shap_importance.csv", index=False)
        grp.to_csv(T / "rq3_shap_groups.csv", index=False)
        im.to_csv(T / "rq3_shap_interaction_matrix.csv")
        pd.Series(ish).to_csv(T / "rq3_shap_interaction_share.csv", header=["value"])
        for k, (mean, n) in pairs.items():
            mean.to_csv(T / f"rq3_inter_{k}.csv")
            n.to_csv(T / f"rq3_inter_{k}_n.csv")
        gap.to_csv(T / "rq3_state_gap_by_zone.csv")
        loc_eff.to_csv(T / "rq3_location_shap.csv")
        rows = []
        for name, i in ex.items():
            rows.append({"example": name, "row": i, "id_event": test.id_event[i], "player": test.player[i],
                         "team": test.event_team[i], "is_goal": int(test.is_goal[i]),
                         "xg": sigmoid(base + phi[i].sum()),
                         **{f"shap_{f}": phi[i, k] for k, f in enumerate(feature_columns())}})
        pd.DataFrame(rows).to_csv(T / "rq3_waterfall_examples.csv", index=False)
    return res


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", None)
    r = run_step7(recompute=True)
    print(r["importance"].round(4)); print(r["groups"].round(4)); print(r["inter_share"])
    print(r["inter_matrix"].round(4)); print(r["state_gap"].round(4))
    for k, (m, n) in r["pairs"].items():
        print(k); print(m.round(3))
    print(r["location_effects"].round(3)); print(r["examples"])
