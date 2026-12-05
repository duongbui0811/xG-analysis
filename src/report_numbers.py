r"""Step 10: every number of the IEEE paper is generated here from report/tables/*.csv.

    python -m src.report_numbers     # -> report/ieee/numbers.tex (\newcommand macros)
                                     #    report/ieee/tab_*.tex  (LaTeX tables)
                                     #    report/ieee/figures/*  (copies of report/figures)
    python -m src.report_numbers --check   # gate 6a: no hand-typed result number in main.tex

main.tex never types a result: it uses macros such as \NTestAUC or \input{tab_cv}.
"""
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .config import CFG, PATHS, ROOT

T = PATHS["tables"]
OUT = ROOT / "report" / "ieee"
FIGS = ["rq0_pipeline.png", "rq0_data_profile.png", "rq1_zone_conversion.png", "rq1_confounding_state.png", "rq2_cv_comparison.png", "rq2_reliability.png",
        "rq3_shap_importance.png", "rq3_interaction_heatmaps.png", "rq3_state_gap_by_zone.png",
        "rq3_goals_vs_xg.png", "rq3_finishing_stability.png", "rq3_top_scorers.png", "rq3_waterfalls.png"]


# ------------------------------------------------------------------ formatting
def n(x) -> str:                      # integer with thousands separator
    return f"{int(round(x)):,}"


def f(x, d=3) -> str:                 # fixed decimals, LaTeX minus
    s = f"{x:.{d}f}"
    return s.replace("-", "$-$") if s.startswith("-") else s


def sf(x, d=3) -> str:                # signed
    s = f"{x:+.{d}f}"
    return s.replace("-", "$-$").replace("+", "$+$")


def p(x, d=1) -> str:                 # percent
    s = f"{100 * x:.{d}f}\\%"
    return s.replace("-", "$-$") if s.startswith("-") else s


def sp(x, d=1) -> str:                # signed percent
    s = f"{100 * x:+.{d}f}\\%"
    return s.replace("-", "$-$").replace("+", "$+$")


def ci(lo, hi, d=3) -> str:
    return f"[{f(lo, d)}, {f(hi, d)}]"


def title(name: str) -> str:
    fix = {"luis suarez": "Luis Su\\'arez", "gonzalo higuain": "Gonzalo Higua\\'in",
           "alexis sanchez": "Alexis S\\'anchez", "franck ribery": "Franck Rib\\'ery",
           "cedric barbosa": "C\\'edric Barbosa", "cristiano ronaldo": "Cristiano Ronaldo",
           "sergio aguero": "Sergio Ag\\\"uero", "ivan rakitic": "Ivan Rakiti\\'c",
           "klaasjan huntelaar": "Klaas-Jan Huntelaar", "pierreemerick aubameyang": "Pierre-Emerick Aubameyang",
           "stefan kiessling": "Stefan Kie\\ss ling", "ruben castro": "Rub\\'en Castro",
           "zlatan ibrahimovic": "Zlatan Ibrahimovi\\'c", "mario mandzukic": "Mario Mand\\v{z}uki\\'c"}
    return fix.get(name, " ".join(w.capitalize() for w in str(name).split()))


# ------------------------------------------------------------------ macros
def build_macros() -> dict:
    M = {}
    flog = pd.read_csv(T / "features_filter_log.csv", index_col=0)["value"]
    seasons = pd.read_csv(T / "audit_season_league.csv")
    sp_ = pd.read_csv(T / "split_by_split.csv").set_index("split")
    M.update(NMatchesAll=n(seasons.TOTAL.sum()), NAttempts=n(flog.attempts), NOwnGoals=n(flog.own_goals_dropped), NNoLocation=n(flog.not_recorded_dropped),
             NAttemptGoals=n(flog.attempt_goals), NNoLocationGoals=n(flog.not_recorded_goals_dropped),
             NMismatchGoals=n(flog.mismatch_goals_dropped), NPenGoals=n(flog.penalty_goals),
             NDFKGoals=n(flog.direct_free_kick_goals),
             NMismatch=n(flog.mismatch_matches), NMismatchShots=n(flog.mismatch_shots_dropped),
             NShotsAll=n(flog.shots_all), NGoalsAll=n(flog.goals_all), NConvAll=p(flog.conv_all),
             NPens=n(flog.penalties), NPenConv=p(flog.penalty_conv), NDFK=n(flog.direct_free_kicks),
             NDFKConv=p(flog.direct_free_kick_conv), NShots=n(flog.model_shots), NGoals=n(flog.model_goals),
             NConv=p(flog.model_conv, 2), NMatches=n(sp_.matches.sum()))
    for s in ["train", "calib", "test"]:
        k = s.capitalize()
        M[f"N{k}Shots"], M[f"N{k}Matches"] = n(sp_.loc[s, "shots"]), n(sp_.loc[s, "matches"])
        M[f"N{k}Rate"] = p(sp_.loc[s, "goal_rate"], 2)

    # ---- RQ1
    r = pd.read_csv(T / "rq1_rates.csv")
    r["level"] = r.level.astype(str)
    g = lambda var, lev: r[(r.variable == var) & (r.level == str(lev))].iloc[0]
    for lev, name in [(13, "VeryClose"), (3, "Centre"), (10, "SixLeft"), (12, "SixRight"), (15, "Outside"),
                      (9, "SideLeft"), (11, "SideRight"), (17, "ThirtyFive")]:
        row = g("location", lev)
        M[f"NRate{name}"], M[f"NShare{name}"] = p(row.rate), p(row.share)
    for lev, name in [("trailing", "Trailing"), ("drawing", "Drawing"), ("leading", "Leading")]:
        M[f"NRate{name}"] = p(g("match_state", lev).rate)
    for lev, name in [("open_play", "OpenPlay"), ("fast_break", "FastBreak"), ("set_piece", "SetPiece")]:
        M[f"NRate{name}"] = p(g("play_pattern", lev).rate)
    M["NShareFastBreak"] = p(g("play_pattern", "fast_break").share)
    for lev, name in [(3, "Head"), (1, "Right"), (2, "Left")]:
        M[f"NRate{name}"] = p(g("bodypart", lev).rate)
    M["NRateThrough"] = p(g("assist_method", 4).rate)
    chi = pd.read_csv(T / "rq1_chi2.csv").set_index("variable")
    for v, name in [("location", "Location"), ("play_pattern", "Pattern"), ("assist_method", "Assist"),
                    ("match_state", "State"), ("bodypart", "Body"), ("is_home", "Home")]:
        M[f"NV{name}"] = f(chi.loc[v, "cramers_v"])
    mix = pd.read_csv(T / "rq1_location_mix_by_state.csv").set_index("match_state")
    M["NOutsideTrailing"], M["NOutsideLeading"] = p(mix.loc["trailing", "Outside box"]), p(mix.loc["leading", "Outside box"])
    std = pd.read_csv(T / "rq1_state_standardized.csv").set_index("level")
    M["NStdLeading"], M["NStdTrailing"] = p(std.loc["leading", "location_adjusted_rate"]), p(std.loc["trailing", "location_adjusted_rate"])
    o = pd.read_csv(T / "rq1_state_adjusted_or.csv")
    full = o[o.model == "adj_location_bodypart_fastbreak"].set_index("level")
    crude = o[o.model == "crude"].set_index("level")
    M["NORLeadCrude"] = f(crude.loc["leading", "odds_ratio"], 2)
    M["NORLead"], M["NORLeadCI"] = f(full.loc["leading", "odds_ratio"], 2), ci(full.loc["leading", "or_low"], full.loc["leading", "or_high"], 2)
    M["NORTrail"], M["NORTrailCI"] = f(full.loc["trailing", "odds_ratio"], 2), ci(full.loc["trailing", "or_low"], full.loc["trailing", "or_high"], 2)

    # ---- RQ2: tuning + CV
    prm = json.loads((PATHS["models"] / "xgb_params.json").read_text())
    M.update(NDepth=str(prm["max_depth"]), NLR=f(prm["learning_rate"], 4), NTrees=n(prm["n_estimators"]),
             NMCW=f(prm["min_child_weight"], 2), NSubsample=f(prm["subsample"], 2),
             NColsample=f(prm["colsample_bytree"], 2), NLambda=f(prm["reg_lambda"], 2))
    tr = pd.read_csv(T / "rq2_optuna_trials.csv")
    M["NTrials"], M["NTrialRange"] = str(len(tr)), f(tr.value.max() - tr.value.min(), 4)
    cv = pd.read_csv(T / "rq2_cv_summary.csv").set_index("model")
    for m_, name in [("constant", "Const"), ("logreg_location", "LRLoc"), ("logreg", "LR"), ("xgboost", "XGB")]:
        M[f"NCV{name}LL"], M[f"NCV{name}AUC"] = f(cv.loc[m_, "log_loss_mean"], 4), f(cv.loc[m_, "roc_auc_mean"], 3)
    folds = pd.read_csv(T / "rq2_cv_folds.csv").pivot(index="fold", columns="model", values="log_loss")
    d = folds.logreg - folds.xgboost
    M["NCVWins"] = str(int((d > 0).sum()))
    M["NCVGain"] = f(d.mean(), 5)
    M["NCVGainPct"] = p(d.mean() / folds.logreg.mean(), 2)
    M["NCVPval"] = f(stats.ttest_rel(folds.logreg, folds.xgboost).pvalue, 4)
    c0, cl, cx = (cv.loc[k, "log_loss_mean"] for k in ["constant", "logreg_location", "xgboost"])
    M["NLocShareGain"] = p((c0 - cl) / (c0 - cx), 0)
    M["NLRShareGain"] = p((c0 - cv.loc["logreg", "log_loss_mean"]) / (c0 - cx), 1)
    sens = pd.read_csv(T / "rq2_sensitivity_mismatch.csv")
    M["NSensClean"], M["NSensWith"] = f(sens.log_loss.iloc[0], 5), f(sens.log_loss.iloc[1], 5)

    # ---- RQ2: test
    tm = pd.read_csv(T / "rq2_test_metrics.csv", index_col=0)
    tci = pd.read_csv(T / "rq2_test_metrics_ci.csv").set_index(["model", "metric"])
    x = tm.loc["xgb_raw"]
    M.update(NTestLL=f(x.log_loss, 4), NTestBrier=f(x.brier, 4), NTestBSS=f(x.bss, 3), NTestAUC=f(x.roc_auc, 3),
             NTestPRAUC=f(x.pr_auc, 3), NTestECE=f(x.ece, 4), NTestSlope=f(x.cal_slope, 2),
             NTestIntercept=f(x.cal_intercept, 3), NTestDev=sp(x.xg_minus_goals_pct),
             NTestSumXG=n(x.sum_xg), NTestGoals=n(x.goals))
    M["NTestAUCCI"] = ci(*tci.loc[("xgb_raw", "roc_auc"), ["ci_low", "ci_high"]])
    M["NTestSlopeCI"] = ci(*tci.loc[("xgb_raw", "cal_slope"), ["ci_low", "ci_high"]], d=2)
    M["NTestInterceptCI"] = ci(*tci.loc[("xgb_raw", "cal_intercept"), ["ci_low", "ci_high"]])
    M["NTestLRAUC"], M["NTestLRLL"] = f(tm.loc["logreg", "roc_auc"], 3), f(tm.loc["logreg", "log_loss"], 4)
    pdf = pd.read_csv(T / "rq2_test_paired_diffs.csv").set_index(["comparison", "metric"])
    for (cmp, met), name in [(("xgb_raw - logreg", "log_loss"), "DiffLL"), (("xgb_raw - logreg", "roc_auc"), "DiffAUC"),
                             (("xgb_raw - logreg", "brier"), "DiffBrier"),
                             (("xgb_platt - xgb_raw", "log_loss"), "DiffPlattLL"),
                             (("xgb_isotonic - xgb_raw", "log_loss"), "DiffIsoLL"),
                             (("xgb_isotonic - xgb_raw", "pr_auc"), "DiffIsoPR")]:
        row = pdf.loc[(cmp, met)]
        dd = 3 if met == "pr_auc" else (5 if met == "brier" else 4)
        M[f"N{name}"], M[f"N{name}CI"] = sf(row["diff"], dd), ci(row.ci_low, row.ci_high, dd)
    pl = load_pickle_platt()
    M["NPlattA"], M["NPlattB"] = f(pl[0], 3), f(pl[1], 3)
    cc = pd.read_csv(T / "rq2_calibrator_choice.csv").set_index("calibrator")
    M["NCalibRawLL"], M["NCalibPlattLL"], M["NCalibIsoLL"] = (f(cc.loc[k, "log_loss"], 4) for k in ["raw", "platt", "isotonic"])
    M["NChosen"] = json.loads((PATHS["models"] / "calibrator_choice.json").read_text())["chosen"]
    b = pd.read_csv(T / "rq2_xg_bins.csv").query("model == 'xgb_raw'").reset_index(drop=True)
    M["NBinLowShare"], M["NBinLowXG"], M["NBinLowObs"] = p(b.share[0], 0), p(b.mean_xg[0], 2), p(b.obs_rate[0], 2)
    M["NBinHighN"], M["NBinHighXG"], M["NBinHighObs"] = n(b.shots[3]), p(b.mean_xg[3]), p(b.obs_rate[3])
    M["NBinMidXG"], M["NBinMidObs"] = p(b.mean_xg[1], 2), p(b.obs_rate[1], 2)
    lg = pd.read_csv(T / "rq2_test_totals_by_league.csv").set_index("league").diff_pct_xgb_raw
    M["NLeagueDevMin"], M["NLeagueDevMax"] = sp(lg.min()), sp(lg.max())
    oq = pd.read_csv(T / "rq3_oof_quality.csv").set_index("subset")
    ls = pd.read_csv(T / "rq3_oof_league_season.csv")
    M["NOOFLL"], M["NOOFAUC"], M["NOOFDev"] = f(oq.loc["all", "log_loss"], 4), f(oq.loc["all", "roc_auc"], 3), sp(oq.loc["all", "xg_minus_goals_pct"], 2)
    M["NLSsd"], M["NLSmin"], M["NLSmax"] = p(ls.xg_minus_goals_pct.std()), sp(ls.xg_minus_goals_pct.min()), sp(ls.xg_minus_goals_pct.max())

    # ---- RQ3: SHAP
    imp = pd.read_csv(T / "rq3_shap_importance.csv").set_index("feature")
    for ft, name in [("location", "Loc"), ("bodypart", "Body"), ("situation", "Sit"), ("assist_method", "Assist"),
                     ("match_state", "State"), ("fast_break", "FB"), ("time", "Time"), ("league", "League"),
                     ("is_home", "Home")]:
        # one decimal, so that the feature shares add up to the group shares printed beside them
        M[f"NShap{name}"] = p(imp.loc[ft, "share"], 1)
    grp = pd.read_csv(T / "rq3_shap_groups.csv").set_index("group").share
    M["NGeom"], M["NBuild"], M["NPress"] = p(grp["Shot geometry"], 1), p(grp["Build-up / situation"], 1), p(grp["Match pressure / context"], 1)
    ish = pd.read_csv(T / "rq3_shap_interaction_share.csv", index_col=0)["value"]
    M["NInterShare"] = p(ish.interaction_share, 0)
    im = pd.read_csv(T / "rq3_shap_interaction_matrix.csv", index_col=0)
    M["NIntLocAssist"], M["NIntLocBody"] = f(im.loc["location", "assist_method"]), f(im.loc["location", "bodypart"])
    M["NIntBodyAssist"], M["NIntLocState"] = f(im.loc["bodypart", "assist_method"]), f(im.loc["location", "match_state"])
    loc = pd.read_csv(T / "rq3_location_shap.csv").set_index("level")["mean"]
    M["NShapLocMin"], M["NShapLocMax"] = f(loc.min(), 3), f(loc.max(), 3)
    # the printed range gives the printed factor: exp(range) with the range rounded as shown
    M["NShapLocRange"] = f(loc.max() - loc.min(), 2)
    M["NShapLocOdds"] = n(np.exp(round(loc.max() - loc.min(), 2)))
    hb = pd.read_csv(T / "rq3_inter_location_x_bodypart.csv", index_col=0)["3"]
    M["NHeadSideMin"], M["NHeadSideMax"] = f(hb.loc[[7, 9, 11]].min(), 2), f(hb.loc[[7, 9, 11]].max(), 2)
    M["NHeadVeryClose"], M["NHeadSixLeft"] = f(hb.loc[13], 2), sf(hb.loc[10], 2)
    fbi = pd.read_csv(T / "rq3_inter_location_x_fast_break.csv", index_col=0)["1"]
    M["NFBCentre"] = sf(fbi.loc[3], 2)
    sg = pd.read_csv(T / "rq3_state_gap_by_zone.csv").set_index("zone_group")
    # three decimals so that exp() of the printed gap gives the printed odds multiplier
    M["NGapLOMin"], M["NGapLOMax"] = f(sg.logodds_gap_lead_vs_trail.min(), 3), f(sg.logodds_gap_lead_vs_trail.max(), 3)
    M["NGapRelSix"], M["NGapRelOut"] = sp(sg.loc["Six-yard box", "relative_gap"], 0), sp(sg.loc["Outside box", "relative_gap"], 0)
    M["NGapAbsSix"], M["NGapAbsOut"] = sf(100 * sg.loc["Six-yard box", "xg_gap_lead_vs_trail"], 1), sf(100 * sg.loc["Outside box", "xg_gap_lead_vs_trail"], 1)
    M["NORfromSHAPmin"], M["NORfromSHAPmax"] = f(np.exp(sg.logodds_gap_lead_vs_trail.min()), 2), f(np.exp(sg.logodds_gap_lead_vs_trail.max()), 2)
    wf = pd.read_csv(T / "rq3_waterfall_examples.csv")
    hz = wf[wf.player == "eden hazard"].iloc[0]
    M["NHazardXG"], M["NHazardFB"], M["NHazardAssist"] = f(hz.xg, 2), sf(hz.shap_fast_break, 2), sf(hz.shap_assist_method, 2)
    rk = wf[wf.player == "ivan rakitic"].iloc[0]
    M["NRakiticXG"], M["NRakiticLoc"], M["NRakiticState"] = f(rk.xg, 3), sf(rk.shap_location, 2), sf(rk.shap_match_state, 2)

    # ---- RQ3: finishing
    pl_ = pd.read_csv(T / "rq3_player_finishing.csv")
    tm_ = pd.read_csv(T / "rq3_team_finishing.csv")
    fc = CFG["finishing"]
    bins = CFG["evaluation"]["xg_bins"]
    M.update(NBinA=f(bins[1], 2), NBinB=f(bins[2], 2), NBinC=f(bins[3], 2), NFDRalpha=f(fc["fdr_alpha"], 2),
             NClipLo=f(CFG["calibration"]["prob_clip"][0], 3), NClipHi=f(CFG["calibration"]["prob_clip"][1], 3),
             NBootTest=n(CFG["evaluation"]["n_bootstrap"]), NECEbins=str(CFG["calibration"]["n_bins_ece"]),
             NFolds=str(CFG["split"]["n_folds"]), NSeed=str(CFG["random_state"]))
    M.update(NMinShotsPlayer=str(fc["min_shots_player"]), NMinShotsTeam=str(fc["min_shots_team"]),
             NBoot=n(fc["n_bootstrap"]), NNullSims=str(fc["n_null_sims"]), NMinShotsSeason=str(fc["min_shots_season"]),
             NPlayers=n(len(pl_)), NTeams=str(len(tm_)))
    M["NPlayersNS"], M["NPlayersNSPct"] = n((pl_.verdict == "n.s.").sum()), p((pl_.verdict == "n.s.").mean(), 0)
    v = pd.read_csv(T / "rq3_finishing_verdicts.csv").set_index(["entity", "flag"])
    for ent, E in [("player", "P"), ("team", "T")]:
        for fl, F in [("over", "Over"), ("under", "Under"), ("fdr_sig", "FDR"), ("over_z", "OverZ"), ("under_z", "UnderZ")]:
            row = v.loc[(ent, fl)]
            M[f"N{E}{F}"], M[f"N{E}{F}Null"] = str(int(row.observed)), f(row.null_mean, 1)
            M[f"N{E}{F}NullHi"], M[f"N{E}{F}P"] = n(row.null_p95), f(row.p_excess, 2)
    u = pl_[pl_.verdict == "under"]
    M["NUnderLowGoals"] = str(int((u.goals <= 3).sum()))
    me = pl_.set_index("player")
    M["NMessiG"], M["NMessiXG"], M["NMessiDiff"] = n(me.loc["lionel messi", "goals"]), f(me.loc["lionel messi", "xg"], 1), sf(me.loc["lionel messi", "g_minus_xg"], 1)
    M["NMessiCI"] = ci(me.loc["lionel messi", "ci_lo"], me.loc["lionel messi", "ci_hi"], 1)
    for who, k in [("cristiano ronaldo", "Ronaldo"), ("edinson cavani", "Cavani"), ("klaasjan huntelaar", "Huntelaar")]:
        M[f"N{k}RG"], M[f"N{k}RD"] = str(me.loc[who, "rank_goals"]), str(me.loc[who, "rank_g_minus_xg"])
    M["NRonaldoShots"], M["NRonaldoXGps"] = n(me.loc["cristiano ronaldo", "shots"]), f(me.loc["cristiano ronaldo", "xg_per_shot"], 2)
    M["NMessiXGps"] = f(me.loc["lionel messi", "xg_per_shot"], 2)
    tt = tm_.set_index("event_team")
    for team, k in [("Barcelona", "Barca"), ("Real Madrid", "Real"), ("Bayern Munich", "Bayern"), ("Napoli", "Napoli"),
                    ("Granada", "Granada")]:
        M[f"N{k}Diff"] = sf(tt.loc[team, "g_minus_xg"], 0)
    # every FDR-significant team, named, so that the count in the text can be checked
    def _team_list(d):
        items = [f"{t} ({sf(v, 0)})" for t, v in d.g_minus_xg.items()]
        return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]
    fdr = tt[tt.fdr_sig.astype(bool)]
    up, down = fdr[fdr.g_minus_xg > 0].sort_values("g_minus_xg", ascending=False), fdr[fdr.g_minus_xg < 0].sort_values("g_minus_xg")
    M["NTFDROver"], M["NTFDRUnder"] = str(len(up)), str(len(down))
    M["NTFDROverList"], M["NTFDRUnderList"] = _team_list(up), _team_list(down)
    rc = pd.read_csv(T / "rq3_rank_correlation.csv").set_index(["entity", "a", "b"]).spearman
    M["NRhoGoalsXG"], M["NRhoGoalsDiff"] = f(rc.loc[("player", "goals", "xg")], 2), f(rc.loc[("player", "goals", "g_minus_xg")], 2)
    M["NRhoTeamGoalsDiff"] = f(rc.loc[("team", "goals", "g_minus_xg")], 2)
    ts = pd.read_csv(T / "rq3_top_scorers.csv")
    M["NTopOver"] = str(int((ts.verdict == "over").sum()))
    st = pd.read_csv(T / "rq3_finishing_stability.csv").set_index(["entity", "metric"])
    for ent, E in [("player", "P"), ("event_team", "T")]:
        for met, K in [("xg_per_shot", "XGps"), ("conversion", "Conv"), ("g_minus_xg_per_shot", "Fin")]:
            row = st.loc[(ent, met)]
            M[f"NStab{E}{K}"], M[f"NStab{E}{K}CI"] = f(row.pearson_r, 2), ci(row.ci_lo, row.ci_hi, 2)
        row = st.loc[(ent, "g_minus_xg_per_shot")]
        M[f"NStab{E}NullCI"] = ci(row.null_r_lo, row.null_r_hi, 2)
        M[f"NStab{E}Pairs"] = n(row.n_pairs)
    se = pd.read_csv(T / "rq3_finishing_sensitivity.csv").set_index("entity")
    M["NSensRho"], M["NSensAgree"] = f(se.loc["player", "spearman_g_minus_xg_raw_vs_adj"], 3), p(se.loc["player", "verdict_agreement"])

    qg = pd.read_csv(T / "quality_gates.csv").set_index("gate")
    rep = pd.read_csv(T / "quality_reproducibility.csv")
    M["NReproTables"] = f"{(rep.status == 'IDENTICAL').sum()}/{len(rep)}"
    M["NTests"] = qg.loc["5b", "value"].split()[0]
    M["NCommentaryAgree"] = p(float(qg.loc["2b", "value"]))
    cc = pd.read_csv(T / "audit_commentary_check.csv", index_col=0)["value"]
    M["NCommentaryGoals"], M["NCommentaryOK"] = n(cc.goals_checked), n(cc.goals_agree)
    M["NCommentaryBad"], M["NCommentaryBadMatches"] = n(cc.residual_goals), n(cc.residual_matches)
    return M


def load_pickle_platt():
    import pickle
    with open(PATHS["models"] / "calibrator_platt.pkl", "rb") as fh:
        c = pickle.load(fh)
    return float(c.a), float(c.b)


# ------------------------------------------------------------------ tables
def _tab(path, body: str):
    (OUT / path).write_text(body, encoding="utf-8")


def make_tables():
    sp_ = pd.read_csv(T / "split_by_split.csv").set_index("split")
    def season_range(s):                      # "2012,2013,2014,2015" -> "2012--2015" (keeps Table I in one column)
        y = sorted(int(x) for x in str(s).split(","))
        return f"{y[0]}--{y[-1]}" if len(y) > 1 and y == list(range(y[0], y[-1] + 1)) else ", ".join(map(str, y))

    rows = "\n".join(f"{s.capitalize()} & {season_range(sp_.loc[s, 'seasons'])} & {n(sp_.loc[s, 'matches'])} & "
                     f"{n(sp_.loc[s, 'shots'])} & {n(sp_.loc[s, 'goals'])} & {p(sp_.loc[s, 'goal_rate'], 2)} \\\\"
                     for s in ["train", "calib", "test"])
    _tab("tab_split.tex", "\\begin{tabular}{lrrrrr}\n\\toprule\nSet & Seasons & Matches & Shots & Goals & Rate \\\\\n"
         "\\midrule\n" + rows + "\n\\bottomrule\n\\end{tabular}\n")

    cv = pd.read_csv(T / "rq2_cv_summary.csv").set_index("model")
    lab = {"constant": "Constant rate", "logreg_location": "Logistic, location only", "logreg": "Logistic, all features",
           "xgboost": "XGBoost (tuned)"}
    rows = "\n".join(f"{lab[m]} & {f(cv.loc[m, 'log_loss_mean'], 4)} & {f(cv.loc[m, 'brier_mean'], 4)} & "
                     f"{f(cv.loc[m, 'bss_mean'], 3)} & {f(cv.loc[m, 'roc_auc_mean'], 3)} & {f(cv.loc[m, 'pr_auc_mean'], 3)} \\\\"
                     for m in lab)
    _tab("tab_cv.tex", "\\begin{tabular}{lrrrrr}\n\\toprule\nModel & LL & Brier & BSS & AUC & PR-AUC \\\\\n"
         "\\midrule\n" + rows.replace("$-$0.000", "0.000") + "\n\\bottomrule\n\\end{tabular}\n")

    tm = pd.read_csv(T / "rq2_test_metrics.csv", index_col=0)
    tci = pd.read_csv(T / "rq2_test_metrics_ci.csv").set_index(["model", "metric"])
    lab = {"logreg": "Logistic", "xgb_raw": "XGB raw", "xgb_platt": "XGB + Platt", "xgb_isotonic": "XGB + isotonic"}
    rows = []
    for m in lab:
        r = tm.loc[m]
        a = tci.loc[(m, "roc_auc")]
        s = tci.loc[(m, "cal_slope")]
        rows.append(f"{lab[m]} & {f(r.log_loss, 4)} & {f(r.brier, 4)} & {f(r.roc_auc, 3)} {{\\scriptsize [{f(a.ci_low, 3)}, {f(a.ci_high, 3)}]}} & "
                    f"{f(r.ece, 4)} & {f(r.cal_slope, 2)} {{\\scriptsize [{f(s.ci_low, 2)}, {f(s.ci_high, 2)}]}} & {sp(r.xg_minus_goals_pct)} \\\\")
    _tab("tab_test.tex", "\\begin{tabular}{lrrrrrr}\n\\toprule\nModel & LL & Brier & AUC [95\\% CI] & ECE & Slope [95\\% CI] & $\\Sigma$xG$-$G \\\\\n"
         "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

    pl = pd.read_csv(T / "rq3_player_finishing.csv")
    fdr = pl[pl.fdr_sig].sort_values("g_minus_xg", ascending=False)
    rows = "\n".join(f"{title(r.player)} & {r.team} & {n(r.shots)} & {n(r.goals)} & {f(r.xg, 1)} & {sf(r.g_minus_xg, 1)} & "
                     f"[{f(r.ci_lo, 1)}, {f(r.ci_hi, 1)}] & {f(r.q_value_bh, 3)} \\\\" for r in fdr.itertuples())
    _tab("tab_players.tex", "\\begin{tabular}{llrrrrrr}\n\\toprule\nPlayer & Main team & Shots & G & xG & G$-$xG & 95\\% CI & $q$ \\\\\n"
         "\\midrule\n" + rows.replace("Paris Saint-Germain", "PSG").replace("Evian Thonon Gaillard", "Evian TG")
         + "\n\\bottomrule\n\\end{tabular}\n")

    v = pd.read_csv(T / "rq3_finishing_verdicts.csv")
    lab = {"over": "CI $>0$ (over)", "under": "CI $<0$ (under)", "fdr_sig": "BH $q<0.05$"}
    rows = []
    for ent, E in [("player", "Players"), ("team", "Teams")]:
        for fl in lab:
            r = v[(v.entity == ent) & (v.flag == fl)].iloc[0]
            rows.append(f"{E} & {lab[fl]} & {r.observed} & {f(r.null_mean, 1)} & {n(r.null_p95)} & {f(r.p_excess, 2)} \\\\")
        if ent == "player":
            rows.append("\\midrule")
    _tab("tab_verdicts.tex", "\\begin{tabular}{llrrrr}\n\\toprule\n & Flag & Obs. & Null mean & Null 95th & $P_{\\text{null}}\\geq$obs \\\\\n"
         "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


# In the paper the caption replaces the in-figure title (suptitle) and, for the zone map, the footnote.
CROP = {"rq1_zone_conversion.png": ("top", "bottom"), "rq1_confounding_state.png": ("top",),
        "rq2_reliability.png": ("top",), "rq3_shap_importance.png": ("top",),
        "rq3_interaction_heatmaps.png": ("top",), "rq3_waterfalls.png": ("top",),
        "rq3_finishing_stability.png": ("top",)}


def _text_bands(img) -> list:
    """Row ranges (start, end) that contain anything other than the figure background."""
    a = np.asarray(img.convert("RGB")).astype(int)
    rows = (np.abs(a - a[3, 3]).max(axis=2) > 40).any(axis=1)
    edges = np.flatnonzero(np.diff(np.r_[0, rows.astype(int), 0]))
    return list(zip(edges[::2], edges[1::2]))


def crop_figure(src, dst, parts):
    from PIL import Image
    img = Image.open(src)
    b = _text_bands(img)
    top, bottom = 0, img.height
    if "top" in parts:                        # drop the first band (title), keep a small margin
        top = max(b[0][1] + 2, b[1][0] - 12)
    if "bottom" in parts:                     # drop the last band (footnote)
        bottom = min(b[-2][1] + 12, b[-1][0] - 2)
    img.crop((0, int(top), img.width, int(bottom))).save(dst, dpi=img.info.get("dpi", (200, 200)))


def copy_figures():
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    for fig in FIGS:
        if fig in CROP:
            crop_figure(PATHS["figures"] / fig, OUT / "figures" / fig, CROP[fig])
        else:
            shutil.copy2(PATHS["figures"] / fig, OUT / "figures" / fig)


def write_all():
    OUT.mkdir(parents=True, exist_ok=True)
    M = build_macros()
    lines = ["% AUTO-GENERATED by `python -m src.report_numbers` from report/tables/*.csv - do not edit."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()]
    (OUT / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    make_tables()
    copy_figures()
    # the Beamer slides (report/slide/slides.tex) use the same macros and figures as the paper
    slide = OUT.parent / "slide"
    (slide / "figs").mkdir(parents=True, exist_ok=True)
    shutil.copy2(OUT / "numbers.tex", slide / "numbers.tex")
    for fig in FIGS:
        shutil.copy2(OUT / "figures" / fig, slide / "figs" / fig)
    write_submit_slides(slide)
    return M


def write_submit_slides(slide: Path) -> Path | None:
    """Submission copy of the deck: slides.tex without the back-up appendix frames (kept for Q&A
    in the presenter's copy). Derived from slides.tex so the two can never drift apart."""
    src = slide / "slides.tex"
    if not src.exists():
        return None
    tex = src.read_text(encoding="utf-8")
    # cut at the \appendix COMMAND on its own line, not at a mention of it inside a comment
    parts = re.split(r"(?m)^[ \t]*\\appendix[ \t]*$", tex, maxsplit=1)
    head, tail = (parts[0], parts[1]) if len(parts) == 2 else (tex, "")
    if tail:
        head = head.rstrip()
        head = re.sub(r"\n%\s*-+\s*appendix\s*$", "", head)          # drop the section rule comment
        head += "\n\n\\end{document}\n"
    note = "% AUTO-GENERATED from slides.tex by `python -m src.report_numbers`: same deck without the appendix.\n"
    out = slide / "slides_submit.tex"
    out.write_text(note + head, encoding="utf-8")
    return out


# ------------------------------------------------------------------ gate 6a
def check_main(path=None) -> dict:
    """No hand-typed result numbers in main.tex: no decimals, no percentages, no thousands-separated
    integers outside the preamble / bibliography; every \\N... macro used is defined."""
    path = path or OUT / "main.tex"
    tex = path.read_text(encoding="utf-8")
    body = tex.split("\\begin{document}", 1)[1].split("\\begin{thebibliography}", 1)[0]
    body = re.sub(r"(?<!\\)%.*", "", body)                                # comments
    body = re.sub(r"\\(includegraphics|input|label|ref|eqref|cite)(\[[^\]]*\])?\{[^}]*\}", "", body)
    body = re.sub(r"\\(begin|end)\{[^}]*\}(\{[^}]*\})?", "", body)
    body = re.sub(r"width=[0-9.]+", "", body)
    body = re.sub(r"\\[()]|\$", "", body)            # inline-math delimiters must not hide a number
    decimals = re.findall(r"(?<![\w\\])\d+\.\d+", body)
    percents = [x for x in re.findall(r"\d+\s*\\%", body) if x != r"95\%"]   # "95% CI" is a label
    thousands = re.findall(r"\d{1,3},\d{3}", body)
    defined = set(re.findall(r"\\newcommand\{\\(N\w+)\}", (OUT / "numbers.tex").read_text(encoding="utf-8")))
    used = set(re.findall(r"\\(N[A-Z]\w*)", body))
    undefined = sorted(used - defined)
    # a macro name typed without its backslash prints literally (e.g. "NMinShotsPlayer" in a caption)
    bare = sorted({m for m in re.findall(r"(?<![\\\w])(N[A-Z]\w*)", body) if m in defined})
    return {"decimals": decimals, "percents": percents, "thousands": thousands, "undefined_macros": undefined,
            "bare_macros": bare, "macros_used": len(used),
            "ok": not (decimals or percents or thousands or undefined or bare)}


if __name__ == "__main__":
    if "--check" in sys.argv:
        r = check_main()
        print(r)
        sys.exit(0 if r["ok"] else 1)
    M = write_all()
    print(len(M), "macros written to", OUT / "numbers.tex")
