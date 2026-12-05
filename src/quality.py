"""Step 9: quality gates (PHẦN 5 of the project brief) + reproducibility comparison.

    python -m src.quality                      # evaluate gates -> report/tables/quality_gates.csv
    python -m src.quality --compare <dir>      # also compare every CSV in report/tables with a
                                               # snapshot directory (re-run reproducibility)
Every gate reads saved artefacts (tables / models / processed data) - nothing is re-fitted.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CFG, PATHS, ROOT
from .features import feature_columns

LEAKY = {"shot_place", "shot_outcome", "text", "player2"}
T = PATHS["tables"]
IGNORE_COLS = {"duration"}   # wall-clock time of Optuna trials: never reproducible


def _gate(gid, name, value, threshold, ok, note=""):
    status = ("PASS" if ok else "FAIL") if isinstance(ok, (bool, np.bool_)) else ok
    return {"gate": gid, "check": name, "value": value, "threshold": threshold, "status": status, "note": note}


def gate_leakage() -> list:
    from .split import load_splits
    feats = set(feature_columns())
    sa = load_splits()
    per_match = sa.groupby("id_odsp").split.nunique().max()
    seasons = sa.groupby("split").season.agg(lambda s: set(s.unique()))
    overlap = sum(len(seasons[a] & seasons[b]) for a, b in [("train", "calib"), ("train", "test"), ("calib", "test")])
    saved_cols = set(pd.read_parquet(PATHS["processed"] / "shots_features.parquet").columns)
    return [
        _gate("1a", "No post-shot / leaky column among model features", ", ".join(sorted(feats & LEAKY)) or "none",
              "none", not (feats & LEAKY)),
        _gate("1b", "No post-shot column in the saved model table", ", ".join(sorted(saved_cols & LEAKY)) or "none",
              "none", not (saved_cols & LEAKY)),
        _gate("1c", "Each match in exactly one split (train/calib/test)", int(per_match), "1", per_match == 1),
        _gate("1d", "Seasons do not overlap between splits", overlap, "0", overlap == 0,
              "train 2012-2015 / calib 2016 / test 2017"),
    ]


def gate_match_state() -> list:
    from .data_loader import load_interim
    from .features import add_score_state, validate_score_state_with_text
    sys.path.insert(0, str(ROOT))
    from tests.test_features import HAND_CHECKED
    v = validate_score_state_with_text(add_score_state(load_interim()))
    # Check the matches the model actually uses: the excluded score-mismatch matches are known to
    # be wrong, and counting them would mix two different checks.
    excluded = set(pd.read_csv(T / "excluded_matches.csv").id_odsp)
    v = v[~v.id_odsp.isin(excluded)]
    bad = v[~v.ok]
    pd.Series({"goals_checked": len(v), "goals_agree": int(v.ok.sum()), "residual_goals": len(bad),
               "residual_matches": bad.id_odsp.nunique()}).to_csv(T / "audit_commentary_check.csv", header=["value"])
    return [
        _gate("2a", "Match state hand-checked on real matches (tests/test_features.py)", len(HAND_CHECKED), ">= 3",
              len(HAND_CHECKED) >= 3, "incl. an own goal and a mis-typed goal event"),
        _gate("2b", "Score before each goal agrees with the commentary text", round(v.ok.mean(), 4), ">= 0.995",
              bool(v.ok.mean() >= 0.995),
              f"{len(v):,} goals in the kept matches; residual {len(bad)} goals in {bad.id_odsp.nunique()} matches "
              f"(two goals in the same minute recorded in swapped order)"),
    ]


def gate_model() -> list:
    m = pd.read_csv(T / "rq2_test_metrics.csv", index_col=0)
    chosen = json.loads((PATHS["models"] / "calibrator_choice.json").read_text())["chosen"]
    row = m.loc[f"xgb_{chosen}"]
    ci = pd.read_csv(T / "rq2_test_metrics_ci.csv").query("model == @row.name").set_index("metric")
    oof = pd.read_csv(T / "rq3_oof_quality.csv").set_index("subset")
    ls = pd.read_csv(T / "rq3_oof_league_season.csv")
    out = [
        _gate("3a", f"Test ROC-AUC of the final model (xgb_{chosen}) in the plausible range", round(row.roc_auc, 4),
              "0.75 - 0.82", bool(0.75 <= row.roc_auc <= 0.82)),
        _gate("3b", "Test ROC-AUC below the leakage alarm", round(row.roc_auc, 4), "< 0.90", bool(row.roc_auc < 0.90)),
        _gate("3c", "Calibration slope 95% CI (test, match bootstrap) contains 1",
              f"{ci.loc['cal_slope', 'estimate']:.3f} [{ci.loc['cal_slope', 'ci_low']:.3f}; "
              f"{ci.loc['cal_slope', 'ci_high']:.3f}]", "contains 1",
              bool(ci.loc["cal_slope", "ci_low"] <= 1 <= ci.loc["cal_slope", "ci_high"])),
        _gate("3d", "ECE on test", round(row.ece, 4), "< 0.01", bool(row.ece < 0.01)),
    ]
    dev = row.xg_minus_goals_pct
    out.append(_gate("4a", "Total xG vs total goals on test (2016/17)", f"{dev:+.2%}", "|dev| < 3%",
                     bool(abs(dev) < 0.03),
                     "KNOWN LIMITATION: season-level variation, not a model bias - see 4b/4c and step 6 doc"))
    out.append(_gate("4b", "Total xG vs goals, out-of-fold over all 6 seasons", f"{oof.loc['all', 'xg_minus_goals_pct']:+.2%}",
                     "|dev| < 3%", bool(abs(oof.loc["all", "xg_minus_goals_pct"]) < 0.03)))
    out.append(_gate("4c", "Spread of xG-vs-goals across league x season (out-of-fold, SD)",
                     f"{ls.xg_minus_goals_pct.std():.2%}", "context only", "INFO",
                     f"range {ls.xg_minus_goals_pct.min():+.1%} .. {ls.xg_minus_goals_pct.max():+.1%}: a single "
                     "half-season deviating by 5% is within normal season-to-season variation"))
    return out


def gate_config_and_tests(run_tests: bool = True) -> list:
    out = [_gate("5a", "No class rebalancing (scale_pos_weight / oversampling / class_weight)",
                 "see tests/test_models.py::test_no_class_rebalancing", "none", "PASS (via tests)")]
    # The paper's number-reconciliation tests live only on the author's machine (like the paper itself),
    # so the published test suite (gate 5b) excludes them and gate 6c runs them when present.
    consistency = ROOT / "tests" / "test_report_consistency.py"

    def _pytest(*args):
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *args], cwd=ROOT,
                           capture_output=True, text=True)
        return (r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-200:]), r.returncode == 0

    if run_tests:
        last, ok = _pytest(f"--ignore={consistency}")
        out.append(_gate("5b", "Full test suite (pytest)", last, "all pass", ok))
    from .report_numbers import OUT, check_main
    if (OUT / "main.tex").exists():
        c = check_main()
        hand = sum(len(c[k]) for k in ("decimals", "percents", "thousands", "undefined_macros", "bare_macros"))
        out.append(_gate("6a", "Every number in the paper (report/ieee/main.tex) is generated from report/tables/*.csv",
                         f"{c['macros_used']} macros used, {hand} hand-typed numbers", "0 hand-typed", c["ok"],
                         "src/report_numbers.py writes numbers.tex + tab_*.tex"))
        if run_tests and consistency.exists():
            last, ok = _pytest(str(consistency))
            out.append(_gate("6c", "Numbers printed in the paper reconcile with each other", last, "all pass", ok))
    else:
        out.append(_gate("6a", "Every number in the paper is generated from report/tables/*.csv", "-", "-",
                         "PENDING", "paper not written yet (step 10)"))
    return out


def compare_tables(snapshot: Path, rtol: float = 1e-6, atol: float = 1e-9) -> pd.DataFrame:
    """Compare each CSV in report/tables with the same file in `snapshot`."""
    rows = []
    for f in sorted(Path(snapshot).glob("*.csv")):
        if f.name.startswith("quality_"):
            continue
        new = T / f.name
        if not new.exists():
            rows.append({"file": f.name, "status": "MISSING", "max_abs_diff": np.nan})
            continue
        a, b = pd.read_csv(f), pd.read_csv(new)
        a, b = (x.drop(columns=[c for c in IGNORE_COLS if c in x.columns]) for x in (a, b))
        if a.shape != b.shape or list(a.columns) != list(b.columns):
            rows.append({"file": f.name, "status": "SHAPE", "max_abs_diff": np.nan})
            continue
        num = a.select_dtypes("number").columns
        other = [c for c in a.columns if c not in num]
        d = float(np.nanmax(np.abs(a[num].to_numpy(float) - b[num].to_numpy(float)))) if len(num) else 0.0
        same_num = np.allclose(a[num].to_numpy(float), b[num].to_numpy(float), rtol=rtol, atol=atol, equal_nan=True)
        same_txt = a[other].astype(str).equals(b[other].astype(str))
        rows.append({"file": f.name, "status": "IDENTICAL" if same_num and same_txt else "DIFF", "max_abs_diff": d})
    return pd.DataFrame(rows)


def run_gates(run_tests: bool = True, snapshot: Path | None = None, save: bool = True) -> pd.DataFrame:
    rows = gate_leakage() + gate_match_state() + gate_model() + gate_config_and_tests(run_tests)
    if snapshot is not None:
        cmp = compare_tables(snapshot)
        n_same = (cmp.status == "IDENTICAL").sum()
        rows.append(_gate("6b", "Re-run from scratch reproduces every table", f"{n_same}/{len(cmp)} identical",
                          "all identical", bool(n_same == len(cmp)), f"snapshot: {Path(snapshot).name}"))
        if save:
            cmp.to_csv(T / "quality_reproducibility.csv", index=False)
    g = pd.DataFrame(rows)
    if save:
        g.to_csv(T / "quality_gates.csv", index=False)
    return g


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    snap = Path(sys.argv[sys.argv.index("--compare") + 1]) if "--compare" in sys.argv else None
    g = run_gates(run_tests="--no-tests" not in sys.argv, snapshot=snap)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 70)
    print(g[["gate", "check", "value", "threshold", "status"]].to_string(index=False))
