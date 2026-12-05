"""Run the whole pipeline end to end (raw CSV -> every table, figure and model).

    python run_all.py                  # all steps; Optuna resumes from models/optuna_xgb.db
                                       # (60 finished trials -> tuning is skipped, ~5 min total)
    python run_all.py --fresh          # delete the Optuna study first -> full re-tuning (~20 min)
    python run_all.py --from 5         # start at a given step (earlier outputs must exist)
    python run_all.py --notebooks      # also re-execute notebook/*.ipynb at the end
    python run_all.py --compare DIR    # quality gates also compare report/tables with snapshot DIR

Steps: 2.1 audit · 2.2-2.3 shot table · 2.4 split · 3 EDA (RQ1) · 5 tuning + CV (RQ2) ·
       6 calibration + test evaluation (RQ2) · 7 SHAP (RQ3) · 8 finishing (RQ3) ·
       10 paper numbers/tables · 9 quality gates (run last, they check everything).
"""
import subprocess
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402


def step_2_1():
    from src.data_loader import run_audit
    r = run_audit()
    print("   merged events:", r["shapes"]["merged"], "| dictionary mismatches:", r["dictionary_mismatch"])


def step_2_2():
    from src.features import build_shots
    feats, log = build_shots()
    print("   model shots:", feats.shape)


def step_2_4():
    from src.split import build_splits
    r = build_splits()
    print(r["by_split"] if isinstance(r, dict) and "by_split" in r else "   splits saved")


def step_3():
    from src.eda import make_figures, run_eda
    from src.overview_plots import data_profile, pipeline_diagram
    res = run_eda()
    make_figures(res)
    data_profile()        # data profiling & preparation figure
    pipeline_diagram()    # architecture diagram
    plt.close("all")


def step_5():
    import json
    from src.config import PATHS
    from src.models.plots import cv_comparison, optuna_history
    from src.models.xgb_model import run_step5
    r = run_step5()
    T = PATHS["tables"]
    cv_comparison(pd.read_csv(T / "rq2_cv_folds.csv"))
    optuna_history(pd.read_csv(T / "rq2_optuna_trials.csv"))
    plt.close("all")
    print("   params:", json.dumps(r["params"]))
    print(r["cv_summary"].round(5).to_string())


def step_6():
    from src.config import PATHS
    from src.evaluate import MODEL_ORDER, run_step6
    from src.models.plots import reliability_diagram, roc_pr_curves
    r = run_step6()
    xt = pd.read_parquet(PATHS["processed"] / "xg_test.parquet")
    preds = {k: xt[f"xg_{k}"].to_numpy() for k in MODEL_ORDER}
    reliability_diagram(pd.read_csv(PATHS["tables"] / "rq2_reliability_bins.csv"), preds)
    roc_pr_curves(xt.is_goal.to_numpy(), preds)
    plt.close("all")
    print("   chosen calibrator:", r["calib"]["chosen"])
    print(r["point"][["log_loss", "roc_auc", "ece", "xg_minus_goals_pct"]].astype(float).round(4).to_string())


def step_7():
    from src.explain import run_step7
    r = run_step7(recompute=True)
    plt.close("all")
    print(r["groups"].round(3).to_string())


def step_8():
    from src.finishing import run_step8
    r = run_step8(recompute=True)
    plt.close("all")
    print(r["verdicts"].round(2).to_string())


def step_10():
    from src.report_numbers import write_all
    m = write_all()
    print(f"   {len(m)} LaTeX macros + tables written to report/ieee/ (compile main.tex, e.g. on Overleaf)")


STEPS = [("2.1", "Load + audit raw data", step_2_1), ("2.2", "Shot table + features", step_2_2),
         ("2.4", "Season split + GroupKFold", step_2_4), ("3", "EDA (RQ1)", step_3),
         ("5", "Tuning + CV (RQ2)", step_5), ("6", "Calibration + test evaluation (RQ2)", step_6),
         ("7", "TreeSHAP (RQ3)", step_7), ("8", "Finishing re-rated (RQ3)", step_8),
         ("10", "Paper numbers + tables (IEEE)", step_10)]


def main(argv):
    start = argv[argv.index("--from") + 1] if "--from" in argv else STEPS[0][0]
    keys = [k for k, _, _ in STEPS]
    if start not in keys:
        sys.exit(f"--from must be one of {keys}")
    if "--fresh" in argv:
        db = ROOT / "models" / "optuna_xgb.db"
        if db.exists():
            db.unlink()
            print("deleted Optuna study -> full re-tuning")
    t_all = time.time()
    for key, name, fn in STEPS[keys.index(start):]:
        t0 = time.time()
        print(f"\n=== Step {key}: {name}", flush=True)
        fn()
        print(f"=== Step {key} done in {time.time() - t0:.0f}s", flush=True)

    print("\n=== Step 9: quality gates", flush=True)
    from src.quality import run_gates
    snap = Path(argv[argv.index("--compare") + 1]) if "--compare" in argv else None
    g = run_gates(snapshot=snap)
    pd.set_option("display.width", 250)
    print(g[["gate", "check", "value", "status"]].to_string(index=False))

    if "--notebooks" in argv:
        for nb in sorted((ROOT / "notebook").glob("*.ipynb")):
            print("executing", nb.name, flush=True)
            subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
                            "--inplace", str(nb), "--ExecutePreprocessor.timeout=3600"], check=True)
    print(f"\nTotal: {(time.time() - t_all) / 60:.1f} min")


if __name__ == "__main__":
    main(sys.argv[1:])
