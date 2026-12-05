"""Step 5 / RQ2: XGBoost xG model - Optuna tuning on the stored GroupKFold folds (mean log loss,
early stopping), fair CV comparison with the baselines, final refit on all of train.

Run:  python -m src.models.xgb_model          (tuning resumes from models/optuna_xgb.db)
"""
import json
import pickle
import time

import numpy as np
import optuna
import pandas as pd
from xgboost import XGBClassifier

from ..config import CFG, PATHS, RANDOM_STATE
from ..evaluate import metrics, summarise_folds
from ..features import TARGET
from .baseline import (fit_predict_constant, fit_predict_logreg, fit_predict_logreg_location,
                       make_logreg)
from .common import cross_validate, load_model_data, xy

XGB_FIXED = dict(objective="binary:logistic", eval_metric="logloss", tree_method="hist",
                 enable_categorical=True, max_cat_to_onehot=1, random_state=RANDOM_STATE,
                 n_jobs=-1)  # NO scale_pos_weight: we want probabilities, not balanced classes
MAX_TREES = 3000
EARLY_STOP = 100
STUDY_NAME = "xgb_logloss"
STUDY_DB = f"sqlite:///{(PATHS['models'] / 'optuna_xgb.db').as_posix()}"
PARAMS_FILE = PATHS["models"] / "xgb_params.json"


def suggest_params(trial: optuna.Trial) -> dict:
    s = CFG["xgb_search"]
    return {
        "max_depth": trial.suggest_int("max_depth", *s["max_depth"]),
        "learning_rate": trial.suggest_float("learning_rate", *s["learning_rate"], log=True),
        "min_child_weight": trial.suggest_float("min_child_weight", *s["min_child_weight"], log=True),
        "subsample": trial.suggest_float("subsample", *s["subsample"]),
        "colsample_bytree": trial.suggest_float("colsample_bytree", *s["colsample_bytree"]),
        "reg_lambda": trial.suggest_float("reg_lambda", *s["reg_lambda"]),
    }


def _objective(df_train: pd.DataFrame):
    from ..split import train_folds
    X, y = xy(df_train)
    folds = list(train_folds(df_train))

    def objective(trial):
        params = suggest_params(trial)
        losses, iters = [], []
        for k, (tr, va) in enumerate(folds):
            m = XGBClassifier(**XGB_FIXED, **params, n_estimators=MAX_TREES,
                              early_stopping_rounds=EARLY_STOP)
            m.fit(X.iloc[tr], y[tr], eval_set=[(X.iloc[va], y[va])], verbose=False)
            losses.append(m.best_score)
            iters.append(m.best_iteration + 1)
            trial.report(float(np.mean(losses)), k)
            if trial.should_prune():
                raise optuna.TrialPruned()
        trial.set_user_attr("best_iterations", iters)
        trial.set_user_attr("fold_logloss", losses)
        return float(np.mean(losses))
    return objective


def tune(df_train: pd.DataFrame, n_trials: int | None = None) -> optuna.Study:
    """TPE search (seeded) + median pruner; resumable from the sqlite study."""
    n_trials = n_trials or CFG["xgb_search"]["n_trials"]
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        study_name=STUDY_NAME, storage=STUDY_DB, load_if_exists=True, direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=1))
    done = len([t for t in study.trials if t.state in (optuna.trial.TrialState.COMPLETE,
                                                         optuna.trial.TrialState.PRUNED)])
    remaining = max(0, n_trials - done)
    t0 = time.time()

    def log(study, trial):
        print(f"trial {trial.number:3d} {trial.state.name:8s} value={trial.value}  "
              f"best={study.best_value:.5f}  elapsed={time.time() - t0:.0f}s", flush=True)
    if remaining:
        study.optimize(_objective(df_train), n_trials=remaining, callbacks=[log])
    return study


def final_params(study: optuna.Study) -> dict:
    """Best trial's hyper-parameters; n_estimators = mean early-stopping iteration over folds."""
    best = study.best_trial
    p = dict(best.params)
    p["n_estimators"] = int(round(np.mean(best.user_attrs["best_iterations"])))
    return p


def make_xgb(params: dict) -> XGBClassifier:
    return XGBClassifier(**XGB_FIXED, **params)


def fit_predict_xgb_factory(params: dict):
    """Fixed n_estimators, no early stopping on the validation fold -> CV score is directly
    comparable with the logistic baselines (no peeking at the validation labels)."""
    def fit_predict(X_tr, y_tr, X_va, y_va):
        return make_xgb(params).fit(X_tr, y_tr).predict_proba(X_va)[:, 1]
    return fit_predict


def trials_table(study: optuna.Study) -> pd.DataFrame:
    t = study.trials_dataframe(attrs=("number", "value", "state", "params", "duration", "user_attrs"))
    t.columns = [c.replace("params_", "").replace("user_attrs_", "") for c in t.columns]
    return t


# ---------------------------------------------------------------- sensitivity
def sensitivity_mismatch_matches(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Refit on train WITH the shots of the 25 goal-mismatch matches (their match_state may be
    wrong) and compare with the clean model on the clean calib set."""
    from ..data_loader import load_interim
    from ..features import build_shots
    old = CFG.get("drop_goal_mismatch_matches", False)
    CFG["drop_goal_mismatch_matches"] = False
    try:
        feats_all, _ = build_shots(load_interim(), save=False)
    finally:
        CFG["drop_goal_mismatch_matches"] = old
    excluded = set(pd.read_csv(PATHS["tables"] / "excluded_matches.csv").id_odsp)
    extra = feats_all[feats_all.id_odsp.isin(excluded)
                      & feats_all.season.isin(CFG["split"]["train_seasons"])].copy()
    for c in df.select_dtypes("category").columns:
        extra[c] = pd.Categorical(extra[c], categories=df[c].cat.categories)
    train = df[df.split == "train"]
    calib = df[df.split == "calib"]
    Xc, yc = xy(calib)
    rows, preds = [], {}
    for name, tr in [("clean (25 matches dropped)", train),
                     ("with mismatch matches", pd.concat([train, extra], ignore_index=True))]:
        X, y = xy(tr)
        p = make_xgb(params).fit(X, y).predict_proba(Xc)[:, 1]
        preds[name] = p
        rows.append({"train_variant": name, "train_shots": len(tr), "train_goals": int(y.sum()),
                     **metrics(yc, p)})
    out = pd.DataFrame(rows)
    a, b = preds.values()
    out["max_abs_diff_vs_clean"] = [0.0, float(np.max(np.abs(a - b)))]
    out["mean_abs_diff_vs_clean"] = [0.0, float(np.mean(np.abs(a - b)))]
    out["extra_shots_added"] = [0, len(extra)]
    return out


# ---------------------------------------------------------------- full step
def run_step5(n_trials: int | None = None, save: bool = True) -> dict:
    df = load_model_data()
    train = df[df.split == "train"].reset_index(drop=True)

    study = tune(train, n_trials)
    params = final_params(study)
    print("final params:", params, flush=True)

    fold_rows, oof = [], {}
    for name, fp in [("constant", fit_predict_constant),
                     ("logreg_location", fit_predict_logreg_location),
                     ("logreg", fit_predict_logreg),
                     ("xgboost", fit_predict_xgb_factory(params))]:
        fm, o = cross_validate(train, fp, name)
        fold_rows.append(fm)
        oof[name] = o
        print(name, fm[["log_loss", "roc_auc"]].mean().round(5).to_dict(), flush=True)
    folds = pd.concat(fold_rows, ignore_index=True)
    cv = summarise_folds(folds)

    X, y = xy(train)
    logreg = make_logreg().fit(X, y)
    xgb = make_xgb(params).fit(X, y)
    sens = sensitivity_mismatch_matches(df, params)

    res = {"study": study, "params": params, "cv_folds": folds, "cv_summary": cv,
           "oof": train[["id_event", "id_odsp", "fold", TARGET]].assign(**{f"p_{k}": v for k, v in oof.items()}),
           "sensitivity": sens, "logreg": logreg, "xgb": xgb}
    if save:
        xgb.save_model(PATHS["models"] / "xgb_raw.json")
        with open(PATHS["models"] / "logreg.pkl", "wb") as f:
            pickle.dump(logreg, f)
        PARAMS_FILE.write_text(json.dumps(params, indent=2))
        trials_table(study).to_csv(PATHS["tables"] / "rq2_optuna_trials.csv", index=False)
        folds.to_csv(PATHS["tables"] / "rq2_cv_folds.csv", index=False)
        cv.to_csv(PATHS["tables"] / "rq2_cv_summary.csv")
        sens.to_csv(PATHS["tables"] / "rq2_sensitivity_mismatch.csv", index=False)
        res["oof"].to_parquet(PATHS["processed"] / "oof_train.parquet", index=False)
    return res


def load_xgb() -> XGBClassifier:
    m = XGBClassifier()
    m.load_model(PATHS["models"] / "xgb_raw.json")
    return m


def load_logreg():
    with open(PATHS["models"] / "logreg.pkl", "rb") as f:
        return pickle.load(f)


if __name__ == "__main__":
    r = run_step5()
    pd.set_option("display.width", 200)
    print(r["cv_summary"].round(5))
    print(r["sensitivity"].round(5))
