"""Step 6 / RQ2: post-hoc calibration of the raw XGBoost probabilities.

Calibrators are fitted on the CALIB season only (never seen by XGBoost):
  isotonic - IsotonicRegression(out_of_bounds="clip"), monotone step function
  platt    - logistic regression on logit(p_raw)  ("sigmoid" in config)
The calibrator used by predict_xg() is CHOSEN by GroupKFold CV inside calib (log loss),
so the test season is never used to make a choice.
"""
import json
import pickle

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from ..config import CFG, PATHS, RANDOM_STATE
from ..evaluate import ece, metrics
from .common import load_model_data, xy

CLIP = tuple(CFG["calibration"]["prob_clip"])
CHOICE_FILE = PATHS["models"] / "calibrator_choice.json"


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class Identity:
    name = "raw"

    def fit(self, p, y):
        return self

    def predict(self, p):
        return np.asarray(p, dtype=float)


class Platt:
    """p_cal = sigmoid(a + b * logit(p_raw)); unpenalised so a, b are the MLE."""
    name = "platt"

    def fit(self, p, y):
        self.lr = LogisticRegression(penalty=None, max_iter=1000).fit(logit(p).reshape(-1, 1), y)
        self.a, self.b = float(self.lr.intercept_[0]), float(self.lr.coef_[0, 0])
        return self

    def predict(self, p):
        return self.lr.predict_proba(logit(p).reshape(-1, 1))[:, 1]


class Isotonic:
    """Monotone step function; output clipped to CLIP because a step can be exactly 0 or 1."""
    name = "isotonic"

    def fit(self, p, y):
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p, y)
        return self

    def predict(self, p):
        return np.clip(self.iso.predict(p), *CLIP)


CALIBRATORS = {"raw": Identity, "platt": Platt, "isotonic": Isotonic}


def choose_calibrator(p_calib, y_calib, groups) -> pd.DataFrame:
    """GroupKFold (by match) inside calib: fit each calibrator on 4/5, score on 1/5."""
    gkf = GroupKFold(n_splits=CFG["calibration"]["n_cv_folds_calib"], shuffle=True,
                     random_state=RANDOM_STATE)
    rows = []
    for k, (a, b) in enumerate(gkf.split(p_calib, groups=groups)):
        for name, cls in CALIBRATORS.items():
            q = cls().fit(p_calib[a], y_calib[a]).predict(p_calib[b])
            m = metrics(y_calib[b], q)
            rows.append({"calibrator": name, "fold": k, "log_loss": m["log_loss"], "brier": m["brier"],
                         "ece": ece(y_calib[b], q)})
    return pd.DataFrame(rows)


def fit_calibrators(save: bool = True) -> dict:
    from .xgb_model import load_xgb
    df = load_model_data()
    calib = df[df.split == "calib"]
    X, y = xy(calib)
    p_raw = load_xgb().predict_proba(X)[:, 1]
    cv = choose_calibrator(p_raw, y, calib.id_odsp.to_numpy())
    cv_sum = cv.groupby("calibrator", sort=False)[["log_loss", "brier", "ece"]].mean()
    chosen = cv_sum.log_loss.idxmin()
    fitted = {n: cls().fit(p_raw, y) for n, cls in CALIBRATORS.items()}
    if save:
        for n in ("platt", "isotonic"):
            with open(PATHS["models"] / f"calibrator_{n}.pkl", "wb") as f:
                pickle.dump(fitted[n], f)
        CHOICE_FILE.write_text(json.dumps({"chosen": chosen, "rule": "lowest mean log loss, 5-fold GroupKFold inside calib",
                                           "platt_a": fitted["platt"].a, "platt_b": fitted["platt"].b}, indent=2))
        cv.to_csv(PATHS["tables"] / "rq2_calibrator_cv_on_calib.csv", index=False)
    return {"cv": cv, "cv_summary": cv_sum, "chosen": chosen, "fitted": fitted, "p_raw_calib": p_raw}


def load_calibrator(name: str):
    if name == "raw":
        return Identity()
    with open(PATHS["models"] / f"calibrator_{name}.pkl", "rb") as f:
        return pickle.load(f)


def chosen_calibrator() -> str:
    return json.loads(CHOICE_FILE.read_text())["chosen"]


def predict_xg(df: pd.DataFrame, method: str | None = None) -> np.ndarray:
    """Final xG for a model-format shot table (categoricals as in load_model_data()).
    method: 'raw' | 'platt' | 'isotonic'; default = the calibrator chosen on calib."""
    from ..features import feature_columns
    from .xgb_model import load_xgb
    p = load_xgb().predict_proba(df[feature_columns()])[:, 1]
    return load_calibrator(method or chosen_calibrator()).predict(p)
