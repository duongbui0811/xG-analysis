"""Baselines: constant rate, location-only logistic, full logistic regression (one-hot + scaling)."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ..config import RANDOM_STATE
from .common import CAT, NUM


def make_logreg(cat=CAT, num=NUM) -> Pipeline:
    """One-hot categoricals (all levels; L2 handles the redundancy), standardise numerics.
    class_weight=None: we want calibrated probabilities, not balanced classes."""
    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), list(cat)),
                             ("num", StandardScaler(), list(num))])
    clf = LogisticRegression(C=1.0, max_iter=3000, class_weight=None, random_state=RANDOM_STATE)
    return Pipeline([("pre", pre), ("clf", clf)])


def fit_predict_constant(X_tr, y_tr, X_va, y_va):
    """Predict the training goal rate for every shot: the 'no information' reference."""
    return np.full(len(X_va), y_tr.mean())


def fit_predict_logreg_location(X_tr, y_tr, X_va, y_va):
    """Simplest xG: probability depends on the pitch zone only."""
    m = make_logreg(cat=["location"], num=[]).fit(X_tr, y_tr)
    return m.predict_proba(X_va)[:, 1]


def fit_predict_logreg(X_tr, y_tr, X_va, y_va):
    m = make_logreg().fit(X_tr, y_tr)
    return m.predict_proba(X_va)[:, 1]
