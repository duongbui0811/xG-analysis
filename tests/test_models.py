"""Step 5 checks on the saved models (skipped until `python -m src.models.xgb_model` has run)."""
import json

import numpy as np
import pytest

from src.config import PATHS
from src.features import feature_columns

XGB_FILE = PATHS["models"] / "xgb_raw.json"
pytestmark = pytest.mark.skipif(not XGB_FILE.exists(), reason="models not trained yet (step 5)")


@pytest.fixture(scope="module")
def train():
    from src.models.common import load_model_data
    df = load_model_data()
    return df[df.split == "train"]


def test_no_class_rebalancing():
    from src.models.xgb_model import XGB_FIXED, load_logreg
    params = json.loads((PATHS["models"] / "xgb_params.json").read_text())
    assert "scale_pos_weight" not in params and "scale_pos_weight" not in XGB_FIXED
    assert load_logreg().named_steps["clf"].class_weight is None


def test_models_use_only_feature_columns(train):
    from src.models.xgb_model import load_xgb
    assert list(load_xgb().get_booster().feature_names) == feature_columns()


def test_predictions_are_probabilities_matching_base_rate(train):
    from src.models.common import xy
    from src.models.xgb_model import load_logreg, load_xgb
    X, y = xy(train)
    for m in (load_xgb(), load_logreg()):
        p = m.predict_proba(X)[:, 1]
        assert ((p > 0) & (p < 1)).all()
        assert abs(p.mean() - y.mean()) < 0.005  # log-loss models reproduce the base rate


# ---------------------------------------------------------------- step 6
CAL_FILE = PATHS["models"] / "calibrator_choice.json"
needs_cal = pytest.mark.skipif(not CAL_FILE.exists(), reason="calibrators not fitted yet (step 6)")


@needs_cal
def test_calibrators_monotone_and_bounded():
    from src.models.calibrate import load_calibrator
    grid = np.linspace(0.001, 0.95, 500)
    for name in ("platt", "isotonic"):
        q = load_calibrator(name).predict(grid)
        assert ((q > 0) & (q < 1)).all()
        assert (np.diff(q) >= -1e-12).all(), f"{name} not monotone"


@needs_cal
def test_predict_xg_matches_chosen_calibrator():
    from src.models.calibrate import chosen_calibrator, predict_xg
    from src.models.common import load_model_data
    df = load_model_data()
    s = df[df.split == "test"].head(500)
    assert chosen_calibrator() in {"raw", "platt", "isotonic"}
    p = predict_xg(s)
    assert len(p) == len(s) and ((p > 0) & (p < 1)).all()


@needs_cal
def test_test_auc_is_plausible_no_leakage():
    """Quality gate: zone-based xG AUC is typically 0.75-0.82; > 0.9 would signal leakage."""
    import pandas as pd
    m = pd.read_csv(PATHS["tables"] / "rq2_test_metrics.csv", index_col=0)
    assert m.roc_auc.between(0.70, 0.90).all()
