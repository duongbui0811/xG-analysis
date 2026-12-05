"""Step 7 checks on the saved SHAP values (skipped until `python -m src.explain` has run)."""
import numpy as np
import pytest

from src.config import PATHS

SHAP_FILE = PATHS["processed"] / "shap_test.npz"
pytestmark = pytest.mark.skipif(not SHAP_FILE.exists(), reason="SHAP not computed yet (step 7)")


@pytest.fixture(scope="module")
def sh():
    from src.explain import load_shap
    return load_shap()


def test_shap_is_additive_and_matches_model(sh):
    """base + sum(SHAP) = model log-odds, and its sigmoid = predict_xg(method='raw')."""
    from src.explain import sigmoid
    from src.models.calibrate import predict_xg
    f = sh["base"] + sh["phi"].sum(1)
    assert np.abs(f - sh["margin"]).max() < 1e-4
    p = predict_xg(sh["test"].head(1000), method="raw")
    assert np.abs(sigmoid(f[:1000]) - p).max() < 1e-5


def test_interactions_sum_to_main_effects(sh):
    assert np.abs(sh["inter"].sum(2) - sh["phi"]).max() < 1e-4
    assert np.allclose(sh["inter"], sh["inter"].transpose(0, 2, 1), atol=1e-5)  # symmetric


def test_no_leakage_feature_explained(sh):
    from src.features import feature_columns
    assert sh["phi"].shape[1] == len(feature_columns())
    assert not {"shot_place", "shot_outcome"} & set(sh["X"].columns)
