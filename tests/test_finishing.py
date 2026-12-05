"""Step 8 checks on the out-of-fold xG (skipped until `python -m src.finishing` has run)."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src.config import CFG, PATHS

OOF_FILE = PATHS["processed"] / "xg_oof_all.parquet"
pytestmark = pytest.mark.skipif(not OOF_FILE.exists(), reason="OOF xG not computed yet (step 8)")


@pytest.fixture(scope="module")
def oof():
    return pd.read_parquet(OOF_FILE)


def test_oof_is_grouped_by_match_and_complete(oof):
    """Every shot has an OOF xG, and all shots of one match sit in the same held-out fold."""
    assert oof.xg.notna().all() and oof.xg.between(0, 1).all()
    assert (oof.groupby("id_odsp").oof_fold.nunique() == 1).all()
    assert oof.id_event.is_unique and len(oof) == len(pd.read_parquet(PATHS["processed"] / "shots_features.parquet"))


def test_oof_totals_and_auc_plausible(oof):
    assert abs(oof.xg.sum() / oof.is_goal.sum() - 1) < 0.02
    assert 0.70 < roc_auc_score(oof.is_goal, oof.xg) < 0.90       # > 0.9 would mean leakage


def test_adjusted_xg_matches_goals_in_every_league_season(oof):
    g = oof.groupby(["league", "season"])
    assert np.allclose(g.xg_adj.sum(), g.is_goal.sum(), atol=1e-3)


def test_entity_table_arithmetic():
    t = pd.read_csv(PATHS["tables"] / "rq3_player_finishing.csv")
    assert (t.shots >= CFG["finishing"]["min_shots_player"]).all()
    assert np.allclose(t.g_minus_xg, t.goals - t.xg)
    assert ((t.ci_lo <= t.g_minus_xg) & (t.g_minus_xg <= t.ci_hi)).all()
    assert set(t.verdict) <= {"over", "under", "n.s."}
