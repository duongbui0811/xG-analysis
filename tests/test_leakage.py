"""Leakage guards on the feature table (and on splits once step 2.4 has produced them)."""
import pandas as pd
import pytest

from src.codebook import LOC_NOT_RECORDED, LOC_PENALTY, SITUATION_FREE_KICK
from src.config import CFG, PATHS
from src.features import LEAKAGE_COLS, TARGET, feature_columns, load_shot_features, model_matrix

FORBIDDEN = {"shot_place", "shot_outcome", "is_goal", "text", "player2"}


@pytest.fixture(scope="module")
def shots():
    return load_shot_features()


def test_feature_list_has_no_leakage():
    assert not FORBIDDEN & set(feature_columns())


def test_model_matrix_has_no_leakage(shots):
    X, y = model_matrix(shots)
    assert not FORBIDDEN & set(X.columns)
    assert len(X) == len(y) and set(y.unique()) <= {0, 1}


def test_saved_table_has_no_post_shot_columns(shots):
    assert not (set(LEAKAGE_COLS) - {"event_type2"}) & set(shots.columns)


def test_shot_filter(shots):
    assert not shots.location.isin([LOC_NOT_RECORDED]).any()
    if CFG["exclude_penalties"]:
        assert not shots.location.isin([LOC_PENALTY]).any()
    if CFG.get("exclude_direct_free_kicks", False):
        assert not shots.situation.isin([SITUATION_FREE_KICK]).any()
    assert shots[feature_columns() + [TARGET]].notna().all().all()
    assert shots.id_event.is_unique


def test_no_own_goals_in_shots(shots):
    ev = pd.read_parquet(PATHS["interim"] / "events_merged.parquet", columns=["id_event", "event_type2"])
    own_goal_ids = set(ev.loc[ev.event_type2 == 15, "id_event"])
    assert own_goal_ids and not own_goal_ids & set(shots.id_event)


SPLIT_DIR = PATHS["processed"] / "splits"
needs_splits = pytest.mark.skipif(not (SPLIT_DIR / "split_assignment.parquet").exists(),
                                  reason="splits not built yet (step 2.4)")


@needs_splits
def test_splits_disjoint_by_match_and_season():
    sa = pd.read_parquet(SPLIT_DIR / "split_assignment.parquet")
    groups = {k: g for k, g in sa.groupby("split")}
    for a in groups:
        for b in groups:
            if a < b:
                assert not set(groups[a].id_odsp) & set(groups[b].id_odsp), (a, b)
                assert not set(groups[a].season) & set(groups[b].season), (a, b)


@needs_splits
def test_splits_cover_model_set_and_folds_grouped(shots):
    """Every model shot has exactly one split; CV folds exist only on train and never split a match."""
    sa = pd.read_parquet(SPLIT_DIR / "split_assignment.parquet")
    assert len(sa) == len(shots) and set(sa.id_event) == set(shots.id_event)
    assert set(sa.split) == {"train", "calib", "test"}
    for name, key in [("train", "train_seasons"), ("calib", "calib_seasons"), ("test", "test_seasons")]:
        assert set(sa.loc[sa.split == name, "season"]) <= set(CFG["split"][key])
    tr = sa[sa.split == "train"]
    assert set(tr.fold) == set(range(CFG["split"]["n_folds"]))
    assert (sa.loc[sa.split != "train", "fold"] == -1).all()
    assert tr.groupby("id_odsp").fold.nunique().max() == 1


def test_goal_mismatch_matches_excluded(shots):
    """Every retained match: goals counted from the event log equal the official score, per team."""
    if not CFG.get("drop_goal_mismatch_matches", False):
        pytest.skip("drop_goal_mismatch_matches is off")
    excluded = pd.read_csv(PATHS["tables"] / "excluded_matches.csv")
    assert len(excluded) > 0 and not set(excluded.id_odsp) & set(shots.id_odsp)
    ev = pd.read_parquet(PATHS["interim"] / "events_merged.parquet",
                         columns=["id_odsp", "side", "is_goal", "fthg", "ftag"])
    ev = ev[ev.id_odsp.isin(set(shots.id_odsp))]
    g = ev.is_goal == 1
    per = ev.assign(h=g & (ev.side == 1), a=g & (ev.side == 2)).groupby("id_odsp").agg(
        h=("h", "sum"), a=("a", "sum"), fthg=("fthg", "first"), ftag=("ftag", "first"))
    assert ((per.h == per.fthg) & (per.a == per.ftag)).all()


def test_not_recorded_only_direct_free_kicks_kept():
    """In the full shot table, location 19 may only remain for direct free kicks (their goals
    are always logged without a zone) - and those must not reach the model set."""
    all_shots = pd.read_parquet(PATHS["processed"] / "shots.parquet")
    nr = all_shots[all_shots.location == LOC_NOT_RECORDED]
    assert (nr.situation == SITUATION_FREE_KICK).all()
    fk = all_shots[all_shots.situation == SITUATION_FREE_KICK]
    assert fk.is_goal.sum() > 0  # free-kick goals are no longer silently dropped
