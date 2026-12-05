"""Steps 2.2-2.3: build the shot table, add contextual features, apply leakage guard."""
import numpy as np
import pandas as pd

from .codebook import (EVENT_ATTEMPT, EVENT2_OWN_GOAL, LOC_NOT_RECORDED, LOC_PENALTY,
                       SITUATION_FREE_KICK)
from .config import CFG, PATHS

TARGET = "is_goal"
ID_COLS = ["id_odsp", "id_event", "sort_order", "season", "date", "player", "event_team", "opponent"]
# Post-shot or free-text columns: never allowed in the feature matrix.
LEAKAGE_COLS = ["shot_place", "shot_outcome", "text", "player2", "player_in", "player_out", "event_type2"]

TIME_BINS = [-1, 15, 30, 45, 60, 75, np.inf]
TIME_LABELS = ["0-15", "16-30", "31-45+", "46-60", "61-75", "76-90+"]
SET_PIECE_SITUATIONS = {2, 3, 4}  # Set piece, Corner, Free kick
SCORE_CLIP = 3


def feature_columns() -> list:
    f = CFG["features"]
    return f["categorical"] + f["binary"] + f["numeric"]


def add_score_state(events: pd.DataFrame) -> pd.DataFrame:
    """Score before each event, from the acting team's perspective.

    Goals are counted over ALL events with is_goal == 1 (incl. own goals, which are credited to
    the benefiting team via `side`, and 5 goals mis-typed as event_type 3). The event's own goal
    is excluded (cumsum minus self), so a shot's score_diff is the state *before* the shot.
    """
    ev = events.sort_values(["id_odsp", "sort_order"]).copy()
    home_goal = ((ev.is_goal == 1) & (ev.side == 1)).astype(int)
    away_goal = ((ev.is_goal == 1) & (ev.side == 2)).astype(int)
    ev["home_before"] = home_goal.groupby(ev.id_odsp).cumsum() - home_goal
    ev["away_before"] = away_goal.groupby(ev.id_odsp).cumsum() - away_goal
    sign = np.where(ev.side == 1, 1, -1)
    ev["score_diff_raw"] = (ev.home_before - ev.away_before) * sign
    ev["score_diff"] = ev.score_diff_raw.clip(-SCORE_CLIP, SCORE_CLIP).astype(int)
    ev["match_state"] = np.select([ev.score_diff > 0, ev.score_diff < 0], ["leading", "trailing"], "drawing")
    return ev


def add_context(shots: pd.DataFrame) -> pd.DataFrame:
    s = shots.copy()
    s["time_bin"] = pd.cut(s.time, TIME_BINS, labels=TIME_LABELS).astype(str)
    s["is_home"] = (s.side == 1).astype(int)
    s["play_pattern"] = np.select(
        [s.fast_break == 1, s.situation.isin(SET_PIECE_SITUATIONS)], ["fast_break", "set_piece"], "open_play")
    return s


def filter_shots(ev: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Keep real attempts; drop own goals and unrecorded locations (except direct free kicks).
    Returns (shots, filter log)."""
    log = {}
    att = ev[ev.event_type == EVENT_ATTEMPT]
    log["attempts"] = len(att)
    log["attempt_goals"] = int(att.is_goal.sum())
    # .eq(...).fillna(False): nullable Int columns give <NA> on compare, and ~<NA> would drop rows
    og = att.event_type2.eq(EVENT2_OWN_GOAL).fillna(False).astype(bool)
    log["own_goals_dropped"] = int(og.sum())
    att = att[~og]
    # Location 19 = "Not recorded". All 737 direct free-kick GOALS sit here (their commentary has
    # no zone), so drop only the non-free-kick ones; free kicks are handled as a separate type.
    nr = att.location.eq(LOC_NOT_RECORDED).fillna(False).astype(bool)
    fk = att.situation.eq(SITUATION_FREE_KICK).fillna(False).astype(bool)
    log["not_recorded_fk_kept"] = int((nr & fk).sum())
    nr = nr & ~fk
    log["not_recorded_dropped"] = int(nr.sum())
    log["not_recorded_goals_dropped"] = int(att[nr].is_goal.sum())
    shots = att[~nr].copy()
    return shots, log


def goal_mismatch_matches(ev: pd.DataFrame) -> pd.DataFrame:
    """Matches whose goals counted from the event log (is_goal by side) differ from the official
    final score in ginf (fthg / ftag), checked PER TEAM. In such matches the reconstructed score,
    hence match_state, is unreliable. reason:
      duplicated  - more goals in the log than official (events recorded twice)
      missing     - fewer goals in the log than official (events missing from the log)
      wrong_side  - same total, but a goal (own goal) credited to the wrong team
    `text_scores` = score written in the commentary after each logged goal, in log order."""
    goal = ev.is_goal == 1
    per = (ev.assign(h=goal & (ev.side == 1), a=goal & (ev.side == 2))
             .groupby("id_odsp").agg(league=("league", "first"), season=("season", "first"),
                                     date=("date", "first"), home=("ht", "first"), away=("at", "first"),
                                     fthg=("fthg", "first"), ftag=("ftag", "first"),
                                     log_home=("h", "sum"), log_away=("a", "sum"), n_events=("id_event", "size")))
    bad = per[(per.log_home != per.fthg) | (per.log_away != per.ftag)].copy()
    diff = (bad.log_home + bad.log_away) - (bad.fthg + bad.ftag)
    bad["reason"] = np.select([diff > 0, diff < 0], ["duplicated", "missing"], "wrong_side")
    g = ev[goal & ev.id_odsp.isin(bad.index)].sort_values(["id_odsp", "sort_order"])
    x = g.text.str.extract(SCORE_RE)
    bad["text_scores"] = (x[1].fillna("?") + "-" + x[3].fillna("?")).groupby(g.id_odsp).agg(" > ".join)
    return bad.reset_index().sort_values(["reason", "league", "id_odsp"]).reset_index(drop=True)


def _summarise(shots: pd.DataFrame, log: dict) -> None:
    log["shots_all"] = len(shots)
    log["goals_all"] = int(shots.is_goal.sum())
    log["conv_all"] = round(shots.is_goal.mean(), 4)
    pen = shots.location == LOC_PENALTY
    log["penalties"] = int(pen.sum())
    log["penalty_goals"] = int(shots.loc[pen, "is_goal"].sum())
    log["penalty_conv"] = round(shots.loc[pen, "is_goal"].mean(), 4)
    dfk = shots.situation == SITUATION_FREE_KICK
    log["direct_free_kicks"] = int(dfk.sum())
    log["direct_free_kick_goals"] = int(shots.loc[dfk, "is_goal"].sum())
    log["direct_free_kick_conv"] = round(shots.loc[dfk, "is_goal"].mean(), 4)


def leakage_guard(df: pd.DataFrame) -> pd.DataFrame:
    """Return ID + feature + target columns only; assert no leakage column survives."""
    feats = feature_columns()
    bad = set(feats) & (set(LEAKAGE_COLS) | {TARGET})
    assert not bad, f"leakage columns in feature list: {bad}"
    extra = ["league", "play_pattern", "score_diff_raw"] + CFG["features"].get("descriptive", [])
    cols = list(dict.fromkeys(ID_COLS + extra + feats + [TARGET]))
    return df[cols].copy()


def model_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """X (features only) and y, for modelling code."""
    X = df[feature_columns()].copy()
    assert not set(X.columns) & set(LEAKAGE_COLS + [TARGET])
    return X, df[TARGET].astype(int)


def build_shots(events: pd.DataFrame | None = None, save: bool = True) -> tuple[pd.DataFrame, dict]:
    """Full step 2.2-2.3. Saves shots.parquet (all real shots incl. penalties and direct free kicks,
    for reporting), shots_features.parquet (model set: open play + corners/set pieces, without
    penalties / direct free kicks per config, leakage-guarded)
    and excluded_matches.csv (matches dropped when drop_goal_mismatch_matches)."""
    from .data_loader import load_interim
    ev = add_score_state(events if events is not None else load_interim())
    shots, log = filter_shots(ev)
    excluded = goal_mismatch_matches(ev)
    log["mismatch_matches"] = len(excluded)
    if CFG.get("drop_goal_mismatch_matches", False):
        drop = shots.id_odsp.isin(excluded.id_odsp)
        log["mismatch_shots_dropped"] = int(drop.sum())
        log["mismatch_goals_dropped"] = int(shots[drop].is_goal.sum())
        shots = shots[~drop].copy()
    _summarise(shots, log)
    shots = add_context(shots)
    for c in ["location", "bodypart", "situation", "assist_method", "side"]:
        shots[c] = shots[c].astype(int)

    model = shots
    if CFG["exclude_penalties"]:
        model = model[model.location != LOC_PENALTY]
    if CFG.get("exclude_direct_free_kicks", False):
        model = model[model.situation != SITUATION_FREE_KICK]
    feats = leakage_guard(model).reset_index(drop=True)
    log["model_shots"] = len(feats)
    log["model_goals"] = int(feats.is_goal.sum())
    log["model_conv"] = round(feats.is_goal.mean(), 4)

    if save:
        shots.drop(columns=["text"]).to_parquet(PATHS["processed"] / "shots.parquet", index=False)
        feats.to_parquet(PATHS["processed"] / "shots_features.parquet", index=False)
        pd.Series(log).to_csv(PATHS["tables"] / "features_filter_log.csv", header=["value"])
        excluded.to_csv(PATHS["tables"] / "excluded_matches.csv", index=False)
    return feats, log


def load_shot_features() -> pd.DataFrame:
    return pd.read_parquet(PATHS["processed"] / "shots_features.parquet")


# ---------- validation helpers (used by tests / notebook) ----------
SCORE_RE = r"(?:^Goal!\s+|\.\s+)([^.]*?) (\d+), ([^.]*?) (\d+)\."


def validate_score_state_with_text(ev_state: pd.DataFrame) -> pd.DataFrame:
    """For goal events, the commentary text gives the score AFTER the goal ('Home a, Away b').
    Check home_before + home_goal == a and away_before + away_goal == b."""
    g = ev_state[ev_state.is_goal == 1].copy()
    x = g.text.str.extract(SCORE_RE)
    g["txt_home"] = pd.to_numeric(x[1])
    g["txt_away"] = pd.to_numeric(x[3])
    g = g.dropna(subset=["txt_home"])
    g["ok"] = ((g.home_before + (g.side == 1)) == g.txt_home) & ((g.away_before + (g.side == 2)) == g.txt_away)
    return g
