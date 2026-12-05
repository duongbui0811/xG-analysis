"""Match-state correctness: synthetic unit test + 3 hand-checked real matches + text cross-check."""
import pandas as pd
import pytest

from src.data_loader import load_interim
from src.features import (add_context, add_score_state, validate_score_state_with_text)


@pytest.fixture(scope="module")
def events():
    return load_interim()


def test_score_state_synthetic():
    # home scores at 2, away own goal (credited to home, side=1) at 4, away scores at 6
    ev = pd.DataFrame({
        "id_odsp": ["m"] * 7, "sort_order": range(1, 8),
        "side":    [1, 2, 1, 2, 1, 2, 1],
        "is_goal": [0, 0, 1, 0, 1, 0, 0],
    })
    ev.loc[5, "is_goal"] = 1  # away goal at sort_order 6
    out = add_score_state(ev).set_index("sort_order")
    # the goal-scoring shot itself must see the score BEFORE it
    assert out.loc[3, "score_diff_raw"] == 0
    assert out.loc[4, "score_diff_raw"] == -1          # away shot, home leads 1-0
    assert out.loc[5, "score_diff_raw"] == 1           # home (own-goal credit) before: 1-0
    assert out.loc[6, "score_diff_raw"] == -2          # away shot at 2-0
    assert out.loc[7, "score_diff_raw"] == 1           # home shot at 2-1
    assert out.loc[7, "match_state"] == "leading"


# Hand-checked against commentary text (see docs/steps/step_2.2-2.3_features.md)
HAND_CHECKED = {
    # Dortmund 3-1 Hamburg: goals at sort 14, 27, 51 (BVB) and 93 (HSV)
    "UFot0hit/": {1: 0, 14: 0, 15: 1, 27: 1, 35: 2, 51: 2, 59: 3, 93: -3, 94: -2},
    # Nancy 1-1 Lille, Nancy's equaliser is an own goal by a Lille player (sort 83)
    "WQGN5NXn/": {4: 0, 67: 0, 68: 1, 83: -1, 96: 0},
    # Eibar 1-1 Granada, Granada's goal is mis-typed as event_type 3 (Foul) at sort 7
    "rZAJjbxD/": {7: 0, 12: 1, 45: -1, 50: 0},
}


@pytest.mark.parametrize("match_id", list(HAND_CHECKED))
def test_score_state_hand_checked(events, match_id):
    ev = add_score_state(events[events.id_odsp == match_id]).set_index("sort_order")
    for sort_order, expected in HAND_CHECKED[match_id].items():
        assert ev.loc[sort_order, "score_diff_raw"] == expected, (match_id, sort_order)


def test_score_state_matches_commentary(events):
    v = validate_score_state_with_text(add_score_state(events))
    assert len(v) > 20000
    # residual mismatches = source swaps the order of 2 goals scored in the same minute (~0.3%)
    assert v.ok.mean() >= 0.995


def test_context_features():
    s = pd.DataFrame({"time": [0, 15, 16, 45, 46, 90, 98], "side": [1, 2, 1, 2, 1, 2, 1],
                      "fast_break": [1, 0, 0, 0, 0, 1, 0], "situation": [1, 3, 1, 4, 2, 2, 1]})
    out = add_context(s)
    assert out.time_bin.tolist() == ["0-15", "0-15", "16-30", "31-45+", "46-60", "76-90+", "76-90+"]
    assert out.is_home.tolist() == [1, 0, 1, 0, 1, 0, 1]
    # fast_break takes precedence over set piece
    assert out.play_pattern.tolist() == ["fast_break", "set_piece", "open_play", "set_piece",
                                         "set_piece", "fast_break", "open_play"]
