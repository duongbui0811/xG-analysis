"""Code -> label maps, transcribed from data/raw/dictionary.txt (source of truth)."""
import re
from .config import PATHS

EVENT_TYPE = {0: "Announcement", 1: "Attempt", 2: "Corner", 3: "Foul", 4: "Yellow card",
              5: "Second yellow card", 6: "Red card", 7: "Substitution", 8: "Free kick won",
              9: "Offside", 10: "Hand ball", 11: "Penalty conceded"}
EVENT_TYPE2 = {12: "Key Pass", 13: "Failed through ball", 14: "Sending off", 15: "Own goal"}
SIDE = {1: "Home", 2: "Away"}
SHOT_PLACE = {1: "Bit too high", 2: "Blocked", 3: "Bottom left corner", 4: "Bottom right corner",
              5: "Centre of the goal", 6: "High and wide", 7: "Hits the bar", 8: "Misses to the left",
              9: "Misses to the right", 10: "Too high", 11: "Top centre of the goal",
              12: "Top left corner", 13: "Top right corner"}
SHOT_OUTCOME = {1: "On target", 2: "Off target", 3: "Blocked", 4: "Hit the bar"}
LOCATION = {1: "Attacking half", 2: "Defensive half", 3: "Centre of the box", 4: "Left wing",
            5: "Right wing", 6: "Difficult angle and long range", 7: "Difficult angle on the left",
            8: "Difficult angle on the right", 9: "Left side of the box",
            10: "Left side of the six yard box", 11: "Right side of the box",
            12: "Right side of the six yard box", 13: "Very close range", 14: "Penalty spot",
            15: "Outside the box", 16: "Long range", 17: "More than 35 yards",
            18: "More than 40 yards", 19: "Not recorded"}
BODYPART = {1: "right foot", 2: "left foot", 3: "head"}
ASSIST_METHOD = {0: "None", 1: "Pass", 2: "Cross", 3: "Headed pass", 4: "Through ball"}
SITUATION = {1: "Open play", 2: "Set piece", 3: "Corner", 4: "Free kick"}

CODEBOOK = {"event_type": EVENT_TYPE, "event_type2": EVENT_TYPE2, "side": SIDE,
            "shot_place": SHOT_PLACE, "shot_outcome": SHOT_OUTCOME, "location": LOCATION,
            "bodypart": BODYPART, "assist_method": ASSIST_METHOD, "situation": SITUATION}

LOC_NOT_RECORDED = 19
LOC_PENALTY = 14
EVENT_ATTEMPT = 1
EVENT2_OWN_GOAL = 15
SITUATION_FREE_KICK = 4  # direct free kick; its GOALS are always logged with location 19


def parse_dictionary(path=None) -> dict:
    """Parse dictionary.txt into {section: {code: label}}."""
    path = path or PATHS["raw"] / "dictionary.txt"
    out, section = {}, None
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if not line.strip():
            continue
        m = re.match(r"^(\d+)\t(.+)$", line)
        if m and section:
            out[section][int(m.group(1))] = m.group(2).strip()
        else:
            section = line.strip()
            out[section] = {}
    return out


def verify_against_dictionary() -> list:
    """Return list of mismatches between CODEBOOK and dictionary.txt (empty = OK)."""
    parsed = parse_dictionary()
    issues = []
    for name, mapping in CODEBOOK.items():
        if parsed.get(name) != mapping:
            issues.append(name)
    return issues


def label(df, col):
    """Return a Series of labels for a coded column."""
    return df[col].map(CODEBOOK[col])
