"""Step 2.1: load raw CSVs, cast types, merge events <- ginf, save interim parquet, audit."""
import pandas as pd
from .config import PATHS

GINF_KEEP = ["id_odsp", "league", "season", "country", "date", "ht", "at", "fthg", "ftag"]
INT_CODES = ["event_type", "event_type2", "side", "shot_place", "shot_outcome", "location",
             "bodypart", "assist_method", "situation"]


def load_events() -> pd.DataFrame:
    ev = pd.read_csv(PATHS["raw"] / "events.csv", encoding="utf-8", encoding_errors="replace")
    for c in INT_CODES:
        ev[c] = ev[c].astype("Int16")
    for c in ["is_goal", "fast_break"]:
        ev[c] = ev[c].astype("int8")
    ev["time"] = ev["time"].astype("int16")
    return ev


def load_ginf() -> pd.DataFrame:
    g = pd.read_csv(PATHS["raw"] / "ginf.csv")
    g["season"] = g["season"].astype(int)
    g["date"] = pd.to_datetime(g["date"])
    return g


def merge(ev: pd.DataFrame, g: pd.DataFrame) -> pd.DataFrame:
    m = ev.merge(g[GINF_KEEP], on="id_odsp", how="left", validate="many_to_one")
    assert len(m) == len(ev), "merge changed row count"
    return m


def build_interim() -> pd.DataFrame:
    ev, g = load_events(), load_ginf()
    m = merge(ev, g)
    m.to_parquet(PATHS["interim"] / "events_merged.parquet", index=False)
    return m


def load_interim() -> pd.DataFrame:
    return pd.read_parquet(PATHS["interim"] / "events_merged.parquet")


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    return (df.isna().mean().mul(100).round(2).rename("pct_missing").to_frame()
            .assign(dtype=df.dtypes.astype(str)))


def goal_consistency(m: pd.DataFrame, g: pd.DataFrame) -> pd.DataFrame:
    """Compare sum(is_goal) per match vs fthg+ftag (ginf), only for matches present in events."""
    ev_goals = m.groupby("id_odsp")["is_goal"].sum().rename("ev_goals")
    gg = g.set_index("id_odsp").assign(ft_goals=lambda d: d.fthg + d.ftag)["ft_goals"]
    out = pd.concat([ev_goals, gg], axis=1, join="inner")
    out["match"] = out.ev_goals == out.ft_goals
    out["diff"] = out.ev_goals - out.ft_goals
    return out


def run_audit(save: bool = True) -> dict:
    """Run the full step-2.1 audit; returns dict of DataFrames and saves them to tables/."""
    from .codebook import CODEBOOK, verify_against_dictionary
    ev, g = load_events(), load_ginf()
    m = merge(ev, g)
    m.to_parquet(PATHS["interim"] / "events_merged.parquet", index=False)

    res = {"dictionary_mismatch": verify_against_dictionary(),
           "shapes": {"events": ev.shape, "ginf": g.shape, "merged": m.shape},
           "missing_events": missing_report(ev), "missing_ginf": missing_report(g)}

    freq = []
    for col in ["event_type", "location", "bodypart", "situation", "assist_method"]:
        base = m if col == "event_type" else m[m.event_type == 1]  # non-event_type cols: attempts only
        vc = base[col].value_counts(dropna=False).rename("n").reset_index()
        vc.columns = ["code", "n"]
        vc["label"] = vc["code"].map(CODEBOOK[col])
        vc["pct"] = (vc.n / vc.n.sum() * 100).round(2)
        vc.insert(0, "variable", col)
        freq.append(vc.sort_values("code"))
    res["freq"] = pd.concat(freq, ignore_index=True)

    res["unmatched_events"] = int(m["league"].isna().sum())
    res["matches_in_events"] = m.id_odsp.nunique()
    res["matches_in_ginf"] = len(g)
    res["season_league"] = (m.drop_duplicates("id_odsp").pivot_table(
        index="season", columns="league", values="id_odsp", aggfunc="count", fill_value=0))
    res["season_league"]["TOTAL"] = res["season_league"].sum(axis=1)
    shots = m[m.event_type == 1]
    res["season_shots"] = shots.groupby("season").agg(shots=("is_goal", "size"), goals=("is_goal", "sum"),
                                                       conv=("is_goal", "mean")).round(4)
    gc = goal_consistency(m, g)
    res["goal_consistency"] = gc
    res["goal_match_rate"] = float(gc["match"].mean())

    if save:
        t = PATHS["tables"]
        res["missing_events"].to_csv(t / "audit_missing_events.csv")
        res["freq"].to_csv(t / "audit_code_freq.csv", index=False)
        res["season_league"].to_csv(t / "audit_season_league.csv")
        res["season_shots"].to_csv(t / "audit_season_shots.csv")
        gc["diff"].value_counts().sort_index().to_csv(t / "audit_goal_consistency.csv")
    return res
