"""Step 2.4: time split by season (train / calib / test) + GroupKFold by match on train.

Output: data/processed/splits/split_assignment.parquet - one row per model shot:
    id_event, id_odsp, season, league, is_goal, split ("train"/"calib"/"test"), fold (0..k-1 on
    train, -1 elsewhere). Modelling code joins on id_event or uses the helpers below.
"""
import pandas as pd
from sklearn.model_selection import GroupKFold

from .config import CFG, PATHS, RANDOM_STATE
from .features import TARGET, load_shot_features

SPLIT_ORDER = ["train", "calib", "test"]
SPLIT_DIR = PATHS["processed"] / "splits"
SPLIT_FILE = SPLIT_DIR / "split_assignment.parquet"


def season_to_split() -> dict:
    s = CFG["split"]
    m = {}
    for name, key in [("train", "train_seasons"), ("calib", "calib_seasons"), ("test", "test_seasons")]:
        for season in s[key]:
            assert season not in m, f"season {season} assigned twice in config"
            m[season] = name
    return m


def assign_splits(df: pd.DataFrame) -> pd.DataFrame:
    """Add `split` (by season) and `fold` (GroupKFold by id_odsp, train only)."""
    m = season_to_split()
    missing = set(df.season.unique()) - set(m)
    assert not missing, f"seasons not assigned to any split: {missing}"
    out = df[["id_event", "id_odsp", "season", "league", TARGET]].copy()
    out["split"] = out.season.map(m)
    out["fold"] = -1
    tr = out.index[out.split == "train"]
    # shuffle=True: groups are dealt to folds in random order (seeded), not by sorted id
    gkf = GroupKFold(n_splits=CFG["split"]["n_folds"], shuffle=True, random_state=RANDOM_STATE)
    for k, (_, va) in enumerate(gkf.split(tr, groups=out.loc[tr, "id_odsp"])):
        out.loc[tr[va], "fold"] = k
    return out


def summarise(sa: pd.DataFrame, by) -> pd.DataFrame:
    t = sa.groupby(by, sort=False).agg(seasons=("season", lambda s: ",".join(map(str, sorted(s.unique())))),
                                       matches=("id_odsp", "nunique"), shots=(TARGET, "size"),
                                       goals=(TARGET, "sum"), goal_rate=(TARGET, "mean"))
    t["share_shots"] = t.shots / t.shots.sum()
    return t


def build_splits(save: bool = True) -> dict:
    df = load_shot_features()
    sa = assign_splits(df)
    res = {
        "assignment": sa,
        "by_split": summarise(sa, "split").loc[SPLIT_ORDER],
        "by_season": summarise(sa, "season").sort_index(),
        "by_fold": summarise(sa[sa.split == "train"], "fold").sort_index(),
        "league_share": pd.crosstab(sa.split, sa.league, normalize="index").loc[SPLIT_ORDER],
        "league_rate": pd.crosstab(sa.split, sa.league, values=sa[TARGET], aggfunc="mean").loc[SPLIT_ORDER],
    }
    if save:
        SPLIT_DIR.mkdir(parents=True, exist_ok=True)
        sa.to_parquet(SPLIT_FILE, index=False)
        for k in ["by_split", "by_season", "by_fold", "league_share", "league_rate"]:
            res[k].to_csv(PATHS["tables"] / f"split_{k}.csv")
    return res


# ---------- helpers for modelling code ----------
def load_splits() -> pd.DataFrame:
    return pd.read_parquet(SPLIT_FILE)


def shots_with_split() -> pd.DataFrame:
    """Model shot table with `split` and `fold` attached (row order kept)."""
    df = load_shot_features()
    sa = load_splits()[["id_event", "split", "fold"]]
    out = df.merge(sa, on="id_event", how="left", validate="one_to_one")
    assert out.split.notna().all() and len(out) == len(df)
    return out


def train_folds(train: pd.DataFrame):
    """Yield (train_idx, valid_idx) positional indices from the stored `fold` column."""
    folds = train.fold.to_numpy()
    for k in sorted(set(folds)):
        yield (folds != k).nonzero()[0], (folds == k).nonzero()[0]
