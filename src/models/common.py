"""Shared design-matrix preparation and cross-validation loop for every model."""
import numpy as np
import pandas as pd

from ..config import CFG
from ..evaluate import metrics
from ..features import TARGET, feature_columns
from ..split import shots_with_split, train_folds

CAT = CFG["features"]["categorical"]
NUM = CFG["features"]["binary"] + CFG["features"]["numeric"]


def load_model_data() -> pd.DataFrame:
    """Model shot table + split/fold, categorical columns as pandas `category` with FIXED levels
    (taken from the whole model table - labels are not used, so no leakage) so that train,
    calib and test always share the same category codes."""
    df = shots_with_split()
    for c in CAT:
        levels = sorted(df[c].unique())
        df[c] = pd.Categorical(df[c], categories=levels)
    train_levels = {c: set(df.loc[df.split == "train", c].unique()) for c in CAT}
    for c in CAT:
        unseen = set(df[c].cat.categories) - train_levels[c]
        assert not unseen, f"{c}: levels never seen in train {unseen}"
    return df


def xy(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    X = df[feature_columns()]
    return X, df[TARGET].to_numpy().astype(int)


def cross_validate(df_train: pd.DataFrame, fit_predict, name: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Run fit_predict(X_tr, y_tr, X_va, y_va) -> p_va over the stored folds.
    Returns per-fold metrics and out-of-fold predictions (aligned with df_train rows)."""
    X, y = xy(df_train)
    oof = np.full(len(y), np.nan)
    rows = []
    for k, (tr, va) in enumerate(train_folds(df_train)):
        p = fit_predict(X.iloc[tr], y[tr], X.iloc[va], y[va])
        oof[va] = p
        rows.append({"model": name, "fold": k, **metrics(y[va], p)})
    assert not np.isnan(oof).any()
    return pd.DataFrame(rows), oof
