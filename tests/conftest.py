import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import PATHS  # noqa: E402

# Tests that read the event data or the shot table. The repository ships without data (Kaggle
# files are too large and rebuilt locally), so on a fresh clone these are skipped instead of erroring.
DATA_FILES = [PATHS["interim"] / "events_merged.parquet", PATHS["processed"] / "shots_features.parquet",
              PATHS["processed"] / "shots.parquet"]
DATA_FIXTURES = {"events", "shots", "train"}
DATA_TESTS = {"test_not_recorded_only_direct_free_kicks_kept", "test_predict_xg_matches_chosen_calibrator"}


def pytest_collection_modifyitems(config, items):
    if all(f.exists() for f in DATA_FILES):
        return
    skip = pytest.mark.skip(reason="needs data: put the Kaggle files in data/raw/ and run `python run_all.py`")
    for item in items:
        if DATA_FIXTURES & set(getattr(item, "fixturenames", ())) or item.originalname in DATA_TESTS:
            item.add_marker(skip)
