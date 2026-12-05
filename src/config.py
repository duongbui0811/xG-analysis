"""Load config.yaml once and expose CFG + resolved absolute paths."""
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]

with open(ROOT / "config.yaml", encoding="utf-8") as f:
    CFG = yaml.safe_load(f)

RANDOM_STATE = CFG["random_state"]
PATHS = {k: ROOT / v for k, v in CFG["paths"].items()}
for _p in PATHS.values():
    _p.mkdir(parents=True, exist_ok=True)
