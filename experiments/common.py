"""Parameters shared by all Gaussian experiments."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flowreg import style  # noqa: E402

M = 2.0   # target mean
S = 0.5   # target standard deviation
SEED = 20261210


def dump(name, obj):
    style.RES_DIR.mkdir(exist_ok=True)
    with open(style.RES_DIR / f"{name}.json", "w") as f:
        json.dump(obj, f, indent=2)
