"""Reproduce every figure and number in the report.

    python run_all.py

Figures go to figures/, numbers to results/*.json.  Takes a few minutes.
"""
import runpy
import sys
import time
from pathlib import Path

EXP = Path(__file__).resolve().parent / "experiments"
SCRIPTS = [
    "exp1_regression.py",
    "exp2_error_decomposition.py",
    "exp3_paths.py",
    "exp4_weak_continuity.py",
    "exp5_mixture.py",
    "exp6_robot.py",
]

if __name__ == "__main__":
    sys.path.insert(0, str(EXP))
    for name in SCRIPTS:
        print(f"\n=== {name} ===", flush=True)
        t0 = time.time()
        runpy.run_path(str(EXP / name), run_name="__main__")
        print(f"--- done in {time.time() - t0:.0f}s", flush=True)
