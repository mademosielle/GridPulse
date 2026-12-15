"""Score a predictions file against a truth file (synthetic answers or your own holdout).

    python scripts/score.py PRED.parquet TRUTH.parquet
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gridpulse import config as C  # noqa: E402
from gridpulse.metrics import report  # noqa: E402

p = pd.read_parquet(sys.argv[1])
t = pd.read_parquet(sys.argv[2])
k = [C.KEY_METER, C.KEY_TIME]
m = t.merge(p, on=k, how="left")
print("missing predictions:", int(m[C.PRED].isna().sum()), "| extra rows:", len(p) - len(m))
print(report(m[C.TARGET], m[C.PRED].fillna(0)))
