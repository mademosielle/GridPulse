"""End-to-end smoke test on generated data: forecast, insights, submission checks."""
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def run(*a):
    subprocess.run([sys.executable, *map(str, a)], check=True, cwd=ROOT)


def test_end_to_end(tmp_path):
    data, out = tmp_path / "s2", tmp_path / "out"
    run(ROOT / "scripts/make_synthetic.py", "--out", data, "--meters", "12")
    run(ROOT / "scripts/train_forecast.py", "--data", data, "--out", out,
        "--team", "T", "--sample-frac", "0.3")
    run(ROOT / "scripts/build_insights.py", "--data", data, "--out", out)
    sub = pd.read_parquet(out / "T_S2_predictions.parquet")
    truth = pd.read_parquet(data / "_answers/test_truth.parquet")
    assert len(sub) == len(truth)
    assert list(sub.columns) == ["METER_CODE", "INTERVAL_END_TIME", "pred_kwh_import"]
    assert (out / "segments.csv").exists() and (out / "insights_meta.json").exists()
