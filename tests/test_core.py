"""Unit tests on tiny hand-made frames (no real data)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gridpulse import config as C, intervals, io, scenarios as S  # noqa: E402
from gridpulse.metrics import wape  # noqa: E402


def test_wape():
    assert wape([1, 1, 2], [1, 1, 2]) == 0
    assert abs(wape([2, 2], [1, 3]) - 0.5) < 1e-12


def test_outage_pairing():
    t = pd.to_datetime(["2026-01-01 10:00", "2026-01-01 10:30", "2026-01-02 08:00",
                        "2026-01-05 00:00"])
    ev = pd.DataFrame({"meter": ["A", "A", "A", "B"], "descr": "Power Failure",
                       "cat": ["Occurrence", "Restoration", "Occurrence", "Occurrence"], "t": t})
    o = io.outages(ev)
    assert len(o) == 3
    assert o.iloc[0]["e"] == pd.Timestamp("2026-01-01 10:30") and o.iloc[0]["restored"]
    # unrestored occurrences are capped
    assert (o.iloc[1]["e"] - o.iloc[1]["s"]) == pd.Timedelta(hours=C.PF_MAX_HOURS)


def _toy_ls(days=3, meters=("A", "B")):
    start = pd.date_range("2026-03-01", periods=days * 96, freq="15min")
    rows = []
    for m in meters:
        y = 0.1 + 0.2 * ((start.hour >= 18) & (start.hour < 22))
        rows.append(pd.DataFrame({C.KEY_METER: m, "start": start, C.TARGET: y}))
    return pd.concat(rows, ignore_index=True)


def test_scenario_conserves_energy_and_cuts_peak():
    ls = _toy_ls()
    sc = S.Scenario("t", 0.2, (18, 19, 20, 21), (10, 11, 12, 13))
    res = S.summary(S.apply(ls, sc))
    assert abs(res["energy_balance_kwh"]) < 1e-3
    assert res["peak_reduction_kw"] > 0


def test_conformal_coverage_on_exchangeable_noise():
    rng = np.random.default_rng(0)
    n = 20000
    p = rng.uniform(0.5, 2, n); scale = np.ones(n); da = rng.uniform(0, 31, n)
    y = p + rng.normal(0, 0.3, n)
    q = intervals.calibrate(y[: n // 2], p[: n // 2], scale[: n // 2], pd.Series(da[: n // 2]), 0.1)
    lo, hi = intervals.interval(p[n // 2:], scale[n // 2:], pd.Series(da[n // 2:]), q)
    assert abs(intervals.coverage(y[n // 2:], lo, hi) - 0.9) < 0.02
