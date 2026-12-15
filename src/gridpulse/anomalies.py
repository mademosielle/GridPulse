"""Unusual consumption: transparent rules first, Isolation Forest for what rules miss.

Rules (each one explainable to a field engineer in a sentence):
  * flatline     - long run of identical non-zero readings (stuck register / comms)
  * zero_run     - long run of zero import not covered by a power-fail event
  * spike        - slot far above the meter's own 99th percentile
  * level_shift  - last 14 days' mean differs sharply from the 56 days before

Isolation Forest scores meter-days on a small, interpretable feature vector, ranked
by score so analysts review the top-N rather than a hard threshold.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from . import config as C


def _runs(mask: pd.Series):
    grp = (mask != mask.shift()).cumsum()
    return mask.groupby(grp).transform("size").where(mask, 0)


def rule_flags(ls: pd.DataFrame, outages: pd.DataFrame | None = None,
               flat_slots=48, zero_slots=288, spike_mult=3.0, spike_min_slots=5,
               shift_ratio=0.5) -> pd.DataFrame:
    """Defaults were set on the official data (15 Dec 2026). Over 13 months of 15-min
    readings, the earlier 4 h flatline / 12 h zero-run limits flagged 56% of meters,
    mostly shops closed overnight. Now: 12 h of identical non-zero readings, 3 days of
    zero import with no power-fail event, 5+ spike slots, or a 50% level shift."""
    out = []
    for m, g in ls.dropna(subset=[C.TARGET]).groupby(C.KEY_METER, sort=False):
        y = g[C.TARGET]
        same = y.eq(y.shift()) & y.gt(0)
        zero = y.le(0)
        if outages is not None and len(outages):
            o = outages[outages["meter"] == m]
            if len(o):
                st = g["start"].to_numpy()
                cov = np.zeros(len(g), bool)
                for s, e in zip(o["s"].to_numpy(), o["e"].to_numpy()):
                    cov |= (st >= s) & (st < e)
                zero = zero & ~pd.Series(cov, index=g.index)
        q99 = y.quantile(0.99)
        tail = g["start"] >= g["start"].max() - pd.Timedelta(days=14)
        prev = (~tail) & (g["start"] >= g["start"].max() - pd.Timedelta(days=70))
        a, b = y[tail].mean(), y[prev].mean()
        out.append({
            C.KEY_METER: m,
            "flatline_max_slots": int(_runs(same).max()),
            "zero_run_max_slots": int(_runs(zero).max()),
            "spike_slots": int((y > spike_mult * max(q99, 1e-6)).sum()),
            "level_shift": float((a - b) / b) if b and b > 0 else np.nan,
        })
    f = pd.DataFrame(out)
    f["flag_flatline"] = f["flatline_max_slots"] >= flat_slots
    f["flag_zero_run"] = f["zero_run_max_slots"] >= zero_slots
    f["flag_spike"] = f["spike_slots"] >= spike_min_slots
    f["flag_level_shift"] = f["level_shift"].abs() >= shift_ratio
    return f


def meter_day_features(ls: pd.DataFrame) -> pd.DataFrame:
    h = ls.dropna(subset=[C.TARGET]).assign(day=lambda d: d["start"].dt.normalize(),
                                            hour=lambda d: d["start"].dt.hour)
    g = h.groupby([C.KEY_METER, "day"])[C.TARGET]
    f = pd.DataFrame({"kwh": g.sum(), "peak": g.max(), "zeros": g.apply(lambda s: (s <= 0).mean()),
                      "slots": g.size()})
    night = h[h["hour"].isin([0, 1, 2, 3, 4])].groupby([C.KEY_METER, "day"])[C.TARGET].sum()
    f["night_share"] = (night / f["kwh"].replace(0, np.nan)).reindex(f.index)
    base = f.groupby(level=0)["kwh"].transform("median").replace(0, np.nan)
    f["kwh_vs_own_median"] = f["kwh"] / base
    f["peak_to_mean"] = f["peak"] / (f["kwh"] / f["slots"]).replace(0, np.nan)
    return f.replace([np.inf, -np.inf], np.nan)


def isolation_forest(f: pd.DataFrame, contamination="auto", seed=0) -> pd.Series:
    cols = ["kwh_vs_own_median", "peak_to_mean", "zeros", "night_share"]
    X = f[cols].fillna(f[cols].median())
    iso = IsolationForest(n_estimators=300, contamination=contamination, random_state=seed)
    iso.fit(X)
    return pd.Series(-iso.score_samples(X), index=f.index, name="anomaly_score")
