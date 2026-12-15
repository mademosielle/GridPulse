"""Transparent demand-shifting scenario engine.

A scenario says: "for meters in group G, move X% of the energy used in source hours S
into target hours T, spread in proportion to their existing use in T". Energy is
conserved per meter per day, so the scenario changes *when* energy is used, not how
much. The output compares the aggregate curve before and after: peak kW, peak hour,
load factor and energy moved. Every number traces back to a line of arithmetic, which
is the point: a utility planner must be able to check it by hand.

kW from 15-min kWh: kW = kWh / 0.25.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config as C

KW_PER_KWH_SLOT = 60 / C.SLOT_MINUTES


@dataclass
class Scenario:
    name: str
    shift_frac: float               # share of source-hour energy that moves (0..1)
    source_hours: tuple[int, ...]   # hours of day energy is moved away from
    target_hours: tuple[int, ...]   # hours of day energy is moved into
    groups: tuple[str, ...] | None = None   # which segments/tariffs take part (None = all)
    participation: float = 1.0      # share of eligible meters that respond


def apply(ls: pd.DataFrame, sc: Scenario, membership: pd.Series | None = None, seed=0):
    d = ls[[C.KEY_METER, "start", C.TARGET]].dropna().copy()
    d["hour"] = d["start"].dt.hour
    d["day"] = d["start"].dt.normalize()
    meters = d[C.KEY_METER].unique()
    if sc.groups is not None and membership is not None:
        meters = membership[membership.astype(str).isin(sc.groups)].index.intersection(meters)
    rng = np.random.default_rng(seed)
    meters = rng.choice(meters, int(round(len(meters) * sc.participation)), replace=False)
    on = d[C.KEY_METER].isin(meters)

    src = on & d["hour"].isin(sc.source_hours)
    tgt = on & d["hour"].isin(sc.target_hours)
    moved = (d.loc[src, C.TARGET] * sc.shift_frac)
    d["new"] = d[C.TARGET]
    d.loc[src, "new"] -= moved
    pool = moved.groupby([d.loc[src, C.KEY_METER], d.loc[src, "day"]]).sum().rename("pool")
    t = d.loc[tgt, [C.KEY_METER, "day", C.TARGET]]
    w = t[C.TARGET] + 1e-6
    wsum = w.groupby([t[C.KEY_METER], t["day"]]).transform("sum")
    p = pd.MultiIndex.from_arrays([t[C.KEY_METER], t["day"]])
    d.loc[tgt, "new"] += (w / wsum).to_numpy() * pool.reindex(p).fillna(0).to_numpy()
    return d


def summary(d: pd.DataFrame) -> dict:
    before = d.groupby("start")[C.TARGET].sum() * KW_PER_KWH_SLOT
    after = d.groupby("start")["new"].sum() * KW_PER_KWH_SLOT

    def stats(s):
        hourly = s.groupby(s.index.hour).mean()
        return {"peak_kw": float(s.max()), "peak_time": str(s.idxmax()),
                "typical_peak_hour": int(hourly.idxmax()),
                "load_factor": float(s.mean() / s.max()) if s.max() > 0 else np.nan}
    b, a = stats(before), stats(after)
    return {"before": b, "after": a,
            "peak_reduction_kw": b["peak_kw"] - a["peak_kw"],
            "peak_reduction_pct": (b["peak_kw"] - a["peak_kw"]) / b["peak_kw"] * 100,
            "energy_moved_kwh": float((d[C.TARGET] - d["new"]).clip(lower=0).sum()),
            "energy_balance_kwh": float(d["new"].sum() - d[C.TARGET].sum())}
