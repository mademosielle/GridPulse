"""Who drives the peak: decompose aggregate demand by segment and tariff category.

Works on any grouping of meters (behavioural segment, tariff_category, DT, feeder).
"""
from __future__ import annotations

import pandas as pd

from . import config as C


def aggregate_profile(ls: pd.DataFrame) -> pd.Series:
    """Total kWh per slot across all meters (the 'system' curve of the sample)."""
    return ls.groupby("start")[C.TARGET].sum()


def peak_slots(agg: pd.Series, top_frac=0.05) -> pd.DatetimeIndex:
    n = max(1, int(len(agg) * top_frac))
    return agg.nlargest(n).index


def contribution(ls: pd.DataFrame, groups: pd.Series, top_frac=0.05) -> pd.DataFrame:
    """For each group: share of all energy vs share of energy in the top peak slots.
    A group whose peak share exceeds its energy share is a peak driver."""
    g = groups.rename("group")
    d = ls.merge(g, left_on=C.KEY_METER, right_index=True, how="left")
    d["group"] = d["group"].astype(str).fillna("unknown")
    pk = peak_slots(aggregate_profile(d), top_frac)
    e_all = d.groupby("group")[C.TARGET].sum()
    e_pk = d[d["start"].isin(pk)].groupby("group")[C.TARGET].sum()
    out = pd.DataFrame({"energy_share": e_all / e_all.sum(),
                        "peak_share": (e_pk / e_pk.sum()).reindex(e_all.index).fillna(0)})
    out["peak_index"] = out["peak_share"] / out["energy_share"]
    out["meters"] = d.groupby("group")[C.KEY_METER].nunique()
    return out.sort_values("peak_share", ascending=False)


def typical_day(ls: pd.DataFrame, groups: pd.Series | None = None) -> pd.DataFrame:
    """Mean kWh by hour of day (rows) per group (columns)."""
    d = ls.assign(hour=ls["start"].dt.hour)
    if groups is None:
        return d.groupby("hour")[C.TARGET].mean().to_frame("all")
    d = d.merge(groups.rename("group"), left_on=C.KEY_METER, right_index=True, how="left")
    return d.groupby(["hour", "group"])[C.TARGET].mean().unstack()
