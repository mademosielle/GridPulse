"""Behavioural segmentation of consumers from their load shape, compared with tariff category.

Each meter is described by *how* it uses energy, not how much:
  * a normalised 24-hour profile (hourly mean / daily mean), weekdays and weekends
  * weekend-to-weekday ratio, share of zero readings, day-to-day variability
  * size (log mean daily kWh) kept as a separate column so clusters are shape-driven

K is chosen by silhouette score over a small range. The cross-tab with tariff_category
shows where billing categories hide different behaviours (e.g. two domestic groups with
different peak timing), which is the question a utility actually asks.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from . import config as C


def meter_profiles(ls: pd.DataFrame, since=None, until=None) -> pd.DataFrame:
    h = ls.dropna(subset=[C.TARGET])
    if since is not None:
        h = h[h["start"] >= pd.Timestamp(since)]
    if until is not None:
        h = h[h["start"] < pd.Timestamp(until)]
    h = h.assign(hour=h["start"].dt.hour, we=(h["start"].dt.dayofweek >= 5).astype(int),
                 day=h["start"].dt.normalize())
    daily = h.groupby([C.KEY_METER, "day"])[C.TARGET].sum()
    mean_day = daily.groupby(level=0).mean()

    prof = h.groupby([C.KEY_METER, "we", "hour"])[C.TARGET].mean().unstack(["we", "hour"])
    hourly_mean = prof.mean(axis=1).replace(0, np.nan)
    prof = prof.div(hourly_mean, axis=0)
    prof.columns = [f"{'we' if w else 'wd'}_h{hr:02d}" for w, hr in prof.columns]

    wk = h.groupby([C.KEY_METER, "we"])[C.TARGET].mean().unstack()
    feat = pd.DataFrame({
        "kwh_per_day": mean_day,
        "log_kwh_per_day": np.log1p(mean_day),
        "weekend_ratio": (wk.get(1) / wk.get(0).replace(0, np.nan)),
        "zero_share": h.groupby(C.KEY_METER)[C.TARGET].apply(lambda s: (s <= 0).mean()),
        "daily_cv": daily.groupby(level=0).std() / mean_day.replace(0, np.nan),
        "peak_hour": h.groupby([C.KEY_METER, "hour"])[C.TARGET].mean().unstack().idxmax(axis=1),
    })
    return feat.join(prof).replace([np.inf, -np.inf], np.nan)


SHAPE_EXCLUDE = {"kwh_per_day", "log_kwh_per_day", "peak_hour"}


def fit_kmeans(feat: pd.DataFrame, k_range=range(3, 9), seed=0, min_days_kwh=0.01):
    """Cluster on shape features. Returns (labels Series, fitted KMeans, scaler, scores)."""
    use = feat[feat["kwh_per_day"] > min_days_kwh]
    cols = [c for c in feat.columns if c not in SHAPE_EXCLUDE]
    X = use[cols].fillna(use[cols].median())
    scaler = StandardScaler().fit(X)
    Z = scaler.transform(X)
    scores, best = {}, None
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(Z)
        s = silhouette_score(Z, km.labels_, sample_size=min(len(Z), 5000), random_state=seed)
        scores[k] = float(s)
        if best is None or s > scores[best.n_clusters]:
            best = km
    labels = pd.Series(best.labels_, index=use.index, name="segment")
    return labels, best, scaler, scores


def describe_segments(feat, labels):
    f = feat.join(labels, how="inner")
    hours = [f"wd_h{h:02d}" for h in range(24)]
    summ = f.groupby("segment").agg(meters=("kwh_per_day", "size"),
                                    kwh_per_day_median=("kwh_per_day", "median"),
                                    weekend_ratio=("weekend_ratio", "median"),
                                    zero_share=("zero_share", "median"),
                                    peak_hour_mode=("peak_hour", lambda s: s.mode().iat[0]))
    summ["energy_share"] = f.groupby("segment")["kwh_per_day"].sum() / f["kwh_per_day"].sum()
    shapes = f.groupby("segment")[hours].median()
    return summ, shapes


def vs_tariff(labels, det):
    """Rows: tariff_category, columns: behavioural segment, values: meter counts."""
    if det is None or C.DET_TARIFF not in det:
        return None
    t = det.set_index("meter")[C.DET_TARIFF]
    j = labels.to_frame().join(t, how="left")
    return pd.crosstab(j[C.DET_TARIFF].astype(str), j["segment"], margins=True)


def tod_mix(reg_monthly: pd.DataFrame) -> pd.DataFrame:
    """Share of each meter's energy in each register ToD zone (all ~22k register meters).
    Lets the segmentation extend beyond the 1,094 meters that have 15-min data."""
    z = reg_monthly.groupby("meter")[C.REG_TOD].sum(min_count=1)
    tot = z.sum(axis=1).replace(0, np.nan)
    share = z.div(tot, axis=0)
    share.columns = [f"share_Z{i + 1}" for i in range(len(C.REG_TOD))]
    return share
