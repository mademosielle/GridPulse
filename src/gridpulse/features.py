"""Cutoff-based forecast features.

For a forecast month starting at `cutoff`, every feature uses only readings
before the cutoff (the test month hides all of October, so horizons run 1 to 31
days). Profiles are divided by the meter's recent mean ("scale") so one model
serves small and large consumers; the model predicts y/scale and is trained with
L1 loss weighted by scale, which minimises WAPE exactly.
"""
import numpy as np
import pandas as pd
from . import config as C

M = C.KEY_METER


def _calendar(df):
    st = df["start"]
    df["slot"] = (st.dt.hour * 60 + st.dt.minute) // C.SLOT_MINUTES
    df["dow"] = st.dt.dayofweek
    df["is_weekend"] = (df["dow"] >= 5).astype("int8")
    df["dom"] = st.dt.day
    df["month"] = st.dt.month
    df["doy"] = st.dt.dayofyear
    return df


def outage_minutes(keys, pf):
    """Minutes of each target slot covered by a power-fail event."""
    if pf is None or pf.empty:
        return np.zeros(len(keys), "float32")
    lo, hi = keys["start"].min(), keys["start"].max() + pd.Timedelta(minutes=C.SLOT_MINUTES)
    ev = pf[(pf["e"] > lo) & (pf["s"] < hi) & pf["meter"].isin(keys[M].unique())].copy()
    if ev.empty:
        return np.zeros(len(keys), "float32")
    ev["e"] = ev["e"].clip(upper=ev["s"] + pd.Timedelta(days=7))  # cap runaway events
    step = pd.Timedelta(minutes=C.SLOT_MINUTES)
    first = ev["s"].dt.floor(f"{C.SLOT_MINUTES}min")
    n = ((ev["e"] - first) / step).apply(np.ceil).astype(int).clip(lower=1)
    rep = ev.loc[ev.index.repeat(n)].copy()
    k = rep.groupby(level=0).cumcount().to_numpy()
    rep["slot_start"] = first.loc[rep.index].to_numpy() + k * step
    a = np.maximum(rep["s"].to_numpy(), rep["slot_start"].to_numpy())
    b = np.minimum(rep["e"].to_numpy(), (rep["slot_start"] + step).to_numpy())
    rep["mins"] = np.clip((b - a) / pd.Timedelta(minutes=1), 0, C.SLOT_MINUTES)
    agg = rep.groupby(["meter", "slot_start"])["mins"].sum().clip(upper=C.SLOT_MINUTES)
    idx = pd.MultiIndex.from_arrays([keys[M], keys["start"]])
    return agg.reindex(idx).fillna(0).to_numpy("float32")


def build(hist, keys, cutoff, pf=None, det=None):
    """hist: readings (any time; only those before cutoff are used).
    keys: rows to predict, with METER_CODE and start (and target if known)."""
    cutoff = pd.Timestamp(cutoff)
    h = hist[(hist["start"] < cutoff) &
             (hist["start"] >= cutoff - pd.Timedelta(days=max(C.PROFILE_WINDOWS)))]
    h = h.dropna(subset=[C.TARGET]).copy()
    h = _calendar(h)
    h["age"] = (cutoff - h["start"]).dt.days
    y = C.TARGET

    out = _calendar(keys.copy())
    out["days_ahead"] = ((out["start"] - cutoff).dt.total_seconds() / 86400).astype("float32")

    # meter level
    met = h[h["age"] < 28].groupby(M)[y].agg(scale="mean", std28="std",
                                              zero28=lambda s: (s <= 0).mean(), n28="size")
    met7 = h[h["age"] < 7].groupby(M)[y].mean().rename("mean7")
    met56 = h.groupby(M)[y].mean().rename("mean56")
    met = met.join(met7, how="outer").join(met56, how="outer")
    met["scale"] = met["scale"].fillna(met["mean56"])
    glob = float(h[y].mean()) if len(h) else 0.1
    out = out.merge(met, left_on=M, right_index=True, how="left")
    out["new_meter"] = out["scale"].isna().astype("int8")
    out["scale"] = out["scale"].fillna(glob).clip(lower=1e-3).astype("float32")
    out["trend7_28"] = (out["mean7"] / out["scale"]).astype("float32")
    out["trend28_56"] = (out["scale"] / out["mean56"].clip(lower=1e-3)).astype("float32")
    out["cv28"] = (out["std28"] / out["scale"]).astype("float32")

    # slot profiles, normalised by scale
    feats = []
    for w in C.PROFILE_WINDOWS:
        hw = h[h["age"] < w]
        feats.append((hw.groupby([M, "slot"])[y].mean().rename(f"p{w}_slot"), [M, "slot"]))
        if w >= 28:
            feats.append((hw.groupby([M, "slot", "dow"])[y].mean().rename(f"p{w}_slotdow"),
                          [M, "slot", "dow"]))
            feats.append((hw.groupby([M, "slot", "is_weekend"])[y].mean()
                          .rename(f"p{w}_slotwe"), [M, "slot", "is_weekend"]))
    hw = h[h["age"] < 28]
    feats.append((hw.groupby([M, "slot"])[y].median().rename("p28_slot_med"), [M, "slot"]))
    feats.append((hw.groupby([M, "slot"])[y].quantile(0.9).rename("p28_slot_q90"), [M, "slot"]))
    # population profile shape (helps new meters)
    pop = (h[h["age"] < 28].assign(r=lambda d: d[y] / d[M].map(met["scale"]).clip(lower=1e-3))
           .groupby(["slot", "dow"])["r"].mean().rename("pop_slotdow"))
    feats.append((pop, ["slot", "dow"]))
    for s, on in feats:
        out = out.merge(s, left_on=on, right_index=True, how="left")
        if s.name != "pop_slotdow":
            out[s.name] = (out[s.name] / out["scale"]).astype("float32")

    # last value before cutoff, same slot (recency)
    last_day = h[h["age"] == 0].set_index([M, "slot"])[y].rename("last_day_slot")
    out = out.merge(last_day, left_on=[M, "slot"], right_index=True, how="left")
    out["last_day_slot"] = (out["last_day_slot"] / out["scale"]).astype("float32")

    out["outage_min"] = outage_minutes(out, pf)
    # same weekday + slot in the last week, short 14-day profiles,
    # per-slot zero share and 56-day median (all before the cutoff)
    lw = h[h["age"] < 7].groupby([M, "slot", "dow"])[y].mean().rename("lastweek_slotdow")
    out = out.merge(lw, left_on=[M, "slot", "dow"], right_index=True, how="left")
    out["lastweek_slotdow"] = (out["lastweek_slotdow"] / out["scale"]).astype("float32")
    h14 = h[h["age"] < 14]
    for s, on in [(h14.groupby([M, "slot"])[y].mean().rename("p14_slot"), [M, "slot"]),
                  (h14.groupby([M, "slot", "is_weekend"])[y].mean().rename("p14_slotwe"),
                   [M, "slot", "is_weekend"]),
                  (h.groupby([M, "slot"])[y].median().rename("p56_slot_med"), [M, "slot"]),
                  (h[h["age"] < 28].groupby([M, "slot"])[y].quantile(0.25)
                   .rename("p28_slot_q25"), [M, "slot"])]:
        out = out.merge(s, left_on=on, right_index=True, how="left")
        out[s.name] = (out[s.name] / out["scale"]).astype("float32")
    zs = (h[h["age"] < 28].assign(z=lambda d: (d[y] <= 0).astype("float32"))
          .groupby([M, "slot"])["z"].mean().rename("zero28_slot"))
    out = out.merge(zs, left_on=[M, "slot"], right_index=True, how="left")
    # how often this meter lost power in the 28 days before the cutoff
    if pf is not None and not pf.empty:
        pw = pf[(pf["s"] < cutoff) & (pf["s"] >= cutoff - pd.Timedelta(days=28))]
        dur = ((pw["e"].clip(upper=cutoff) - pw["s"]).dt.total_seconds() / 3600)
        hrs = dur.groupby(pw["meter"]).sum().clip(upper=28 * 24).rename("outage_hrs28")
        out = out.merge(hrs, left_on=M, right_index=True, how="left")
        out["outage_hrs28"] = out["outage_hrs28"].fillna(0).astype("float32")

    out["outage_min"] = outage_minutes(out, pf)
    if det is not None:
        d = det.drop(columns=[c for c in C.DET_GROUPS if c in det.columns])
        out = out.merge(d, left_on=M, right_on="meter", how="left").drop(columns="meter")
    return out


DROP = {C.KEY_METER, C.KEY_TIME, "start", C.TARGET, "_raw_time", "scale", "n28",
        "mean7", "mean56", "std28", "doy", "cutoff", *C.DET_GROUPS}


def feature_cols(df):
    return [c for c in df.columns if c not in DROP]
