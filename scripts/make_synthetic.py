"""Synthetic S2-shaped data for smoke tests. Every value is generated; no real data is used.

Column names follow the organisers' DATA_DICTIONARY.md.

  python scripts/make_synthetic.py --out /tmp/s2_fake --meters 80
Writes train/val/test meter_load_survey (monthly parquet), meter_power_fail_events,
meter_registers, reference/consumer_details.parquet, and _answers/test_truth.parquet for scoring.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--meters", type=int, default=80)
ap.add_argument("--seed", type=int, default=7)
a = ap.parse_args()
rng = np.random.default_rng(a.seed)
root = Path(a.out)

ends = pd.date_range("2025-09-01 00:15", "2026-11-01 00:00", freq="15min")
starts = ends - pd.Timedelta(minutes=15)
T = len(ends)
hour = (starts.hour + starts.minute / 60).to_numpy()
dow = starts.dayofweek.to_numpy()
doy = starts.dayofyear.to_numpy()
day_idx = ((starts - starts[0]).days).to_numpy()

season = 1 + 0.45 * np.exp(-((doy - 150) / 40.0) ** 2) + 0.15 * np.exp(-((doy - 230) / 50.0) ** 2)
fest = 1 + 0.25 * ((starts >= "2025-10-01") & (starts < "2025-10-06")
                   | (starts >= "2026-10-17") & (starts < "2026-10-22")).astype(float)

def g(h, mu, sd):
    return np.exp(-((h - mu) / sd) ** 2)

rows, pf, det, regs = [], [], [], []
for i in range(a.meters):
    code = f"CODL{i+1:04d}"
    kind = rng.choice(["RES", "COM"], p=[0.8, 0.2])
    base = rng.lognormal(np.log(0.12), 0.7)
    if kind == "RES":
        shape = 0.5 + 0.8 * g(hour, 7.5, 1.5) + 1.3 * g(hour, 20.5, 2.2) + 0.4 * g(hour, 1, 3)
        wk = np.where(dow >= 5, 1.1, 1.0)
    else:
        shape = 0.2 + 1.8 * ((hour >= 9) & (hour < 19))
        wk = np.where(dow == 6, 0.3, 1.0)
    ac = rng.uniform(0.3, 1.5)
    level = np.exp(np.cumsum(rng.normal(0, 0.02, day_idx.max() + 1)))[day_idx]
    y = base * shape * wk * (1 + ac * (season - 1)) * fest * level
    y *= rng.gamma(6, 1 / 6, T)
    if rng.random() < 0.08:  # vacancy spell
        s = rng.integers(0, day_idx.max() - 60); L = rng.integers(20, 60)
        y[(day_idx >= s) & (day_idx < s + L)] *= 0.02
    # outages
    n_ev = rng.poisson(2.5 * 14)
    ev_s = starts[0] + pd.to_timedelta(rng.uniform(0, T * 15, n_ev), unit="min")
    ev_d = pd.to_timedelta(rng.exponential(45, n_ev) + 2, unit="min")
    for s, d in zip(ev_s, ev_d):
        e = s + d
        pf.append((code, "Power Failure", "Occurrence", s.floor("s")))
        pf.append((code, "Power Failure", "Restoration", e.floor("s")))
        m = (starts < e) & (ends > s)
        frac = 1 - np.clip((np.minimum(ends[m], e) - np.maximum(starts[m], s))
                           / pd.Timedelta(minutes=15), 0, 1)
        y[m] *= frac
    y = np.round(y, 3).astype("float32")
    keep = rng.random(T) > 0.01
    rows.append(pd.DataFrame({"METER_CODE": code, "INTERVAL_END_TIME": ends[keep],
                              "Int-kWh-I": y[keep]}))
    det.append((f"CA{i:06d}", "DOM_OTH" if kind == "RES" else "LT_GENPRPS", code,
                pd.Timestamp("2025-06-01"), float(rng.choice([1, 2, 3, 5, 10])),
                f"DT{i % 7:02d}", f"FDR{i % 3}"))
    # daily cumulative registers with 4 ToD zones (zone hours are made up here)
    zone = np.select([(hour >= 6) & (hour < 12), (hour >= 12) & (hour < 18),
                      (hour >= 18) & (hour < 24)], [0, 1, 2], 3)
    dkey = (ends - pd.Timedelta(minutes=15)).normalize() + pd.Timedelta(days=1)
    z = pd.DataFrame({"t": dkey, "z": zone, "y": y}).groupby(["t", "z"])["y"].sum().unstack(fill_value=0)
    cum = z.cumsum()
    regs.append(pd.DataFrame({"METER_CODE": code, "END_TIME": cum.index,
                              "CKWH": cum.sum(axis=1).to_numpy(),
                              **{f"CKWH_TOD{k+1}": cum[k].to_numpy() for k in range(4)},
                              "KWH_MD": (pd.Series(y).groupby(dkey.to_numpy()).max() * 4).cummax().to_numpy()}))

ls = pd.concat(rows, ignore_index=True)
pf = pd.DataFrame(pf, columns=["METER_CODE", "MASTER_EVENT_DESCRIPTION", "EVENT_CATEGORY",
                               "EVENT_TIME"])
reg = pd.concat(regs, ignore_index=True)
st = ls["INTERVAL_END_TIME"] - pd.Timedelta(minutes=15)
split = np.where(st < "2026-08-01", "train", np.where(st < "2026-10-01", "val", "test"))
for sp in ["train", "val", "test"]:
    d = ls[split == sp]
    for per, g_ in d.groupby((d["INTERVAL_END_TIME"] - pd.Timedelta(minutes=15)).dt.to_period("M")):
        p = root / sp / "meter_load_survey"; p.mkdir(parents=True, exist_ok=True)
        (g_[["METER_CODE", "INTERVAL_END_TIME"]] if sp == "test" else g_).to_parquet(
            p / f"{per}.parquet", index=False)
    e_sp = np.where(pf["EVENT_TIME"] < "2026-08-01", "train",
                    np.where(pf["EVENT_TIME"] < "2026-10-01", "val", "test"))
    p = root / sp / "meter_power_fail_events"; p.mkdir(parents=True, exist_ok=True)
    pf[e_sp == sp].to_parquet(p / "events.parquet", index=False)
    r_sp = np.where(reg["END_TIME"] <= "2026-08-01", "train",
                    np.where(reg["END_TIME"] <= "2026-10-01", "val", "test"))
    p = root / sp / "meter_registers"; p.mkdir(parents=True, exist_ok=True)
    r = reg[r_sp == sp]
    (r[["METER_CODE", "END_TIME"]] if sp == "test" else r).to_parquet(p / "regs.parquet", index=False)
(root / "reference").mkdir(parents=True, exist_ok=True)
pd.DataFrame(det, columns=["contract_account_code", "tariff_category", "meter_code",
                           "installation_date", "contract_load", "dt_name", "feeder_name"]
             ).to_parquet(root / "reference/consumer_details.parquet", index=False)
(root / "_answers").mkdir(exist_ok=True)
ls[split == "test"].to_parquet(root / "_answers/test_truth.parquet", index=False)
print(f"wrote {len(ls):,} rows for {a.meters} meters, {len(pf):,} outages to {root}")
