"""Load the S2 tables with DuckDB (fast parquet scans) and hand pandas frames on.

Expected layout, as delivered by the portal:
    <root>/{train,val,test}/meter_load_survey/*.parquet
    <root>/{train,val,test}/meter_power_fail_events/*.parquet
    <root>/{train,val,test}/meter_registers/*.parquet
    <root>/reference/consumer_details.parquet

The data never lives in this repository (see docs/DATA_POLICY.md).
"""
from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from . import config as C


def _glob(root, split, table):
    p = Path(root) / split / table
    return str(p / "*.parquet") if p.is_dir() and any(p.glob("*.parquet")) else None


def _q(sql: str) -> pd.DataFrame:
    con = duckdb.connect()
    try:
        return con.execute(sql).df()
    finally:
        con.close()


def add_start(df: pd.DataFrame) -> pd.DataFrame:
    """Work on slot starts: INTERVAL_END_TIME marks the end of the 15-min slot."""
    df[C.KEY_TIME] = pd.to_datetime(df[C.KEY_TIME])
    df["start"] = df[C.KEY_TIME] - pd.Timedelta(minutes=C.SLOT_MINUTES)
    return df


def load_survey(root, splits=("train", "val")) -> pd.DataFrame:
    """15-min import per meter. Duplicate (meter, time) keys keep the last row."""
    globs = [g for s in splits if (g := _glob(root, s, "meter_load_survey"))]
    if not globs:
        raise FileNotFoundError(f"no meter_load_survey parquet under {root} for {splits}")
    src = " UNION ALL ".join(
        f'SELECT "{C.KEY_METER}" AS m, "{C.KEY_TIME}" AS t, TRY_CAST("{C.TARGET}" AS FLOAT) AS y '
        f"FROM read_parquet('{g}')" for g in globs)
    df = _q(f"""
        SELECT m AS "{C.KEY_METER}", t AS "{C.KEY_TIME}", any_value(y) AS "{C.TARGET}"
        FROM ({src}) GROUP BY m, t
    """)
    df[C.TARGET] = df[C.TARGET].astype("float32")
    df[C.KEY_METER] = df[C.KEY_METER].astype(str)
    df = add_start(df)
    return df.sort_values([C.KEY_METER, "start"], ignore_index=True)


def test_keys(root) -> pd.DataFrame:
    g = _glob(root, "test", "meter_load_survey")
    df = _q(f'SELECT DISTINCT "{C.KEY_METER}", "{C.KEY_TIME}" FROM read_parquet(\'{g}\')')
    df[C.KEY_METER] = df[C.KEY_METER].astype(str)
    raw = df[C.KEY_TIME].copy()
    df = add_start(df)
    df["_raw_time"] = raw   # written back exactly as given
    return df


def power_fail_events(root, splits=("train", "val", "test")) -> pd.DataFrame | None:
    globs = [g for s in splits if (g := _glob(root, s, "meter_power_fail_events"))]
    if not globs:
        return None
    src = " UNION ".join(
        f'SELECT "{C.PF_METER}" AS meter, "{C.PF_DESC}" AS descr, '
        f'"{C.PF_CATEGORY}" AS cat, CAST("{C.PF_TIME}" AS TIMESTAMP) AS t '
        f"FROM read_parquet('{g}')" for g in globs)   # UNION drops duplicate event keys
    df = _q(f"SELECT * FROM ({src}) ORDER BY meter, t")
    df["meter"] = df["meter"].astype(str)
    return df


def outages(events: pd.DataFrame | None) -> pd.DataFrame | None:
    """Pair each Occurrence with the next Restoration of the same meter -> (meter, s, e).

    An Occurrence followed by another Occurrence (or by nothing) is closed at the
    next event or after PF_MAX_HOURS, whichever comes first.
    """
    if events is None or events.empty:
        return None
    ev = events.sort_values(["meter", "t"]).reset_index(drop=True)
    nxt_t = ev.groupby("meter")["t"].shift(-1)
    nxt_c = ev.groupby("meter")["cat"].shift(-1)
    occ = ev["cat"].eq(C.PF_OCCURRENCE)
    cap = ev["t"] + pd.Timedelta(hours=C.PF_MAX_HOURS)
    end = nxt_t.where(nxt_t.notna(), cap).clip(upper=cap)
    out = pd.DataFrame({"meter": ev["meter"], "s": ev["t"], "e": end,
                        "restored": nxt_c.eq(C.PF_RESTORATION)})[occ]
    return out[out["e"] > out["s"]].reset_index(drop=True)


def details(root) -> pd.DataFrame | None:
    p = Path(root) / "reference" / "consumer_details.parquet"
    if not p.exists():
        return None
    df = pd.read_parquet(p)
    keep = [c for c in [C.DET_METER, *C.DET_CATEGORICALS, *C.DET_NUMERIC, *C.DET_GROUPS]
            if c in df.columns]
    df = df[keep].drop_duplicates(C.DET_METER).rename(columns={C.DET_METER: "meter"})
    df["meter"] = df["meter"].astype(str)
    for c in C.DET_CATEGORICALS + C.DET_GROUPS:
        if c in df:
            df[c] = df[c].astype("category")
    return df


def registers_monthly(root, splits=("train", "val")) -> pd.DataFrame | None:
    """Monthly kWh per meter and per time-of-day zone from the daily cumulative registers.

    Consumption in a month = max(register) - min(register) inside that month; negative
    differences (register resets or replacements) are set to missing.
    """
    globs = [g for s in splits if (g := _glob(root, s, "meter_registers"))]
    if not globs:
        return None
    cols = [C.REG_KWH, *C.REG_TOD]
    sel = ", ".join(f'"{c}"' for c in cols)
    src = " UNION ALL ".join(
        f'SELECT "{C.KEY_METER}" AS meter, CAST("{C.REG_TIME}" AS TIMESTAMP) AS t, {sel}, '
        f'"{C.REG_MD}" AS md FROM read_parquet(\'{g}\')' for g in globs)
    agg = ", ".join(f'max("{c}") - min("{c}") AS "{c}"' for c in cols)
    df = _q(f"""
        SELECT meter, date_trunc('month', t - INTERVAL 1 MINUTE) AS month, {agg},
               max(md) AS max_demand_kw, count(*) AS n_reads
        FROM ({src}) GROUP BY ALL
    """)
    for c in cols:
        df.loc[df[c] < 0, c] = None
    df["meter"] = df["meter"].astype(str)
    return df
