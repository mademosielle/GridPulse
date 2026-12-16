"""LightGBM forecaster, baselines and rolling-origin backtest.

The scored month (Oct 2026) hides every reading inside it, so each forecast is made
from the 1st of a month with no in-month data (horizon 1 to 31 days). Training and
validation reproduce exactly that: one window per calendar month, features built only
from readings before the window's cutoff.
"""
from __future__ import annotations

import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config as C
from . import features as F
from .metrics import report, wape


def month_starts(lo, hi):
    lo = pd.Timestamp(lo)
    first = lo.to_period("M").to_timestamp()
    if first < lo:
        first += pd.offsets.MonthBegin(1)
    return list(pd.date_range(first, pd.Timestamp(hi), freq="MS"))


def window(ls, pf, det, cutoff, sample_frac=1.0, seed=0):
    end = cutoff + pd.offsets.MonthBegin(1)
    keys = ls[(ls["start"] >= cutoff) & (ls["start"] < end)].dropna(subset=[C.TARGET])
    if sample_frac < 1:
        keys = keys.sample(frac=sample_frac, random_state=seed)
    f = F.build(ls, keys[[C.KEY_METER, C.KEY_TIME, "start", C.TARGET]], cutoff, pf, det)
    f["cutoff"] = cutoff
    return f


def stack(ls, pf, det, cutoffs, frac=1.0, verbose=True, cache=None, bag=0):
    """Build one feature window per cutoff. With `cache` (a folder outside the repo),
    windows are saved once and re-read on later runs. `bag` picks a different row
    sample (only matters when frac < 1)."""
    parts = []
    tag = f"_bag{bag}" if bag and frac < 1 else ""
    for i, c in enumerate(cutoffs):
        t = time.time()
        f = cache / f"win_{c:%Y-%m}_{frac}{tag}.parquet" if cache else None
        if f is not None and f.exists():
            parts.append(pd.read_parquet(f))
        else:
            parts.append(window(ls, pf, det, c, frac, seed=i + 1000 * bag))
            if f is not None:
                parts[-1].to_parquet(f, index=False)
        if verbose:
            print(f"  window {c:%Y-%m}: {len(parts[-1]):,} rows ({time.time() - t:.0f}s)")
    return pd.concat(parts, ignore_index=True)


def _ds(d, cols):
    # Predict y/scale with weight=scale under L1: sum(scale*|y/scale - p|) = sum|y - p*scale|,
    # i.e. the WAPE numerator. One model serves 0.05 kWh and 5 kWh meters alike.
    return lgb.Dataset(d[cols], d[C.TARGET] / d["scale"], weight=d["scale"], free_raw_data=False)


def fit(tr, cols, va=None, rounds=None, params=None):
    params = {**C.LGB_PARAMS, **(params or {})}
    if va is not None:
        return lgb.train(params, _ds(tr, cols), C.NUM_ROUNDS, valid_sets=[_ds(va, cols)],
                         callbacks=[lgb.early_stopping(C.EARLY_STOP, verbose=False),
                                    lgb.log_evaluation(200)])
    return lgb.train(params, _ds(tr, cols), rounds or C.NUM_ROUNDS)


# Bag k uses its own row sample and these settings, so the models' errors differ and
# their average beats each one (measured on Aug-Sep 2026, see README).
BAG_PARAMS = [{}, {"feature_fraction": 0.6, "num_leaves": 63, "seed": 7},
              {"bagging_fraction": 0.7, "lambda_l2": 5.0, "seed": 11}]


def bag_params(k):
    return BAG_PARAMS[k % len(BAG_PARAMS)]


def predict(model, d, cols):
    """`model` may be one booster or a list of them (bagged); bagged scores are averaged."""
    models = model if isinstance(model, (list, tuple)) else [model]
    p = np.mean([m.predict(d[cols]) for m in models], axis=0) * d["scale"].to_numpy()
    p = np.clip(p, 0, None)
    if "outage_min" in d:   # a slot fully inside a power failure imports ~nothing
        p = np.where(d["outage_min"].to_numpy() >= C.SLOT_MINUTES, 0.0, p)
    return p


def baseline_lag28(ls, d):
    """Organisers' reference: value of the same meter 28 days earlier (~0.40 WAPE)."""
    lag = ls[[C.KEY_METER, "start", C.TARGET]].copy()
    lag["start"] = lag["start"] + pd.Timedelta(days=28)
    v = d[[C.KEY_METER, "start"]].merge(lag, on=[C.KEY_METER, "start"], how="left")[C.TARGET]
    return v.fillna(0).to_numpy()


def baseline_profile(d):
    """Cutoff-fair baseline: mean of the same weekday+slot over the 4 weeks before cutoff."""
    return (d["p28_slotdow"].fillna(d["p28_slot"]).fillna(1) * d["scale"]).to_numpy()


def evaluate(y, p, d, ls):
    res = {"model": report(y, p),
           "baseline_lag28": report(y, baseline_lag28(ls, d)),
           "baseline_profile4w": report(y, baseline_profile(d))}
    bins = pd.cut(d["days_ahead"], [0, 7, 14, 21, 32], right=False)
    res["model_wape_by_horizon_days"] = {
        str(b): round(wape(y[m], p[m]), 4)
        for b, m in ((b, (bins == b).to_numpy()) for b in bins.cat.categories) if m.any()}
    return res


def rolling_origin_backtest(ls, pf, det, folds, first_cutoff, frac=0.35):
    """Expanding-window backtest. For each fold month M: train on windows before M-1,
    early-stop on M-1, score M. Returns one report per fold."""
    out = []
    for m in folds:
        m = pd.Timestamp(m)
        es_m = m - pd.offsets.MonthBegin(1)
        tr_cuts = month_starts(first_cutoff, es_m - pd.offsets.MonthBegin(1))
        if not tr_cuts:
            continue
        tr = stack(ls, pf, det, tr_cuts, frac, verbose=False)
        es = stack(ls, pf, det, [es_m], frac, verbose=False)
        te = stack(ls, pf, det, [m], 1.0, verbose=False)
        cols = F.feature_cols(tr)
        model = fit(tr, cols, es)
        y = te[C.TARGET].to_numpy()
        p = predict(model, te, cols)
        r = evaluate(y, p, te, ls)
        r["fold"] = f"{m:%Y-%m}"
        r["train_months"] = len(tr_cuts)
        print(f"  fold {m:%Y-%m}: model WAPE {r['model']['WAPE']:.4f} | "
              f"lag28 {r['baseline_lag28']['WAPE']:.4f}")
        out.append(r)
    return out


def validation_tables(d, y, p, ls):
    """Aggregate views of a scored window for the dashboard: system daily totals
    (actual, forecast, 28-day lag) and accuracy per meter. No row-level output."""
    lag = baseline_lag28(ls, d)
    t = pd.DataFrame({"meter": d[C.KEY_METER].to_numpy(), "day": d["start"].dt.normalize().to_numpy(),
                      "actual": y, "forecast": p, "lag28": lag})
    daily = t.groupby("day")[["actual", "forecast", "lag28"]].sum()
    g = t.assign(err=(t["actual"] - t["forecast"]).abs()).groupby("meter")
    by_meter = pd.DataFrame({"actual_kwh": g["actual"].sum(), "forecast_kwh": g["forecast"].sum(),
                             "abs_err_kwh": g["err"].sum()})
    by_meter["wape"] = by_meter["abs_err_kwh"] / by_meter["actual_kwh"].replace(0, np.nan)
    return daily, by_meter
