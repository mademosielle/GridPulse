"""Train, backtest and predict the 15-minute import forecast.

    python scripts/train_forecast.py --data /path/to/S2 --out /path/outside/repo --team TEAM01

Steps
  1. Rolling-origin backtest (expanding window) on the last train months  [--backtest]
  2. Validation: windows Oct 2025..Jun 2026 train, Jul 2026 early stop, Aug+Sep 2026 scored
  3. Conformal intervals calibrated on Aug, coverage checked on Sep
  4. SHAP global importance on the validation rows
  5. Refit on every month to Sep 2026, predict Oct 2026 -> <TEAM>_S2_predictions.parquet
  With --bags K, steps 2 and 5 train K models on different row samples and average them.

All outputs go to --out, which must be outside the repository (data policy).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gridpulse import config as C, features as F, forecast as FC, intervals, io  # noqa: E402
from gridpulse.metrics import report, wape  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--team", default="TEAM01")
    ap.add_argument("--sample-frac", type=float, default=0.35,
                    help="share of rows sampled per training month (memory); 1.0 = all")
    ap.add_argument("--backtest", action="store_true", help="also run rolling-origin folds")
    ap.add_argument("--shap", action="store_true", help="also compute SHAP importance")
    ap.add_argument("--cache", help="folder for cached feature windows (outside the repo)")
    ap.add_argument("--bags", type=int, default=1,
                    help="train this many models on different row samples and average them")
    ap.add_argument("--skip-final", action="store_true")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    repo = Path(__file__).resolve().parents[1]
    if repo in out.parents or out == repo:
        sys.exit("--out must be outside the repository (no data or derived files in git)")
    out.mkdir(parents=True, exist_ok=True)
    cache = None
    if a.cache:
        cache = Path(a.cache).resolve()
        if repo in cache.parents or cache == repo:
            sys.exit("--cache must be outside the repository (no data or derived files in git)")
        cache.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    ls = io.load_survey(a.data, ("train", "val"))
    pf = io.outages(io.power_fail_events(a.data))
    det = io.details(a.data)
    print(f"load survey {len(ls):,} rows, {ls[C.KEY_METER].nunique()} meters, "
          f"{ls['start'].min()} .. {ls['start'].max()}; "
          f"outages {0 if pf is None else len(pf):,} ({time.time() - t0:.0f}s)")

    first = ls["start"].min() + pd.Timedelta(days=C.MIN_HISTORY_DAYS)
    res = {}

    if a.backtest:
        print("rolling-origin backtest")
        res["backtest"] = FC.rolling_origin_backtest(
            ls, pf, det, ["2026-04-01", "2026-05-01", "2026-06-01", "2026-07-01"],
            first, a.sample_frac)

    train_cut = FC.month_starts(first, "2026-06-01")
    es_cut = [pd.Timestamp("2026-07-01")]
    val_cut = [pd.Timestamp("2026-08-01"), pd.Timestamp("2026-09-01")]
    print("building windows")
    va = FC.stack(ls, pf, det, val_cut, 1.0, cache=cache)
    models, bests, single = [], [], []
    for k in range(a.bags):
        tr = FC.stack(ls, pf, det, train_cut, a.sample_frac, cache=cache, bag=k)
        es = FC.stack(ls, pf, det, es_cut, a.sample_frac, cache=cache, bag=k)
        cols = F.feature_cols(tr)
        if k == 0:
            print(f"{len(cols)} features")
        m = FC.fit(tr, cols, es, params=FC.bag_params(k))
        models.append(m)
        bests.append(m.best_iteration or C.NUM_ROUNDS)
        single.append(round(wape(va[C.TARGET].to_numpy(), FC.predict(m, va, cols)), 4))
        print(f"  bag {k}: best iteration {bests[-1]}, validation WAPE {single[-1]}")
        del tr, es
    model = models if a.bags > 1 else models[0]
    best = bests[0]
    y = va[C.TARGET].to_numpy()
    p = FC.predict(model, va, cols)
    res["validation_aug_sep"] = FC.evaluate(y, p, va, ls)
    res["best_iteration"] = [int(b) for b in bests] if a.bags > 1 else int(best)
    if a.bags > 1:
        res["single_model_wape"] = single
    for c in val_cut:
        m = (va["cutoff"] == c).to_numpy()
        res[f"model_{c:%Y-%m}"] = report(y[m], p[m])

    aug = (va["cutoff"] == val_cut[0]).to_numpy()
    q = intervals.calibrate(y[aug], p[aug], va.loc[aug, "scale"], va.loc[aug, "days_ahead"], 0.1)
    lo, hi = intervals.interval(p[~aug], va.loc[~aug, "scale"], va.loc[~aug, "days_ahead"], q)
    res["conformal_90"] = {"calibrated_on": "2026-08", "checked_on": "2026-09",
                           "coverage": round(intervals.coverage(y[~aug], lo, hi), 4),
                           "q_by_horizon_bucket": q}
    print(json.dumps(res, indent=2, default=str))
    (out / "metrics_validation.json").write_text(json.dumps(res, indent=2, default=str))
    daily, by_meter = FC.validation_tables(va, y, p, ls)
    daily.to_csv(out / "validation_daily.csv")
    by_meter.to_csv(out / "validation_by_meter.csv")
    pd.Series(models[0].feature_importance("gain"), index=cols).sort_values(ascending=False) \
        .to_csv(out / "feature_importance_gain.csv", header=["gain"])
    if a.shap:
        from gridpulse.explain import global_importance
        global_importance(models[0], va[cols]).to_csv(out / "shap_importance.csv", index=False)

    if a.skip_final:
        return
    print("final refit on all months to Sep 2026")
    finals = []
    for k in range(a.bags):
        allw = FC.stack(ls, pf, det, train_cut + es_cut + val_cut, a.sample_frac,
                        verbose=False, cache=cache, bag=k)
        f = FC.fit(allw, cols, rounds=int(bests[k] * 1.1), params=FC.bag_params(k))
        f.save_model(str(out / (f"gridpulse_lgbm_bag{k}.txt" if a.bags > 1 else "gridpulse_lgbm.txt")))
        finals.append(f)
        del allw
    final = finals if a.bags > 1 else finals[0]

    keys = io.test_keys(a.data)
    cutoff = keys["start"].min().normalize()
    tf = F.build(ls, keys, cutoff, pf, det)
    sub = pd.DataFrame({C.KEY_METER: tf[C.KEY_METER].to_numpy(),
                        C.KEY_TIME: tf["_raw_time"].to_numpy(),
                        C.PRED: FC.predict(final, tf, cols).astype("float64")})
    assert len(sub) == len(keys), "row count must match the test keys"
    assert not sub.duplicated([C.KEY_METER, C.KEY_TIME]).any()
    assert np.isfinite(sub[C.PRED]).all() and (sub[C.PRED] >= 0).all()
    path = out / f"{a.team}_S2_predictions.parquet"
    sub.to_parquet(path, index=False)
    print(f"wrote {path} ({len(sub):,} rows) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
