"""Segmentation, peak drivers, anomalies and scenarios -> files the dashboard reads.

    python scripts/build_insights.py --data /path/to/S2 --out /path/outside/repo
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gridpulse import anomalies as A, config as C, io, peaks, scenarios as S  # noqa: E402
from gridpulse import segmentation as SEG  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--since", default="2025-10-01")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    repo = Path(__file__).resolve().parents[1]
    if repo in out.parents or out == repo:
        sys.exit("--out must be outside the repository (no data or derived files in git)")
    out.mkdir(parents=True, exist_ok=True)

    ls = io.load_survey(a.data, ("train", "val"))
    det = io.details(a.data)
    pf = io.outages(io.power_fail_events(a.data, ("train", "val")))

    feat = SEG.meter_profiles(ls, since=a.since)
    labels, km, _, scores = SEG.fit_kmeans(feat)
    summ, shapes = SEG.describe_segments(feat, labels)
    labels.to_csv(out / "segments.csv")
    seg_of = labels.astype(str).reindex(ls[C.KEY_METER].unique()).fillna("unknown")
    summ.to_csv(out / "segment_summary.csv")
    shapes.to_csv(out / "segment_shapes.csv")
    xt = SEG.vs_tariff(labels, det)
    if xt is not None:
        xt.to_csv(out / "segment_vs_tariff.csv")

    # per-meter card for the dashboard's meter explorer (stays outside the repo)
    prof = feat.join(labels, how="left")
    if det is not None:
        prof = prof.join(det.set_index("meter"), how="left")
    prof.index.name = "meter"
    prof.to_csv(out / "meter_profiles.csv")

    # monthly energy by segment, and network roll-up by feeder
    mon = ls.dropna(subset=[C.TARGET]).assign(
        month=lambda d: d["start"].dt.to_period("M").dt.to_timestamp(),
        segment=lambda d: d[C.KEY_METER].map(seg_of))
    mon.groupby(["month", "segment"])[C.TARGET].sum().unstack().to_csv(out / "monthly_energy_by_segment.csv")
    if det is not None and "feeder_name" in det:
        fd = det.set_index("meter")["feeder_name"].astype(str)
        peaks.contribution(ls, fd).to_csv(out / "peak_drivers_by_feeder.csv")

    reg = io.registers_monthly(a.data)
    if reg is not None:
        SEG.tod_mix(reg).to_csv(out / "tod_zone_mix.csv")

    peaks.contribution(ls, labels.astype(str)).to_csv(out / "peak_drivers_by_segment.csv")
    if det is not None:
        t = det.set_index("meter")[C.DET_TARIFF]
        peaks.contribution(ls, t).to_csv(out / "peak_drivers_by_tariff.csv")
    peaks.typical_day(ls, labels.astype(str)).to_csv(out / "typical_day_by_segment.csv")
    # typical day per month and segment (for the animated chart)
    tm = ls.dropna(subset=[C.TARGET]).assign(
        month=lambda d: d["start"].dt.to_period("M").astype(str), hour=lambda d: d["start"].dt.hour,
        segment=lambda d: d[C.KEY_METER].map(seg_of))
    tm.groupby(["month", "hour", "segment"])[C.TARGET].mean().rename("kwh").reset_index() \
        .to_csv(out / "typical_day_by_month.csv", index=False)

    A.rule_flags(ls, pf).to_csv(out / "anomaly_rules.csv", index=False)
    md = A.meter_day_features(ls)
    md.join(A.isolation_forest(md)).sort_values("anomaly_score", ascending=False) \
        .head(500).to_csv(out / "anomaly_top500_meter_days.csv")

    # Example scenario; the dashboard lets the user set these interactively.
    agg = peaks.typical_day(ls)["all"]
    top = tuple(int(h) for h in agg.nlargest(3).index)
    low = tuple(int(h) for h in agg.nsmallest(6).index)
    sc = S.Scenario("shift 10% from top-3 hours", 0.10, top, low, participation=0.5)
    res = S.summary(S.apply(ls, sc))
    meta = {"silhouette_by_k": scores, "k": int(km.n_clusters),
            "example_scenario": {"definition": sc.__dict__, "result": res}}
    (out / "insights_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print(json.dumps(meta, indent=2, default=str))


if __name__ == "__main__":
    main()
