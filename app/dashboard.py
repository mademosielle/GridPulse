"""GridPulse dashboard (Streamlit). Reads the files written by the two pipeline scripts.

    streamlit run app/dashboard.py -- --results /path/outside/repo

Pages: Overview | Segments | Peak drivers | Anomalies | Forecast | Scenario lab.
The scenario lab recomputes on the fly from the raw load survey when --data is given.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gridpulse import io, scenarios as S  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--results", required=True)
ap.add_argument("--data", default=None, help="S2 folder, enables the live scenario lab")
args, _ = ap.parse_known_args()
R = Path(args.results)

st.set_page_config(page_title="GridPulse", layout="wide")
st.title("GridPulse")
st.caption("Smart-meter intelligence: who consumes how much, when, and what shifting would change.")


def read(name, **kw):
    p = R / name
    return pd.read_csv(p, **kw) if p.exists() else None


def segment_names():
    """Readable labels from the data, e.g. 'S1 · 291 meters · busiest 11:00'."""
    s = read("segment_summary.csv", index_col=0)
    if s is None:
        return {}
    return {str(i): f"S{i} · {int(r.meters)} meters · busiest {int(r.peak_hour_mode):02d}:00"
            for i, r in s.iterrows()}


NAMES = segment_names()


if not R.is_dir() or not any(R.glob("*.csv")):
    st.error(f"No results found in {R}. Put the files written by scripts/train_forecast.py and "
             "scripts/build_insights.py (metrics_validation.json, segment_summary.csv, ...) "
             "in that folder, then refresh this page.")
    st.stop()

page = st.sidebar.radio("View", ["Overview", "Segments", "Peak drivers", "Anomalies",
                                 "Forecast", "Scenario lab"])

if page == "Overview":
    m = R / "metrics_validation.json"
    if m.exists():
        v = json.loads(m.read_text())["validation_aug_sep"]
        c = st.columns(3)
        c[0].metric("Forecast WAPE (Aug-Sep)", v["model"]["WAPE"])
        c[1].metric("28-day-lag baseline WAPE", v["baseline_lag28"]["WAPE"])
        c[2].metric("4-week profile baseline WAPE", v["baseline_profile4w"]["WAPE"])
    td = read("typical_day_by_segment.csv", index_col=0)
    if td is not None:
        td = td.rename(columns=NAMES)
        st.plotly_chart(px.line(td, labels={"value": "mean kWh per 15 min", "hour": "hour"},
                                title="Typical day by behavioural segment"), width="stretch")

elif page == "Segments":
    s = read("segment_summary.csv", index_col=0)
    sh = read("segment_shapes.csv", index_col=0)
    xt = read("segment_vs_tariff.csv", index_col=0)
    if s is not None:
        st.dataframe(s)
    if sh is not None:
        st.plotly_chart(px.line(sh.T.rename(columns=NAMES), title="Normalised weekday shape per segment"),
                        width="stretch")
    if xt is not None:
        st.subheader("Behavioural segment vs tariff category (meter counts)")
        st.dataframe(xt)

elif page == "Peak drivers":
    for f, t in [("peak_drivers_by_segment.csv", "By segment"),
                 ("peak_drivers_by_tariff.csv", "By tariff category")]:
        d = read(f, index_col=0)
        if d is not None:
            st.subheader(t)
            st.caption("peak_index > 1: the group's share of peak-slot energy exceeds its share of all energy")
            st.plotly_chart(px.bar(d.reset_index(), x=d.index.name or "index",
                                   y=["energy_share", "peak_share"], barmode="group"),
                            width="stretch")

elif page == "Anomalies":
    r = read("anomaly_rules.csv")
    a = read("anomaly_top500_meter_days.csv")
    if r is not None:
        st.subheader("Rule flags per meter")
        st.dataframe(r[r.filter(like="flag_").any(axis=1)])
    if a is not None:
        st.subheader("Isolation Forest: highest-scoring meter-days")
        st.dataframe(a.head(100))

elif page == "Forecast":
    imp = read("shap_importance.csv")
    if imp is not None:
        st.plotly_chart(px.bar(imp.head(15), x="mean_abs_shap", y="feature", orientation="h",
                               title="What drives the forecast (mean |SHAP|)"),
                        width="stretch")
    m = R / "metrics_validation.json"
    if m.exists():
        st.json(json.loads(m.read_text()))

elif page == "Scenario lab":
    if not args.data:
        st.info("Start with --data <S2 folder> to run scenarios live. "
                "Showing the precomputed example.")
        meta = R / "insights_meta.json"
        if meta.exists():
            st.json(json.loads(meta.read_text())["example_scenario"])
    else:
        ls = st.cache_data(lambda p: io.load_survey(p, ("val",)))(args.data)
        seg = read("segments.csv", index_col=0)
        hours = list(range(24))
        # Defaults come from the data: the 3 busiest and 6 quietest hours of the typical day.
        typical = ls.groupby(ls["start"].dt.hour)["Int-kWh-I"].mean()
        c1, c2 = st.columns(2)
        src = c1.multiselect("Move energy away from hours", hours,
                             sorted(int(h) for h in typical.nlargest(3).index))
        tgt = c2.multiselect("Into hours", hours,
                             sorted(int(h) for h in typical.nsmallest(6).index))
        frac = st.slider("Share of source-hour energy shifted", 0.0, 0.5, 0.10, 0.01)
        part = st.slider("Share of eligible meters that respond", 0.0, 1.0, 0.5, 0.05)
        groups = None
        if seg is not None:
            pick = st.multiselect("Segments taking part", sorted(seg["segment"].astype(str).unique()),
                                  format_func=lambda k: NAMES.get(k, k))
            groups = tuple(pick) or None
        sc = S.Scenario("custom", frac, tuple(src), tuple(tgt), groups, part)
        d = S.apply(ls, sc, None if seg is None else seg["segment"].astype(str))
        res = S.summary(d)
        c = st.columns(3)
        c[0].metric("Peak before (kW)", f"{res['before']['peak_kw']:.1f}")
        c[1].metric("Peak after (kW)", f"{res['after']['peak_kw']:.1f}",
                    f"{-res['peak_reduction_pct']:.1f}%")
        c[2].metric("Energy moved (kWh)", f"{res['energy_moved_kwh']:.0f}")
        curve = d.groupby(d["start"].dt.hour)[["Int-kWh-I", "new"]].mean() * S.KW_PER_KWH_SLOT
        st.plotly_chart(px.line(curve.rename(columns={"Int-kWh-I": "before", "new": "after"}),
                                labels={"value": "mean kW per meter-slot", "start": "hour"}),
                        width="stretch")
