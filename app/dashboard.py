"""GridPulse dashboard (Streamlit). Reads the files written by the two pipeline scripts.

    streamlit run app/dashboard.py -- --results /path/outside/repo [--data /path/to/S2]

Pages: Overview | Consumer segments | Peak drivers | Forecast quality | Meter explorer |
Unusual consumption | Scenario lab. Every page works from the results folder alone;
--data adds each meter's daily history and the live scenario lab.
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gridpulse import config as C, io, scenarios as S  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--results", default=None, help="folder written by the pipeline scripts; "
                "without it the app runs a public demo on synthetic data")
ap.add_argument("--data", default=None, help="S2 folder: meter history and live scenarios")
args, _ = ap.parse_known_args()
REPO = Path(__file__).resolve().parents[1]
DEMO = args.results is None

NAVY, ORANGE, GREY = "#4C78A8", "#E8590C", "#8A94A6"   # readable on light and dark themes
SEQ = [NAVY, ORANGE, "#2F9E44", "#7048E8", "#1098AD", "#F08C00", GREY]
px.defaults.color_discrete_sequence = SEQ
px.defaults.template = "plotly_white"

st.set_page_config(page_title="GridPulse", page_icon="⚡", layout="wide")


@st.cache_resource(show_spinner=False)
def build_demo():
    """Public demo: generate synthetic meters (random processes, no hackathon data) and run
    the real pipeline on them in a temp folder. Nothing is written inside the repository."""
    root = Path(tempfile.gettempdir()) / "gridpulse_demo"
    data, out = root / "synthetic_S2", root / "results"
    if not (out / "insights_meta.json").exists():
        py = sys.executable
        steps = [[py, REPO / "scripts/make_synthetic.py", "--out", data, "--meters", "40", "--seed", "7"],
                 [py, REPO / "scripts/train_forecast.py", "--data", data, "--out", out, "--team", "DEMO",
                  "--shap"],
                 [py, REPO / "scripts/build_insights.py", "--data", data, "--out", out]]
        for cmd in steps:
            subprocess.run([str(c) for c in cmd], check=True, capture_output=True)
    return out, data


if DEMO:
    with st.spinner("Building the demo on synthetic data (first visit only, about a minute)..."):
        R, demo_data = build_demo()
    args.data = args.data or str(demo_data)
else:
    R = Path(args.results)

st.markdown("""<style>
div[data-testid="stMetric"] {background:rgba(128,128,128,0.08);border:1px solid rgba(128,128,128,0.28);
  border-radius:10px;padding:12px 16px}
div[data-testid="stMetricLabel"] p {font-size:0.85rem;opacity:0.8}
.block-container {padding-top:1.6rem}
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------- loading
@st.cache_data
def read(name, **kw):
    p = R / name
    return pd.read_csv(p, **kw) if p.exists() else None


@st.cache_data
def read_json(name):
    p = R / name
    return json.loads(p.read_text()) if p.exists() else None


@st.cache_data
def predictions():
    files = sorted(R.glob("*_S2_predictions.parquet"))
    if not files:
        return None
    d = pd.read_parquet(files[0])
    d[C.KEY_TIME] = pd.to_datetime(d[C.KEY_TIME])
    return d


@st.cache_data
def history(data, meter):
    ls = io.load_survey(data, ("train", "val"))
    g = ls[ls[C.KEY_METER] == meter]
    return g.groupby(g["start"].dt.normalize())[C.TARGET].sum()


@st.cache_data
def survey_val(data):
    return io.load_survey(data, ("val",))


if not R.is_dir() or not any(R.glob("*.csv")):
    st.error(f"No results found in {R}. Put the files written by scripts/train_forecast.py and "
             "scripts/build_insights.py in that folder, then refresh this page.")
    st.stop()

summ = read("segment_summary.csv", index_col=0)
shapes = read("segment_shapes.csv", index_col=0)
profiles = read("meter_profiles.csv", index_col=0)
segs = read("segments.csv", index_col=0)
metrics = read_json("metrics_validation.json")


def segment_label(i, row):
    """Name each segment from its own data: how flat its day is and when it is busiest."""
    name = f"S{i}"
    if shapes is not None and i in shapes.index:
        s = shapes.loc[i, [f"wd_h{h:02d}" for h in range(24)]]
        h = int(s.values.argmax())
        if s.max() / max(s.min(), 1e-6) < 1.6:
            kind = "Round-the-clock"
        elif 5 <= h <= 8:
            kind = "Early-morning"
        elif 9 <= h <= 16:
            kind = "Daytime"
        else:
            kind = "Late-day"
        name = f"{kind} (S{i})"
    return name


NAMES = {} if summ is None else {str(i): segment_label(i, r) for i, r in summ.iterrows()}


def nm(k):
    return NAMES.get(str(k), "Not segmented" if str(k) in ("unknown", "nan") else str(k))


def pct(x, d=0):
    return f"{100 * x + 1e-9:.{d}f}%"


# ---------------------------------------------------------------- layout
if DEMO:
    st.warning("**Demo on synthetic data.** Every number here comes from 40 randomly generated meters. "
               "The results on the official hackathon data are shown privately, because the data "
               "terms do not allow publishing them.", icon="🧪")
st.sidebar.markdown("## ⚡ GridPulse")
st.sidebar.caption("Smart-meter intelligence for distribution utilities")
page = st.sidebar.radio("View", ["Overview", "Consumer segments", "Peak drivers", "Forecast quality",
                                 "Meter explorer", "Unusual consumption", "Scenario lab"])
st.sidebar.divider()
st.sidebar.caption("Mode: public demo, synthetic data" if DEMO else f"Results: `{R}`")
st.sidebar.caption("Data: " + ("connected" if args.data else "not connected (history and live scenarios off)"))


# ---------------------------------------------------------------- pages
if page == "Overview":
    st.title("GridPulse")
    st.markdown("**Who consumes how much, when, and what shifting load would change.**")
    v = metrics["validation_aug_sep"] if metrics else None
    c = st.columns(4)
    if profiles is not None:
        c[0].metric("Meters analysed", f"{len(profiles):,}")
        c[1].metric("Median use per meter", f"{profiles['kwh_per_day'].median():.1f} kWh/day")
    if v:
        m, b = v["model"]["WAPE"], v["baseline_lag28"]["WAPE"]
        c[2].metric("Forecast error (WAPE, Aug–Sep)", f"{m:.4f}", f"{(m - b) / b:+.0%} vs 28-day baseline",
                    delta_color="inverse")
    if metrics and "conformal_90" in metrics:
        c[3].metric("90% band coverage (Sep)", pct(metrics["conformal_90"]["coverage"], 1))

    pk = read("peak_drivers_by_segment.csv", index_col=0)
    tar = read("peak_drivers_by_tariff.csv", index_col=0)
    rules = read("anomaly_rules.csv")
    st.subheader("Key findings")
    notes = []
    if pk is not None:
        top = pk.drop(index="unknown", errors="ignore").sort_values("peak_index").iloc[-1]
        notes.append(f"**{nm(top.name)}** consumers use {pct(top.energy_share)} of the energy but "
                     f"{pct(top.peak_share)} of demand at the system peak (peak index {top.peak_index:.2f}): "
                     "the first place to look for demand shifting.")
    if summ is not None:
        big = summ.sort_values("energy_share").iloc[-1]
        notes.append(f"**{nm(big.name)}** is the largest group: {int(big.meters)} meters, "
                     f"{pct(big.energy_share)} of all energy.")
    if tar is not None:
        t = tar.sort_values("energy_share").iloc[-1]
        notes.append(f"Tariff **{t.name}** accounts for {pct(t.energy_share)} of energy and "
                     f"{pct(t.peak_share)} of peak demand.")
    if rules is not None:
        n = int(rules.filter(like="flag_").any(axis=1).sum())
        notes.append(f"**{n} of {len(rules):,} meters** show unusual consumption worth a field check.")
    for s in notes:
        st.markdown(f"- {s}")

    left, right = st.columns(2)
    td = read("typical_day_by_segment.csv", index_col=0)
    if td is not None:
        td = td[[c for c in td.columns if c not in ("unknown",)]].rename(columns=nm)
        fig = px.line(td * 4, markers=True, labels={"value": "average kW per meter", "hour": "hour of day",
                                                    "variable": "segment"},
                      title="Typical day by consumer segment")
        left.plotly_chart(fig, width="stretch")
    mon = read("monthly_energy_by_segment.csv", index_col=0, parse_dates=True)
    if mon is not None:
        mon = mon[mon.sum(axis=1) > 0.2 * mon.sum(axis=1).median()]
        mon = mon.drop(columns=["unknown"], errors="ignore").rename(columns=nm) / 1000
        fig = px.area(mon, labels={"value": "MWh", "month": "", "variable": "segment"},
                      title="Monthly energy by segment (sample meters)")
        right.plotly_chart(fig, width="stretch")

elif page == "Consumer segments":
    st.title("Consumer segments")
    st.caption("Meters grouped by the shape of their day (K-Means on normalised hourly profiles), "
               "not by tariff. Size is kept out of the clustering so a small shop and a large one "
               "with the same routine land together.")
    if summ is not None:
        cols = st.columns(len(summ))
        for col, (i, r) in zip(cols, summ.iterrows()):
            col.markdown(f"#### {nm(i)}")
            col.metric("Meters", int(r.meters))
            col.metric("Median use", f"{r.kwh_per_day_median:.1f} kWh/day")
            col.metric("Share of energy", pct(r.energy_share))
            col.caption(f"Busiest hour {int(r.peak_hour_mode):02d}:00 · weekend/weekday {r.weekend_ratio:.2f} · "
                        f"zero readings {pct(r.zero_share, 1)}")
    if shapes is not None:
        sh = shapes.T.rename(columns=nm)
        sh.index = [int(c[-2:]) for c in sh.index]
        st.plotly_chart(px.line(sh, markers=True, title="Weekday shape (1.0 = the meter's own daily average)",
                                labels={"index": "hour of day", "value": "relative load", "variable": "segment"}),
                        width="stretch")
    left, right = st.columns(2)
    xt = read("segment_vs_tariff.csv", index_col=0)
    if xt is not None:
        xt = xt.drop(index="All", errors="ignore").drop(columns="All", errors="ignore")
        xt = xt[xt.sum(axis=1) >= 5]
        share = xt.div(xt.sum(axis=1), axis=0).rename(columns=nm)
        fig = px.imshow(share, text_auto=".0%", aspect="auto", color_continuous_scale="Blues",
                        title="Tariff categories split across segments (row = 100%)",
                        labels={"x": "segment", "y": "tariff", "color": "share"})
        left.plotly_chart(fig, width="stretch")
        left.caption("Tariffs with at least 5 meters. A tariff spread over several segments means the "
                     "tariff label alone does not say when those consumers use power.")
    tod = read("tod_zone_mix.csv", index_col=0)
    if tod is not None and segs is not None:
        z = tod.join(segs["segment"].astype(str)).dropna().groupby("segment").mean()
        z.index = [nm(i) for i in z.index]
        z.columns = [c.replace("share_", "") for c in z.columns]
        fig = px.bar(z, barmode="stack", title="Billing time-of-day zone mix (from meter registers)",
                     labels={"value": "share of energy", "index": "segment", "variable": "zone"})
        right.plotly_chart(fig, width="stretch")
        right.caption("The utility does not publish the clock hours of zones Z1–Z4, so they are shown as recorded.")

elif page == "Peak drivers":
    st.title("Peak drivers")
    st.caption("Peak = the 5% of 15-minute slots with the highest total demand across the sample. "
               "Peak index = share of peak demand ÷ share of energy. Above 1, a group pushes the peak "
               "more than its size suggests.")
    for f, t, n in [("peak_drivers_by_segment.csv", "By consumer segment", None),
                    ("peak_drivers_by_tariff.csv", "By tariff category", 12)]:
        d = read(f, index_col=0)
        if d is None:
            continue
        d = d.drop(index="unknown", errors="ignore")
        if n:
            d = d.sort_values("energy_share", ascending=False).head(n)
        d.index = [nm(i) if f.endswith("segment.csv") else i for i in d.index]
        left, right = st.columns([3, 2])
        long = d[["energy_share", "peak_share"]].rename(columns={"energy_share": "share of energy",
                                                                 "peak_share": "share of peak demand"})
        left.plotly_chart(px.bar(long, barmode="group", title=t, labels={"value": "share", "index": "",
                                                                          "variable": ""}),
                          width="stretch")
        fig = px.bar(d.sort_values("peak_index"), x="peak_index", orientation="h", title="Peak index",
                     color=d.sort_values("peak_index")["peak_index"] > 1,
                     color_discrete_map={True: ORANGE, False: NAVY}, labels={"index": "", "color": "above 1"})
        fig.add_vline(x=1, line_dash="dash", line_color=GREY)
        right.plotly_chart(fig, width="stretch")
    fd = read("peak_drivers_by_feeder.csv", index_col=0)
    if fd is not None:
        st.subheader("Feeders that push the peak most")
        fd = fd[(fd["meters"] >= 5) & fd.index.notna() & (fd.index.astype(str) != "nan")].sort_values("peak_index", ascending=False)
        top = fd.head(15).assign(energy_share=lambda x: 100 * x.energy_share,
                                 peak_share=lambda x: 100 * x.peak_share)
        st.dataframe(top, width="stretch", column_config={
            "energy_share": st.column_config.NumberColumn("share of energy", format="%.1f%%"),
            "peak_share": st.column_config.NumberColumn("share of peak", format="%.1f%%"),
            "peak_index": st.column_config.NumberColumn("peak index", format="%.2f")})
        st.caption("Feeders with at least 5 sample meters. Links to feeders are by name in the source data.")

elif page == "Forecast quality":
    st.title("Forecast quality")
    st.caption("Every forecast is made from the 1st of the month with no readings from inside it, "
               "exactly as in the October test. Lower WAPE is better.")
    if metrics:
        v = metrics["validation_aug_sep"]
        c = st.columns(4)
        c[0].metric("GridPulse", f"{v['model']['WAPE']:.4f}")
        c[1].metric("4-week profile baseline", f"{v['baseline_profile4w']['WAPE']:.4f}")
        c[2].metric("28-day-lag baseline", f"{v['baseline_lag28']['WAPE']:.4f}")
        if "conformal_90" in metrics:
            c[3].metric("90% band coverage", pct(metrics["conformal_90"]["coverage"], 1))
        left, right = st.columns(2)
        hz = pd.Series(v["model_wape_by_horizon_days"])
        hz.index = ["days 1–7", "8–14", "15–21", "22–31"][:len(hz)]
        left.plotly_chart(px.bar(hz, title="Error by days ahead (Aug–Sep 2026)", text_auto=".3f",
                                 labels={"index": "", "value": "WAPE"}).update_layout(showlegend=False),
                          width="stretch")
        bt = metrics.get("backtest")
        if bt:
            b = pd.DataFrame({r["fold"]: {"GridPulse": r["model"]["WAPE"],
                                          "4-week profile": r["baseline_profile4w"]["WAPE"],
                                          "28-day lag": r["baseline_lag28"]["WAPE"]} for r in bt}).T
            b.index = [pd.Timestamp(i).strftime("%b %Y") for i in b.index]
            b.loc["Aug–Sep 2026"] = [v["model"]["WAPE"], v["baseline_profile4w"]["WAPE"],
                                     v["baseline_lag28"]["WAPE"]]
            right.plotly_chart(px.bar(b, barmode="group", title="Rolling-origin backtest, month by month",
                                      labels={"index": "forecast month", "value": "WAPE", "variable": ""}),
                               width="stretch")
    vd = read("validation_daily.csv", index_col=0, parse_dates=True)
    if vd is not None:
        fig = go.Figure()
        for col, name, color, dash in [("actual", "actual", NAVY, None), ("forecast", "GridPulse", ORANGE, None),
                                       ("lag28", "28-day lag", GREY, "dot")]:
            fig.add_scatter(x=vd.index, y=vd[col] / 1000, name=name, line=dict(color=color, dash=dash))
        fig.update_layout(title="Daily energy of all sample meters: actual vs forecast (MWh)",
                          template="plotly_white", yaxis_title="MWh")
        st.plotly_chart(fig, width="stretch")
    left, right = st.columns(2)
    vm = read("validation_by_meter.csv", index_col=0)
    if vm is not None:
        w = vm["wape"].dropna().clip(upper=1.5)
        fig = px.histogram(w, nbins=40, title="Error per meter (WAPE, capped at 1.5)",
                           labels={"value": "WAPE", "count": "meters"})
        fig.update_layout(showlegend=False)
        left.plotly_chart(fig, width="stretch")
        left.caption(f"Median meter {vm['wape'].median():.2f}. Large meters are forecast best; "
                     "near-zero meters have high relative error but little energy.")
    imp = read("shap_importance.csv")
    if imp is not None:
        fig = px.bar(imp.head(12).iloc[::-1], x="mean_abs_shap", y="feature", orientation="h",
                     title="What the forecast relies on (mean |SHAP|)", labels={"mean_abs_shap": "", "feature": ""})
        right.plotly_chart(fig, width="stretch")

elif page == "Meter explorer":
    st.title("Meter explorer")
    if profiles is None:
        st.info("meter_profiles.csv not found: rerun scripts/build_insights.py.")
        st.stop()
    p = profiles.copy()
    p["segment_name"] = p["segment"].map(lambda s: nm(int(s)) if pd.notna(s) else "Not segmented")
    f1, f2, f3 = st.columns(3)
    sg = f1.multiselect("Segment", sorted(p["segment_name"].unique()))
    tf = f2.multiselect("Tariff", sorted(p["tariff_category"].dropna().astype(str).unique())) \
        if "tariff_category" in p else []
    if sg:
        p = p[p["segment_name"].isin(sg)]
    if tf:
        p = p[p["tariff_category"].astype(str).isin(tf)]
    order = p.sort_values("kwh_per_day", ascending=False).index.tolist()
    if not order:
        st.warning("No meters match these filters.")
        st.stop()
    meter = f3.selectbox(f"Meter ({len(order)} match, largest first)", order)
    r = profiles.loc[meter]
    vm = read("validation_by_meter.csv", index_col=0)
    rules = read("anomaly_rules.csv", index_col=0)
    seg_txt = nm(int(r.segment)) if pd.notna(r.segment) else "Not segmented"
    st.markdown(f"### {meter} · {seg_txt} · tariff {r.get('tariff_category', '–')}")
    c = st.columns(4)
    c[0].metric("Average use", f"{r.kwh_per_day:.1f} kWh/day")
    c[1].metric("Busiest hour", f"{int(r.peak_hour):02d}:00" if pd.notna(r.peak_hour) else "–")
    c[2].metric("Weekend / weekday", f"{r.weekend_ratio:.2f}" if pd.notna(r.weekend_ratio) else "–")
    if vm is not None and meter in vm.index:
        c[3].metric("Forecast error (Aug–Sep)", f"{vm.loc[meter, 'wape']:.2f}")
    info = {k: r.get(k) for k in ["contract_load", "division_description", "feeder_name", "dt_name"] if k in r}
    st.caption(" · ".join(f"{k.replace('_', ' ')}: {v}" for k, v in info.items() if pd.notna(v)))
    if rules is not None and meter in rules.index:
        fl = [c.replace("flag_", "").replace("_", " ") for c in rules.columns
              if c.startswith("flag_") and bool(rules.loc[meter, c])]
        (st.warning if fl else st.success)("Unusual consumption: " + (", ".join(fl) if fl else "none flagged"))

    left, right = st.columns(2)
    prof = pd.DataFrame({"weekday": [r[f"wd_h{h:02d}"] for h in range(24)],
                         "weekend": [r[f"we_h{h:02d}"] for h in range(24)]})
    left.plotly_chart(px.line(prof, markers=True, title="Daily shape (1.0 = own average)",
                              labels={"index": "hour of day", "value": "relative load", "variable": ""}),
                      width="stretch")
    tod = read("tod_zone_mix.csv", index_col=0)
    if tod is not None and meter in tod.index:
        z = tod.loc[meter].rename(lambda c: c.replace("share_", "")).sort_index()
        right.plotly_chart(px.pie(values=z.values, names=z.index, hole=0.5, title="Time-of-day zone mix",
                                  color_discrete_sequence=SEQ, category_orders={"names": list(z.index)}),
                           width="stretch")
    if args.data:
        hst = history(args.data, meter)
        st.plotly_chart(px.line(hst, title="Daily energy, Sep 2025 – Sep 2026",
                                labels={"value": "kWh/day", "start": ""}).update_layout(showlegend=False),
                        width="stretch")
    pr = predictions()
    if pr is not None:
        g = pr[pr[C.KEY_METER] == meter].set_index(C.KEY_TIME)[C.PRED]
        if len(g):
            st.plotly_chart(px.line(g * 4, title=f"October 2026 forecast, 15-minute ({g.sum():,.0f} kWh in total)",
                                    labels={"value": "kW", C.KEY_TIME: ""}).update_layout(showlegend=False),
                            width="stretch")

elif page == "Unusual consumption":
    st.title("Unusual consumption")
    st.caption("Plain rules a field engineer can check, plus an Isolation Forest that ranks meter-days "
               "for review. Thresholds were set on this data so they flag a workable list.")
    rules = read("anomaly_rules.csv")
    if rules is not None:
        flags = {"flag_zero_run": ("No import for 3+ days", "with no power-fail event recorded"),
                 "flag_level_shift": ("Level shift", "last 14 days ±50% vs the 56 before"),
                 "flag_spike": ("Repeated spikes", "5+ slots above 3× the meter's 99th percentile"),
                 "flag_flatline": ("Flatline", "12 h+ of identical non-zero readings")}
        c = st.columns(len(flags) + 1)
        c[0].metric("Meters flagged", f"{int(rules.filter(like='flag_').any(axis=1).sum())} / {len(rules):,}")
        for col, (k, (t, why)) in zip(c[1:], flags.items()):
            if k in rules:
                col.metric(t, int(rules[k].sum()), help=why)
        pick = st.multiselect("Show meters flagged for", [flags[k][0] for k in flags if k in rules],
                              default=[flags[k][0] for k in flags if k in rules])
        keys = [k for k in flags if flags[k][0] in pick]
        view = rules[rules[keys].any(axis=1)] if keys else rules.iloc[0:0]
        st.dataframe(view.rename(columns={"zero_run_max_slots": "longest zero run (slots)",
                                          "flatline_max_slots": "longest flatline (slots)",
                                          "spike_slots": "spike slots", "level_shift": "level shift"}),
                     width="stretch", hide_index=True)
    a = read("anomaly_top500_meter_days.csv")
    if a is not None:
        st.subheader("Meter-days ranked by the Isolation Forest")
        st.dataframe(a.head(100).rename(columns={"kwh_vs_own_median": "kWh vs own median",
                                                 "peak_to_mean": "peak ÷ mean", "zeros": "zero share",
                                                 "night_share": "night share"}),
                     width="stretch", hide_index=True)

elif page == "Scenario lab":
    st.title("Scenario lab")
    st.caption("Move a share of energy between hours for chosen segments. Energy is conserved per meter "
               "per day: the scenario changes when energy is used, not how much. Participation is an input, "
               "not a prediction of consumer behaviour.")
    if not args.data:
        meta = read_json("insights_meta.json")
        st.info("Start the app with --data <S2 folder> to run your own scenarios. Showing the saved example.")
        if meta:
            ex = meta["example_scenario"]
            d, res = ex["definition"], ex["result"]
            st.markdown(f"Move **{pct(d['shift_frac'])}** of energy out of hours "
                        f"**{', '.join(f'{h:02d}:00' for h in d['source_hours'])}** into "
                        f"**{', '.join(f'{h:02d}:00' for h in d['target_hours'])}**, with "
                        f"**{pct(d['participation'])}** of meters taking part.")
            c = st.columns(4)
            c[0].metric("Peak before", f"{res['before']['peak_kw']:,.0f} kW")
            c[1].metric("Peak after", f"{res['after']['peak_kw']:,.0f} kW", f"-{res['peak_reduction_pct']:.1f}%",
                        delta_color="inverse")
            c[2].metric("Load factor", f"{res['after']['load_factor']:.3f}",
                        f"{res['after']['load_factor'] - res['before']['load_factor']:+.3f}")
            c[3].metric("Energy moved", f"{res['energy_moved_kwh']:,.0f} kWh")
    else:
        ls = survey_val(args.data)
        hours = list(range(24))
        typical = ls.groupby(ls["start"].dt.hour)[C.TARGET].mean()
        c1, c2 = st.columns(2)
        src = c1.multiselect("Move energy away from hours", hours,
                             sorted(int(h) for h in typical.nlargest(3).index))
        tgt = c2.multiselect("Into hours", hours, sorted(int(h) for h in typical.nsmallest(6).index))
        c3, c4 = st.columns(2)
        frac = c3.slider("Share of source-hour energy shifted", 0.0, 0.5, 0.10, 0.01)
        part = c4.slider("Share of eligible meters that respond", 0.0, 1.0, 0.5, 0.05)
        groups = None
        if segs is not None:
            pick = st.multiselect("Segments taking part (empty = all)",
                                  sorted(segs["segment"].astype(str).unique()), format_func=nm)
            groups = tuple(pick) or None
        if not src or not tgt:
            st.warning("Pick at least one source hour and one target hour.")
            st.stop()
        sc = S.Scenario("custom", frac, tuple(src), tuple(tgt), groups, part)
        d = S.apply(ls, sc, None if segs is None else segs["segment"].astype(str))
        res = S.summary(d)
        c = st.columns(4)
        c[0].metric("Peak before", f"{res['before']['peak_kw']:,.0f} kW")
        c[1].metric("Peak after", f"{res['after']['peak_kw']:,.0f} kW", f"-{res['peak_reduction_pct']:.1f}%",
                    delta_color="inverse")
        c[2].metric("Load factor", f"{res['after']['load_factor']:.3f}",
                    f"{res['after']['load_factor'] - res['before']['load_factor']:+.3f}")
        c[3].metric("Energy moved", f"{res['energy_moved_kwh']:,.0f} kWh")
        slot = d.groupby("start")[[C.TARGET, "new"]].sum() * S.KW_PER_KWH_SLOT   # system kW per slot
        curve = slot.groupby(slot.index.hour).mean()
        fig = go.Figure()
        fig.add_scatter(x=curve.index, y=curve[C.TARGET], name="before", line=dict(color=NAVY))
        fig.add_scatter(x=curve.index, y=curve["new"], name="after", line=dict(color=ORANGE))
        fig.update_layout(title="Average day of the sample, Aug–Sep 2026 (kW)", template="plotly_white",
                          xaxis_title="hour of day", yaxis_title="kW")
        st.plotly_chart(fig, width="stretch")
