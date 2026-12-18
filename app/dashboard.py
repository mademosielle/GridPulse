"""GridPulse dashboard (Streamlit). Reads the files written by the two pipeline scripts.

    streamlit run app/dashboard.py -- --results /path/outside/repo [--data /path/to/S2]

Without --results the app builds a public demo on synthetic data (nothing from the hackathon).
Pages (top navigation): Story | Segments | Peak drivers | Forecast | Meter explorer |
Unusual consumption | Peak Challenge. Every page works from the results folder alone;
--data adds each meter's daily history and an exact 15-minute check in the challenge.
"""
import argparse
import html
import itertools
import json
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gridpulse import config as C, io, scenarios as S  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--results", default=None, help="folder written by the pipeline scripts; "
                "without it the app runs a public demo on synthetic data")
ap.add_argument("--data", default=None, help="S2 folder: meter history and exact scenario check")
args, _ = ap.parse_known_args()
REPO = Path(__file__).resolve().parents[1]
DEMO = args.results is None

st.set_page_config(page_title="GridPulse", page_icon="⚡", layout="wide")
ss = st.session_state

# Accessibility settings (sidebar widgets keep their values in session state; read them first)
TEXT_SCALE = {"Normal": 1.0, "Large": 1.15, "Extra large": 1.3}[ss.get("a11y_text", "Normal")]
CONTRAST = bool(ss.get("a11y_contrast", False))
CALM = bool(ss.get("a11y_calm", False))
CB_SAFE = bool(ss.get("a11y_cb", False))

if CB_SAFE:   # Okabe-Ito palette, distinguishable with the common forms of colour blindness
    ORANGE, CYAN, VIOLET, GREEN, AMBER, PINK, GREY = ("#E69F00", "#56B4E9", "#CC79A7", "#009E73",
                                                      "#F0E442", "#D55E00", "#999999")
else:
    ORANGE, CYAN, VIOLET, GREEN, AMBER, PINK, GREY = ("#FF7A1A", "#22B8CF", "#9775FA", "#40C057",
                                                      "#FAB005", "#F06595", "#8A94A6")
SEQ = [CYAN, ORANGE, VIOLET, GREEN, AMBER, PINK, GREY]
px.defaults.color_discrete_sequence = SEQ


@st.cache_resource(show_spinner=False)
def build_demo():
    """Public demo: generate synthetic meters (random processes, no hackathon data) and run
    the real pipeline on them in a temp folder. Nothing is written inside the repository."""
    root = Path(tempfile.gettempdir()) / "gridpulse_demo"
    data, out = root / "synthetic_S2", root / "results"
    if not (out / "typical_day_by_month.csv").exists():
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

# ---------------------------------------------------------------- look and feel
st.markdown("""<style>
@keyframes aurora {0% {background-position:0% 0%, 100% 100%, 0 0} 50% {background-position:30% 20%, 70% 80%, 0 0}
  100% {background-position:0% 0%, 100% 100%, 0 0}}
[data-testid="stApp"] {background:
  radial-gradient(900px 600px at 10% -10%, rgba(255,122,26,.16), transparent 60%),
  radial-gradient(900px 700px at 110% 110%, rgba(34,184,207,.14), transparent 60%),
  linear-gradient(rgba(34,184,207,.045) 1px, transparent 1px) 0 0/44px 44px,
  linear-gradient(90deg, rgba(34,184,207,.045) 1px, transparent 1px) 0 0/44px 44px, #0B1220;
  background-size:140% 140%, 140% 140%, 44px 44px, 44px 44px; animation:aurora 18s ease-in-out infinite}
[data-testid="stHeader"] {background:rgba(11,18,32,.55); backdrop-filter:blur(12px)}
[data-testid="stSidebar"] {background:rgba(18,27,46,.72); backdrop-filter:blur(14px)}
.kpi, .card, div[data-testid="stMetric"] {backdrop-filter:blur(10px)}
iframe {border-radius:20px}
html, body, [data-testid="stMain"], [data-testid="stAppViewContainer"], section.main {scroll-behavior:smooth}
.block-container {padding-top:4.2rem; max-width:1320px}
@keyframes fadeUp {from {opacity:0; transform:translateY(18px)} to {opacity:1; transform:none}}
@keyframes glow {0%,100% {box-shadow:0 0 0 rgba(255,122,26,0)} 50% {box-shadow:0 0 28px rgba(255,122,26,.35)}}
@keyframes shimmer {0% {background-position:0% 50%} 100% {background-position:200% 50%}}
@keyframes pulse {0%,100% {transform:scale(1)} 50% {transform:scale(1.06)}}
@property --n {syntax:'<integer>'; initial-value:0; inherits:false}
@keyframes count {from {--n:0}}
.count {animation:count 1.8s ease-out forwards; counter-reset:n var(--n)}
.count::after {content:counter(n)}
.hero {border-radius:22px; padding:38px 40px 30px; margin-bottom:8px; animation:fadeUp .7s ease-out;
  background:radial-gradient(1200px 300px at 0% 0%, rgba(255,122,26,.28), transparent 60%),
             radial-gradient(900px 300px at 100% 100%, rgba(34,184,207,.25), transparent 60%),
             rgba(128,128,128,.06);
  border:1px solid rgba(128,128,128,.25)}
.hero h1 {font-size:3rem; margin:0; line-height:1.1; font-weight:800;
  background:linear-gradient(90deg,#FF7A1A,#FAB005,#22B8CF,#9775FA,#FF7A1A); background-size:200% auto;
  -webkit-background-clip:text; background-clip:text; color:transparent; animation:shimmer 6s linear infinite}
.hero p.lead {font-size:1.2rem; opacity:.9; margin:.6rem 0 1.2rem; max-width:860px}
.chips a {display:inline-block; margin:4px 8px 4px 0; padding:8px 16px; border-radius:999px; font-weight:600;
  text-decoration:none !important; border:1px solid rgba(255,122,26,.55); color:inherit !important;
  background:rgba(255,122,26,.10); transition:all .2s}
.chips a:hover {background:rgba(255,122,26,.30); transform:translateY(-2px)}
.kpis {display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:14px; margin:18px 0 6px}
.kpi {border-radius:16px; padding:18px 20px; border:1px solid rgba(128,128,128,.25);
  background:rgba(128,128,128,.07); animation:fadeUp .8s ease-out both; transition:transform .2s}
.kpi:hover {transform:translateY(-4px); animation:glow 1.6s ease-in-out infinite}
.kpi .v {font-size:2.1rem; font-weight:800; line-height:1.15}
.kpi .l {font-size:.92rem; opacity:.8}
.kpi .s {font-size:.85rem; margin-top:4px; color:#40C057; font-weight:600}
.kpi:nth-child(2) {animation-delay:.1s} .kpi:nth-child(3) {animation-delay:.2s} .kpi:nth-child(4) {animation-delay:.3s}
.card {border-radius:16px; padding:18px 20px; border:1px solid rgba(128,128,128,.25);
  background:rgba(128,128,128,.06); animation:fadeUp .7s ease-out both; height:100%}
.card h4 {margin:0 0 .3rem}
.tag {display:inline-block; padding:2px 10px; border-radius:999px; font-size:.8rem; font-weight:700;
  background:rgba(34,184,207,.18); margin-right:6px}
.medal {font-size:4rem; text-align:center; animation:pulse 1.4s ease-in-out infinite}
.big {font-size:1.15rem}
div[data-testid="stMetric"] {background:rgba(128,128,128,.07); border:1px solid rgba(128,128,128,.25);
  border-radius:14px; padding:12px 16px; transition:transform .2s}
div[data-testid="stMetric"]:hover {transform:translateY(-3px)}
div[data-testid="stMetricLabel"] p {font-size:.9rem; opacity:.85}
h2 {scroll-margin-top:80px}
</style>""", unsafe_allow_html=True)
CONTRAST_CSS = """
[data-testid="stApp"] {background:#000 !important; animation:none !important}
.stApp, .stMarkdown, p, li, label, span, h1, h2, h3, h4 {color:#FFFFFF !important}
.stCaption p, .kpi .l, .hero p.lead, div[data-testid="stMetricLabel"] p {opacity:1 !important; color:#FFFFFF !important}
.kpi, .card, div[data-testid="stMetric"], .hero {background:#000 !important; border:2px solid #FFFFFF !important}
.hero h1 {color:#FFB000 !important; background:none !important; -webkit-text-fill-color:#FFB000}
a {color:#FFD54F !important; text-decoration:underline !important}
"""
CALM_CSS = """
*, *::before, *::after {animation:none !important; transition:none !important; scroll-behavior:auto !important}
"""
st.markdown(f"""<style>
:focus-visible {{outline:3px solid #FFB000 !important; outline-offset:2px}}
html {{font-size:{16 * TEXT_SCALE:.0f}px}}
{CONTRAST_CSS if CONTRAST else ""}
{CALM_CSS if CALM else ""}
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
rules_all = read("anomaly_rules.csv", index_col=0)


def segment_label(i):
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


NAMES = {} if summ is None else {str(i): segment_label(i) for i in summ.index}
SEG_COLOR = {n: SEQ[k % len(SEQ)] for k, n in enumerate(NAMES.values())}
ICON = {"Round-the-clock": "🏭", "Daytime": "☀️", "Early-morning": "🌅", "Late-day": "🌙"}


def nm(k):
    return NAMES.get(str(k), "Not segmented" if str(k) in ("unknown", "nan") else str(k))


def icon(name):
    return next((v for k, v in ICON.items() if name.startswith(k)), "🔌")


def pct(x, d=0):
    return f"{100 * x + 1e-9:.{d}f}%"


def show(fig, height=None, key=None):
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(l=10, r=10, t=56, b=10), legend_title_text="",
                      hoverlabel=dict(font_size=round(13 * TEXT_SCALE)), font=dict(size=round(12 * TEXT_SCALE)),
                      **({"height": height} if height else {}))
    if CONTRAST:
        fig.update_layout(paper_bgcolor="#000", plot_bgcolor="#000", font_color="#FFFFFF")
    st.plotly_chart(fig, width="stretch", theme="streamlit", key=key)


def kpis(items):
    """items: (value_html, label, sub). value_html may hold <span class=count style=--n:..>."""
    cells = "".join(f'<div class="kpi"><div class="v">{v}</div><div class="l">{lab}</div>'
                    f'{f"<div class=s>{s}</div>" if s else ""}</div>' for v, lab, s in items)
    st.markdown(f'<div class="kpis">{cells}</div>', unsafe_allow_html=True)


def counter(n):
    return f'<span class="count" style="--n:{int(n)}"></span>'


# ---------------------------------------------------------------- 3D scenes (three.js, bundled in app/static)
SCENE_JS = (Path(__file__).parent / "static" / "scenes.js").read_text()


def scene3d(bars, frames, opts, frame_labels=None, height=560, caption="", summary=""):
    """Render the bundled three.js bar-field engine. Three.js is served by Streamlit's static
    folder (enableStaticServing); a CDN copy is the fallback if that is switched off."""
    opts = {**opts, "calm": CALM, "summary": summary}
    cfg = json.dumps({"bars": bars, "frames": frames, "frameLabels": frame_labels, "opts": opts},
                     separators=(",", ":"))
    legend = "".join(f'<span><i style="background:{c}"></i>{html.escape(n)}</span>'
                     for n, c in opts.get("legend", []))
    page = f"""<!DOCTYPE html><html><head><style>
html,body {{margin:0;height:100%;background:transparent;overflow:hidden;font-family:"Source Sans Pro",sans-serif;color:#E8EEF7}}
#gp {{position:absolute;inset:0;border-radius:20px;overflow:hidden;cursor:grab;
  background:radial-gradient(ellipse at 50% 120%, rgba(255,122,26,.20), transparent 60%),
             radial-gradient(ellipse at 50% -20%, rgba(34,184,207,.18), transparent 60%), #0B1220;
  border:1px solid rgba(128,128,128,.25)}}
#gp:active {{cursor:grabbing}}
#gp:focus-visible {{outline:3px solid #FFB000;outline-offset:-3px}}
.ov {{position:absolute;pointer-events:none;z-index:2}}
#ttl {{top:18px;left:22px;font-size:22px;font-weight:800;letter-spacing:.3px;text-shadow:0 0 18px rgba(255,122,26,.6)}}
#sub {{top:50px;left:22px;font-size:13px;opacity:.75;max-width:60%}}
#frame {{top:16px;right:22px;font-size:40px;font-weight:800;color:#FF7A1A;text-shadow:0 0 22px rgba(255,122,26,.8);
  font-variant-numeric:tabular-nums}}
#legend {{bottom:16px;left:22px;font-size:13px}}
#legend span {{margin-right:16px;white-space:nowrap}}
#legend i {{display:inline-block;width:11px;height:11px;border-radius:3px;margin-right:6px;box-shadow:0 0 8px currentColor}}
#hint {{bottom:16px;right:22px;font-size:12px;opacity:.6}}
#play {{position:absolute;top:72px;right:24px;z-index:3;background:rgba(255,122,26,.18);color:#FF7A1A;
  border:1px solid rgba(255,122,26,.6);border-radius:999px;padding:4px 14px;font-size:14px;cursor:pointer}}
#tip {{position:absolute;display:none;z-index:4;pointer-events:none;background:rgba(11,18,32,.92);
  border:1px solid rgba(255,122,26,.6);border-radius:10px;padding:8px 12px;font-size:13px;line-height:1.4}}
#err {{position:absolute;inset:0;display:none;align-items:center;justify-content:center;opacity:.7}}
</style></head><body>
<div id="gp"></div>
<div class="ov" id="ttl">{html.escape(opts.get("title", ""))}</div>
<div class="ov" id="sub">{html.escape(opts.get("sub", ""))}</div>
<div class="ov" id="frame"></div><button id="play">❚❚</button>
<div class="ov" id="legend">{legend}</div>
<div class="ov" id="hint">drag to orbit · scroll to zoom · hover a bar</div>
<div id="tip"></div><div id="err">3D view could not start in this browser.</div>
<script>window.GP_SCENE = {cfg};</script>
<script>
function gpStart() {{ var s = document.createElement("script"); s.textContent = {json.dumps(SCENE_JS)};
  document.body.appendChild(s); }}
function gpLoad(urls) {{
  if (!urls.length) {{ document.getElementById("err").style.display = "flex"; return; }}
  var s = document.createElement("script"); s.src = urls[0];
  s.onload = function () {{ try {{ gpStart(); }} catch (e) {{ document.getElementById("err").style.display = "flex"; }} }};
  s.onerror = function () {{ gpLoad(urls.slice(1)); }};
  document.head.appendChild(s);
}}
gpLoad(["/app/static/three.min.js", "https://unpkg.com/three@0.149.0/build/three.min.js"]);
</script></body></html>"""
    if hasattr(st, "iframe"):
        st.iframe(page, height=height)
    else:
        components.html(page, height=height)
    if summary:
        with st.expander("Text summary of this 3D view"):
            st.markdown(summary)
    if caption:
        st.caption(caption)


def city_scene():
    """Every meter as a tower in its segment's district; heights follow its weekday shape hour by hour."""
    if profiles is None or "segment" not in profiles:
        return
    p = profiles.dropna(subset=["segment", "kwh_per_day"]).copy()
    p["segment"] = p["segment"].astype(int)
    shape_cols = [f"wd_h{h:02d}" for h in range(24)]
    p[shape_cols] = p[shape_cols].fillna(1.0)
    base = np.log1p(p["kwh_per_day"].clip(lower=0))
    p["base"] = 18 * base / max(base.quantile(0.98), 1e-6)
    bars, heights, x0, step = [], [], 0.0, 1.7
    legend = []
    for sgi, g in p.groupby("segment"):
        n = len(g)
        side = int(np.ceil(np.sqrt(n)))
        cells = [(i, j) for i in range(side) for j in range(side)]
        c = (side - 1) / 2
        cells.sort(key=lambda ij: (ij[0] - c) ** 2 + (ij[1] - c) ** 2)   # biggest meters in the middle
        g = g.sort_values("kwh_per_day", ascending=False)
        color = SEG_COLOR.get(nm(sgi), GREY)
        legend.append([f"{nm(sgi)} · {n} meters", color])
        for (i, j), (meter, r) in zip(cells, g.iterrows()):
            bars.append({"x": x0 + i * step, "z": (j - c) * step, "w": 1.15, "c": color,
                         "label": f"<b>{html.escape(str(meter))}</b><br>{html.escape(nm(sgi))}<br>"
                                  f"{r.kwh_per_day:,.0f} kWh/day · busiest {int(r.peak_hour) if pd.notna(r.peak_hour) else 0:02d}:00"})
            heights.append((r["base"] * np.clip(r[shape_cols].to_numpy(dtype=float), 0, 4) / 1.6).round(2))
        x0 += side * step + 7
    xs = [b["x"] for b in bars]
    mid = (min(xs) + max(xs)) / 2
    for b in bars:
        b["x"] = round(b["x"] - mid, 2)
        b["z"] = round(b["z"], 2)
    frames = np.array(heights).T.tolist()
    span = max(xs) - min(xs) + 40
    scene3d(bars, frames, {"title": "The energy city", "camera": [span * 0.36, span * 0.30, span * 0.46],
                           "sub": f"{len(bars):,} meters, one tower each. Height follows each meter's weekday use, "
                                  "hour by hour. Districts are the consumer segments.",
                           "legend": legend, "ground": span * 1.4, "frameMs": 1100, "targetY": 4},
            frame_labels=[f"{h:02d}:00" for h in range(24)], height=600,
            summary=" ".join(f"{nm(sgi)}: {len(g)} meters, median {g.kwh_per_day.median():.0f} kWh/day, "
                             f"busiest around {int(g.peak_hour.mode().iloc[0]) if g.peak_hour.notna().any() else 0:02d}:00."
                             for sgi, g in p.groupby("segment")))


def clock_scene():
    """24-hour clock in 3D: one ring per segment, bar height = load at that hour, animated month by month."""
    tm = read("typical_day_by_month.csv")
    if tm is None or summ is None:
        return
    tm = tm[tm["segment"].astype(str) != "unknown"].copy()
    months = tm.groupby("month")["kwh"].count()
    tm = tm[tm["month"].isin(months[months >= months.max() * 0.9].index)]
    piv = tm.pivot_table(index=["month", "segment"], columns="hour", values="kwh").fillna(0)
    segs_ = sorted(piv.index.get_level_values(1).unique(), key=str)
    month_list = sorted(piv.index.get_level_values(0).unique())
    bars, legend = [], []
    for k, sg in enumerate(segs_):
        r = 9 + 7 * k
        color = SEG_COLOR.get(nm(sg), GREY)
        legend.append([nm(sg), color])
        for h in range(24):
            a = h / 24 * 2 * np.pi
            bars.append({"x": round(r * np.sin(a), 2), "z": round(-r * np.cos(a), 2), "w": 1.7, "c": color,
                         "label": f"<b>{html.escape(nm(sg))}</b><br>{h:02d}:00 to {h + 1:02d}:00"})
    frames = []
    for m in month_list:
        f = []
        for sg in segs_:
            v = piv.loc[(m, sg)].reindex(range(24)).fillna(0).to_numpy() if (m, sg) in piv.index else np.zeros(24)
            mean = piv.xs(sg, level=1).to_numpy().mean() or 1
            f += (6 * v / mean).round(2).tolist()
        frames.append(f)
    rmax = 9 + 7 * (len(segs_) - 1) + 5
    labels = [{"x": round(rmax * np.sin(h / 24 * 2 * np.pi), 2), "z": round(-rmax * np.cos(h / 24 * 2 * np.pi), 2),
               "text": f"{h:02d}:00", "size": 11} for h in range(0, 24, 3)]
    scene3d(bars, frames, {"title": "The 24-hour clock in 3D", "camera": [0, 62, 48], "spin": 0.0012,
                           "sub": "One ring per segment. Bar height = that segment's load in each hour "
                                  "(relative to its own average), month by month.",
                           "legend": legend, "ring": [9 + 7 * k for k in range(len(segs_))], "labels": labels,
                           "ground": rmax * 2.6, "frameMs": 1400, "targetY": 2},
            frame_labels=[pd.Timestamp(m).strftime("%b %Y") for m in month_list], height=560,
            summary=" ".join(f"{nm(sg)} is busiest at {int(piv.xs(sg, level=1).mean().idxmax()):02d}:00 and quietest "
                             f"at {int(piv.xs(sg, level=1).mean().idxmin()):02d}:00, averaged over "
                             f"{len(month_list)} months." for sg in segs_))


# ---------------------------------------------------------------- game state
ss.setdefault("visited", set())
ss.setdefault("badges", {})
ss.setdefault("best_score", 0)
BADGES = {"explorer": ("🧭", "Explorer", "Opened every view"),
          "analyst": ("🧠", "Peak detective", "Guessed the peak driver"),
          "reader": ("⏰", "Meter whisperer", "Guessed a meter's busiest hour within 1 hour"),
          "bronze": ("🥉", "Bronze", "Cut the peak in the challenge"),
          "silver": ("🥈", "Silver", "Big peak cut in the challenge"),
          "gold": ("🥇", "Gold", "Near-best peak cut in the challenge"),
          "gentle": ("🌱", "Gentle planner", "Gold while moving under 3% of daily energy")}
N_PAGES = 8


def award(key):
    if key not in ss.badges:
        ss.badges[key] = True
        e, t, _ = BADGES[key]
        st.toast(f"Badge unlocked: {e} {t}", icon="🏅")


def visit(name):
    ss.visited.add(name)
    if len(ss.visited) >= N_PAGES:
        award("explorer")


def sidebar():
    with st.sidebar:
        st.markdown("## ⚡ GridPulse")
        st.caption("Smart-meter intelligence for distribution utilities")
        xp = 10 * len(ss.visited) + 25 * len(ss.badges)
        lvl = ["Visitor", "Explorer", "Analyst", "Planner", "Grid master"][min(xp // 60, 4)]
        st.markdown(f"**Level: {lvl}** · {xp} XP")
        st.progress(min(len(ss.visited) / N_PAGES, 1.0), text=f"{len(ss.visited)}/{N_PAGES} views explored")
        st.markdown("**Badges**")
        st.markdown("  ".join(f'<span title="{html.escape(t + ": " + d)}" style="font-size:1.6rem;'
                              f'{"" if k in ss.badges else "filter:grayscale(1);opacity:.25"}">{e}</span>'
                              for k, (e, t, d) in BADGES.items()), unsafe_allow_html=True)
        st.caption(f"{len(ss.badges)} of {len(BADGES)} unlocked. Hover a badge to see how to earn it.")
        if ss.best_score:
            st.caption(f"Best challenge score this session: **{ss.best_score}**")
        st.divider()
        with st.expander("♿ Accessibility", expanded=False):
            st.radio("Text size", ["Normal", "Large", "Extra large"], key="a11y_text", horizontal=True)
            st.toggle("High contrast", key="a11y_contrast", help="Black background, white text, strong borders")
            st.toggle("Reduce motion", key="a11y_calm",
                      help="Stops animations, background movement and auto-rotation in the 3D views")
            st.toggle("Colour-blind-safe colours", key="a11y_cb", help="Okabe-Ito palette")
            st.caption("3D views: click one, then use the arrow keys to orbit, + and − to zoom, "
                       "space to pause. Each 3D view has a text summary below it.")
        st.divider()
        st.caption("Mode: public demo, synthetic data" if DEMO else f"Results: `{R}`")
        st.caption("Data: " + ("connected" if args.data else "not connected (history and exact check off)"))


# ---------------------------------------------------------------- average-day model for the game
@st.cache_data
def seg_curves():
    """Average kW of each segment by hour (sum over its meters) from typical_day_by_segment."""
    td = read("typical_day_by_segment.csv", index_col=0)
    if td is None or summ is None:
        return None
    td = td[[c for c in td.columns if c in summ.index.astype(str)]]
    return td * S.KW_PER_KWH_SLOT * summ["meters"].reindex(td.columns.astype(int)).to_numpy()


def play(curves, groups, src, tgt, frac, part):
    """Move frac of source-hour energy into target hours (by existing use) for the chosen
    segments, part of their meters responding. Daily energy is unchanged."""
    new = curves.copy()
    for g in groups:
        c = np.array(new[g], dtype=float)
        moved = c[src] * frac * part
        c[src] -= moved
        w = c[tgt] + 1e-9
        c[tgt] += w / w.sum() * moved.sum()
        new[g] = c
    return new


@st.cache_data
def best_cut(_curves, key):
    """Best peak cut found by a small search, so medals adapt to any dataset."""
    curves = _curves
    base = curves.sum(axis=1)
    order = list(base.sort_values(ascending=False).index)
    low = list(base.sort_values().index)
    best = 0.0
    groups = list(curves.columns)
    subsets = [s for k in range(1, len(groups) + 1) for s in itertools.combinations(groups, k)]
    for gs, k, t, f in itertools.product(subsets, range(1, 9), (4, 6, 8), (0.1, 0.2, 0.3, 0.4, 0.5)):
        new = play(curves, gs, order[:k], low[:t], f, 1.0).sum(axis=1)
        best = max(best, (base.max() - new.max()) / base.max())
    return best


# ---------------------------------------------------------------- pages
def page_story():
    visit("story")
    v = metrics["validation_aug_sep"] if metrics else None
    n_m = len(profiles) if profiles is not None else 0
    st.markdown("""<div class="hero">
<h1>⚡ GridPulse</h1>
<p class="lead">Smart-meter intelligence for distribution utilities: <b>who uses how much electricity, when,
and what would change if some of it moved to other hours.</b></p>
<div class="chips"><a href="#the-consumers">👥 The consumers</a><a href="#the-peak">⚡ The peak</a>
<a href="#the-forecast">📈 The forecast</a><a href="#play">🎮 Play the challenge</a></div>
</div>""", unsafe_allow_html=True)
    if DEMO:
        st.info("**Demo on synthetic data.** Every number here comes from 40 randomly generated meters. "
                "Results on the official hackathon data are shown privately, because the data terms do "
                "not allow publishing them.", icon="🧪")
    items = [(counter(n_m), "smart meters analysed", "15-minute readings")]
    if v:
        m, b = v["model"]["WAPE"], v["baseline_lag28"]["WAPE"]
        items.append((f"{m:.3f}", "forecast error (WAPE, Aug–Sep)", f"▼ {(b - m) / b:.0%} vs 28-day baseline"))
    if summ is not None:
        items.append((counter(len(summ)), "consumer segments found", "by the shape of their day"))
    if rules_all is not None:
        items.append((counter(int(rules_all.filter(like="flag_").any(axis=1).sum())),
                      "meters with unusual consumption", f"of {len(rules_all):,} checked"))
    kpis(items)
    city_scene()

    st.header("👥 The consumers", anchor="the-consumers")
    st.markdown("Consumers fall into groups by **when** they use power, not just how much. "
                "Press ▶ to watch a typical day change month by month.")
    tm = read("typical_day_by_month.csv")
    if tm is not None:
        tm = tm[tm["segment"].astype(str) != "unknown"].copy()
        tm["segment"] = tm["segment"].map(nm)
        tm["kW per meter"] = tm["kwh"] * S.KW_PER_KWH_SLOT
        months = tm.groupby("month")["kwh"].count()
        tm = tm[tm["month"].isin(months[months >= months.max() * 0.9].index)].sort_values(["month", "hour"])
        fig = px.line(tm, x="hour", y="kW per meter", color="segment", animation_frame="month", markers=True,
                      color_discrete_map=SEG_COLOR, range_y=[0, tm["kW per meter"].max() * 1.1],
                      title="Typical day by segment, month by month (average kW per meter)")
        fig.update_xaxes(dtick=2, title="hour of day")
        fig.layout.updatemenus[0].buttons[0].args[1]["frame"]["duration"] = 700
        show(fig, 460)
    if summ is not None:
        cols = st.columns(len(summ))
        for col, (i, r) in zip(cols, summ.iterrows()):
            n = nm(i)
            col.markdown(f"""<div class="card"><h4>{icon(n)} {n}</h4>
<span class="tag">{int(r.meters)} meters</span><span class="tag">{pct(r.energy_share)} of energy</span>
<p style="margin:.6rem 0 0">Median <b>{r.kwh_per_day_median:.1f} kWh/day</b>, busiest around
<b>{int(r.peak_hour_mode):02d}:00</b>, weekend/weekday {r.weekend_ratio:.2f}.</p></div>""",
                         unsafe_allow_html=True)

    st.header("⚡ The peak", anchor="the-peak")
    pk = read("peak_drivers_by_segment.csv", index_col=0)
    if pk is not None:
        pk = pk.drop(index="unknown", errors="ignore")
        pk.index = [nm(i) for i in pk.index]
        top = pk["peak_index"].idxmax()
        st.markdown("**Quick quiz:** which group pushes the system peak the most for its size?")
        guess = st.radio("Your guess", list(pk.index), index=None, horizontal=True, key="quiz",
                         label_visibility="collapsed")
        if guess:
            if guess == top:
                st.success(f"Correct! {top} uses {pct(pk.loc[top, 'energy_share'])} of the energy but "
                           f"{pct(pk.loc[top, 'peak_share'])} of demand at peak times.", icon="🎯")
                award("analyst")
            else:
                st.error(f"Not quite. It is **{top}**: {pct(pk.loc[top, 'energy_share'])} of the energy, "
                         f"{pct(pk.loc[top, 'peak_share'])} of peak demand.", icon="🔎")
            long = pk[["energy_share", "peak_share"]].rename(columns={"energy_share": "share of energy",
                                                                      "peak_share": "share of peak demand"})
            fig = px.bar(long, barmode="group", text_auto=".0%", color_discrete_sequence=[CYAN, ORANGE],
                         title="Share of energy vs share of peak demand", labels={"value": "", "index": ""})
            fig.update_yaxes(tickformat=".0%")
            show(fig, 380)

    st.header("📈 The forecast", anchor="the-forecast")
    if v:
        st.markdown("Every forecast is made from the 1st of the month with **no readings from inside it**, "
                    "the same way the October test works. Lower error is better.")
        g = st.columns(3)
        for col, (name, val, color) in zip(g, [("GridPulse", v["model"]["WAPE"], ORANGE),
                                               ("4-week profile", v["baseline_profile4w"]["WAPE"], VIOLET),
                                               ("28-day lag", v["baseline_lag28"]["WAPE"], GREY)]):
            with col:
                gauge(name, val, color)

    st.header("🎮 Your turn", anchor="play")
    st.markdown("Can you flatten the peak by moving some consumption to quieter hours? Pick the groups, "
                "the hours and how many consumers join in, and earn a medal.")
    if st.button("🎮 Play the Peak Challenge", type="primary"):
        st.switch_page(P_CHALLENGE)


def gauge(name, val, color, top=0.5):
    fig = go.Figure(go.Indicator(mode="gauge+number", value=val,
                                 number={"valueformat": ".3f", "font": {"size": 40}},
                                 title={"text": name, "font": {"size": 18}}, gauge={"axis": {"range": [0, top]},
                                                              "bar": {"color": color}, "bgcolor": "rgba(0,0,0,0)",
                                                              "steps": [{"range": [0, top], "color": "rgba(128,128,128,.12)"}]}))
    show(fig, 230, key=f"g_{name}")


def page_segments():
    visit("segments")
    st.title("👥 Consumer segments")
    st.caption("Meters grouped by the shape of their day (K-Means on normalised hourly profiles), not by "
               "tariff. Size is kept out of the clustering, so a small shop and a large one with the same "
               "routine land together.")
    if summ is not None:
        c = st.columns(len(summ))
        for col, (i, r) in zip(c, summ.iterrows()):
            shape = shapes.loc[i].tolist() if shapes is not None and i in shapes.index else None
            col.metric(f"{icon(nm(i))} {nm(i)}", f"{int(r.meters)} meter{'s' * (int(r.meters) != 1)}", f"{pct(r.energy_share)} of energy",
                       delta_color="off", delta_arrow="off", chart_data=shape, chart_type="area",
                       help="Sparkline: the segment's weekday shape, hour 0 to 23")
    clock_scene()
    t1, t2, t3, t4 = st.tabs(["🕐 Daily rhythm", "🏷️ Tariff vs segment", "🧾 Billing zones", "📅 Month by month"])
    with t1:
        if shapes is not None:
            sh = shapes.T.rename(columns=nm)
            sh.index = [int(c[-2:]) for c in sh.index]
            left, right = st.columns([3, 2])
            with left:
                fig = px.line(sh, markers=True, color_discrete_map=SEG_COLOR,
                              title="Weekday shape (1.0 = the meter's own daily average)",
                              labels={"index": "hour of day", "value": "relative load", "variable": ""})
                show(fig, 420)
            with right:
                fig = go.Figure()
                for n in sh.columns:
                    fig.add_barpolar(r=sh[n], theta=[h * 15 for h in sh.index], name=n, opacity=.75,
                                     marker_color=SEG_COLOR.get(n))
                fig.update_layout(title="The 24-hour clock", polar=dict(
                    bgcolor="rgba(0,0,0,0)", radialaxis=dict(showticklabels=False, ticks=""), angularaxis=dict(direction="clockwise", rotation=90,
                                                              tickvals=list(range(0, 360, 45)),
                                                              ticktext=[f"{h:02d}:00" for h in range(0, 24, 3)])))
                show(fig, 420)
    with t2:
        xt = read("segment_vs_tariff.csv", index_col=0)
        if xt is not None:
            xt = xt.drop(index="All", errors="ignore").drop(columns="All", errors="ignore")
            xt = xt[xt.sum(axis=1) >= 5]
            share = xt.div(xt.sum(axis=1), axis=0).rename(columns=nm)
            fig = px.imshow(share, text_auto=".0%", aspect="auto", color_continuous_scale="Oranges",
                            title="How each tariff splits across segments (row = 100%)",
                            labels={"x": "segment", "y": "tariff", "color": "share"})
            show(fig, 460)
            st.caption("Tariffs with at least 5 meters. A tariff spread over several segments means the tariff "
                       "label alone does not tell you when those consumers use power.")
    with t3:
        tod = read("tod_zone_mix.csv", index_col=0)
        if tod is not None and segs is not None:
            z = tod.join(segs["segment"].astype(str)).dropna().groupby("segment").mean()
            z.index = [nm(i) for i in z.index]
            z.columns = [c.replace("share_", "") for c in z.columns]
            fig = px.bar(z, barmode="stack", text_auto=".0%", title="Billing time-of-day zone mix (meter registers)",
                         labels={"value": "share of energy", "index": "", "variable": "zone"})
            fig.update_yaxes(tickformat=".0%")
            show(fig, 420)
            st.caption("The clock hours of zones Z1–Z4 are not published, so they are shown as recorded.")
    with t4:
        mon = read("monthly_energy_by_segment.csv", index_col=0, parse_dates=True)
        if mon is not None:
            mon = mon[mon.sum(axis=1) > 0.2 * mon.sum(axis=1).median()]
            mon = mon.drop(columns=["unknown"], errors="ignore").rename(columns=nm) / 1000
            fig = px.area(mon, color_discrete_map=SEG_COLOR, title="Monthly energy by segment (MWh)",
                          labels={"value": "MWh", "month": "", "variable": ""})
            show(fig, 420)
        tm = read("typical_day_by_month.csv")
        if tm is not None:
            tm = tm[tm["segment"].astype(str) != "unknown"]
            pick = st.segmented_control("Surface for", sorted(tm["segment"].astype(str).unique()), format_func=nm,
                                        default=sorted(tm["segment"].astype(str).unique())[0], key="surf_seg")
            z = (tm[tm["segment"].astype(str) == (pick or str(tm["segment"].iloc[0]))]
                 .pivot_table(index="month", columns="hour", values="kwh") * S.KW_PER_KWH_SLOT)
            z = z[z.notna().sum(axis=1) >= 20]
            fig = go.Figure(go.Surface(z=z.to_numpy(), x=list(z.columns), y=list(z.index), colorscale="Inferno",
                                       contours={"z": {"show": True, "usecolormap": True, "project_z": True}},
                                       colorbar={"title": "kW"}))
            fig.update_layout(title="Month × hour landscape (average kW per meter). Drag to rotate",
                              scene=dict(xaxis_title="hour", yaxis_title="", zaxis_title="kW",
                                         camera=dict(eye=dict(x=1.6, y=-1.5, z=0.9)),
                                         xaxis=dict(backgroundcolor="rgba(0,0,0,0)"),
                                         yaxis=dict(backgroundcolor="rgba(0,0,0,0)"),
                                         zaxis=dict(backgroundcolor="rgba(0,0,0,0)")))
            show(fig, 560, key="surface")


def page_peaks():
    visit("peaks")
    st.title("⚡ Peak drivers")
    st.caption("Peak = the 5% of 15-minute slots with the highest total demand. Peak index = share of peak "
               "demand ÷ share of energy. Above 1, a group pushes the peak more than its size suggests.")
    by = st.segmented_control("Group by", ["Segment", "Tariff", "Feeder"], default="Segment")
    f = {"Segment": "peak_drivers_by_segment.csv", "Tariff": "peak_drivers_by_tariff.csv",
         "Feeder": "peak_drivers_by_feeder.csv"}[by or "Segment"]
    d = read(f, index_col=0)
    if d is None:
        st.info(f"{f} not found.")
        return
    d = d[d.index.notna() & ~d.index.astype(str).isin(["unknown", "nan"])]
    if by == "Feeder":
        d = d[d["meters"] >= 5]
    if by in (None, "Segment"):
        d.index = [nm(i) for i in d.index]
    d = d.sort_values("energy_share", ascending=False).head(25)
    d["pushes peak"] = np.where(d["peak_index"] > 1, "more than its size", "less than its size")
    left, right = st.columns([3, 2])
    with left:
        mx = max(d["energy_share"].max(), d["peak_share"].max()) * 1.1
        fig = px.scatter(d.reset_index(names="group"), x="energy_share", y="peak_share", size="meters",
                         color="pushes peak", hover_name="group", size_max=48,
                         color_discrete_map={"more than its size": ORANGE, "less than its size": CYAN},
                         title="Above the line = pushes the peak more than its size",
                         labels={"energy_share": "share of energy", "peak_share": "share of peak demand"})
        fig.add_shape(type="line", x0=0, y0=0, x1=mx, y1=mx, line=dict(dash="dash", color=GREY))
        fig.update_xaxes(tickformat=".0%", range=[0, mx])
        fig.update_yaxes(tickformat=".0%", range=[0, mx])
        show(fig, 470)
    with right:
        s = d.sort_values("peak_index").tail(15)
        fig = px.bar(s, x="peak_index", orientation="h", color="pushes peak", text_auto=".2f",
                     color_discrete_map={"more than its size": ORANGE, "less than its size": CYAN},
                     title="Peak index", labels={"index": "", "peak_index": ""})
        fig.add_vline(x=1, line_dash="dash", line_color=GREY)
        fig.update_layout(showlegend=False)
        show(fig, 470)
    top = d["peak_index"].idxmax()
    st.success(f"**{top}** has the highest peak index ({d.loc[top, 'peak_index']:.2f}): "
               f"{pct(d.loc[top, 'energy_share'], 1)} of energy, {pct(d.loc[top, 'peak_share'], 1)} of peak demand.",
               icon="🎯")
    with st.expander("See the table"):
        st.dataframe(d.drop(columns="pushes peak"), width="stretch", column_config={
            "energy_share": st.column_config.ProgressColumn("share of energy", format="percent", min_value=0,
                                                            max_value=float(d["energy_share"].max())),
            "peak_share": st.column_config.ProgressColumn("share of peak", format="percent", min_value=0,
                                                          max_value=float(d["peak_share"].max())),
            "peak_index": st.column_config.NumberColumn("peak index", format="%.2f")})
        st.download_button("⬇️ Download (CSV)", d.drop(columns="pushes peak").to_csv(), f"peak_drivers_{by}.csv",
                           "text/csv")


def page_forecast():
    visit("forecast")
    st.title("📈 Forecast quality")
    st.caption("Every forecast is made from the 1st of the month with no readings from inside it, exactly as "
               "in the October test. WAPE = total absolute error ÷ total energy; lower is better.")
    if metrics:
        v = metrics["validation_aug_sep"]
        g = st.columns(4)
        for col, (name, val, color) in zip(g, [("GridPulse", v["model"]["WAPE"], ORANGE),
                                               ("4-week profile", v["baseline_profile4w"]["WAPE"], VIOLET),
                                               ("28-day lag", v["baseline_lag28"]["WAPE"], GREY)]):
            with col:
                gauge(name, val, color)
        if "conformal_90" in metrics:
            with g[3]:
                cov = metrics["conformal_90"]["coverage"]
                fig = go.Figure(go.Indicator(mode="gauge+number", value=100 * cov, number={"suffix": "%"},
                                             title={"text": "90% band coverage", "font": {"size": 18}},
                                             gauge={"axis": {"range": [50, 100]}, "bar": {"color": GREEN},
                                                    "threshold": {"line": {"color": ORANGE, "width": 3},
                                                                  "value": 90}}))
                show(fig, 230, key="g_cov")
        t1, t2, t3 = st.tabs(["📅 Day by day", "🔁 Month by month", "🧩 What drives it"])
        with t1:
            vd = read("validation_daily.csv", index_col=0, parse_dates=True)
            if vd is not None:
                fig = go.Figure()
                for col, name, color, dash in [("actual", "actual", CYAN, None),
                                               ("forecast", "GridPulse", ORANGE, None),
                                               ("lag28", "28-day lag", GREY, "dot")]:
                    fig.add_scatter(x=vd.index, y=vd[col] / 1000, name=name, mode="lines",
                                    line=dict(color=color, dash=dash, width=2.5 if col != "lag28" else 1.5))
                fig.update_layout(title="Daily energy of all sample meters, actual vs forecast (MWh)",
                                  yaxis_title="MWh", hovermode="x unified")
                fig.update_xaxes(rangeslider_visible=True)
                show(fig, 470)
        with t2:
            left, right = st.columns(2)
            with left:
                hz = pd.Series(v["model_wape_by_horizon_days"])
                hz.index = ["days 1–7", "8–14", "15–21", "22–31"][:len(hz)]
                fig = px.bar(hz, text_auto=".3f", title="Error by days ahead (Aug–Sep 2026)",
                             color_discrete_sequence=[ORANGE], labels={"index": "", "value": "WAPE"})
                fig.update_layout(showlegend=False)
                show(fig, 400)
            with right:
                bt = metrics.get("backtest")
                if bt:
                    b = pd.DataFrame({r["fold"]: {"GridPulse": r["model"]["WAPE"],
                                                  "4-week profile": r["baseline_profile4w"]["WAPE"],
                                                  "28-day lag": r["baseline_lag28"]["WAPE"]} for r in bt}).T
                    b.index = [pd.Timestamp(i).strftime("%b %Y") for i in b.index]
                    b.loc["Aug–Sep 2026"] = [v["model"]["WAPE"], v["baseline_profile4w"]["WAPE"],
                                             v["baseline_lag28"]["WAPE"]]
                    fig = px.bar(b, barmode="group", color_discrete_sequence=[ORANGE, VIOLET, GREY],
                                 title="Rolling-origin backtest, month by month",
                                 labels={"index": "forecast month", "value": "WAPE", "variable": ""})
                    show(fig, 400)
        with t3:
            left, right = st.columns(2)
            vm = read("validation_by_meter.csv", index_col=0)
            with left:
                if vm is not None:
                    w = vm[["wape", "actual_kwh"]].dropna()
                    fig = px.scatter(w, x="actual_kwh", y=w["wape"].clip(upper=1.5), log_x=True, opacity=.6,
                                     color_discrete_sequence=[CYAN], hover_name=w.index,
                                     title="Bigger meters are forecast better",
                                     labels={"actual_kwh": "meter energy Aug–Sep (kWh, log)", "y": "WAPE"})
                    show(fig, 420)
                    st.caption(f"Median meter WAPE {vm['wape'].median():.2f}. Near-zero meters have high "
                               "relative error but little energy.")
            with right:
                imp = read("shap_importance.csv")
                if imp is not None:
                    fig = px.bar(imp.head(12).iloc[::-1], x="mean_abs_shap", y="feature", orientation="h",
                                 color="mean_abs_shap", color_continuous_scale="Oranges",
                                 title="What the forecast relies on (mean |SHAP|)",
                                 labels={"mean_abs_shap": "", "feature": ""})
                    fig.update_coloraxes(showscale=False)
                    show(fig, 420)


def grade(w):
    return next((g for t, g in [(0.15, "A+"), (0.25, "A"), (0.35, "B"), (0.5, "C")] if w < t), "D")


def page_meter():
    visit("meter")
    st.title("🔍 Meter explorer")
    if profiles is None:
        st.info("meter_profiles.csv not found: rerun scripts/build_insights.py.")
        return
    p = profiles.copy()
    p["segment_name"] = p["segment"].map(lambda s: nm(int(s)) if pd.notna(s) else "Not segmented")
    f1, f2, f3, f4 = st.columns([2, 2, 3, 1])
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
        return
    f4.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
    if f4.button("🎲 Surprise me", width="stretch"):
        ss["meter_pick"] = str(np.random.default_rng().choice(order))
        ss.pop("hour_guess_done", None)
    if ss.get("meter_pick") not in order:
        ss["meter_pick"] = order[0]
    meter = f3.selectbox(f"Meter ({len(order)} match, largest first)", order, key="meter_pick")
    r = profiles.loc[meter]
    vm = read("validation_by_meter.csv", index_col=0)
    seg_txt = nm(int(r.segment)) if pd.notna(r.segment) else "Not segmented"
    st.markdown(f"### {icon(seg_txt)} {meter} &nbsp;<span class='tag'>{seg_txt}</span>"
                f"<span class='tag'>tariff {r.get('tariff_category', '–')}</span>", unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown("**⏰ Mini-game: guess this meter's busiest hour before you look at the charts.**")
        g1, g2 = st.columns([4, 1])
        h = g1.slider("Busiest hour", 0, 23, 12, format="%d:00", key=f"hg_{meter}")
        if g2.button("Lock in", key=f"lock_{meter}", width="stretch"):
            ss["hour_guess_done"] = (meter, h)
        done = ss.get("hour_guess_done")
        if done and done[0] == meter and pd.notna(r.peak_hour):
            true_h = int(r.peak_hour)
            off = min(abs(done[1] - true_h), 24 - abs(done[1] - true_h))
            if off <= 1:
                st.success(f"Spot on! Busiest hour is {true_h:02d}:00 (you said {done[1]:02d}:00).", icon="🎯")
                award("reader")
            else:
                st.warning(f"Busiest hour is {true_h:02d}:00, you were {off} hours away. Try 🎲 another meter.",
                           icon="⏰")
    reveal = bool(ss.get("hour_guess_done")) and ss["hour_guess_done"][0] == meter

    c = st.columns(4)
    c[0].metric("Average use per day", f"{r.kwh_per_day:,.0f} kWh")
    c[1].metric("Busiest hour", (f"{int(r.peak_hour):02d}:00" if reveal else "🔒 guess first")
                if pd.notna(r.peak_hour) else "–")
    c[2].metric("Weekend / weekday", f"{r.weekend_ratio:.2f}" if pd.notna(r.weekend_ratio) else "–")
    if vm is not None and meter in vm.index and pd.notna(vm.loc[meter, "wape"]):
        w = vm.loc[meter, "wape"]
        c[3].metric("Forecast grade (Aug–Sep)", grade(w), f"WAPE {w:.2f}", delta_color="off", delta_arrow="off")
    info = {k: r.get(k) for k in ["contract_load", "division_description", "feeder_name", "dt_name"] if k in r}
    st.caption(" · ".join(f"{k.replace('_', ' ')}: {v}" for k, v in info.items() if pd.notna(v)))
    if rules_all is not None and meter in rules_all.index:
        fl = [k.replace("flag_", "").replace("_", " ") for k in rules_all.columns
              if k.startswith("flag_") and bool(rules_all.loc[meter, k])]
        (st.warning if fl else st.success)("Unusual consumption: " + (", ".join(fl) if fl else "none flagged"))

    if reveal:
        left, right = st.columns([3, 2])
        with left:
            prof = pd.DataFrame({"weekday": [r[f"wd_h{h:02d}"] for h in range(24)],
                                 "weekend": [r[f"we_h{h:02d}"] for h in range(24)]})
            fig = px.area(prof, color_discrete_sequence=[ORANGE, CYAN], title="Daily shape (1.0 = own average)",
                          labels={"index": "hour of day", "value": "relative load", "variable": ""})
            fig.update_traces(line_shape="spline")
            show(fig, 380)
        with right:
            tod = read("tod_zone_mix.csv", index_col=0)
            if tod is not None and meter in tod.index:
                z = tod.loc[meter].rename(lambda c: c.replace("share_", "")).sort_index()
                fig = px.pie(values=z.values, names=z.index, hole=0.55, title="Billing zone mix",
                             color_discrete_sequence=SEQ, category_orders={"names": list(z.index)})
                show(fig, 380)
    else:
        st.info("Lock in a guess to unlock the daily-shape charts.", icon="🔒")
    with st.expander("⚖️ Compare with other meters"):
        others = st.multiselect("Add up to 3 meters", [m for m in profiles.index if m != meter],
                                max_selections=3, key="cmp_meters",
                                help="Type to search by meter code")
        sel = [meter] + others
        cols = [f"wd_h{h:02d}" for h in range(24)]
        cmp_ = profiles.loc[sel, cols].T
        cmp_.index = range(24)
        fig = px.line(cmp_, markers=True, title="Weekday shape (1.0 = each meter's own average)",
                      labels={"index": "hour of day", "value": "relative load", "variable": "meter"})
        show(fig, 360, key="cmp_fig")
        tbl = profiles.loc[sel, ["kwh_per_day"] + (["peak_hour"] if reveal else []) + ["weekend_ratio"]].copy()
        tbl["segment"] = [nm(int(x)) if pd.notna(x) else "–" for x in profiles.loc[sel, "segment"]]
        st.dataframe(tbl, width="stretch", column_config={
            "kwh_per_day": st.column_config.NumberColumn("kWh/day", format="%.1f"),
            "peak_hour": st.column_config.NumberColumn("busiest hour", format="%d:00"),
            "weekend_ratio": st.column_config.NumberColumn("weekend ÷ weekday", format="%.2f")})
    if args.data:
        hst = history(args.data, meter)
        fig = px.area(hst, title="Daily energy, Sep 2025 – Sep 2026", color_discrete_sequence=[CYAN],
                      labels={"value": "kWh/day", "start": ""})
        fig.update_layout(showlegend=False)
        fig.update_xaxes(rangeslider_visible=True)
        show(fig, 380)
    pr = predictions()
    if pr is not None:
        g = pr[pr[C.KEY_METER] == meter].set_index(C.KEY_TIME)[C.PRED].sort_index()
        if len(g):
            fig = px.line(g * 4, title=f"October 2026 forecast, 15-minute ({g.sum():,.0f} kWh in total)",
                          color_discrete_sequence=[ORANGE], labels={"value": "kW", C.KEY_TIME: ""})
            fig.update_layout(showlegend=False)
            show(fig, 340)


def page_anomalies():
    visit("anomalies")
    st.title("🚨 Unusual consumption")
    st.caption("Plain rules a field engineer can check, plus an Isolation Forest that ranks meter-days for "
               "review. Thresholds were set on this data so they flag a workable list.")
    rules = rules_all
    if rules is None:
        st.info("anomaly_rules.csv not found.")
        return
    flags = {"flag_zero_run": ("🕳️ No import for 3+ days", "with no power-fail event recorded"),
             "flag_level_shift": ("📉 Level shift", "last 14 days ±50% vs the 56 before"),
             "flag_spike": ("⚡ Repeated spikes", "5+ slots above 3× the meter's 99th percentile"),
             "flag_flatline": ("➖ Flatline", "12 h+ of identical non-zero readings")}
    flags = {k: v for k, v in flags.items() if k in rules}
    flagged = rules.filter(like="flag_").any(axis=1)
    kpis([(counter(int(flagged.sum())), "meters flagged", f"of {len(rules):,} checked")] +
         [(counter(int(rules[k].sum())), t, why) for k, (t, why) in flags.items()])
    left, right = st.columns([2, 3])
    with left:
        cnt = pd.Series({t: int(rules[k].sum()) for k, (t, _) in flags.items()})
        fig = px.pie(values=cnt.values, names=cnt.index, hole=.6, title="What was flagged",
                     color_discrete_sequence=[ORANGE, VIOLET, AMBER, CYAN])
        fig.update_layout(annotations=[dict(text=f"<b>{int(flagged.sum())}</b><br>meters", showarrow=False,
                                            font_size=20)])
        show(fig, 400)
    with right:
        pick = st.pills("Show meters flagged for", [t for t, _ in flags.values()],
                        default=[t for t, _ in flags.values()], selection_mode="multi")
        keys = [k for k, (t, _) in flags.items() if t in (pick or [])]
        view = rules[rules[keys].any(axis=1)] if keys else rules.iloc[0:0]
        view = view.rename(columns={"zero_run_max_slots": "longest zero run (slots)",
                                    "flatline_max_slots": "longest flatline (slots)",
                                    "spike_slots": "spike slots", "level_shift": "level shift"})
        st.dataframe(view, width="stretch", height=330, column_config={
            "level shift": st.column_config.NumberColumn(format="%.2f")})
        st.download_button(f"⬇️ Download these {len(view)} meters (CSV)", view.to_csv(), "flagged_meters.csv",
                           "text/csv")
    a = read("anomaly_top500_meter_days.csv")
    if a is not None:
        st.subheader("🔬 Meter-days ranked by the Isolation Forest")
        a = a.head(300)
        fig = px.scatter(a, x="kwh_vs_own_median", y="peak_to_mean", size="anomaly_score", color="anomaly_score",
                         hover_name="METER_CODE", hover_data=["day", "kwh"], log_x=True,
                         color_continuous_scale="Inferno", size_max=22,
                         title="Each bubble is one meter-day: bigger and brighter = more unusual",
                         labels={"kwh_vs_own_median": "day's kWh ÷ meter's own median (log)",
                                 "peak_to_mean": "peak ÷ mean"})
        show(fig, 440)
        with st.expander("See the top 100 meter-days"):
            st.dataframe(a.head(100), width="stretch", hide_index=True)


def page_challenge():
    visit("challenge")
    st.title("🎮 Peak Challenge")
    st.markdown("<p class='big'>Flatten the peak. Move a share of consumption out of the busiest hours "
                "into quiet ones. Daily energy stays the same: you only change <b>when</b> it is used. "
                "Move too much and you create a new peak somewhere else.</p>", unsafe_allow_html=True)
    curves = seg_curves()
    if curves is None:
        st.info("typical_day_by_segment.csv not found: rerun scripts/build_insights.py.")
        return
    base = curves.sum(axis=1)
    best = best_cut(curves, str(R))
    tiers = [("gold", 0.8 * best), ("silver", 0.5 * best), ("bronze", 0.2 * best)]
    st.caption(f"Medals: 🥉 {pct(tiers[2][1], 1)} · 🥈 {pct(tiers[1][1], 1)} · 🥇 {pct(tiers[0][1], 1)} peak cut. "
               f"Best our search found: {pct(best, 1)}.")
    hours = list(range(24))
    seg_all = list(curves.columns)
    ranked = [int(h) for h in base.sort_values(ascending=False).index]
    at_peak = (curves.loc[ranked[0]] / curves.mean()).idxmax()    # group most over its average at the peak hour

    def preset(groups_, part_, n_src, n_tgt, frac_):
        ss.ch_groups, ss.ch_part, ss.ch_frac = groups_, part_, frac_
        ss.ch_src, ss.ch_tgt = sorted(ranked[:n_src]), sorted(ranked[::-1][:n_tgt])

    if "ch_groups" not in ss or not set(ss.ch_groups) <= set(seg_all):
        preset(seg_all, 25, 3, 4, 5)
    st.markdown("**Quick start:** try a ready-made plan, then tweak it.")
    b = st.columns(4)
    b[0].button("🌱 Gentle nudge", on_click=preset, args=(seg_all, 25, 3, 4, 10), width="stretch",
                help="Everyone, a quarter respond, 10% of the 3 busiest hours moves to the 4 quietest")
    b[1].button(f"{icon(nm(at_peak))} Target {nm(at_peak).split(' (')[0]}", on_click=preset,
                args=([at_peak], 60, 4, 6, 30), width="stretch",
                help="Only the group that is most above its usual level at the peak hour")
    b[2].button("🚀 Bold move", on_click=preset, args=(seg_all, 100, 5, 8, 40), width="stretch",
                help="Everyone moves a lot. Watch out for a new peak!")
    b[3].button("↺ Reset", on_click=preset, args=(seg_all, 25, 3, 4, 5), width="stretch")
    with st.container(border=True):
        c1, c2 = st.columns(2)
        groups = c1.pills("Who takes part", seg_all, selection_mode="multi", key="ch_groups",
                          format_func=lambda g: f"{icon(nm(g))} {nm(g)}")
        part = c2.slider("Consumers who respond", 0, 100, step=5, format="%d%%", key="ch_part") / 100
        c3, c4 = st.columns(2)
        src = c3.multiselect("Move energy away from", hours, key="ch_src", format_func=lambda h: f"{h:02d}:00")
        tgt = c4.multiselect("Into", hours, key="ch_tgt", format_func=lambda h: f"{h:02d}:00")
        frac = st.slider("Share of their energy in those hours that moves", 0, 60, step=5, format="%d%%",
                         key="ch_frac") / 100
    if not groups or not src or not tgt:
        st.warning("Pick at least one group, one hour to move from and one hour to move into.")
        return
    if set(src) & set(tgt):
        st.warning("An hour cannot be both a source and a target.")
        return
    new = play(curves, list(groups), [hours.index(h) for h in src], [hours.index(h) for h in tgt], frac, part)
    after = new.sum(axis=1)
    cut = (base.max() - after.max()) / base.max()
    moved = (curves.sum(axis=1) - after).clip(lower=0).sum() / base.sum()
    score = max(0, int(round(1000 * cut / best - 40 * 100 * moved))) if best > 0 else 0
    medal = next((m for m, t in tiers if cut >= t and cut > 0), None)

    left, right = st.columns([3, 1])
    with left:
        view = st.segmented_control("View", ["📈 Chart", "🌐 3D"], default="📈 Chart", key="ch_view",
                                    label_visibility="collapsed")
    if view == "🌐 3D":
        with left:
            top = float(max(base.max(), after.max()))
            floor = 0.8 * float(min(base.min(), after.min()))
            bars, hb, ha = [], [], []
            for h in hours:
                x = (h - 11.5) * 2.4
                bars.append({"x": round(x, 2), "z": -2.2, "w": 1.6, "c": "#5B6478",
                             "label": f"<b>{h:02d}:00 before</b><br>{base[h]:,.0f} kW"})
                bars.append({"x": round(x, 2), "z": 2.2, "w": 1.6,
                             "c": PINK if h in src else GREEN if h in tgt else ORANGE,
                             "label": f"<b>{h:02d}:00 after</b><br>{after[h]:,.0f} kW ({after[h] - base[h]:+,.0f})"})
                hb.append(round(28 * (base[h] - floor) / (top - floor), 2))
                ha.append(round(28 * (after[h] - floor) / (top - floor), 2))
            frames = [[v for pair in zip(hb, ha) for v in pair]]
            labels = [{"x": round((h - 11.5) * 2.4, 2), "z": 6.5, "text": f"{h:02d}:00", "size": 6}
                      for h in range(0, 24, 3)]
            scene3d(bars, frames, {"title": "Before (grey) and after (colour), hour by hour",
                                   "sub": f"Pink = moved from, green = moved into. Heights start at {floor:,.0f} kW so small changes show.",
                                   "camera": [10, 34, 62], "spin": 0.0, "labels": labels, "ground": 90,
                                   "targetY": 8}, height=470,
                    summary=f"Before: peak {base.max():,.0f} kW at {int(base.idxmax()):02d}:00. After: peak "
                            f"{after.max():,.0f} kW at {int(after.idxmax()):02d}:00. Energy moved out of "
                            f"{', '.join(f'{h:02d}:00' for h in src)} into {', '.join(f'{h:02d}:00' for h in tgt)}.")
    else:
        with left:
            fig = go.Figure()
            fig.add_scatter(x=hours, y=base, name="before", mode="lines", line=dict(color=GREY, width=2, dash="dot"))
            fig.add_scatter(x=hours, y=after, name="after", mode="lines", fill="tozeroy",
                            line=dict(color=ORANGE, width=3, shape="spline"), fillcolor="rgba(255,122,26,.18)")
            fig.add_hline(y=base.max(), line_dash="dash", line_color=GREY, annotation_text="old peak")
            fig.add_hline(y=after.max(), line_color=ORANGE, annotation_text="new peak",
                          annotation_position="bottom right")
            for h in src:
                fig.add_vrect(x0=h - .5, x1=h + .5, fillcolor=PINK, opacity=.10, line_width=0)
            for h in tgt:
                fig.add_vrect(x0=h - .5, x1=h + .5, fillcolor=GREEN, opacity=.10, line_width=0)
            fig.update_layout(title="Average day of the sample (kW). Pink = moved from, green = moved into",
                              xaxis=dict(title="hour of day", dtick=2), hovermode="x unified",
                              yaxis=dict(title="kW", range=[0.8 * min(base.min(), after.min()),
                                                            1.04 * max(base.max(), after.max())]))
            show(fig, 430)
    with right:
        e = {"gold": "🥇", "silver": "🥈", "bronze": "🥉"}.get(medal, "⚡" if cut > 0 else "🤔")
        st.markdown(f"<div class='medal'>{e}</div>", unsafe_allow_html=True)
        st.metric("Peak cut", pct(cut, 1), f"{after.max() - base.max():+,.0f} kW", delta_color="inverse")
        st.metric("Load factor", f"{after.mean() / after.max():.3f}",
                  f"{after.mean() / after.max() - base.mean() / base.max():+.3f}")
        st.metric("Score", score, help="1000 × (your cut ÷ best cut) − 40 per 1% of daily energy moved. "
                  "A good plan cuts the peak while asking consumers to move as little as possible.")
        st.progress(min(max(cut / best, 0), 1.0) if best > 0 else 0.0, text="toward the best cut")
    if cut < 0:
        st.error("You created a new, higher peak in the target hours. Try moving less or spreading it wider.",
                 icon="📈")
    elif medal:
        st.success(f"{medal.title()} medal! Peak down {pct(cut, 1)}, while consumers moved "
                   f"{pct(moved, 1)} of daily energy.", icon="🏅")
        for m in ("bronze", "silver", "gold")[:("bronze", "silver", "gold").index(medal) + 1]:
            award(m)
        if medal == "gold" and moved < 0.03:
            award("gentle")
        if score > ss.best_score:
            ss.best_score = score
            if medal == "gold":
                st.balloons()
    else:
        st.info("Not enough yet. Hint: look at which group is busiest when the peak happens.", icon="💡")
    plan = {"groups": [nm(g) for g in groups], "respond_share": part, "move_share": frac,
            "from_hours": src, "into_hours": tgt, "peak_before_kw": round(float(base.max()), 1),
            "peak_after_kw": round(float(after.max()), 1), "peak_cut_pct": round(100 * cut, 2),
            "energy_moved_share_of_day": round(float(moved), 4), "score": score}
    st.download_button("⬇️ Save this plan (JSON)", json.dumps(plan, indent=2), "gridpulse_plan.json",
                       "application/json")
    st.caption("This game uses each segment's average day, so it is instant. The peak on a real day can "
               "differ; the exact 15-minute check below replays every reading.")

    with st.expander("🔬 Exact check on 15-minute readings (Aug–Sep 2026)"):
        if not args.data:
            meta = read_json("insights_meta.json")
            st.info("Start the app with --data <S2 folder> to replay your plan on every reading. "
                    "Showing the saved example.")
            if meta:
                ex = meta["example_scenario"]
                d, res = ex["definition"], ex["result"]
                st.markdown(f"Move **{pct(d['shift_frac'])}** of energy out of "
                            f"**{', '.join(f'{h:02d}:00' for h in d['source_hours'])}** into "
                            f"**{', '.join(f'{h:02d}:00' for h in d['target_hours'])}**, with "
                            f"**{pct(d['participation'])}** of meters taking part: peak "
                            f"**−{res['peak_reduction_pct']:.1f}%**, load factor "
                            f"{res['before']['load_factor']:.3f} → {res['after']['load_factor']:.3f}.")
        elif st.button("Run my plan on every reading"):
            with st.spinner("Replaying every 15-minute reading..."):
                ls = survey_val(args.data)
                sc = S.Scenario("custom", frac, tuple(src), tuple(tgt), tuple(groups), part)
                d = S.apply(ls, sc, None if segs is None else segs["segment"].astype(str))
                res = S.summary(d)
            c = st.columns(4)
            c[0].metric("Peak before", f"{res['before']['peak_kw']:,.0f} kW")
            c[1].metric("Peak after", f"{res['after']['peak_kw']:,.0f} kW", f"-{res['peak_reduction_pct']:.1f}%",
                        delta_color="inverse")
            c[2].metric("Load factor", f"{res['after']['load_factor']:.3f}",
                        f"{res['after']['load_factor'] - res['before']['load_factor']:+.3f}")
            c[3].metric("Energy moved", f"{res['energy_moved_kwh']:,.0f} kWh")


def parse_upload(f):
    """Any CSV with a time column and an energy column (kWh per reading, any interval).
    Returns hourly-of-day mean kWh per hour, daily totals and the cleaned readings."""
    d = pd.read_csv(f)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tcol = next((c for c in d.columns if not pd.api.types.is_numeric_dtype(d[c])
                     and pd.to_datetime(d[c].head(500), errors="coerce").notna().mean() > 0.9), None)
    ncol = next((c for c in d.columns if c != tcol and pd.api.types.is_numeric_dtype(d[c])), None)
    if tcol is None or ncol is None:
        raise ValueError("Need one date-time column and one numeric kWh column.")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t = pd.to_datetime(d[tcol], errors="coerce")
    d = pd.DataFrame({"t": t, "kwh": pd.to_numeric(d[ncol], errors="coerce")}).dropna().sort_values("t")
    if len(d) < 24:
        raise ValueError("Need at least 24 readings.")
    hourly = d.set_index("t")["kwh"].resample("1h").sum(min_count=1).dropna()
    by_hour = hourly.groupby(hourly.index.hour).mean().reindex(range(24)).interpolate().bfill().ffill()
    daily = d.set_index("t")["kwh"].resample("1D").sum(min_count=1).dropna()
    return by_hour, daily, d, (tcol, ncol)


def page_check():
    visit("check")
    st.title("🧪 Check a load profile")
    st.markdown("Bring your own numbers: type a typical day or upload readings from any meter. GridPulse "
                "tells you which consumer group it behaves like, when it is busiest, and what shifting some use "
                "out of the system's busiest hours would mean.")
    st.caption("🔒 Your input is processed in memory for this session only. Nothing is stored or sent anywhere.")
    curves = seg_curves()
    mode = st.radio("How do you want to give the data?", ["✍️ Type a typical day", "📤 Upload a CSV"],
                    horizontal=True, key="chk_mode")
    by_hour, daily = None, None
    if mode.startswith("✍️"):
        starts = {"Flat (same every hour)": np.full(24, 1.0)}
        td = read("typical_day_by_segment.csv", index_col=0)
        if td is not None:
            for c in td.columns:
                if c != "unknown":
                    starts[f"Like {nm(c)}"] = (td[c] * 4).to_numpy()
        c1, c2 = st.columns([2, 1])
        start = c1.selectbox("Start from", list(starts), key="chk_start",
                             help="Pick a starting shape, then edit any hour in the table.")
        scale = c2.number_input("Scale the whole day by", 0.1, 100.0, 1.0, 0.1, key="chk_scale",
                                help="Multiply every hour, e.g. 2 for a consumer twice as large.")
        base_df = pd.DataFrame({"hour": [f"{h:02d}:00" for h in range(24)],
                                "kWh in this hour": np.round(starts[start] * scale, 3)})
        ed = st.data_editor(base_df, hide_index=True, width="stretch", height=300, key=f"chk_ed_{start}_{scale}",
                            disabled=["hour"], column_config={"kWh in this hour": st.column_config.NumberColumn(
                                min_value=0.0, max_value=1e5, step=0.1, format="%.3f")})
        by_hour = pd.Series(ed["kWh in this hour"].fillna(0).to_numpy(dtype=float), index=range(24))
    else:
        tmpl = pd.DataFrame({"timestamp": pd.date_range("2026-08-01", periods=96 * 2, freq="15min"),
                             "kwh": np.round(0.2 + 0.3 * np.sin(np.linspace(0, 4 * np.pi, 192)) ** 2, 3)})
        st.download_button("⬇️ Download a template CSV", tmpl.to_csv(index=False), "gridpulse_template.csv",
                           "text/csv", help="Two columns: a date-time and the kWh used in each reading.")
        f = st.file_uploader("Upload readings (CSV: a date-time column and a kWh column, any interval)",
                             type=["csv"], key="chk_file")
        if f is None:
            st.info("Upload a file to start, or switch to typing a day.", icon="📤")
            return
        try:
            by_hour, daily, rd, (tcol, ncol) = parse_upload(f)
        except Exception as e:   # bad file: tell the user what we need instead of crashing
            st.error(f"Could not read this file: {e}", icon="⚠️")
            return
        st.success(f"Read {len(rd):,} readings from **{tcol}** and **{ncol}**, "
                   f"{rd.t.min():%d %b %Y} to {rd.t.max():%d %b %Y}.", icon="✅")
    if by_hour is None or by_hour.sum() <= 0:
        st.warning("Enter some consumption first: every hour is zero.")
        return

    shape = by_hour / by_hour.mean()
    dist = None
    if shapes is not None:
        cen = shapes[[f"wd_h{h:02d}" for h in range(24)]]
        dist = pd.Series({nm(i): float(np.sqrt(((shape.to_numpy() - r.to_numpy()) ** 2).mean()))
                          for i, r in cen.iterrows()})
    kwh_day = float(by_hour.sum())
    peak_h = int(by_hour.idxmax())
    sys_peak_hours = list(curves.sum(axis=1).nlargest(3).index.astype(int)) if curves is not None else []
    quiet_hours = list(curves.sum(axis=1).nsmallest(4).index.astype(int)) if curves is not None else []
    share_peak = float(by_hour[sys_peak_hours].sum() / kwh_day) if sys_peak_hours else np.nan
    items = [(f"{kwh_day:,.1f}", "kWh per day", f"≈ {kwh_day * 30:,.0f} kWh a month"),
             ((f"{peak_h:02d}:00", "busiest hour", f"{by_hour.max():,.2f} kWh in that hour")
              if by_hour.mean() / by_hour.max() < 0.97 else ("none", "busiest hour", "the day is almost flat")),
             (f"{by_hour.mean() / by_hour.max():.2f}", "load factor", "1.0 = perfectly flat day")]
    if sys_peak_hours:
        items.append((pct(share_peak), "of use in the system's 3 busiest hours",
                      f"{', '.join(f'{h:02d}:00' for h in sys_peak_hours)} · 12.5% if flat"))
    kpis(items)
    left, right = st.columns([3, 2])
    with left:
        fig = go.Figure()
        fig.add_bar(x=list(range(24)), y=by_hour, name="this profile", marker_color=ORANGE)
        if dist is not None:
            best = dist.idxmin()
            k = next(i for i in shapes.index if nm(i) == best)
            fig.add_scatter(x=list(range(24)), y=shapes.loc[k, [f"wd_h{h:02d}" for h in range(24)]].to_numpy()
                            * by_hour.mean(), name=f"{best}, same size", mode="lines",
                            line=dict(color=CYAN, width=3, dash="dash"))
        for h in sys_peak_hours:
            fig.add_vrect(x0=h - .5, x1=h + .5, fillcolor=PINK, opacity=.12, line_width=0)
        fig.update_layout(title="Your day, hour by hour (pink = system's busiest hours)",
                          xaxis=dict(title="hour of day", dtick=2), yaxis_title="kWh", hovermode="x unified")
        show(fig, 400)
    with right:
        if dist is not None:
            sim = (100 * np.exp(-dist)).round(0)
            best = dist.idxmin()
            st.markdown(f"<div class='card'><h4>{icon(best)} Behaves most like: {best}</h4>"
                        f"<p>Shape similarity <b>{sim[best]:.0f}%</b>. Its busiest hour is {peak_h:02d}:00.</p></div>",
                        unsafe_allow_html=True)
            fig = px.bar(sim.sort_values(), orientation="h", text_auto=".0f", color=sim.sort_values().index,
                         color_discrete_map=SEG_COLOR, title="Similarity to each segment (%)",
                         labels={"value": "", "index": ""})
            fig.update_layout(showlegend=False)
            fig.update_xaxes(range=[0, 100])
            show(fig, 260)
    if sys_peak_hours:
        st.subheader("💡 What if some use moved out of the busiest hours?")
        mv = st.slider("Share of use in the system's busiest hours that moves", 0, 100, 20, 5, format="%d%%",
                       key="chk_mv") / 100
        moved = float(by_hour[sys_peak_hours].sum() * mv)
        new = by_hour.copy()
        new[sys_peak_hours] *= (1 - mv)
        w = new[quiet_hours] + 1e-9
        new[quiet_hours] += w / w.sum() * moved
        c = st.columns(3)
        c[0].metric("Moved each day", f"{moved:,.2f} kWh", f"{moved * 30:,.0f} kWh a month", delta_arrow="off",
                    delta_color="off")
        c[1].metric("Your use in busiest hours", f"{new[sys_peak_hours].sum():,.2f} kWh",
                    f"{-moved:+,.2f} kWh", delta_color="inverse")
        c[2].markdown(f"<div class='card'><b>Into the system's quiet hours</b><br>"
                      f"{', '.join(f'{h:02d}:00' for h in sorted(quiet_hours))}</div>", unsafe_allow_html=True)
        st.caption("Daily energy stays the same: this changes when it is used, not how much. Under a "
                   "time-of-day tariff, use moved out of peak hours is billed at the lower rate.")
        out = pd.DataFrame({"hour": range(24), "kwh_before": by_hour.round(4), "kwh_after": new.round(4)})
        st.download_button("⬇️ Download this profile and plan (CSV)", out.to_csv(index=False),
                           "gridpulse_my_profile.csv", "text/csv")
    if daily is not None and len(daily) > 3:
        st.subheader("📅 Day by day")
        med = daily.median()
        flags = daily[(daily < 0.05 * med) | (daily > 3 * med)]
        fig = px.bar(daily, color_discrete_sequence=[CYAN], title="Energy per day (kWh)",
                     labels={"value": "kWh", "t": ""})
        fig.update_layout(showlegend=False)
        show(fig, 320)
        if len(flags):
            st.warning(f"{len(flags)} unusual day(s): near zero or over 3× the typical day "
                       f"({', '.join(f'{d:%d %b}' for d in flags.index[:8])}).", icon="🚨")
        else:
            st.success("No unusual days: none near zero or over 3× the typical day.", icon="✅")


# ---------------------------------------------------------------- navigation
P_STORY = st.Page(page_story, title="Story", icon="🏠", default=True, url_path="story")
P_CHALLENGE = st.Page(page_challenge, title="Peak Challenge", icon="🎮", url_path="challenge")
PAGES = [P_STORY,
         st.Page(page_segments, title="Segments", icon="👥", url_path="segments"),
         st.Page(page_peaks, title="Peak drivers", icon="⚡", url_path="peaks"),
         st.Page(page_forecast, title="Forecast", icon="📈", url_path="forecast"),
         st.Page(page_meter, title="Meter explorer", icon="🔍", url_path="meter"),
         st.Page(page_anomalies, title="Unusual consumption", icon="🚨", url_path="anomalies"),
         st.Page(page_check, title="Check a profile", icon="🧪", url_path="check"),
         P_CHALLENGE]
nav = st.navigation(PAGES, position="top")
nav.run()
sidebar()
