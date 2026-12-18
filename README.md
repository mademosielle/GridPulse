# GridPulse

**GridPulse is a smart-meter intelligence platform that helps electricity distribution utilities understand consumer consumption patterns, identify peak-demand drivers and evaluate data-driven demand-shifting strategies.**

Built by **Team DevX.zip** for Problem Statement 2 (*Smart Meter Data Analytics for Consumer Insights*) of the Odisha Energy Innovation Hackathon 2027.

> **Data policy.** This repository contains code only. The hackathon dataset, samples of it, and anything derived from it (features, predictions, models, figures) are never committed. `.gitignore` blocks data file types, and every script refuses to write output inside the repo. See [docs/DATA_POLICY.md](docs/DATA_POLICY.md).

---

## 1. Problem

A distribution utility with smart meters records every consumer every 15 minutes, but billing still sees one number per month. The questions planners ask are behavioural:

| Question | What GridPulse answers it with |
|---|---|
| Who consumes how much, and when? | Normalised daily load shapes, clustered into behavioural segments |
| Do tariff categories describe behaviour? | Segment × `tariff_category` cross-tab |
| Which consumers drive the aggregate peak? | Energy share vs peak-slot share per segment / tariff / transformer |
| What will each meter use next month? | 15-minute LightGBM forecast with calibrated intervals |
| Which readings look wrong? | Explainable rules + Isolation Forest ranking |
| What if some load moved to other hours? | Transparent, energy-conserving scenario engine |

### Formal forecasting task

For every meter *m* and 15-minute slot *t* in the test month (October 2026), predict active import energy `Int-kWh-I`, ŷ<sub>m,t</sub> ≥ 0. All readings inside the test month are hidden, so the forecast horizon runs from 1 to 31 days. The score is

$$\mathrm{WAPE} = \frac{\sum_{m,t} |y_{m,t} - \hat y_{m,t}|}{\sum_{m,t} |y_{m,t}|}$$

The organisers' reference is a 28-day-lag seasonal naive forecast, at about **0.40 WAPE**.

## 2. Data used (schema only)

| Table | Grain | Used for |
|---|---|---|
| `meter_load_survey` | 15 min, ~1.1k meters | target, profiles, segmentation, peaks, anomalies |
| `meter_registers` | daily cumulative, ~22k meters, 4 time-of-day zones | ToD energy mix at scale |
| `meter_power_fail_events` | one row per Occurrence / Restoration | paired into intervals; minutes of each slot without supply |
| `reference/consumer_details` | one row per meter | `tariff_category`, `contract_load`, DT and feeder roll-ups |
| `consumer_billing` | monthly | planned: reconciliation of metered vs billed energy |

Column names live in one place: [`src/gridpulse/config.py`](src/gridpulse/config.py), checked against the organisers' data dictionary.

## 3. Pipeline

```mermaid
flowchart TD
    A[Raw parquet<br/>train / val / test] --> B[DuckDB scans<br/>dedupe keys, cast types]
    B --> C[Clean frames<br/>slot start = end - 15 min]
    B --> D[Power-fail pairing<br/>Occurrence → Restoration]
    C --> E[Cutoff features<br/>7/28/56-day slot profiles,<br/>trends, zero share, calendar]
    D --> E
    C --> S[Load-shape features<br/>24h normalised profile,<br/>weekend ratio, variability]
    E --> F[LightGBM<br/>y/scale, L1 weighted by scale = WAPE]
    F --> G[Rolling-origin backtest<br/>vs 28-day lag and 4-week profile]
    F --> H[SHAP<br/>global + per-meter]
    F --> I[Split conformal<br/>90% intervals by horizon]
    S --> K[K-Means<br/>K by silhouette]
    K --> L[Segments × tariff category]
    K --> M[Peak drivers<br/>energy share vs peak share]
    C --> N[Rules + Isolation Forest<br/>anomaly ranking]
    M --> O[Scenario engine<br/>shift x% from hours S to T]
    F & L & M & N & O --> P[Streamlit dashboard]
```

### 3.1 Cleaning (`io.py`)
DuckDB reads the monthly parquet files directly and resolves duplicate `(METER_CODE, INTERVAL_END_TIME)` keys before pandas sees them. `INTERVAL_END_TIME` is the end of a slot, so every slot is re-keyed to its start (the 23:45–24:00 slot belongs to the previous day). Power-fail rows are single events, so each `Occurrence` is paired with the next `Restoration` of the same meter; an occurrence with no restoration is dropped rather than given an invented length. Daily cumulative registers are differenced into monthly energy per ToD zone, with negative differences (resets, meter swaps) set to missing.

### 3.2 Forecaster (`features.py`, `forecast.py`)
* **Leakage-safe windows.** Every training example is built the way the test is: a cutoff at the 1st of a month, features only from readings before it, targets for the whole month. One window per month from October 2025.
* **Features.** Per-meter slot profiles over 7/14/28/56 days (by slot, slot×weekday, slot×weekend; mean, median, 25th and 90th percentiles), the same weekday and slot last week, per-slot zero share, trend ratios, coefficient of variation, share of zero readings, last observed day, a population profile for new meters, calendar, minutes of the slot covered by a power-fail interval (this table is released for the test month), hours without supply in the 28 days before the cutoff, tariff category, division and contract load.
* **Objective aligned to the metric.** The model predicts y / scale (scale = meter's 28-day mean) with L1 loss weighted by scale. The weighted loss Σ scale·|y/scale − p| equals Σ|y − p·scale|, the WAPE numerator, so one model serves very small and very large consumers.
* **Validation.** Train on windows to June 2026, early-stop on July, score August and September 2026 (the released validation months). `--backtest` adds rolling-origin folds (April–July 2026, expanding window). Results are reported against the 28-day-lag baseline and a cutoff-fair 4-week profile baseline, overall and by horizon week.
* **Final model.** Refit on every window to September 2026 with 1.1× the early-stopped rounds, predict October, and check row count, key uniqueness and non-negativity before writing `<TeamID>_S2_predictions.parquet`.

### 3.3 Uncertainty (`intervals.py`)
Split conformal prediction: residuals normalised by meter scale are calibrated on August (a month the point model was not trained or early-stopped on), separately per horizon week, and coverage is checked on September. This is the method MAPIE implements, written out in ~30 lines so the guarantee is easy to audit.

### 3.4 Explanations (`explain.py`)
TreeSHAP on the LightGBM model: global mean |SHAP| per feature and per-meter local attributions for the dashboard.

### 3.5 Segmentation (`segmentation.py`)
Each meter is described by *shape*, not size: its 24-hour weekday and weekend profiles divided by its own mean, weekend ratio, zero share and day-to-day variability. Features are standardised, K-Means is fitted for K = 3…8, and K is chosen by silhouette score. Segments are then cross-tabulated against `tariff_category` to show where one billing category hides several behaviours. For the ~22k register-only meters, the 4-zone ToD energy mix extends the same view.

### 3.6 Peak drivers (`peaks.py`)
For any grouping (segment, tariff, transformer, feeder): the group's share of total energy vs its share of energy in the top 5% of aggregate slots. A peak index above 1 marks a group that contributes more to the peak than to the energy total.

### 3.7 Anomalies (`anomalies.py`)
Four rules a field engineer can verify (flatline runs, zero runs not explained by a power-fail interval, spikes over 3× the meter's 99th percentile, level shifts over ±50%), plus an Isolation Forest over meter-days on interpretable features (kWh vs own median, peak-to-mean, zero share, night share), ranked for review rather than thresholded.

### 3.8 Scenario engine (`scenarios.py`)
A scenario moves a share of energy from source hours to target hours for a chosen set of segments and a participation rate. Energy is conserved per meter per day and redistributed in proportion to existing use in the target hours. Outputs: aggregate peak kW before/after, peak time, load factor and energy moved. Every number is plain arithmetic a planner can check by hand.

### 3.9 Dashboard (`app/dashboard.py`)
Streamlit views (top navigation, dark theme, 3D scenes drawn with three.js r149, bundled in `app/static/` and served by Streamlit's static file serving): **Story** (an interactive 3D "energy city" where every meter is a tower whose height follows its day hour by hour, then a scrolling walk-through: who consumes how much and when, an animated month-by-month typical day, a quiz on what drives the peak, forecast gauges), **Segments** (a 3D 24-hour clock animated month by month, a 3D month × hour surface, daily rhythm, tariff split, time-of-day zone mix, month by month), **Peak drivers** (by segment, tariff or feeder), **Forecast** (baselines, horizon, backtest, daily actual vs forecast, per-meter error, SHAP), **Meter explorer** (any meter's profile, flags, history and October forecast, with a guess-the-busiest-hour mini-game), **Unusual consumption**, and the **Peak Challenge**, where the user moves load between hours, sees the peak change instantly and earns medals; with `--data` the same plan is replayed on every 15-minute reading. Badges and XP in the sidebar track what has been explored. **Check a profile** takes your own input (type a 24-hour day or upload any CSV of readings) and reports the matching segment, busiest hour, share of use in the system's busiest hours and what moving some of it would change; input is processed in memory only. An **Accessibility** panel in the sidebar offers larger text, high contrast, reduced motion and a colour-blind-safe (Okabe-Ito) palette; the 3D views take keyboard input and have text summaries. Tables and plans can be downloaded as CSV or JSON. Every view works from the results folder alone.

## 4. Results

Validation on the official data: forecasts for August and September 2026 (6.2 million meter-slots), each made from the 1st of the month with no in-month readings, exactly as in the test.

| Model | WAPE (Aug–Sep 2026) |
|---|---|
| 28-day-lag baseline (organisers' reference) | 0.374 |
| 4-week weekday × slot profile baseline | 0.313 |
| **GridPulse LightGBM, 3-model blend** | **0.259** |

That is 31% lower error than the 28-day-lag baseline. Error grows slowly with horizon:

| Days ahead | 1–7 | 8–14 | 15–21 | 22–31 |
|---|---|---|---|---|
| WAPE | 0.246 | 0.251 | 0.258 | 0.276 |

| Iteration | WAPE (Aug–Sep 2026) |
|---|---|
| Round 1: 26 features, learning rate 0.1, early-stopped at 259 rounds | 0.261 |
| Round 2: + same weekday last week, 14-day profiles, 56-day median, 25th percentile, per-slot zero share, recent outage hours (33 features) | 0.259–0.261 |
| Round 3: average of 3 models, each trained on a different 35% row sample with different leaves / feature and row subsampling / L2 (`--bags 3`); single models 0.2605, 0.2606, 0.2594 | **0.2588** |

Bagging is how the model uses more of the data without more memory: each model sees a different third of every training month.

Tried and dropped: sampling 60% of rows per training month (out of memory at 16 GB RAM) and 255 leaves (worse on the July early-stopping month).

A rerun of `scripts/train_forecast.py` from this repository (15 Dec, early-stopped at 126 rounds) gave 0.2605, so round-to-round differences of ±0.002 are within run-to-run noise.

### Rolling-origin backtest

Expanding window, one fold per month, each forecast made from the 1st with no in-month readings.

| Forecast month | Training months | GridPulse | 4-week profile | 28-day lag |
|---|---|---|---|---|
| Apr 2026 | 5 | **0.283** | 0.324 | 0.376 |
| May 2026 | 6 | **0.290** | 0.329 | 0.378 |
| Jun 2026 | 7 | **0.286** | 0.331 | 0.401 |
| Jul 2026 | 8 | **0.303** | 0.382 | 0.450 |
| Aug–Sep 2026 (validation) | 11 | **0.260** | 0.313 | 0.374 |

The model beats both baselines in every fold, by 25–33% against the 28-day lag.

### Prediction intervals

Split-conformal 90% intervals, scaled by each meter's level and calibrated per horizon bucket on August 2026, covered **89.7%** of September 2026 readings for the single model and **89.6%** for the 3-model blend (target 90%).

### What the forecast relies on (SHAP, validation rows)

The meter's own 28-day median for that 15-minute slot dominates (mean |SHAP| 0.25), followed by its 90th and 25th percentiles for the slot, the 14-day weekday/weekend profile and the 28-day mean. Power-fail minutes in the target slot and the calendar month are next.

### Consumption segments (K-Means on daily load shape, Oct 2025 – Sep 2026)

k = 3 had the best silhouette (0.41; k = 4–8 scored 0.35–0.39).

| Segment | Meters | Median kWh/day | Typical shape | Share of energy | Share of system peak | Peak index |
|---|---|---|---|---|---|---|
| Round-the-clock | 697 | 35.0 | flat across 24 h | 75% | 60% | 0.80 |
| Daytime | 291 | 25.2 | ramps from 09:00, highest 10:00–13:00 | 21% | 36% | **1.76** |
| Early-morning | 95 | 16.1 | highest 06:00–08:00; 44 of 95 are water-works pumping | 5% | 4% | 0.84 |

Peak index = share of system peak ÷ share of energy. The daytime segment draws 21% of the energy but 36% of the demand at the system's peak, so it is where demand-shifting has the most effect. Segments cut across tariffs: general-purpose (LT_GENPRPS) meters split 362 / 201 / 7, so the tariff label alone does not tell a utility when a consumer uses power. By tariff, LT_GENPRPS is 72% of energy and 74% of peak demand; public lighting is 2.2% of energy but 0.3% of peak.

### Unusual consumption

Rule thresholds were set on the real data: the first limits (4 h flatline, 12 h zero run) flagged 56% of meters, mostly premises closed overnight. With 12 h of identical non-zero readings, 3 days of zero import not covered by a power-fail event, 5+ spike slots, or a 50% level shift, **204 of 1,093 meters (19%)** are flagged: 124 zero runs, 97 level shifts, 73 spikes, 14 flatlines. Isolation Forest ranks meter-days for review (top 500 exported), led by days where one slot carries the whole day's import.

### Example scenario

Moving 10% of load out of the three highest-demand hours into the six lowest, with 50% of meters taking part, cuts the sample's peak by 68 kW (1.9%) and lifts the load factor from 0.566 to 0.577. Energy is conserved: 146,030 kWh moved, net change −104 kWh (0.07%, from rounding at day edges). The dashboard's Peak Challenge lets a user change every input.

These are aggregate metrics only; the data, predictions and per-meter outputs stay outside this repository. The test suite runs the full pipeline on synthetic data from `scripts/make_synthetic.py`; those numbers only check that the code works.

## Live demo

**https://gridpulse-wfzuu99uplsnivyrlv7snq.streamlit.app/** (synthetic data)

`streamlit run app/dashboard.py` with no arguments starts a **public demo on synthetic data**: it generates 40 random meters, runs the full pipeline on them in a temp folder and opens the dashboard with a "synthetic data" banner. This is what the hosted demo runs. The official-data results are shown only from a private results folder (`--results`), as the data terms require.

## 5. Reproduce

```bash
pip install -r requirements.txt

# forecast: validation metrics, intervals, SHAP, final predictions
python scripts/train_forecast.py --data /path/to/S2 --out ../gridpulse_out --team <TeamID> --bags 3 --backtest --shap \
    --cache ../gridpulse_cache   # optional: re-use feature windows between runs

# segmentation, peak drivers, anomalies, example scenario
python scripts/build_insights.py --data /path/to/S2 --out ../gridpulse_out

# dashboard
streamlit run app/dashboard.py -- --results ../gridpulse_out --data /path/to/S2
```

`--out` must be outside the repository; the scripts stop otherwise. About 16 GB RAM is enough with the default `--sample-frac 0.35`.

**No data? Run everything on synthetic data:**
```bash
python scripts/make_synthetic.py --out /tmp/s2_fake --meters 40
python scripts/train_forecast.py --data /tmp/s2_fake --out /tmp/s2_out --team DEMO --shap
python scripts/build_insights.py --data /tmp/s2_fake --out /tmp/s2_out
python scripts/score.py /tmp/s2_out/DEMO_S2_predictions.parquet /tmp/s2_fake/_answers/test_truth.parquet
pytest -q
```

## 6. Repository layout

```
src/gridpulse/
  config.py        column names, splits, model settings
  io.py            DuckDB loaders, power-fail pairing, register differencing
  features.py      cutoff-based forecast features
  forecast.py      LightGBM fit/predict, baselines, rolling-origin backtest
  intervals.py     split-conformal prediction intervals
  explain.py       SHAP global and local explanations
  segmentation.py  load-shape features, K-Means, tariff cross-tab, ToD mix
  peaks.py         peak-driver decomposition, typical-day curves
  anomalies.py     rule flags and Isolation Forest
  scenarios.py     energy-conserving demand-shift scenarios
  metrics.py       WAPE, MAE, RMSE
scripts/           train_forecast, build_insights, make_synthetic, score
app/dashboard.py   Streamlit app
tests/             unit tests + synthetic end-to-end test
docs/              data policy, technical note
```

## 7. Design choices and limits

* **No external data.** The data guide allows public data (weather, holidays) for Problem 1 only, so the Problem 2 model uses the released tables alone.
* **Simple models on purpose.** One gradient-boosted model with a metric-aligned loss, one clustering method and one anomaly detector, each with a transparent baseline next to it. Every result in the dashboard can be traced to a few lines of code.
* **ToD zone hours are not published**, so register zones are reported as Z1–Z4 rather than mapped to clock hours.
* **Scenarios describe what would change if load moved,** not whether consumers would move it; participation is an explicit input, not a prediction.

## 8. Team DevX.zip

| Member | Role |
|---|---|
| Monalisha Bal | Data Engineering Lead |
| Jyoti Prasad Mohanta | ML Forecasting Lead |
| Hitesh Mishra | Analytics & Optimisation Lead |
| Smrutiranjan Sahoo | MLOps & Visualisation Lead |
