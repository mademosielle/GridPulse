# GridPulse: technical note

Team DevX.zip · Odisha Energy Innovation Hackathon 2027 · Problem Statement 2 (Smart Meter Data Analytics for Consumer Insights)

GridPulse is a smart-meter intelligence platform that helps electricity distribution utilities understand consumer consumption patterns, identify peak-demand drivers and evaluate data-driven demand-shifting strategies.

## 1. Task and data

* **Scored task:** predict `Int-kWh-I` (active energy imported per 15-minute interval) for every meter and interval of October 2026: 3,001,065 rows across 1,091 meters. Metric: WAPE.
* **Data used:** only the released tables. `meter_load_survey` (15-min, ~1,094 meters, Sep 2025 to Sep 2026) is the target series; `meter_power_fail_events` (released in full for October) gives outage intervals; `reference/consumer_details` gives tariff category, division and contract load; `meter_registers` gives time-of-day zone shares for segmentation. No external data: the data guide allows public data for Problem 1 only.
* **Key constraint:** the test hides every reading in October, so each forecast is made from the 1st of the month with a horizon of 1 to 31 days.

## 2. Forecast method

**Leakage-safe windows.** Training reproduces the test exactly: one window per calendar month (Oct 2025 to Jun 2026 for training, Jul 2026 for early stopping, Aug and Sep 2026 for validation). Every feature for a window is built only from readings before its cutoff.

**Features (33).** Per meter and 15-minute slot, all scaled by the meter's 28-day mean:
* slot profiles over 7, 14, 28 and 56 days, by slot, slot × weekday and slot × weekend; 28-day median, 25th and 90th percentiles; 56-day median;
* the same weekday and slot last week, and the last day's value;
* trend ratios (7 vs 28 days, 28 vs 56 days), variability, share of zero readings overall and per slot;
* a population slot × weekday shape for meters with little history;
* calendar (slot, weekday, day of month, month, days ahead);
* minutes of the target slot inside a power-fail event (pairing each Occurrence with the next Restoration), and outage hours in the 28 days before the cutoff;
* tariff category, division, contract load.

**Loss aligned with the metric.** LightGBM predicts usage ÷ meter scale with L1 loss weighted by the scale. The weighted loss is then Σ|y − ŷ|, the WAPE numerator, so one model serves 0.05 kWh and 5 kWh meters on the same footing. Slots fully inside a power failure are set to zero.

**Bagged ensemble.** Memory limits training to a 35% row sample per month on a 16 GB machine. Three models, each trained on a different sample and with different leaf count, feature and row subsampling and L2, are averaged. Each model sees a different third of the data, so together they use more of it.

## 3. Results

| Method | WAPE, Aug–Sep 2026 (6.2 M rows) |
|---|---|
| 28-day-lag baseline (organisers' reference) | 0.374 |
| Same weekday × slot mean, 4 weeks before cutoff | 0.313 |
| Single LightGBM | 0.2594 – 0.2606 |
| **GridPulse, 3-model blend** | **0.2588** |

Error by horizon (days 1–7 / 8–14 / 15–21 / 22–31): 0.246 / 0.251 / 0.258 / 0.276.

**Rolling-origin backtest** (expanding window, single model): April 0.283, May 0.290, June 0.286, July 0.303, against 0.376 to 0.450 for the 28-day lag. The model wins in every fold.

**Uncertainty.** Split-conformal 90% intervals, scaled by meter level and calibrated per horizon bucket on August, covered 89.6% of September readings.

**Explainability.** SHAP on validation rows: the meter's own 28-day slot median dominates, then its slot 90th and 25th percentiles, the 14-day weekday/weekend profile and power-fail minutes in the target slot.

## 4. Consumer insights

* **Segments.** K-Means on normalised daily load shape (k = 3, best silhouette 0.41) finds round-the-clock users (697 meters, 75% of energy), daytime users (291 meters, busiest 10:00–13:00) and early-morning users (95 meters, busiest 06:00–08:00, many of them water-works pumping).
* **Peak drivers.** The daytime segment draws 21% of the energy but 36% of demand at the system's peak (peak index 1.76), so it is where shifting has most effect. Segments cut across tariffs: general-purpose meters split 362 / 201 / 7 across the three, so the tariff label alone does not say when a consumer uses power.
* **Unusual consumption.** Transparent rules (12 h of identical non-zero readings, 3 days of zero import not explained by a power-fail event, repeated spikes, a 50% level shift) flag 204 of 1,093 meters. Thresholds were set on the real distribution: the first settings flagged 56%, mostly premises closed overnight. An Isolation Forest ranks meter-days for review.
* **Scenarios.** An energy-conserving engine moves a share of load between chosen hours for chosen segments and participation rates. Example: moving 10% of load out of the three busiest hours into the six quietest, with half of meters taking part, lowers the sample peak by 1.9% and raises the load factor from 0.566 to 0.577. Participation is an input, not a prediction.

## 5. Responsible use

* Data and anything derived from it (features, predictions, models) stay outside the repository; the scripts refuse output or cache paths inside it. Meter and account ids are the utility's masks and are never unmasked.
* Every number in the dashboard traces to a few lines of code, with a simple baseline shown next to each model.
* Limits: time-of-day zone hours are not published, so register zones are reported as Z1–Z4; transformer and feeder links are by name only; only ~1,100 of ~22,000 register meters have load-survey data, so segment shares describe that sample.

## 6. Reproduce

```bash
pip install -r requirements.txt
python scripts/train_forecast.py --data <S2> --out ../gridpulse_out --team <TeamID> --bags 3 --shap --cache ../gridpulse_cache
python scripts/build_insights.py --data <S2> --out ../gridpulse_out
streamlit run app/dashboard.py -- --results ../gridpulse_out --data <S2>
```

A full `--bags 3` run takes about 1.7 hours on 4 CPU cores and 16 GB RAM.
