# FlightPulse

**Airline Operations Delay Prediction & Operational Health Analytics** on US BTS On-Time Performance data, January to August 2026, with United Airlines (UA) as the focus carrier.

An airline Network / Station Operations Control team needs to (a) understand where and why delays happen, (b) predict which flights are at risk, and (c) track operational health. This project does all three on 4,728,732 scheduled flights.

## Key results (all numbers come from the scripts in this repository)

| Question | Answer |
|---|---|
| How common are delays? | 23.6% of completed flights arrive 15+ min late; 2.2% of scheduled flights are cancelled. UA: 21.7% late, 1.2% cancelled |
| When do delays happen? | The departure delay rate rises from 11.0% (05:00-09:59) to 37.5% at 20:00; late-arriving aircraft cause 40.0% of delay minutes |
| Where is UA weakest? | ORD has the lowest UA departure on-time share (75.2%) and the longest taxi-out (30.5 min) |
| **Model B**: will a flight that pushed back arrive late? | Test ROC-AUC **0.9705**, PR-AUC 0.955 (the rule "late departure means late arrival" reaches 0.880) |
| **Model A**: which flights are at risk the day before? | Test ROC-AUC **0.723**, PR-AUC 0.492 (airport-hour history rule: 0.700). A modest ranking tool: the riskiest decile of flights is delayed 59.1% of the time, the safest decile 6.7% (28.0% overall) |

Models are trained on January-May, tuned on June and scored once on July-August (time-based split, never random). History features use only earlier days, and a perturbation test proves it (`reports/leakage_test.txt`).
A longer `full` training profile (forest on all rows, more XGBoost tuning) changed the best models by at most 0.0004 ROC-AUC, so the limit is the information in the features, not the tuning (study guide section 21b). A feature ablation shows departure delay alone gives Model B 0.934.
The honest reading: the at-departure model is strong mostly because the departure delay already tells most of the story; the pre-departure model is useful for ranking, not as a yes/no alarm.
See [`reports/management_summary.md`](reports/management_summary.md) for the one-page summary.

## Repository map

| Path | What it is |
|---|---|
| `scripts/` | The pipeline, one numbered script per phase (each skips finished work and logs to `logs/`) |
| `src/` | Shared code: configuration, data loading, features, metrics, modelling helpers |
| `notebooks/01` to `09` | Nine notebooks, one per phase, with their real outputs saved inside (readable on GitHub without running anything) |
| `notebooks/00_run_in_colab.ipynb` | Runs the same scripts in Google Colab from a Drive folder |
| `reports/HOW_TO_RUN.md` | How to set the project up on a new computer: a 10-minute dashboard path and a full reproduction path |
| `dashboard/app.py` | Streamlit "Ops Control Room" with a flight-risk simulator |
| `reports/` | Study guide, data-quality report, EDA insights, statistics, clustering, model results, SHAP explanations, Power BI build guide, management summary |
| `images/` | EDA, clustering, statistics and SHAP charts |
| `data/aggregates/` | Small metric tables for dashboards (raw data is not in the repository) |
| `decision_log.md` | Every non-obvious decision, with reasons, alternatives and limitations |

## How to run

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt      # on Linux/macOS: .venv/bin/python
.venv/Scripts/python.exe scripts/00_download_data.py             # 8 BTS zip files, about 243 MB
.venv/Scripts/python.exe scripts/01_load_raw.py
.venv/Scripts/python.exe scripts/02_quality_and_clean.py
.venv/Scripts/python.exe scripts/03_eda.py
.venv/Scripts/python.exe scripts/04_metrics_stats.py
.venv/Scripts/python.exe scripts/05_clustering.py
.venv/Scripts/python.exe scripts/06_features.py
.venv/Scripts/python.exe scripts/07_train_models.py A
.venv/Scripts/python.exe scripts/07_train_models.py B
.venv/Scripts/python.exe scripts/09_explain.py A
.venv/Scripts/python.exe scripts/09_explain.py B
.venv/Scripts/python.exe scripts/10_export_dashboard_data.py
.venv/Scripts/python.exe scripts/11_make_summary.py
.venv/Scripts/streamlit.exe run dashboard/app.py
```

Run times logged on an 8-core desktop add up to roughly 20 minutes for the default `fast` profile (without the download); `FLIGHTPULSE_PROFILE=full` tunes more and takes longer. Seed 42 is used everywhere.
Data source: BTS "Reporting Carrier On-Time Performance (1987-present)", monthly files `https://www.transtats.bts.gov/PREZIP/On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{YEAR}_{MONTH}.zip`.

## Limitations

- Only January-August 2026; no weather or air-traffic-programme data; results describe prediction, not causes.
- The test months (summer) are harder than the training months (28.0% vs 21.7% of departures delayed), so raw probabilities are too high there until recalibrated.
- `UA` means flights operated by UA itself: to my knowledge regional-partner flights appear under other carrier codes (to verify against BTS documentation).
- The alert threshold rests on an assumed cost ratio (a missed delay costs 3x a false alarm); a sensitivity table is in `reports/`.
- Power BI: a `.pbix` is not included (see `reports/PowerBI_build_guide.md` for the files, relationships and DAX); the Streamlit app is the working dashboard.

More detail: [`decision_log.md`](decision_log.md) and [`reports/Flight_Delay_Project_Study_Guide.md`](reports/Flight_Delay_Project_Study_Guide.md).
