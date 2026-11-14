# Power BI build guide (FlightPulse)

I could not create a `.pbix` file (Power BI Desktop is a Windows app I cannot operate), so this guide lists exactly what to load, how to model it, and the DAX measures. A working **Streamlit** version of the same four pages is in `dashboard/app.py` (run `.venv/Scripts/streamlit.exe run dashboard/app.py`) and shows what the finished report should look like.

## 1. Files to load (Home > Get data)

| File | Connector | Grain | Rows |
|---|---|---|---|
| `data/aggregates/airport_daily_metrics.parquet` | Parquet | airport x day, all carriers | about 87 thousand |
| `data/aggregates/ua_airport_daily_metrics.parquet` | Parquet | airport x day, UA only | about 30 thousand |
| `data/aggregates/carrier_monthly_metrics.csv` | Text/CSV | carrier x month | 104 |
| `data/aggregates/hour_block_metrics.csv` | Text/CSV | carrier (or UA hub) x weekday x scheduled hour | a few thousand |
| `data/aggregates/route_metrics.csv` | Text/CSV | route x carrier (100+ flights) | thousands |
| `reports/airport_clusters.csv`, `reports/cluster_profiles.csv` | Text/CSV | airport profiles | 120 / 5 |

The Parquet files are git-ignored (regenerate them with `scripts/04_metrics_stats.py`). All tables carry raw counts (`completed`, `arr_ontime_flights`, `dep_ontime_flights`, `arr_late_flights`, `arr_late_minutes`, ...), so every ratio below is an exact `SUM / SUM`, never an average of averages.

## 2. Data model (star schema)

Create three small dimension tables (Modeling > New table):

```DAX
Date = CALENDAR(DATE(2026,1,1), DATE(2026,8,31))
Airport = DISTINCT(airport_daily_metrics[Origin])
Carrier = DISTINCT(carrier_monthly_metrics[Reporting_Airline])
```

Relationships (all many-to-one, single direction from the dimension): `airport_daily_metrics[FlightDate]` to `Date[Date]`, `airport_daily_metrics[Origin]` to `Airport[Origin]`, `ua_airport_daily_metrics[FlightDate]` to `Date[Date]`, `ua_airport_daily_metrics[Origin]` to `Airport[Origin]`, `carrier_monthly_metrics[Reporting_Airline]` to `Carrier[Reporting_Airline]`. Why it matters: a DAX measure only responds to a slicer if a relationship carries the filter to the table it sums (filter context).

## 3. DAX measures (put them in a table called `_Measures`)

```DAX
Total Flights        = SUM(airport_daily_metrics[flights])
Completed Flights    = SUM(airport_daily_metrics[completed])

Arrival OTP %        = DIVIDE(SUM(airport_daily_metrics[arr_ontime_flights]), [Completed Flights])
Departure OTP %      = DIVIDE(SUM(airport_daily_metrics[dep_ontime_flights]), [Completed Flights])

Avg Delay (delayed flights) =
    DIVIDE(SUM(airport_daily_metrics[arr_late_minutes]), SUM(airport_daily_metrics[arr_late_flights]))

Delay Min per Flight = DIVIDE(SUM(airport_daily_metrics[arr_delay_minutes_all]), [Completed Flights])
Cancellation %       = DIVIDE(SUM(airport_daily_metrics[cancelled]), [Total Flights])
Taxi-out Excess      = DIVIDE(SUM(airport_daily_metrics[taxi_excess_sum]), SUM(airport_daily_metrics[taxi_flights]))

Late-Aircraft Share  =
    DIVIDE(SUM(airport_daily_metrics[LateAircraftDelay_min]),
           SUM(airport_daily_metrics[CarrierDelay_min]) + SUM(airport_daily_metrics[WeatherDelay_min]) +
           SUM(airport_daily_metrics[NASDelay_min]) + SUM(airport_daily_metrics[SecurityDelay_min]) +
           SUM(airport_daily_metrics[LateAircraftDelay_min]))

-- Month-over-month change in arrival OTP (percentage points)
Arrival OTP MoM =
    [Arrival OTP %] - CALCULATE([Arrival OTP %], DATEADD('Date'[Date], -1, MONTH))

-- Selected airport versus the whole network (ALL removes the airport filter)
Arrival OTP vs Network =
    [Arrival OTP %] - CALCULATE([Arrival OTP %], ALL(Airport))

-- Status pill for the hub cards: thresholds are the median and 25th percentile of airport departure OTP
-- (printed by the Streamlit app and in reports/metrics_*.csv); store them as two parameters.
Hub Status =
    SWITCH(TRUE(),
           [Departure OTP %] >= [Healthy Threshold], "Healthy",
           [Departure OTP %] <= [Critical Threshold], "Critical",
           "Watch")
```

`DIVIDE` returns blank instead of an error when the denominator is zero. `CALCULATE` changes the filter context, `ALL` removes a filter, `DATEADD` shifts the date filter back one month.

## 4. Pages

1. **Network overview**: KPI cards (Arrival OTP, Departure OTP, Cancellation %, Avg Delay of delayed flights, Delay Min per Flight, Total Flights), line chart of Arrival OTP by month (UA versus all), carrier bar chart sorted by OTP with UA highlighted. Slicers: carrier, month.
2. **UA hub health**: one card per hub (ORD, EWR, IAH, DEN, SFO, IAD, LAX) from `ua_airport_daily_metrics` with Hub Status, OTP, Cancellation %, Taxi-out Excess and a daily sparkline; drill-through page with OTP by scheduled hour and delay-cause mix.
3. **Causes and propagation**: stacked bar of the five cause-minute columns; "delay wave" combo chart (columns: delay rate by hour; line: Late-Aircraft Share) from `hour_block_metrics`; calendar heat map of daily Arrival OTP.
4. **Risk insights**: results table from `reports/results_model_A_fast.csv` and `results_model_B_fast.csv`, and the SHAP images from `images/`. (Live prediction needs Python, so the simulator exists only in the Streamlit app.)

Design tokens used in the Streamlit version: background `#0B1220`, cards `#121C30`, accent `#4C8DFF`, good `#2DD4BF`, watch `#F5B84B`, bad `#F2546B`; chart titles state the finding; at most six KPI cards per page.

## 5. Tips

- Keep the report light: only aggregated tables, no raw flight rows.
- Use field-level formatting: percentages with one decimal, minutes with zero decimals.
- Test every page by asking "can a manager read the answer in 10 seconds?".
- If Power BI is too heavy, Tableau Public can read the same CSV files (use the same ratios as calculated fields: `SUM([arr_ontime_flights]) / SUM([completed])`).
- Publishing from a personal account is usually not possible; export screenshots or PDF for the README instead.
