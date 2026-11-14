"""Operational-health metrics: one function, exact definitions, reused for every grouping.

Definitions (all computed per group of flights):
  arr_otp               share of COMPLETED flights with ArrDelay < 15 min (arrival on-time performance)
  dep_otp               share of COMPLETED flights with DepDelay < 15 min
  avg_delay_of_delayed  mean arrival delay minutes among flights that arrived 15+ min late (severity)
  delay_min_per_flight  total arrival delay minutes (early = 0) / completed flights (overall pain)
  cancel_rate           cancelled / scheduled flights
  divert_rate           diverted / scheduled flights
  completion_factor     1 - cancel_rate (flights not cancelled / scheduled)
  taxi_out_excess       mean of (TaxiOut - typical TaxiOut of that airport and scheduled hour), minutes
  late_aircraft_share   LateAircraftDelay minutes / all cause minutes (delay propagation vs local causes)
"""
import numpy as np
import pandas as pd

CAUSES = ["CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay", "LateAircraftDelay"]


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Add the helper columns the aggregation needs (works on a copy of the needed columns)."""
    d = df.copy()
    comp = d["status"] == "Completed"
    d["is_comp"] = comp.astype("int8")
    d["dep_ok"] = (comp & (d["DepDel15"] == 0)).astype("int8")
    d["arr_ok"] = (comp & (d["ArrDel15"] == 0)).astype("int8")
    d["arr_late"] = (comp & (d["ArrDel15"] == 1)).astype("int8")
    d["arr_late_min"] = np.where(d["arr_late"] == 1, d["ArrDelayMinutes"].fillna(0), 0).astype("float32")
    d["arr_delay_min_all"] = np.where(comp, d["ArrDelayMinutes"].fillna(0), 0).astype("float32")
    typical = d["TaxiOut"].where(comp).groupby([d["Origin"], d["sched_dep_hour"]], observed=True).transform("median")
    d["taxi_excess"] = (d["TaxiOut"] - typical).astype("float32")
    d["taxi_n"] = d["taxi_excess"].notna().astype("int8")
    d["taxi_excess"] = d["taxi_excess"].fillna(0)
    return d


def aggregate(d: pd.DataFrame, by) -> pd.DataFrame:
    """Group prepared data and compute every metric. `by` is a column name or a list of names."""
    g = d.groupby(by, observed=True)
    a = g.agg(flights=("is_comp", "size"), completed=("is_comp", "sum"), cancelled=("Cancelled", "sum"),
              diverted=("Diverted", "sum"), dep_ok=("dep_ok", "sum"), arr_ok=("arr_ok", "sum"),
              arr_late=("arr_late", "sum"), arr_late_min=("arr_late_min", "sum"),
              arr_delay_min_all=("arr_delay_min_all", "sum"), taxi_excess_sum=("taxi_excess", "sum"),
              taxi_n=("taxi_n", "sum"), **{c: (c, "sum") for c in CAUSES})
    out = pd.DataFrame(index=a.index)
    out["flights"] = a.flights
    out["completed"] = a.completed
    out["cancelled"] = a.cancelled
    out["diverted"] = a.diverted
    out["arr_otp"] = a.arr_ok / a.completed.replace(0, np.nan)
    out["dep_otp"] = a.dep_ok / a.completed.replace(0, np.nan)
    out["avg_delay_of_delayed"] = a.arr_late_min / a.arr_late.replace(0, np.nan)
    out["delay_min_per_flight"] = a.arr_delay_min_all / a.completed.replace(0, np.nan)
    out["cancel_rate"] = a.cancelled / a.flights
    out["divert_rate"] = a.diverted / a.flights
    out["completion_factor"] = 1 - out["cancel_rate"]
    out["taxi_out_excess"] = a.taxi_excess_sum / a.taxi_n.replace(0, np.nan)
    cause_total = a[CAUSES].sum(axis=1).replace(0, np.nan)
    out["late_aircraft_share"] = a["LateAircraftDelay"] / cause_total
    for c in CAUSES:
        out[c + "_min"] = a[c]
    # Raw counts and sums, so BI tools can recompute every ratio exactly with simple SUM measures.
    out["dep_ontime_flights"] = a.dep_ok
    out["arr_ontime_flights"] = a.arr_ok
    out["arr_late_flights"] = a.arr_late
    out["arr_late_minutes"] = a.arr_late_min
    out["arr_delay_minutes_all"] = a.arr_delay_min_all
    out["taxi_excess_sum"] = a.taxi_excess_sum
    out["taxi_flights"] = a.taxi_n
    return out.reset_index()
