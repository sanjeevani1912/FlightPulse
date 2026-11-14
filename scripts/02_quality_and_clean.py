"""P1b: data-quality report + cleaning.

Reads  data/processed/flights_2026_raw.parquet (never modified)
Writes data/processed/flights_2026_clean.parquet, reports/data_quality_report.csv, reports/cleaning_log.csv

Run:  .venv/Scripts/python.exe scripts/02_quality_and_clean.py     (add --force to rebuild)
The quality checks are read-only. The cleaning rules at the end are the ones written in decision_log.md.
"""
import gc
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import CLEAN_PARQUET, RAW_PARQUET, REPORTS
from src.utils import QualityReport, log, need, timed

if CLEAN_PARQUET.exists() and "--force" not in sys.argv:
    log(f"{CLEAN_PARQUET.name} already exists, skipping (use --force to rebuild)")
    sys.exit(0)
need(RAW_PARQUET, "Run scripts/01_load_raw.py first.")

df = pd.read_parquet(RAW_PARQUET)
N0 = len(df)
log(f"Loaded {N0:,} rows x {df.shape[1]} columns (the Colab run had 4,728,732 x 46)")
qr = QualityReport()
record = qr.record

# ---------------------------------------------------------------- status ----------------------------------
both = ((df.Cancelled == 1) & (df.Diverted == 1)).sum()
record("B status", "rows that are BOTH cancelled and diverted", both, N0, "should be 0")
status = np.select([df.Cancelled.eq(1), df.Diverted.eq(1)], ["Cancelled", "Diverted"], default="Completed")
df["status"] = pd.Categorical(status, categories=["Completed", "Cancelled", "Diverted"])
log("Flight status counts: " + str(df["status"].value_counts().to_dict()))
log("(Colab run: Completed 4,608,866 / Cancelled 103,925 / Diverted 15,941)")

# ---------------------------------------------------------------- A. structure and validity ----------------
with timed("structure and validity checks"):
    key = ["FlightDate", "Reporting_Airline", "Flight_Number_Reporting_Airline", "Origin", "Dest", "CRSDepTime"]
    record("A structure", "rows sharing the same flight key (date+airline+flight no.+route+scheduled time)",
           df.duplicated(subset=key, keep=False).sum(), N0)
    record("A structure", "identical rows on key + tail + dep/arr time + status columns",
           df.duplicated(subset=key + ["Tail_Number", "DepTime", "ArrTime", "Cancelled", "Diverted"]).sum(), N0)
    record("A structure", "Year != 2026", (df.Year != 2026).sum(), N0)
    record("A structure", "Quarter disagrees with Month", (df.Quarter != (df.Month - 1) // 3 + 1).sum(), N0)
    record("A structure", "Month/DayofMonth disagree with FlightDate",
           ((df.Month != df.FlightDate.dt.month) | (df.DayofMonth != df.FlightDate.dt.day)).sum(), N0)
    record("A structure", "DayOfWeek disagrees with FlightDate (Monday=1)",
           (df.DayOfWeek != df.FlightDate.dt.day_of_week + 1).sum(), N0)
    record("A structure", "Reporting_Airline != IATA_CODE_Reporting_Airline",
           (df.Reporting_Airline.astype(str) != df.IATA_CODE_Reporting_Airline.astype(str)).sum(), N0)
    record("A structure", "Origin == Dest", (df.Origin.astype(str) == df.Dest.astype(str)).sum(), N0)

    def bad_hhmm(s):
        """True where a value is not a valid hhmm clock time (hours 0-24, minutes 0-59). NaN -> False."""
        return (s < 0) | (s > 2400) | ((s % 100) >= 60)

    for col in ["CRSDepTime", "CRSArrTime", "DepTime", "ArrTime", "WheelsOff", "WheelsOn"]:
        record("A validity", f"{col}: not a valid hhmm time", bad_hhmm(df[col]).sum(), df[col].notna().sum())
    log("Midnight written as 2400: " + str({c: int((df[c] == 2400).sum())
                                            for c in ["CRSDepTime", "CRSArrTime", "DepTime", "ArrTime"]}))

    # The first time block (0001-0559) covers five hours, so its hour differs from the scheduled hour there.
    dep_blk = df.DepTimeBlk.cat.rename_categories(lambda s: int(str(s)[:2])).astype("int16")
    arr_blk = df.ArrTimeBlk.cat.rename_categories(lambda s: int(str(s)[:2])).astype("int16")
    mm_dep, mm_arr = dep_blk != df.CRSDepTime // 100, arr_blk != df.CRSArrTime // 100
    record("A consistency", "DepTimeBlk hour != CRSDepTime hour", mm_dep.sum(), N0, "explained: block 0001-0559")
    record("A consistency", "ArrTimeBlk hour != CRSArrTime hour", mm_arr.sum(), N0, "explained: block 0001-0559")
    log(f"   dep mismatches outside the 0001-0559 block: {int((mm_dep & (df.DepTimeBlk != '0001-0559')).sum())}")
    del dep_blk, arr_blk, mm_dep, mm_arr
    gc.collect()

# ---------------------------------------------------------------- B. delay columns agree ------------------
with timed("delay consistency checks"):
    for pre, flag in [("Dep", "DepDel15"), ("Arr", "ArrDel15")]:
        d, dm, d15 = df[f"{pre}Delay"], df[f"{pre}DelayMinutes"], df[flag]
        m = d.notna()
        record("A consistency", f"{pre}DelayMinutes != max({pre}Delay, 0)", (dm[m] != d[m].clip(lower=0)).sum(), m.sum())
        record("A consistency", f"{flag} != ({pre}Delay >= 15)", (d15[m] != (d[m] >= 15).astype("float32")).sum(), m.sum())
        record("A consistency", f"{pre}Delay missing but {flag} present (or reverse)", (d.isna() != d15.isna()).sum(), N0)

    def to_min(hhmm):
        return (hhmm // 100) * 60 + (hhmm % 100)

    implied = (to_min(df.DepTime) - to_min(df.CRSDepTime) + 720) % 1440 - 720    # wraps across midnight
    known = df.DepTime.notna() & df.DepDelay.notna()                             # NaN != x is True, so exclude NaN
    mism = known & (implied != df.DepDelay)
    big = df.DepDelay.abs() >= 720
    record("A consistency", "DepDelay disagrees with the clock-implied delay (|delay| < 12 h)",
           (mism & ~big).sum(), known.sum(), "expected 18: 60-minute clock change on 2026-03-07/08")
    log(f"   mismatches with |delay| >= 12 h (the clock cannot represent these): {int((mism & big).sum()):,}")
    gap = (implied - df.DepDelay)[mism & ~big]
    log(f"   gap values (60 = clock change; -1380 = 60 after midnight wrap): {gap.value_counts().to_dict()}")
    log(f"   dates: {df.loc[mism & ~big, 'FlightDate'].dt.strftime('%Y-%m-%d').value_counts().to_dict()}")
    del implied, known, mism, big, gap
    gc.collect()

    m = df[["ActualElapsedTime", "TaxiOut", "AirTime", "TaxiIn"]].notna().all(axis=1)
    diff = (df.ActualElapsedTime - (df.TaxiOut + df.AirTime + df.TaxiIn))[m].abs()
    record("A consistency", "ActualElapsedTime != TaxiOut + AirTime + TaxiIn (off by > 1 min)", (diff > 1).sum(), m.sum())

# ---------------------------------------------------------------- C. status, causes, tails ---------------
with timed("status, causes and tail-number checks"):
    log("CancellationCode present by status:\n" +
        pd.crosstab(df.status, df.CancellationCode.notna()).to_string())
    cols = ["DepTime", "DepDelay", "TaxiOut", "WheelsOff", "WheelsOn", "TaxiIn", "ArrTime", "ArrDelay",
            "AirTime", "ActualElapsedTime", "CarrierDelay", "Tail_Number"]
    log("Missing counts by status:\n" + df[cols].isna().groupby(df.status, observed=True).sum().T.to_string())
    comp = df.status == "Completed"
    for c in ["DepDelay", "DepDel15", "TaxiOut", "WheelsOff", "ArrDelay", "ArrDel15"]:
        record("B status", f"COMPLETED flights with missing {c}", (comp & df[c].isna()).sum(), comp.sum())
    log(f"Cancelled flights that still have a DepTime: {int(((df.status == 'Cancelled') & df.DepTime.notna()).sum()):,}")

    cause_cols = ["CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay", "LateAircraftDelay"]
    has_any = df[cause_cols].notna().any(axis=1)
    has_all = df[cause_cols].notna().all(axis=1)
    record("C causes", "causes partly filled (some but not all five columns)", (has_any & ~has_all).sum(), N0)
    log("Causes filled vs ArrDel15:\n" + pd.crosstab(df.ArrDel15.astype("object").fillna("NaN"), has_any).to_string())
    off = has_any & ((df[cause_cols].sum(axis=1) - df.ArrDelay).abs() > 1)
    record("C causes", "sum of 5 causes differs from ArrDelay by more than 1 min", off.sum(), has_any.sum())
    log(f"   all five causes exactly 0 in {int((df.loc[off, cause_cols].sum(axis=1) == 0).sum())} of those rows")
    log(f"Missing Tail_Number by status: "
        f"{df.Tail_Number.isna().groupby(df.status, observed=True).sum().to_dict()}")
    del has_any, has_all, off
    gc.collect()

    record("A validity", "Distance <= 0", (df.Distance <= 0).sum(), N0)
    record("A validity", "TaxiOut < 0 or TaxiIn < 0", ((df.TaxiOut < 0) | (df.TaxiIn < 0)).sum(), N0)
    record("A validity", "AirTime <= 0", (df.AirTime <= 0).sum(), N0)
    record("A validity", "CRSElapsedTime <= 0", (df.CRSElapsedTime <= 0).sum(), N0)
    log("Key numeric columns:\n" + df[["DepDelay", "ArrDelay", "TaxiOut", "TaxiIn", "AirTime", "CRSElapsedTime", "Distance"]]
        .describe(percentiles=[.001, .01, .5, .99, .999]).T.round(1).to_string())

rep = qr.to_frame()
rep.to_csv(REPORTS / "data_quality_report.csv", index=False)
log(f"Quality report: {len(rep)} checks saved, {(rep.n_flagged > 0).sum()} flagged")

# ================================================================ CLEANING =================================
clean_log = []


def log_step(rule, rows, note=""):
    clean_log.append(dict(rule=rule, rows_affected=int(rows), note=note))
    log(f"CLEAN {rule}: {int(rows):,} rows. {note}")


log_step("R1 status column", N0, "Completed / Cancelled / Diverted")

df["sched_dep_hour"] = ((df.CRSDepTime // 100) % 24).astype("int8")      # % 24 turns 24:00 into hour 0
df["sched_arr_hour"] = ((df.CRSArrTime // 100) % 24).astype("int8")
assert df.sched_dep_hour.between(0, 23).all() and df.sched_arr_hour.between(0, 23).all()
log_step("R2 sched_dep_hour / sched_arr_hour", N0, f"CRSArrTime==2400 mapped to hour 0: {(df.CRSArrTime == 2400).sum()}")

# R3: repair impossible CRSElapsedTime with the median of the same Origin-Dest route (needs 20+ valid flights).
orig = df["CRSElapsedTime"].copy()
valid = df["CRSElapsedTime"].where(df["CRSElapsedTime"] > 0)
grp = valid.groupby([df["Origin"], df["Dest"]], observed=True)
route_med = grp.transform("median").astype("float32")
route_n = grp.transform("count")
bad = (df.CRSElapsedTime.isna() | (df.CRSElapsedTime <= 0) |
       ((route_n >= 20) & ((df.CRSElapsedTime > 2 * route_med) | (df.CRSElapsedTime < 0.5 * route_med))))
can_fix = bad & route_med.notna() & (route_n >= 20)
assert bad.mean() < 0.0005, f"The CRSElapsedTime rule flags {bad.sum():,} rows: too many, inspect first"
new = df["CRSElapsedTime"].copy()
new[bad] = np.nan
new[can_fix] = route_med[can_fix]
df["crs_elapsed_fixed"] = bad.astype("int8")
df["CRSElapsedTime"] = new
log_step("R3 CRSElapsedTime repaired", bad.sum(), f"route median used: {can_fix.sum():,}; left NaN: {(bad & ~can_fix).sum():,}")
log("   changed rows by status: " + str(df.loc[bad, "status"].value_counts().to_dict()))
log("   examples:\n" + df.loc[bad, ["FlightDate", "Reporting_Airline", "Origin", "Dest", "Distance", "status"]]
    .assign(before=orig[bad], after=df.loc[bad, "CRSElapsedTime"]).head(20).to_string())
del orig, valid, grp, route_med, route_n, new
gc.collect()

# R4: which rows each model may use (defined once, here).
comp = df.status == "Completed"
a_ok = comp & df[["DepDel15", "CRSElapsedTime", "Distance", "Tail_Number"]].notna().all(axis=1)
b_ok = a_ok & df[["DepDelay", "TaxiOut", "WheelsOff", "ArrDel15"]].notna().all(axis=1)
df["use_model_a"] = a_ok.astype("int8")
df["use_model_b"] = b_ok.astype("int8")
log_step("R4 use_model_a", a_ok.sum(), f"completed flights {comp.sum():,}; lost to a missing input {comp.sum() - a_ok.sum():,}")
log_step("R4 use_model_b", b_ok.sum(), f"lost vs Model A: {a_ok.sum() - b_ok.sum():,}")

assert len(df) == N0, "Rows were lost or added"
assert df.select_dtypes("object").shape[1] == 0, "A column became 'object'"
with timed("write clean parquet"):
    df.to_parquet(CLEAN_PARQUET, engine="pyarrow", compression="snappy", index=False)
chk = pd.read_parquet(CLEAN_PARQUET, columns=["status", "use_model_a"])
assert len(chk) == N0
pd.DataFrame(clean_log).to_csv(REPORTS / "cleaning_log.csv", index=False)
log(f"Saved {CLEAN_PARQUET.name}: {CLEAN_PARQUET.stat().st_size / 1e6:.0f} MB, {df.shape[1]} columns")
