"""Reading the BTS monthly zip files with only the columns we need and memory-efficient dtypes."""
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

CAT = "category"   # text codes with few distinct values: stored once, referenced by small integers

# Every column we keep, with the smallest safe dtype. Columns that can be missing must be float.
DTYPES = {
    "Year": "int16", "Quarter": "int8", "Month": "int8", "DayofMonth": "int8", "DayOfWeek": "int8",
    "Reporting_Airline": CAT, "IATA_CODE_Reporting_Airline": CAT, "Tail_Number": CAT,
    "Flight_Number_Reporting_Airline": "int16",
    "Origin": CAT, "OriginCityName": CAT, "OriginState": CAT, "Dest": CAT, "DestCityName": CAT, "DestState": CAT,
    "CRSDepTime": "int16", "CRSArrTime": "int16", "CRSElapsedTime": "float32",
    "DepTime": "float32", "DepDelay": "float32", "DepDelayMinutes": "float32", "DepDel15": "float32",
    "DepTimeBlk": CAT, "TaxiOut": "float32", "WheelsOff": "float32",
    "WheelsOn": "float32", "TaxiIn": "float32", "ArrTime": "float32", "ArrDelay": "float32",
    "ArrDelayMinutes": "float32", "ArrDel15": "float32", "ArrTimeBlk": CAT,
    "Cancelled": "float32", "CancellationCode": CAT, "Diverted": "float32",
    "ActualElapsedTime": "float32", "AirTime": "float32", "Flights": "float32", "Distance": "float32",
    "DistanceGroup": "int8",
    "CarrierDelay": "float32", "WeatherDelay": "float32", "NASDelay": "float32",
    "SecurityDelay": "float32", "LateAircraftDelay": "float32",
}
EXPECTED_COLUMNS = ["FlightDate"] + list(DTYPES)


def zip_name(year: int, month: int) -> str:
    return f"On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{year}_{month}.zip"


def load_month(zip_path: Path):
    """Open one zip, find the CSV inside (name not hard-coded), verify columns, load only what we need."""
    with zipfile.ZipFile(zip_path) as zf:
        csvs = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        assert csvs, f"No CSV inside {zip_path.name}"
        csv_name = max(csvs, key=lambda n: zf.getinfo(n).file_size)
        csv_bytes = zf.getinfo(csv_name).file_size
        with zf.open(csv_name) as f:
            header = pd.read_csv(f, nrows=0).columns.tolist()
        missing = [c for c in EXPECTED_COLUMNS if c not in header]
        assert not missing, f"{zip_path.name}: expected columns missing: {missing}"
        dtypes = dict(DTYPES)
        try:
            with zf.open(csv_name) as f:
                df = pd.read_csv(f, usecols=EXPECTED_COLUMNS, dtype=dtypes, parse_dates=["FlightDate"])
        except ValueError as e:        # an int column unexpectedly had blanks: fall back to float
            print(f"   WARNING int dtype failed ({e}); retrying integers as float32", flush=True)
            dtypes = {c: ("float32" if t.startswith("int") else t) for c, t in dtypes.items()}
            with zf.open(csv_name) as f:
                df = pd.read_csv(f, usecols=EXPECTED_COLUMNS, dtype=dtypes, parse_dates=["FlightDate"])
    for c in ["Cancelled", "Diverted", "Flights"]:
        assert df[c].notna().all(), f"{c} has missing values"
        df[c] = df[c].astype("int8")
    return df, header, csv_name, csv_bytes


def unify_categories(frames):
    """Give every month the same category list so pd.concat keeps compact categorical columns."""
    for c in [c for c, t in DTYPES.items() if t == CAT]:
        all_cats = pd.Index(sorted(set().union(*[set(f[c].cat.categories) for f in frames])))
        ctype = pd.CategoricalDtype(all_cats)
        for f in frames:
            f[c] = f[c].astype(ctype)
