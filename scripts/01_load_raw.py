"""P1: read the 8 monthly zips, check the columns, combine, save data/processed/flights_2026_raw.parquet.

Run:  .venv/Scripts/python.exe scripts/01_load_raw.py        (add --force to rebuild)
Skips the work if the raw Parquet already exists, so re-running is cheap.
"""
import gc
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.config import MONTHS, PROCESSED, RAW, RAW_PARQUET, YEAR
from src.data_io import EXPECTED_COLUMNS, load_month, unify_categories, zip_name
from src.utils import log, timed

if RAW_PARQUET.exists() and "--force" not in sys.argv:
    log(f"{RAW_PARQUET.name} already exists, skipping (use --force to rebuild)")
    sys.exit(0)

frames, headers, csv_sizes = [], {}, {}
with timed("load 8 monthly zips"):
    for m in MONTHS:
        zp = RAW / zip_name(YEAR, m)
        assert zp.exists(), f"Missing {zp.name}. Download it first."
        df_m, header, csv_name, csv_bytes = load_month(zp)
        assert (df_m["Year"] == YEAR).all() and (df_m["Month"] == m).all(), f"Month {m}: unexpected Year/Month"
        frames.append(df_m); headers[m] = header; csv_sizes[m] = csv_bytes
        log(f"month {m}: {len(df_m):>9,} rows x {df_m.shape[1]} cols, "
            f"{df_m.memory_usage(deep=True).sum() / 1e6:.0f} MB in RAM")

first = headers[MONTHS[0]]
assert all(h == first for h in headers.values()), "Months have different column layouts"
extra = [c for c in first if c not in EXPECTED_COLUMNS]
log(f"All files share {len(first)} columns; we load {len(EXPECTED_COLUMNS)}; {len(extra)} not loaded")

unify_categories(frames)
total = sum(len(f) for f in frames)
df = pd.concat(frames, ignore_index=True)
assert len(df) == total and set(df.columns) == set(EXPECTED_COLUMNS)
assert df.select_dtypes("object").shape[1] == 0, "A column became 'object'"
del frames
gc.collect()

with timed("write raw parquet"):
    df.to_parquet(RAW_PARQUET, engine="pyarrow", compression="snappy", index=False)
log(f"Rows: {len(df):,} (the Colab run had 4,728,732). Parquet: {RAW_PARQUET.stat().st_size / 1e6:.0f} MB")
log(f"Date range: {df['FlightDate'].min().date()} to {df['FlightDate'].max().date()}")
