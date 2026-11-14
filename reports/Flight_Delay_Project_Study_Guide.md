# Flight Delay Project: Personal Study Guide

**Covers:** Part 1: P0 (setup), P1 (get the data), P1b (data-quality checks and the cleaning cell). Part 2 (near the end): P1b results and P2 to P9 (EDA, metrics and statistics, clustering, features, Models A and B, SHAP, dashboard), run locally.
**Last updated:** 2026-11-14 (Part 2 added; Part 1 was written on 2026-11-09)
**Project:** Airline Operations Delay Prediction & Operational Health Analytics (US BTS On-Time Performance, Jan–Aug 2026)

---

## How to use this guide

- Read it top to bottom once, then use the Q&A in sections 8 and 9 as self-tests.
- **Every number marked "from your output" came from code you ran in Colab.** Numbers marked "my arithmetic" are simple calculations from those outputs. Statements marked "hypothesis" or "to verify" are not proven.
- **Status:** all phases P0 to P9 were run. Part 1 describes the Colab cells you ran yourself (Cells 1–8). Cell 9, the cleaning cell, was later turned into `scripts/02_quality_and_clean.py` and run locally; its results are in Part 2, section 15. Parts of Part 1 that say "not yet run" are historical.
- All code is meant for Google Colab. Variables such as `PROJECT`, `RAW`, `PROCESSED`, `REPORTS` come from the setup cells and are reused later.
- The decision log lives in `decision_log.md` (project root). Section 10 summarises it.

---

## 1. The project in one page

**Business problem.** An airline Network Operations Control (NOC) and Station Operations Control (SOC) team needs to (a) understand where and why delays happen, (b) predict which flights are at risk so teams can act early, and (c) track "operational health" with a few meaningful metrics on a dashboard. The end product is insight a non-technical manager can act on.

**Focus carrier:** United Airlines (`UA`), hubs ORD, EWR, IAH, DEN, SFO, IAD, LAX. Other US carriers are benchmarks and extra training data.

**Data:** US Bureau of Transportation Statistics, "Reporting Carrier On-Time Performance (1987-present)", monthly zip files, January to August 2026.

**Two prediction models**
- **Model A, pre-departure risk:** predict `DepDel15` (departure delayed 15+ min) using only information known before departure (schedule features and past-only historical statistics).
- **Model B, at-departure:** predict `ArrDel15` (arrival delayed 15+ min) using schedule features plus departure-time information (`DepDelay`, `TaxiOut`, `WheelsOff` hour).
- Cancelled and diverted flights are excluded from both models and analysed separately.

**Leakage rules (very important)**
- Model A may not use: `DepTime`, `DepDelay`, `DepDelayMinutes`, `TaxiOut`, `WheelsOff`, `WheelsOn`, `TaxiIn`, `ArrTime`, `ArrDelay`, `ArrDelayMinutes`, `ArrDel15`, `ActualElapsedTime`, `AirTime`, or any delay-cause column.
- Model B may not use anything about arrival (`ArrTime`, `ArrDelay`, `WheelsOn`, `TaxiIn`, `ActualElapsedTime`, `AirTime`, cause columns).
- Any historical or aggregate feature ("average delay at this airport in the previous 7 days") must use only data strictly earlier than the flight being predicted.
- **Never split randomly. Use a time-based split.** Suggested: train Jan–May, validation Jun, test Jul–Aug 2026. (Limitation: summer thunderstorm season appears only in validation and test.)

*Why a random split would give falsely good results (preview, explained in depth in phase P5):* flights on the same day share weather, congestion and aircraft chains. A random split puts neighbours of every test flight into the training set, so the model can recognise "this kind of day" and score unrealistically well. In real use you predict the future from the past, so the test set must be later in time than the training set.

**Tech stack:** Python in Google Colab (about 12 GB RAM), pandas, NumPy, pyarrow/Parquet, matplotlib, seaborn, SciPy, statsmodels, scikit-learn, XGBoost, SHAP, Power BI Desktop, Git + GitHub. Random seed 42 everywhere.

---

## 2. Roadmap (my estimates, assuming 2–3 hours a day)

| Phase | Content | Est. hours |
|---|---|---|
| P0 | Setup: folders, Colab, GitHub plan | done |
| P1 | Download, load month by month, verify columns, save Parquet | 8 (done) |
| P1b | Cleaning and data-quality report | in progress |
| P2 | EDA with business insights (hour, day, month, route, hub, carrier, delay cause) | 10 |
| P3 | Operational-health metrics (precise definitions) and statistics (tests, CIs, effect sizes) | 8 |
| P4 | KMeans airport clustering into operational profiles | 5 |
| P5 | Feature engineering, leakage-safe historical features, time-based split | 8 |
| P6 | Model A: baseline, random forest, XGBoost, imbalance, threshold, calibration | 10 |
| P7 | Model B, same pipeline | 7 |
| P8 | SHAP and feature importance, recommendations, cancellation analysis | 6 |
| P9 | Power BI dashboard, one-page management summary, README, GitHub polish | 12 |

Total about 74 hours, roughly 4–6 weeks.

---

## 3. Phase P0: Setup

### 3.1 Folder structure (Google Drive and GitHub)

```
FlightDelayProject/
├── data/
│   ├── raw/          # the monthly BTS .zip files, untouched
│   ├── processed/    # cleaned Parquet files
│   └── aggregates/   # small CSVs for Power BI (the only data that goes on GitHub)
├── notebooks/        # one notebook per phase
├── src/              # reusable .py code (utils.py from the modelling phase)
├── reports/          # quality report, cleaning log, management summary, this guide
├── dashboard/        # Power BI file and screenshots
├── images/           # charts for the README
├── decision_log.md
├── .gitignore
└── README.md         # written in P9
```

| Folder | Why |
|---|---|
| `data/raw` | Raw data is never edited, so cleaning can always be re-run from the original. |
| `data/processed` | Derived data in Parquet (smaller, faster, keeps dtypes). |
| `data/aggregates` | Power BI needs small summary tables, not millions of rows. |
| `notebooks` | The readable story of the work. |
| `src` | Functions you reuse, so notebooks don't copy-paste code. |
| `reports`, `images` | Deliverables and README charts. |

**Where things live:** Google Drive holds everything including big data. GitHub holds code, small aggregates, docs and images only.

### 3.2 `.gitignore` (keeps large data off GitHub)

```
# Large data: never commit (GitHub rejects files >100 MB)
data/raw/*
data/processed/*
!data/raw/.gitkeep
!data/processed/.gitkeep
*.zip
*.parquet
*.csv
# Small aggregated files used by Power BI ARE allowed
!data/aggregates/*.csv
!data/aggregates/.gitkeep

# Model artefacts (large, reproducible from code)
*.pkl
*.joblib
*.model
*.ubj

# Python / Jupyter noise
__pycache__/
*.pyc
.ipynb_checkpoints/
.venv/
env/

# OS / editor
.DS_Store
Thumbs.db
.vscode/
.idea/
```

### 3.3 First Colab cells

**Cell 1: mount Drive and set paths**
```python
# Mount Google Drive so files persist after the Colab session ends.
# Colab's own disk (/content) is wiped on disconnect; Drive is not.
from google.colab import drive
drive.mount('/content/drive')

from pathlib import Path
PROJECT = Path('/content/drive/MyDrive/FlightDelayProject')

RAW        = PROJECT / 'data' / 'raw'
PROCESSED  = PROJECT / 'data' / 'processed'
AGG        = PROJECT / 'data' / 'aggregates'
REPORTS    = PROJECT / 'reports'
IMAGES     = PROJECT / 'images'

for p in [RAW, PROCESSED, AGG, REPORTS, IMAGES, PROJECT/'notebooks', PROJECT/'src', PROJECT/'dashboard']:
    p.mkdir(parents=True, exist_ok=True)

assert PROJECT.exists(), "Project folder missing, check the Drive path"
print("Project folder OK:", PROJECT)
```

**Cell 2: install packages**
```python
# Colab already has pandas, numpy, scikit-learn, matplotlib, seaborn, scipy.
# shap is often missing; the others are usually present. -q keeps output quiet.
# If this installs anything, restart the runtime once, then re-run Cell 1.
!pip install -q shap pyarrow statsmodels xgboost
```

**Cell 3: seeds and version report**
```python
import random, os
import numpy as np

SEED = 42  # project-wide seed
random.seed(SEED)
np.random.seed(SEED)
os.environ['PYTHONHASHSEED'] = str(SEED)

import pandas, pyarrow, scipy, statsmodels, sklearn, xgboost, shap, matplotlib, seaborn
for lib in [np, pandas, pyarrow, scipy, statsmodels, sklearn, xgboost, shap, matplotlib, seaborn]:
    print(f"{lib.__name__:12s} {lib.__version__}")

import psutil
print(f"\nRAM total: {psutil.virtual_memory().total/1e9:.1f} GB, free: {psutil.virtual_memory().available/1e9:.1f} GB")
```

**Your output (from your output):** numpy 2.4.6, pandas 2.2.3, pyarrow 23.0.1, scipy 1.16.3, statsmodels 0.15.0, sklearn 1.6.1, xgboost 3.4.1, shap 0.54.1, matplotlib 3.10.0, seaborn 0.13.2. RAM total 13.6 GB, 12.2 GB free.

**Why each piece matters:** mounting Drive makes files survive disconnects; one `PROJECT` variable avoids hard-coded paths; the `assert` is the first sanity check; seeds make results reproducible; the version printout documents the environment (results can change between library versions); the RAM printout shows your headroom.

### 3.4 How Colab works

- Colab gives you a **temporary virtual machine**; the notebook is the remote control.
- **Lost on disconnect:** everything in RAM (DataFrames, variables), anything saved only in `/content`, and packages installed with `pip`.
- **Kept:** files in Google Drive, and the notebook file itself.
- **Disconnects happen** after inactivity (roughly an hour or so on the free tier), after a maximum session length (around 12 hours), when you close the tab for a long time, or when you run out of RAM. Google changes these limits and does not guarantee them, so treat the numbers as approximate and check the Colab FAQ.
- **How to avoid losing work:**
  1. Save every expensive result to Drive as Parquet right after computing it.
  2. Process month by month and save each month.
  3. Keep the setup cells at the top so you can re-run them in seconds (Runtime > Run all).
  4. Delete big intermediate objects (`del df; gc.collect()`).
  5. Push code to GitHub regularly.
  6. Don't rely on a long run finishing while you're away.

### 3.5 Decision log template

Columns: `Date | Decision | Why | Alternatives considered`. The live file is `decision_log.md`.

### 3.6 P0 recap

- **Concepts:** reproducibility; raw vs processed data; Parquet; ephemeral vs persistent storage; `.gitignore`.
- **Mistakes:** saving outputs to `/content`; committing a huge CSV to GitHub; hard-coding paths everywhere; overwriting raw data; no seeds; installing packages mid-notebook without restarting.

---

## 4. Phase P1: Get the data

**Check I made before writing the code:** a header-only request showed the January and August 2026 BTS zips exist (HTTP 200; about 27.3 MB and 32.0 MB). The URL pattern was
`https://www.transtats.bts.gov/PREZIP/On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{YEAR}_{MONTH}.zip`

### 4.1 Cell 1: setup (re-run after every disconnect)
```python
from google.colab import drive
drive.mount('/content/drive')

from pathlib import Path
import time, zipfile, gc, random, os, textwrap
import numpy as np, pandas as pd, requests

SEED = 42
random.seed(SEED); np.random.seed(SEED)

PROJECT   = Path('/content/drive/MyDrive/FlightDelayProject')
RAW       = PROJECT / 'data' / 'raw'
PROCESSED = PROJECT / 'data' / 'processed'
assert PROJECT.exists(), "Project folder not found, re-run the P0 setup"
RAW.mkdir(parents=True, exist_ok=True); PROCESSED.mkdir(parents=True, exist_ok=True)
print("Ready. Raw folder:", RAW)
```

### 4.2 Cell 2: download with skip, progress, retries and clear errors
```python
YEAR, MONTHS = 2026, range(1, 9)                 # January to August
URL_TEMPLATE = ("https://www.transtats.bts.gov/PREZIP/"
                "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{year}_{month}.zip")
MAX_TRIES = 3

def download_month(year, month, dest_dir, max_tries=MAX_TRIES):
    """Download one BTS monthly zip. Returns a status string, never crashes the notebook."""
    url  = URL_TEMPLATE.format(year=year, month=month)
    dest = dest_dir / url.split('/')[-1]

    # 1) Skip if a valid zip is already there (saves time and bandwidth on re-runs).
    if dest.exists() and zipfile.is_zipfile(dest):
        print(f"[{year}-{month:02d}] already exists ({dest.stat().st_size/1e6:.1f} MB), skipping")
        return 'exists'

    for attempt in range(1, max_tries + 1):
        try:
            print(f"[{year}-{month:02d}] attempt {attempt}/{max_tries} ...")
            with requests.get(url, stream=True, timeout=(30, 120),
                              headers={'User-Agent': 'Mozilla/5.0 (student data project)'}) as r:
                if r.status_code == 404:        # not published, so retrying is pointless
                    print(f"   ERROR 404: this month is not published at {url}")
                    return 'not_found'
                r.raise_for_status()
                total = int(r.headers.get('Content-Length', 0))
                tmp = dest.with_suffix('.part') # write to .part first so a half-finished file is never mistaken for a good one
                done, next_mark = 0, 0.25
                with open(tmp, 'wb') as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):   # 1 MB at a time keeps RAM tiny
                        f.write(chunk); done += len(chunk)
                        if total and done / total >= next_mark:
                            print(f"   {done/total:4.0%}  ({done/1e6:.1f} / {total/1e6:.1f} MB)")
                            next_mark += 0.25
            if total and done != total:
                raise IOError(f"incomplete download: got {done} of {total} bytes")
            tmp.replace(dest)                   # rename only after the download fully succeeded
            if not zipfile.is_zipfile(dest):
                dest.unlink()
                raise IOError("file is not a valid zip (the server may have sent an error page)")
            print(f"   OK saved {dest.name} ({dest.stat().st_size/1e6:.1f} MB)")
            return 'downloaded'
        except (requests.RequestException, IOError) as e:
            print(f"   problem: {type(e).__name__}: {e}")
            time.sleep(5 * attempt)             # wait longer after each failure
    return 'failed'

status = {m: download_month(YEAR, m, RAW) for m in MONTHS}

print("\nSUMMARY"); [print(f"  month {m}: {s}") for m, s in status.items()]
bad = [m for m, s in status.items() if s not in ('exists', 'downloaded')]
if bad: print(f"\nMonths {bad} need a MANUAL download.")
else:   print("\nAll 8 months are in Drive.")
```

**Why it is built this way:** streaming in 1 MB pieces keeps RAM small; the `.part` file plus size check plus `is_zipfile` stops half-downloaded or error-page files being trusted; re-runs skip files already there; failures return a status instead of crashing the notebook.

**Manual fallback if downloads fail:** paste each URL (the last number goes 1 to 8) into your browser, don't unzip or rename the files, upload them to `My Drive > FlightDelayProject > data > raw`, then re-run Cell 2.

**Your output (from your output):** all 8 months downloaded on the first attempt: Jan 27.3 MB, Feb 25.8, Mar 31.2, Apr 30.5, May 31.7, Jun 31.6, Jul 33.1, Aug 32.0.

### 4.3 Cell 3: column list, dtypes and loader
```python
CAT = 'category'   # text codes with few distinct values: stored once, referenced by small integers

# Every column from the master context, with the smallest safe dtype.
# Columns that can hold missing values (delays, times) must be float, because plain ints cannot store NaN.
DTYPES = {
 # date
 'Year':'int16','Quarter':'int8','Month':'int8','DayofMonth':'int8','DayOfWeek':'int8',
 # carrier / flight
 'Reporting_Airline':CAT,'IATA_CODE_Reporting_Airline':CAT,'Tail_Number':CAT,'Flight_Number_Reporting_Airline':'int16',
 # origin / destination
 'Origin':CAT,'OriginCityName':CAT,'OriginState':CAT,'Dest':CAT,'DestCityName':CAT,'DestState':CAT,
 # scheduled (CRS)
 'CRSDepTime':'int16','CRSArrTime':'int16','CRSElapsedTime':'float32',
 # departure actuals
 'DepTime':'float32','DepDelay':'float32','DepDelayMinutes':'float32','DepDel15':'float32',
 'DepTimeBlk':CAT,'TaxiOut':'float32','WheelsOff':'float32',
 # arrival actuals
 'WheelsOn':'float32','TaxiIn':'float32','ArrTime':'float32','ArrDelay':'float32',
 'ArrDelayMinutes':'float32','ArrDel15':'float32','ArrTimeBlk':CAT,
 # status (BTS writes 0.00 / 1.00, so read as float then convert to int8 below)
 'Cancelled':'float32','CancellationCode':CAT,'Diverted':'float32',
 # other
 'ActualElapsedTime':'float32','AirTime':'float32','Flights':'float32','Distance':'float32','DistanceGroup':'int8',
 # delay causes
 'CarrierDelay':'float32','WeatherDelay':'float32','NASDelay':'float32','SecurityDelay':'float32','LateAircraftDelay':'float32',
}
EXPECTED_COLUMNS = ['FlightDate'] + list(DTYPES)      # FlightDate is parsed as a date, not given a dtype
print("Columns we expect:", len(EXPECTED_COLUMNS))

def load_month(zip_path):
    """Open the zip, find the CSV (any name), verify columns, load only what we need."""
    with zipfile.ZipFile(zip_path) as zf:
        csvs = [n for n in zf.namelist() if n.lower().endswith('.csv')]
        assert csvs, f"No CSV inside {zip_path.name}"
        csv_name = max(csvs, key=lambda n: zf.getinfo(n).file_size)   # biggest CSV, ignoring any readme
        csv_bytes = zf.getinfo(csv_name).file_size

        with zf.open(csv_name) as f:                     # read the header row only (nrows=0)
            header = pd.read_csv(f, nrows=0).columns.tolist()
        missing = [c for c in EXPECTED_COLUMNS if c not in header]
        assert not missing, f"{zip_path.name}: expected columns missing: {missing}"

        dtypes = {c: t for c, t in DTYPES.items()}
        try:
            with zf.open(csv_name) as f:
                df = pd.read_csv(f, usecols=EXPECTED_COLUMNS, dtype=dtypes, parse_dates=['FlightDate'])
        except ValueError as e:
            # An int column unexpectedly had blanks. Fall back to float32 for ints and tell the user.
            print(f"   WARNING int dtype failed ({e}); retrying integers as float32")
            dtypes = {c: ('float32' if t.startswith('int') else t) for c, t in dtypes.items()}
            with zf.open(csv_name) as f:
                df = pd.read_csv(f, usecols=EXPECTED_COLUMNS, dtype=dtypes, parse_dates=['FlightDate'])

    # Flags that should never be missing: convert to compact integers, and prove there are no blanks.
    for c in ['Cancelled', 'Diverted', 'Flights']:
        assert df[c].notna().all(), f"{c} has missing values"
        df[c] = df[c].astype('int8')
    return df, header, csv_name, csv_bytes
```

### 4.4 Cell 4: load all 8 months, one at a time
```python
frames, headers, csv_sizes = [], {}, {}
print(f"{'month':>5} {'rows':>10} {'cols':>5} {'RAM MB':>8}  csv inside zip")
for m in MONTHS:
    zp = RAW / f"On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{YEAR}_{m}.zip"
    assert zp.exists(), f"Missing {zp.name}, run Cell 2 / upload it"
    df_m, header, csv_name, csv_bytes = load_month(zp)

    # Sanity checks: this file really contains the month and year we think it does.
    assert (df_m['Year'] == YEAR).all() and (df_m['Month'] == m).all(), f"Month {m}: unexpected Year/Month values"
    assert df_m['FlightDate'].dt.month.eq(m).all()

    frames.append(df_m); headers[m] = header; csv_sizes[m] = csv_bytes
    print(f"{m:>5} {len(df_m):>10,} {df_m.shape[1]:>5} {df_m.memory_usage(deep=True).sum()/1e6:>8.0f}  {csv_name}")
total_rows = sum(len(f) for f in frames)
print(f"\nTotal rows loaded: {total_rows:,}")
```

**Your output (from your output):**

| Month | Rows | RAM (MB) |
|---|---|---|
| 1 | 544,003 | 69 |
| 2 | 515,037 | 65 |
| 3 | 612,102 | 77 |
| 4 | 597,919 | 75 |
| 5 | 611,735 | 77 |
| 6 | 607,577 | 77 |
| 7 | 631,970 | 80 |
| 8 | 608,389 | 77 |
| **Total** | **4,728,732** | |

The CSV inside each zip is named like `On_Time_Reporting_Carrier_On_Time_Performance_(1987_present)_2026_1.csv` (with brackets), which differs from the zip name. The code found it dynamically, so this didn't matter.

**Why:** `usecols` means pandas never builds the columns we don't need (the biggest RAM saver); `category` stores each text code once; the asserts stop the notebook if a file holds the wrong month.

### 4.5 Cell 5: combine the months and check the column names
```python
# --- Do all months have the same header? ---
first = headers[1]
for m, h in headers.items():
    assert h == first, f"Month {m} has a different column layout than month 1"
print(f"All 8 files share the same {len(first)} columns.")

# --- Compare against the master-context list ---
missing = [c for c in EXPECTED_COLUMNS if c not in first]
extra   = [c for c in first if c not in EXPECTED_COLUMNS]
print("Expected columns missing from the files:", missing if missing else "none")
print(f"Columns in the files that we did NOT load ({len(extra)}):")
print(textwrap.fill(", ".join(extra), 110))

# --- Unify category lists across months, then concatenate ---
# If two months have different category lists, pandas silently turns the column into slow 'object' text.
# Giving every month the SAME category list first prevents that and keeps memory low.
for c in [c for c, t in DTYPES.items() if t == CAT]:
    all_cats = pd.Index(sorted(set().union(*[set(f[c].cat.categories) for f in frames])))
    ctype = pd.CategoricalDtype(all_cats)
    for f in frames:
        f[c] = f[c].astype(ctype)

df = pd.concat(frames, ignore_index=True)
assert len(df) == total_rows, "Row count changed during concat!"
assert set(df.columns) == set(EXPECTED_COLUMNS)
assert df.select_dtypes('object').shape[1] == 0, "A column became 'object' dtype (memory warning)"
del frames; gc.collect()                 # free the per-month copies
print(f"\nCombined: {df.shape[0]:,} rows x {df.shape[1]} columns")
```

**Your output (from your output):** all 8 files share 110 columns; none of our expected columns missing; 64 columns not loaded (airport IDs, state FIPS codes, diversion detail columns `Div1...Div5...`, delay-group columns, etc., plus `Unnamed: 109`, which comes from a trailing comma at the end of each CSV line and is harmless). Combined: 4,728,732 rows x 46 columns.

### 4.6 Cell 6: save as Parquet and compare
```python
out = PROCESSED / 'flights_2026_raw.parquet'
df.to_parquet(out, engine='pyarrow', compression='snappy', index=False)

# --- Reload and prove nothing was lost ---
df2 = pd.read_parquet(out)
assert df2.shape == df.shape
assert (df2.dtypes == df.dtypes).all(), "dtypes changed on round trip"
assert np.isclose(df['DepDelay'].sum(), df2['DepDelay'].sum()), "values changed on round trip"
print("Round trip OK: same shape, same dtypes, same values.")
del df2; gc.collect()

# --- Size comparison. A CSV of the SAME 46 columns, written to Colab's temporary disk, makes it fair. ---
tmp_csv = Path('/content/tmp_flights_selected.csv')
df.to_csv(tmp_csv, index=False)

zip_mb  = sum((RAW / f"On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{YEAR}_{m}.zip").stat().st_size for m in MONTHS) / 1e6
fullcsv = sum(csv_sizes.values()) / 1e6
print(f"\nOriginal zips (all ~110 cols, compressed): {zip_mb:8.0f} MB")
print(f"Original CSVs (all ~110 cols, unzipped):   {fullcsv:8.0f} MB")
print(f"CSV with only our 46 columns:              {tmp_csv.stat().st_size/1e6:8.0f} MB")
print(f"Parquet (46 columns, snappy):              {out.stat().st_size/1e6:8.0f} MB")

# --- Speed: read just 3 columns from each format ---
cols = ['Origin', 'DepDelay', 'ArrDelay']
t = time.time(); _ = pd.read_csv(tmp_csv, usecols=cols);        t_csv = time.time() - t
t = time.time(); _ = pd.read_parquet(out, columns=cols);        t_pq  = time.time() - t
print(f"\nRead 3 columns: CSV {t_csv:.1f}s   vs   Parquet {t_pq:.1f}s")
tmp_csv.unlink(); del _; gc.collect()     # delete the temporary CSV
```

**Your output (from your output):** round trip OK; original zips 243 MB; original CSVs 2,138 MB; CSV with our 46 columns 1,045 MB; **Parquet 131 MB** (about 8 times smaller than the same-columns CSV, my arithmetic); reading 3 columns took **11.7 s from CSV and 0.2 s from Parquet**. (The stray `0` printed at the end is just the return value of `gc.collect()`.)

**Why Parquet beats CSV:** it is compressed; it is columnar, so reading 3 columns reads only those 3 (a CSV must scan every line); it preserves dtypes (dates, categories, `int8`), which a text CSV loses.

### 4.7 Cell 7: inspect the data
```python
pd.set_option('display.width', 140); pd.set_option('display.max_columns', 60)

print("=== First 3 rows (transposed so all columns fit) ===")
display(df.head(3).T)

print("\n=== Dtypes ===")
print(df.dtypes.value_counts().to_string())
print(df.dtypes.to_string())

print(f"\n=== Memory: {df.memory_usage(deep=True).sum()/1e6:,.0f} MB ===")

print("\n=== Date range ===")
print(df['FlightDate'].min().date(), "to", df['FlightDate'].max().date())
print(df.groupby('Month').size().rename('flights').to_frame().assign(share=lambda x: (x.flights/x.flights.sum()).round(3)))

print("\n=== Distinct values ===")
print("Carriers (Reporting_Airline):", df['Reporting_Airline'].nunique())
print("Origins:", df['Origin'].nunique(), "| Destinations:", df['Dest'].nunique())
print("Tail numbers:", df['Tail_Number'].nunique())

print("\n=== United (UA) check ===")
ua = df[df['IATA_CODE_Reporting_Airline'] == 'UA']
print(f"UA flights: {len(ua):,} ({len(ua)/len(df):.1%} of all)  | UA origins: {ua['Origin'].nunique()}")
print("Top UA origins:", ua['Origin'].value_counts().head(8).to_dict())

print("\n=== Missing values (only columns with any) ===")
na = df.isna().sum(); na = na[na > 0]
print(pd.DataFrame({'missing': na, 'pct': (na/len(df)*100).round(2)}).sort_values('missing', ascending=False).to_string())
```

**Your output (from your output):**
- Memory: 592 MB. Date range 2026-01-01 to 2026-08-31.
- 13 carriers; 358 origins; 358 destinations; 6,208 tail numbers.
- **UA: 559,304 flights (11.8% of all), 135 origins.** Top UA origins: DEN 72,612; ORD 69,007; IAH 49,363; EWR 45,206; SFO 41,871; IAD 25,103; LAX 20,131; MCO 10,239. All seven named hubs are present.
- Missing values: `CancellationCode` 4,624,807 (97.80%); the five cause columns 3,642,914 each (77.04%); `ArrDelay`/`ArrDelayMinutes`/`ArrDel15`/`ActualElapsedTime`/`AirTime` 119,866 (2.53%); `WheelsOn`/`ArrTime`/`TaxiIn` 106,214; `WheelsOff`/`TaxiOut` 103,428; `DepDelay`/`DepDelayMinutes`/`DepDel15` 99,967; `DepTime` 99,533; `Tail_Number` 14,564 (0.31%); `CRSElapsedTime` 2.
- The first row is AA flight 1, JFK to LAX: it left 3 minutes early (`DepDelay` = -3) but arrived 43 minutes late, because `TaxiOut` was 67 minutes and the whole delay is coded `NASDelay` = 43. A flight can depart on time and still arrive late.

### 4.8 Column groups in plain English

| Group | Meaning |
|---|---|
| **Date** (Year ... FlightDate) | When the flight was scheduled to operate. `DayOfWeek` runs 1–7 with **Monday = 1** (confirmed by a check against `FlightDate`). |
| **Carrier / flight** | `Reporting_Airline` is the airline code. `Tail_Number` is the physical aircraft's registration; the same tail flies several flights a day, which is how delays propagate. |
| **Origin / Dest** | Airport codes, cities and states. |
| **CRS times** | CRS = Computerized Reservation System, i.e. the **scheduled** time. `CRSDepTime = 1435` means 14:35 local time at the origin. Times are `hhmm` numbers, not minutes, so never subtract them directly. CRS values are known before the flight. |
| **Departure actuals** | `DepTime` actual pushback; `DepDelay` = actual minus scheduled, in minutes, **can be negative**; `DepDelayMinutes` = `DepDelay` floored at 0; `DepDel15` = 1 if the delay is 15+ min; `TaxiOut` = minutes from pushback to takeoff (`WheelsOff`). |
| **DepTimeBlk / ArrTimeBlk** | The hour window of the **scheduled** time, like `0600-0659`. There are 19 blocks. **Important:** the first block `0001-0559` spans five hours, so for overnight flights the block's hour does not equal the real scheduled hour (confirmed in P1b). |
| **Arrival actuals** | `WheelsOn` touchdown, `TaxiIn` minutes from landing to the gate, `ArrDelay` actual minus scheduled arrival, `ArrDel15` = 1 if 15+ min late. |
| **Status** | `Cancelled`, `Diverted` are 1/0. `CancellationCode`: A carrier, B weather, C National Air System, D security; filled only for cancelled flights. Cancelled flights have no arrival data; diverted flights have no `ArrDelay`. |
| **Other** | `Flights` = 1 on every row, a counting helper (`sum(Flights)` = number of flights, handy in Power BI). `Distance` is in miles. `DistanceGroup` buckets distance. `AirTime` and `ActualElapsedTime` are known only after the flight. |
| **Delay causes** | `CarrierDelay`, `WeatherDelay`, `NASDelay` (airport operations, traffic control), `SecurityDelay`, `LateAircraftDelay` (the previous flight of the same aircraft was late). **Confirmed: they are filled when the ARRIVAL delay is 15+ min** (`ArrDel15 = 1`), not the departure delay. |

### 4.9 P1 recap

- **Concepts:** `usecols` and dtypes control RAM at load time; category dtype; columnar storage; atomic file writes (`.part` then rename); assertions as sanity checks; round-trip testing.
- **Mistakes:** loading all 110 columns "just in case"; concatenating categoricals with different category lists (silently becomes `object`); treating `1435` as minutes; trusting a download without checking size or zip validity; assuming a missing delay means 0; comparing Parquet to a CSV with more columns and claiming a huge saving.

---

## 5. Phase P1b: Cleaning and data-quality report

**Principle:** diagnose first (read-only), decide rules from evidence, then clean. Every rule is written in the decision log.

### 5.1 Cell 1: setup and reload from Parquet
```python
from google.colab import drive
drive.mount('/content/drive')

from pathlib import Path
import numpy as np, pandas as pd, random, gc
random.seed(42); np.random.seed(42)                   # project-wide seed
pd.set_option('display.width', 140); pd.set_option('display.max_columns', 60)

PROJECT   = Path('/content/drive/MyDrive/FlightDelayProject')
PROCESSED = PROJECT / 'data' / 'processed'
REPORTS   = PROJECT / 'reports'; REPORTS.mkdir(exist_ok=True)

df = pd.read_parquet(PROCESSED / 'flights_2026_raw.parquet')
assert df.shape == (4_728_732, 46), f"Unexpected shape {df.shape}; did P1 save a different file?"
print(f"Loaded {df.shape[0]:,} rows x {df.shape[1]} columns, {df.memory_usage(deep=True).sum()/1e6:.0f} MB")
```

### 5.2 Cell 2: a helper that records every check, and the flight status
```python
report = []   # every check goes here, and we save it as reports/data_quality_report.csv at the end
N = len(df)

def record(section, check, n_flagged, n_checked=None, note=''):
    """Print one check result and store it. n_flagged = rows that BREAK the rule (0 is ideal)."""
    n_flagged = int(n_flagged); n_checked = int(n_checked) if n_checked is not None else None
    pct = 100 * n_flagged / n_checked if n_checked else None
    report.append(dict(section=section, check=check, n_flagged=n_flagged, n_checked=n_checked,
                       pct_flagged=None if pct is None else round(pct, 4), note=note))
    tag = 'OK  ' if n_flagged == 0 else 'FLAG'
    extra = f" of {n_checked:,} ({pct:.3f}%)" if n_checked else ""
    print(f"[{tag}] {check}: {n_flagged:,}{extra}")

# A 'status' column describing what happened to each flight. Used by many checks below.
both = ((df.Cancelled == 1) & (df.Diverted == 1)).sum()
record('B status', 'rows that are BOTH cancelled and diverted', both, N, 'should be 0')
status = np.select([df.Cancelled.eq(1), df.Diverted.eq(1)], ['Cancelled', 'Diverted'], default='Completed')
df['status'] = pd.Categorical(status, categories=['Completed', 'Cancelled', 'Diverted'])
print("\n", df['status'].value_counts().to_frame('flights').assign(pct=lambda x: (100*x.flights/N).round(3)))
```
**Your output (from your output):** none both; **Completed 4,608,866 (97.465%); Cancelled 103,925 (2.198%); Diverted 15,941 (0.337%).**

### 5.3 Cell 3: structure and validity checks
```python
# ---------- A1. Duplicates ----------
key = ['FlightDate', 'Reporting_Airline', 'Flight_Number_Reporting_Airline', 'Origin', 'Dest', 'CRSDepTime']
dup_key = df.duplicated(subset=key, keep=False)
record('A structure', 'rows sharing the same flight key (date+airline+flight no.+route+scheduled time)', dup_key.sum(), N)
record('A structure', 'fully identical rows (all 46 columns)', df.duplicated(keep='first').sum(), N)
if dup_key.any():
    display(df.loc[dup_key, key + ['Tail_Number', 'DepTime', 'ArrTime', 'status']].sort_values(key).head(8))

# ---------- A2. Calendar consistency ----------
record('A structure', 'Year != 2026', (df.Year != 2026).sum(), N)
record('A structure', 'Quarter disagrees with Month', (df.Quarter != (df.Month - 1) // 3 + 1).sum(), N)
record('A structure', 'Month/DayofMonth disagree with FlightDate',
       ((df.Month != df.FlightDate.dt.month) | (df.DayofMonth != df.FlightDate.dt.day)).sum(), N)
record('A structure', 'DayOfWeek disagrees with FlightDate (assuming Monday=1)',
       (df.DayOfWeek != df.FlightDate.dt.dayofweek + 1).sum(), N,
       'tests the BTS convention that Monday=1')

# ---------- A3. Codes ----------
record('A structure', 'Reporting_Airline != IATA_CODE_Reporting_Airline',
       (df.Reporting_Airline.astype(str) != df.IATA_CODE_Reporting_Airline.astype(str)).sum(), N)
record('A structure', 'Origin == Dest (a flight to itself)', (df.Origin.astype(str) == df.Dest.astype(str)).sum(), N)

# ---------- A4. hhmm time format ----------
def bad_hhmm(s):
    """True where a value is not a valid hhmm clock time (hours 0-24, minutes 0-59). NaN -> False."""
    return (s < 0) | (s > 2400) | ((s % 100) >= 60)

for col in ['CRSDepTime', 'CRSArrTime', 'DepTime', 'ArrTime', 'WheelsOff', 'WheelsOn']:
    record('A validity', f'{col}: not a valid hhmm time', bad_hhmm(df[col]).sum(), df[col].notna().sum())
print("\nHow often is the value exactly 2400 (midnight written as 24:00)?")
print({c: int((df[c] == 2400).sum()) for c in ['CRSDepTime', 'CRSArrTime', 'DepTime', 'ArrTime']})

# ---------- A5. Time blocks match scheduled times ----------
dep_blk_hour = df.DepTimeBlk.cat.rename_categories(lambda s: int(str(s)[:2])).astype('int16')
arr_blk_hour = df.ArrTimeBlk.cat.rename_categories(lambda s: int(str(s)[:2])).astype('int16')
record('A consistency', 'DepTimeBlk hour != CRSDepTime hour', (dep_blk_hour != df.CRSDepTime // 100).sum(), N)
record('A consistency', 'ArrTimeBlk hour != CRSArrTime hour', (arr_blk_hour != df.CRSArrTime // 100).sum(), N,
       'tests that the block is based on the SCHEDULED time')
del dep_blk_hour, arr_blk_hour; gc.collect()
```
**Your output (from your output):** all structure checks OK (0 duplicates, calendar fields consistent, `DayOfWeek` Monday = 1, airline codes identical, no flight to itself, all hhmm times valid). Midnight written as 2400: `CRSDepTime` 0, `CRSArrTime` 2, `DepTime` 508, `ArrTime` 2,599. FLAG: `DepTimeBlk` hour differs from `CRSDepTime` hour on 132,622 rows (2.805%); `ArrTimeBlk` on 51,666 (1.093%). Explained in Cell 8.

### 5.4 Cell 4: arithmetic and consistency of the delay columns
```python
# ---------- Delay columns must agree with each other ----------
for pre, flag in [('Dep', 'DepDel15'), ('Arr', 'ArrDel15')]:
    d, dm, d15 = df[f'{pre}Delay'], df[f'{pre}DelayMinutes'], df[flag]
    m = d.notna()
    record('A consistency', f'{pre}DelayMinutes != max({pre}Delay, 0)', (dm[m] != d[m].clip(lower=0)).sum(), m.sum())
    record('A consistency', f'{flag} != ({pre}Delay >= 15)', (d15[m] != (d[m] >= 15).astype('float32')).sum(), m.sum())
    record('A consistency', f'{pre}Delay missing but {flag} present (or reverse)', (d.isna() != d15.isna()).sum(), N)

# ---------- Does the delay match the clock times? ----------
# hhmm -> minutes since midnight. We compare DepTime vs CRSDepTime on a 24-hour clock.
def to_min(hhmm):
    return (hhmm // 100) * 60 + (hhmm % 100)

m = df.DepTime.notna()
implied = (to_min(df.DepTime[m]) - to_min(df.CRSDepTime[m]) + 720) % 1440 - 720   # wraps across midnight
mismatch = (implied != df.DepDelay[m])
record('A consistency', 'DepDelay disagrees with the delay implied by DepTime - CRSDepTime', mismatch.sum(), m.sum(),
       'only valid for |delay| < 12 h; larger delays are expected to mismatch')
print(f"   ...of which |DepDelay| > 720 min (legit exceptions to this test): "
      f"{(mismatch & (df.DepDelay[m].abs() > 720)).sum():,}")
del implied, mismatch; gc.collect()

# ---------- Elapsed-time identity (exploratory) ----------
m = df[['ActualElapsedTime', 'TaxiOut', 'AirTime', 'TaxiIn']].notna().all(axis=1)
diff = (df.ActualElapsedTime - (df.TaxiOut + df.AirTime + df.TaxiIn))[m].abs()
record('A consistency', 'ActualElapsedTime != TaxiOut + AirTime + TaxiIn (off by > 1 min)', (diff > 1).sum(), m.sum(),
       'exploratory: your first 3 rows satisfy it exactly, now we test all rows')
```
**Your output (from your output):** all delay arithmetic checks OK (`DepDelayMinutes` = max(`DepDelay`, 0); `DepDel15` = (`DepDelay` >= 15); same for arrival; missingness patterns match). `ActualElapsedTime` = `TaxiOut` + `AirTime` + `TaxiIn` on every completed flight (0 exceptions). FLAG: clock-implied delay disagrees with `DepDelay` on 6,512 rows, of which 6,045 have |delay| > 720 min (expected). The remaining 467 are explained in Cell 8.

**A lesson from my own mistake:** this check treated a missing `DepDelay` as a mismatch (in pandas, NaN is never equal to anything), so 434 cancelled flights that have a `DepTime` but no `DepDelay` were counted. Always test checks against missing values.

### 5.5 Cell 5: cancelled, diverted and the missing-value mysteries
```python
# ---------- Is CancellationCode filled only for cancelled flights? ----------
print("CancellationCode present? (rows)")
print(pd.crosstab(df.status, df.CancellationCode.notna(), margins=True, dropna=False)
        .rename(columns={False: 'code missing', True: 'code present'}))
print("\nCancellation codes:", df.CancellationCode.value_counts().to_dict())

# ---------- Missing counts by status ----------
cols = ['DepTime', 'DepDelay', 'TaxiOut', 'WheelsOff', 'WheelsOn', 'TaxiIn',
        'ArrTime', 'ArrDelay', 'AirTime', 'ActualElapsedTime', 'CarrierDelay', 'Tail_Number']
miss_n = df[cols].isna().groupby(df.status, observed=True).sum()
miss_p = (miss_n.div(df.status.value_counts().reindex(miss_n.index), axis=0) * 100).round(1)
print("\nMISSING COUNTS by flight status"); display(miss_n.T)
print("MISSING % within each status");     display(miss_p.T)

# ---------- DepTime vs DepDelay vs Cancelled ----------
q1 = df[df.DepTime.notna() & df.DepDelay.isna()]
print(f"\nRows with a DepTime but NO DepDelay: {len(q1):,}"); print(q1.status.value_counts().to_dict())
q2 = df[(df.status == 'Cancelled') & df.DepTime.notna()]
print(f"Cancelled rows that still have a DepTime: {len(q2):,}")
show = ['FlightDate', 'Reporting_Airline', 'Origin', 'Dest', 'CRSDepTime', 'DepTime', 'DepDelay',
        'Cancelled', 'Diverted', 'CancellationCode']
display(q1[show].head(8)); display(q2[show].head(8))

# ---------- Completed flights should have all core fields ----------
comp = df.status == 'Completed'
for c in ['DepDelay', 'DepDel15', 'TaxiOut', 'WheelsOff', 'ArrDelay', 'ArrDel15']:
    record('B status', f'COMPLETED flights with missing {c}', (comp & df[c].isna()).sum(), comp.sum())
```
**Your output (from your output):**
- `CancellationCode` is filled on **all 103,925 cancelled flights and on no others**. Codes: B (weather) 69,531; A (carrier) 21,892; C (NAS) 12,426; D (security) 76. Weather is about 67% of cancellations (my arithmetic).
- Missing values by status: **Completed flights have 0 missing core fields.** Cancelled flights: `DepTime` missing on 99,533 (95.8%) so **4,392 cancelled flights still have a `DepTime`**; `DepDelay` missing on 99,967 so **3,958 have a `DepDelay`**; `TaxiOut`/`WheelsOff` missing on 103,428 (so 497 cancelled flights have them); arrival fields 100% missing; `Tail_Number` missing on 14,564 (14.0%).
- Diverted flights: `ArrDelay`, `AirTime`, `ActualElapsedTime` 100% missing; `ArrTime`/`WheelsOn`/`TaxiIn` missing on only 2,289 (14.4%), so about 86% have an arrival time (my guess, not verified: arrival at the diversion airport).
- The 434 rows with a `DepTime` but no `DepDelay` are all cancelled flights.
- All six core-field checks on completed flights: OK (0 missing).

### 5.6 Cell 6: delay causes, tail numbers, extreme values
```python
cause_cols = ['CarrierDelay', 'WeatherDelay', 'NASDelay', 'SecurityDelay', 'LateAircraftDelay']

# ---------- Which flights have delay causes? ----------
has_any = df[cause_cols].notna().any(axis=1)
has_all = df[cause_cols].notna().all(axis=1)
record('C causes', 'causes partly filled (some but not all five columns)', (has_any & ~has_all).sum(), N)
print(f"Rows with causes filled: {has_any.sum():,}")
for flag in ['ArrDel15', 'DepDel15']:
    print(f"\nCauses filled vs {flag}  (missing shown as 'NaN')")
    print(pd.crosstab(df[flag].fillna(-1).replace(-1, np.nan).astype('object').fillna('NaN'), has_any,
                      margins=True).rename(columns={False: 'no causes', True: 'causes filled'}))

# ---------- Do the five causes add up to the arrival delay? ----------
tot = df.loc[has_any, cause_cols].sum(axis=1)
off = (tot - df.loc[has_any, 'ArrDelay']).abs() > 1
record('C causes', 'sum of 5 causes differs from ArrDelay by more than 1 min', off.sum(), has_any.sum(),
       'BTS says causes should add up to the arrival delay; verify, do not assume')

# ---------- Tail numbers ----------
tn = df.Tail_Number.isna().groupby(df.Reporting_Airline, observed=True).agg(flights='size', missing='sum', share='mean')
tn['share'] = (tn.share * 100).round(2)
print("\nMissing Tail_Number by carrier"); display(tn.sort_values('missing', ascending=False))
print("Missing Tail_Number by status:", df.Tail_Number.isna().groupby(df.status, observed=True).sum().to_dict())

print("\nRows with missing CRSElapsedTime:")
display(df.loc[df.CRSElapsedTime.isna(), ['FlightDate', 'Reporting_Airline', 'Origin', 'Dest', 'CRSDepTime', 'CRSArrTime', 'status']])

# ---------- Ranges / extreme values (we only LOOK; real extremes are not errors) ----------
rng = ['DepDelay', 'ArrDelay', 'TaxiOut', 'TaxiIn', 'AirTime', 'CRSElapsedTime', 'Distance']
print("\nDistribution of key numeric columns (min / tails / max)")
display(df[rng].describe(percentiles=[.001, .01, .5, .99, .999]).T.round(1))
record('A validity', 'Distance <= 0', (df.Distance <= 0).sum(), N)
record('A validity', 'TaxiOut < 0 or TaxiIn < 0', ((df.TaxiOut < 0) | (df.TaxiIn < 0)).sum(), N)
record('A validity', 'AirTime <= 0 or CRSElapsedTime <= 0', ((df.AirTime <= 0) | (df.CRSElapsedTime <= 0)).sum(), N)
print("\nDepDelay > 24 hours:", int((df.DepDelay > 1440).sum()), "| ArrDelay > 24 hours:", int((df.ArrDelay > 1440).sum()))

# ---------- Carriers overview ----------
car = df.Reporting_Airline.value_counts().to_frame('flights'); car['pct'] = (100 * car.flights / N).round(2)
print("\nFlights per carrier"); display(car)
```
**Your output (from your output):**
- Causes are filled on 1,085,818 rows, always all five at once. Cross-tab with `ArrDel15`: causes filled on **every** row with `ArrDel15 = 1` except one, and on **none** with `ArrDel15 = 0` or missing. So causes follow the **arrival** delay.
- Cross-tab with `DepDel15`: 207,654 flights with `DepDel15 = 0` have causes (they arrived late despite departing on time); 234,148 with `DepDel15 = 1` have none (they recovered). These tables include a few thousand cancelled flights; exact completed-only numbers are in section 5.7.
- Cause sums differ from `ArrDelay` by more than 1 minute on 133 rows (0.012%).
- `Tail_Number` missing on 14,564 rows, **all cancelled**; by carrier: UA 6,325 (1.13%), F9 3,197 (2.17%), YX 1,585, OH 1,497, WN 769, G4 576, AS 391, MQ 199, DL 23, OO 1, AA 1, B6 0, NK 0.
- `CRSElapsedTime` missing on 2 completed flights: OO DEN→ATY (2026-03-13) and YX MKE→LGA (2026-06-06).
- Extremes: `DepDelay` from -66 to 4,380 minutes (99.9th percentile 828); 530 flights delayed over 24 hours (`DepDelay`), 518 for `ArrDelay`; `TaxiOut` max 227, `TaxiIn` max 336; `AirTime` max 910 (99.9th percentile 441); `CRSElapsedTime` min -85, max 1,384; `Distance` 31 to 4,983 miles. FLAG: 9 rows with `CRSElapsedTime` <= 0.
- Flights per carrier: WN 927,832 (19.62%), DL 694,931 (14.70%), AA 667,418 (14.11%), OO 576,912 (12.20%), UA 559,304 (11.83%), YX 246,233 (5.21%), AS 227,606 (4.81%), MQ 217,724 (4.60%), B6 165,621 (3.50%), OH 163,087 (3.45%), F9 147,420 (3.12%), G4 87,442 (1.85%), NK 47,202 (1.00%).

### 5.7 Cell 7: save the report
```python
rep = pd.DataFrame(report)
rep.to_csv(REPORTS / 'data_quality_report.csv', index=False)
print(f"Saved {len(rep)} checks to {REPORTS/'data_quality_report.csv'}")
print(f"\nChecks flagged (n_flagged > 0): {(rep.n_flagged > 0).sum()} of {len(rep)}")
display(rep[rep.n_flagged > 0][['section', 'check', 'n_flagged', 'pct_flagged']])
```
**Your output (from your output):** 36 checks saved; **5 flagged**: `DepTimeBlk` hour mismatch (132,622), `ArrTimeBlk` hour mismatch (51,666), `DepDelay` vs clock (6,512), cause sum vs `ArrDelay` (133), `AirTime`/`CRSElapsedTime` <= 0 (9).

### 5.8 Cell 8: follow-up diagnostics (read-only)
```python
# ---------- 1. Time blocks: is '0001-0559' one early-morning block? ----------
print("All DepTimeBlk values:", sorted(df.DepTimeBlk.cat.categories))
dep_blk_hour = df.DepTimeBlk.cat.rename_categories(lambda s: int(str(s)[:2])).astype('int16')
arr_blk_hour = df.ArrTimeBlk.cat.rename_categories(lambda s: int(str(s)[:2])).astype('int16')
mm_dep = dep_blk_hour != df.CRSDepTime // 100
mm_arr = arr_blk_hour != df.CRSArrTime // 100
vc = df.loc[mm_dep, 'DepTimeBlk'].value_counts(); print("Dep mismatches by block:", vc[vc > 0].to_dict())
vc = df.loc[mm_arr, 'ArrTimeBlk'].value_counts(); print("Arr mismatches by block:", vc[vc > 0].to_dict())
print("Dep mismatches with CRSDepTime NOT in 0100-0559:", int((mm_dep & ~df.CRSDepTime.between(100, 559)).sum()))
print("Arr mismatches with CRSArrTime NOT in 0100-0559:", int((mm_arr & ~df.CRSArrTime.between(100, 559)).sum()))
del dep_blk_hour, arr_blk_hour, mm_dep, mm_arr

# ---------- 2. The unexplained DepDelay mismatches (cancelled flights with NaN delay excluded) ----------
def to_min(hhmm):
    return (hhmm // 100) * 60 + (hhmm % 100)
implied = (to_min(df.DepTime) - to_min(df.CRSDepTime) + 720) % 1440 - 720
both_known = df.DepTime.notna() & df.DepDelay.notna()
mism = both_known & (implied != df.DepDelay)
print(f"\nMismatches where DepTime and DepDelay both exist: {mism.sum():,}  (I predict 6,078 = 6,045 + 33)")
print("   |DepDelay| > 720:", int((mism & (df.DepDelay.abs() > 720)).sum()))
unexpl = mism & (df.DepDelay.abs() <= 720)
print("   |DepDelay| <= 720 (unexplained):", int(unexpl.sum()))
print("   flights with |DepDelay| > 720 in total:", int((df.DepDelay.abs() > 720).sum()),
      "| exactly +-720:", int((df.DepDelay.abs() == 720).sum()))
display(df.loc[unexpl, ['FlightDate', 'Reporting_Airline', 'Origin', 'Dest', 'CRSDepTime', 'DepTime',
                        'DepDelay', 'status']].assign(implied=implied).head(10))
del implied, both_known, mism, unexpl

# ---------- 3. Scheduled elapsed time and AirTime problems ----------
cols_e = ['FlightDate', 'Reporting_Airline', 'Origin', 'Dest', 'Distance', 'CRSDepTime', 'CRSArrTime',
          'CRSElapsedTime', 'ActualElapsedTime', 'status']
print("\nCRSElapsedTime <= 0:"); display(df.loc[df.CRSElapsedTime <= 0, cols_e])
print("Ten largest CRSElapsedTime:"); display(df.nlargest(10, 'CRSElapsedTime')[cols_e])
speed = df.Distance / (df.AirTime / 60)                    # implied average air speed in mph
print("Implied air speed (mph):"); print(speed.describe(percentiles=[.001, .01, .5, .99, .999]).round(0))
print("speed > 700 mph:", int((speed > 700).sum()), "| speed < 100 mph:", int((speed < 100).sum()))
display(df.loc[(speed > 700) | (speed < 100),
               ['FlightDate', 'Reporting_Airline', 'Origin', 'Dest', 'Distance', 'AirTime', 'status']].head(10))
del speed

# ---------- 4. Delay-cause leftovers ----------
cause_cols = ['CarrierDelay', 'WeatherDelay', 'NASDelay', 'SecurityDelay', 'LateAircraftDelay']
has_any = df[cause_cols].notna().any(axis=1)
print("\nArrDel15 == 1 but no causes:")
display(df.loc[(df.ArrDel15 == 1) & ~has_any, ['FlightDate', 'Reporting_Airline', 'Origin', 'Dest', 'ArrDelay'] + cause_cols])
x = df.loc[has_any, cause_cols + ['ArrDelay']].copy()
x['diff'] = x[cause_cols].sum(axis=1) - x['ArrDelay']
bad = x['diff'].abs() > 1
print("Cause-sum mismatches (cause total minus ArrDelay):"); print(x.loc[bad, 'diff'].describe().round(1))
display(x[bad].head(8))
del x, bad, has_any

# ---------- 5. Departure vs arrival delay, COMPLETED flights only ----------
c = df[df.status == 'Completed']
print("\nCounts: rows = DepDel15, columns = ArrDel15"); print(pd.crosstab(c.DepDel15, c.ArrDel15, margins=True))
print("\nRow percentages"); print((pd.crosstab(c.DepDel15, c.ArrDel15, normalize='index') * 100).round(1))
del c; gc.collect()
```

**Your output and what it means (from your output unless marked):**

1. **Time blocks, confirmed.** There are 19 `DepTimeBlk` values; one of them, `0001-0559`, spans five hours. All 132,622 departure mismatches and all 51,666 arrival mismatches are in that block. Zero departure mismatches fall outside 0100–0559; two arrival mismatches do, probably the two `CRSArrTime = 2400` rows (hypothesis). Consequence: **compute the hour ourselves** from the CRS time.
2. **Delay vs clock times.** 6,078 mismatches when both values exist (my prediction was exactly right): 6,045 with |delay| > 720 min; 33 others. Of the 33, **15 are exactly +-720** (a wrap-around artefact of my formula) and **18 are small**. In the 6 small ones shown, the gap is exactly 60 minutes and all are on **2026-03-07** (flights scheduled the evening of March 7 that left after midnight). US clocks changed on March 8, so the clock difference is an hour shorter than the real elapsed time. This is a hypothesis that Cell 9 checks on all 18 rows. Consequence: **trust BTS's `DepDelay`** (real elapsed minutes), and build timestamps as scheduled time + delay, never from `hhmm` clock differences.
3. **`CRSElapsedTime` <= 0:** 9 rows, all Southwest (WN), 7 diverted and 2 cancelled, 0 completed. **Ten largest values:** three completed Spirit (NK) flights have impossible values: DTW→ORD 1,384 min (actual 80), DTW→ORD 1,319 (actual 83), PHL→ACY 1,202 (actual 34, 45 miles). The Honolulu flights (about 688–743 min, ~4,970 miles) are legitimate.
4. **Implied air speed** (completed flights): median 416 mph, 99.9th percentile 581, max 946, min 20. 20 rows above 700 mph and 224 below 100 mph. Some very short hops are legitimately slow (SJU→STT 68 miles in 47 min); a few are absurd (RIC→ORD, 642 miles, 672 min of air time). Neither model may use `AirTime`, so we leave it alone.
5. **Causes.** The single flight with `ArrDel15 = 1` and no causes is F9 MCO→ORD on 2026-07-02, 240 min late. All 133 cause-sum mismatches have causes adding up to **less** than `ArrDelay` (differences from -604 to -49, median -197); in the 8 rows shown all five causes are 0.
6. **Departure vs arrival, completed flights only (4,608,866):**

| | Arrived on time | Arrived 15+ late | Total |
|---|---|---|---|
| Departed on time (`DepDel15` = 0) | 3,297,916 (94.1%) | 207,655 (5.9%) | 3,505,571 |
| Departed 15+ late (`DepDel15` = 1) | 225,131 (20.4%) | 878,164 (79.6%) | 1,103,295 |
| Total | 3,523,047 | 1,085,819 | 4,608,866 |

   My arithmetic: 23.9% of completed flights depart late and 23.6% arrive late (about 1 in 4, moderate class imbalance). The one-line rule "arrives late if it departed late" is right for **90.6%** of completed flights (4,176,080 of 4,608,866). "Always on time" is right for about 76%. **Model B has to be judged against these baselines**, and with imbalance-aware metrics, not accuracy alone.

### 5.9 Cell 9: the cleaning cell (written, NOT YET RUN)

Run this after the P1b setup cell. It always starts from the untouched raw file, so it is safe to re-run.

```python
# ========== CELL 9: CLEANING  (raw Parquet -> clean Parquet) ==========
import numpy as np, pandas as pd, gc

df = pd.read_parquet(PROCESSED / 'flights_2026_raw.parquet')     # always start from the untouched raw file
N0 = len(df); assert N0 == 4_728_732
clean_log = []
def log_step(rule, rows, note=''):
    clean_log.append(dict(rule=rule, rows_affected=int(rows), note=note))
    print(f"{rule}: {int(rows):,} rows. {note}")

# ---- R1. Flight status -----------------------------------------------------------------
status = np.select([df.Cancelled.eq(1), df.Diverted.eq(1)], ['Cancelled', 'Diverted'], default='Completed')
df['status'] = pd.Categorical(status, categories=['Completed', 'Cancelled', 'Diverted'])
vc = df['status'].value_counts()
assert (vc['Completed'], vc['Cancelled'], vc['Diverted']) == (4_608_866, 103_925, 15_941)
log_step('R1 status column', N0, 'Completed / Cancelled / Diverted counts match the quality report')

# ---- R2. Scheduled hour from the CRS time (not from the coarse 0001-0559 block) ----------------
df['sched_dep_hour'] = ((df.CRSDepTime // 100) % 24).astype('int8')      # % 24 turns 24:00 into hour 0
df['sched_arr_hour'] = ((df.CRSArrTime // 100) % 24).astype('int8')
assert df.sched_dep_hour.between(0, 23).all() and df.sched_arr_hour.between(0, 23).all()
log_step('R2 sched_dep_hour / sched_arr_hour', N0, f"CRSArrTime==2400 rows mapped to hour 0: {(df.CRSArrTime == 2400).sum()}")

# ---- R3. Repair impossible CRSElapsedTime with the route median --------------------------------
orig = df['CRSElapsedTime'].copy()
valid = df['CRSElapsedTime'].where(df['CRSElapsedTime'] > 0)              # non-positive values do not count as valid
grp = valid.groupby([df['Origin'], df['Dest']], observed=True)
route_med = grp.transform('median').astype('float32')                     # typical scheduled time of this route
route_n = grp.transform('count')                                          # how many valid flights back that median
bad = (df.CRSElapsedTime.isna() | (df.CRSElapsedTime <= 0) |
       ((route_n >= 20) & ((df.CRSElapsedTime > 2 * route_med) | (df.CRSElapsedTime < 0.5 * route_med))))
can_fix = bad & route_med.notna() & (route_n >= 20)
assert bad.mean() < 0.0005, f"Rule flags {bad.sum():,} rows. That is too many, so inspect before continuing"

new = df['CRSElapsedTime'].copy()
new[bad] = np.nan                                                         # blank every bad value ...
new[can_fix] = route_med[can_fix]                                         # ... then refill where a route median exists
df['crs_elapsed_fixed'] = bad.astype('int8')                              # 1 = value was replaced or blanked
df['CRSElapsedTime'] = new
log_step('R3 CRSElapsedTime repaired', bad.sum(), f"refilled with route median: {can_fix.sum():,}, left NaN: {(bad & ~can_fix).sum():,}")
print("   rows changed by status:", df.loc[bad, 'status'].value_counts().to_dict())
display(df.loc[bad, ['FlightDate', 'Reporting_Airline', 'Origin', 'Dest', 'Distance', 'status']]
          .assign(before=orig[bad], after=df.loc[bad, 'CRSElapsedTime']).head(25))
del orig, valid, grp, route_med, route_n, new; gc.collect()

# ---- R4. Model population flags (defined once, here) -------------------------------------------
comp = df.status == 'Completed'
a_ok = comp & df[['DepDel15', 'CRSElapsedTime', 'Distance', 'Tail_Number']].notna().all(axis=1)
b_ok = a_ok & df[['DepDelay', 'TaxiOut', 'WheelsOff', 'ArrDel15']].notna().all(axis=1)
df['use_model_a'] = a_ok.astype('int8'); df['use_model_b'] = b_ok.astype('int8')
log_step('R4 use_model_a', a_ok.sum(), f"completed flights: {comp.sum():,}; lost to a missing input: {comp.sum() - a_ok.sum():,}")
log_step('R4 use_model_b', b_ok.sum(), f"lost vs Model A: {a_ok.sum() - b_ok.sum():,}")

# ---- Evidence for open questions (no data is changed here) -----------------------------------
def to_min(h): return (h // 100) * 60 + (h % 100)
implied = (to_min(df.DepTime) - to_min(df.CRSDepTime) + 720) % 1440 - 720
unexpl = df.DepTime.notna() & df.DepDelay.notna() & (implied != df.DepDelay) & (df.DepDelay.abs() < 720)
print(f"\nClock mismatches with |DepDelay| < 720: {unexpl.sum()}  (expected 18)")
print("   gap, clock-implied minus DepDelay (60 = clock change; -1380 = the same 60 after midnight wrap):",
      (implied - df.DepDelay)[unexpl].value_counts().to_dict())
print("   flight dates:", df.loc[unexpl, 'FlightDate'].dt.strftime('%Y-%m-%d').value_counts().to_dict())
del implied, unexpl

cause_cols = ['CarrierDelay', 'WeatherDelay', 'NASDelay', 'SecurityDelay', 'LateAircraftDelay']
has_any = df[cause_cols].notna().any(axis=1)
short = has_any & ((df[cause_cols].sum(axis=1) - df.ArrDelay).abs() > 1)
print(f"\nCause-sum mismatches: {short.sum()} (expected 133). All five causes are exactly 0 in "
      f"{int((df.loc[short, cause_cols].sum(axis=1) == 0).sum())} of them")
print("   by carrier:", df.loc[short, 'Reporting_Airline'].value_counts().head(5).to_dict())
print("   by date:   ", df.loc[short, 'FlightDate'].dt.strftime('%Y-%m-%d').value_counts().head(5).to_dict())
del has_any, short; gc.collect()

# ---- Final sanity checks, then save --------------------------------------------------------
assert len(df) == N0, "Rows were lost or added"
assert df.select_dtypes('object').shape[1] == 0, "A column became 'object'"
print(f"\nColumns now: {df.shape[1]} (46 original + status, sched_dep_hour, sched_arr_hour, crs_elapsed_fixed, use_model_a, use_model_b)")

out = PROCESSED / 'flights_2026_clean.parquet'
df.to_parquet(out, engine='pyarrow', compression='snappy', index=False)
chk = pd.read_parquet(out); assert chk.shape == df.shape and (chk.dtypes == df.dtypes).all()
pd.DataFrame(clean_log).to_csv(REPORTS / 'cleaning_log.csv', index=False)
print(f"Saved {out.name}: {out.stat().st_size/1e6:.0f} MB, round trip OK. Cleaning log saved to reports/cleaning_log.csv")
del chk; gc.collect()
```

**Predictions to compare against your output (not results):** the unexplained clock group should be 18 rows with gaps of 60 (and maybe -1380), all on 2026-03-07; the cause-mismatch group should be 133 rows; the `CRSElapsedTime` repair should flag roughly 14 rows (9 non-positive + 2 missing + 3 Spirit); Model A and Model B should each keep roughly 4.6 million completed flights. If any number differs, the output is the authority.

**Note on the route-median repair:** the medians use all months, but the repair touches only a handful of rows and uses no delay information, so I do not consider it leakage.

---

## 6. Key numbers in one place (all from your outputs unless marked)

| Item | Value |
|---|---|
| Rows, Jan–Aug 2026 | 4,728,732 |
| Columns in file / loaded | 110 / 46 |
| Memory (loaded) | 592 MB |
| Parquet vs same-column CSV | 131 MB vs 1,045 MB |
| Carriers / origins / destinations / tail numbers | 13 / 358 / 358 / 6,208 |
| Completed / cancelled / diverted | 4,608,866 / 103,925 / 15,941 |
| UA flights | 559,304 (11.83%), 135 origins |
| Cancellation codes | B 69,531; A 21,892; C 12,426; D 76 |
| Rows with delay causes | 1,085,818 (follow arrival delay) |
| Quality checks / flagged | 36 / 5 |
| Departed late (completed flights, my arithmetic) | 23.9% |
| Arrived late (completed flights, my arithmetic) | 23.6% |
| Late departure: arrives late | 79.6% (recovers: 20.4%) |
| On-time departure: arrives late | 5.9% |
| Baseline "late arrival if late departure" accuracy (my arithmetic) | 90.6% |
| Baseline "always on time" accuracy (my arithmetic) | about 76% |

---

## 7. Concept glossary

- **Reproducibility:** someone else (or you in six months) can re-run and get the same result: seeds, versions, fixed folder layout.
- **Raw vs processed data:** raw stays untouched; processed is derived and can be rebuilt.
- **Parquet:** compressed, typed, column-based file format.
- **Category dtype:** a repeated string stored once, plus small integer codes per row.
- **CRS time:** the scheduled time (Computerized Reservation System).
- **`DepDel15` / `ArrDel15`:** 1 if the departure / arrival delay is 15+ minutes (the prediction targets).
- **Data leakage:** using information at training time that would not be available at prediction time (for example, using `ArrDelay` to predict `ArrDel15`).
- **Structural vs accidental missingness:** a cancelled flight has no arrival delay by design (structural); a completed flight without one would be a data problem (accidental).
- **Invariant:** a fact that must always hold (for example `DepDel15 = (DepDelay >= 15)`); testing invariants finds errors without knowing the "right" answer.
- **Data quality dimensions:** uniqueness (no duplicates), validity (legal values), consistency (columns agree), completeness (required values exist).
- **Fix / flag / exclude / keep:** the four possible responses to an anomaly; always documented.
- **Baseline:** the simplest sensible predictor; a model is only useful if it beats it.
- **Class imbalance:** one class is much rarer (here about 1 in 4 flights is late); accuracy alone is misleading.
- **Delay propagation:** a late aircraft makes its next flight late (`LateAircraftDelay`, tail-number chains).

---

## 8. Common beginner mistakes (all phases)

1. Saving outputs to `/content` and losing them on disconnect.
2. Committing a huge CSV to GitHub.
3. Hard-coding full paths in every cell.
4. Overwriting the raw data after cleaning it.
5. Not setting seeds, then being unable to reproduce a good result.
6. Loading all 110 columns "just in case" and crashing Colab.
7. Concatenating categoricals with different category lists (they silently become `object` and eat RAM).
8. Treating `hhmm` (1435) as a number of minutes.
9. Trusting a download without checking size or zip validity.
10. Calling `df.dropna()` on the whole table: `CancellationCode` is empty on 97.8% of rows and the cause columns on 77.0%, so almost nothing would survive.
11. Filling missing delays with 0 or the mean: a cancelled flight is not an on-time flight.
12. Deleting extreme delays as "outliers" when they are real operational events.
13. Writing a check without testing it against missing values (my own check counted NaN as a mismatch).
14. Defining model rows by missing values instead of an explicit status (3,958 cancelled flights still have a `DepDelay`).
15. Comparing Parquet to a CSV with more columns and claiming a huge saving.
16. Judging a classifier by accuracy alone when a trivial rule already scores 90.6%.

---

## 9. Interview questions with model answers

**P0**
1. *Why keep raw and processed data separate?* So cleaning is repeatable and auditable. If a cleaning step was wrong, you re-run from the untouched source.
2. *Why Parquet over CSV?* It is smaller, faster, preserves dtypes and lets you read selected columns only.
3. *What does setting a random seed guarantee?* That random steps give the same output on re-run, if code, data and library versions are the same. It does not guarantee a good result.

**P1**
4. *Why read CSVs with `usecols` and explicit dtypes?* It reduces the columns built, cutting RAM and time. Smaller dtypes (`int8`, `float32`, `category`) cut memory several times over, and explicit types avoid slow type guessing.
5. *Why is Parquet better than CSV for analytics?* Compressed, columnar (read only needed columns), preserves dtypes.
6. *Why do `Cancelled == 1` rows have empty `DepDelay`?* The flight never departed, so no actual time exists. Filling with 0 would wrongly say "on time". (Refinement from our data: a few thousand cancelled flights do have departure values, which is why we define the model population by status, not by missing values.)

**P1b**
7. *Your check flags 6,512 rows. What do you do?* Don't delete them. Break the flags into explained groups (delays over 12 hours, a check bug with NaN, daylight saving), find the unexplained residue, and examine examples. We went from 6,512 to about 18 this way.
8. *Why define the model population by a status column instead of dropping rows with missing values?* Some cancelled flights still have delay values (3,958 here); filtering on missing values would leave them in the training data.
9. *How do you decide whether to fix, flag, exclude or keep an anomaly?* By whether the field is used (`AirTime` isn't, so I left it), how many rows are affected, whether the cause is known, and whether a defensible fix exists that uses no outcome information. Then document it.
10. *How do you handle missing data in general?* First understand why it is missing: structural, random or systematic. Then pick the action: exclude, flag, impute or model it. Never impute blindly.
11. *Would you remove a 1,000-minute delay as an outlier?* Not automatically. Check whether it is a data error or a real event. A real long delay is exactly what operations teams care about.
12. *How do you detect duplicate records?* Define the business key of one record (date, airline, flight number, route, scheduled time), count rows sharing it, inspect examples, and only then drop.

---

## 10. Self-test questions with answers (try before reading)

**P0**
1. *If Colab disconnects after you cleaned all 8 months, what do you lose and keep?* Lost: everything in RAM, anything only in `/content`, `pip` installs. Kept: files already written to Drive. Habit: save each result to Drive immediately, one file per month.
2. *Why is `*.parquet` in `.gitignore` but a 200 KB CSV in `data/aggregates` allowed?* GitHub rejects files over 100 MB, large data bloats the repo history, and data is reproducible from code and the public source. A tiny aggregate is the input Power BI needs and is fine to commit.
3. *Classmate gets 91%, you get 89%. Which P0 practices make the comparison fair?* Same data and same time-based split, same seed, recorded library versions, same metric on the same test set with no leakage. Also: accuracy is a poor metric when most flights are on time.

**P1**
4. *Why give every month the same category list before `pd.concat`?* Otherwise pandas converts the column to `object` (a full Python string per row), multiplying memory.
5. *`CRSDepTime` 1435 and `DepTime` 1450: is the delay 15 minutes? What about 0005 vs 2355 across midnight?* Yes for the first, but never subtract `hhmm` values yourself: 0005 minus 2355 gives -2350, while the real gap across midnight is 10 minutes. BTS's `DepDelay` already handles it.
6. *Why is `DepDelayMinutes` different from `DepDelay`, and which for "average early arrival"?* `DepDelayMinutes` floors negatives at 0, so early departures disappear. Use `DepDelay` (or `ArrDelay`) for earliness.

**P1b (first set)**
7. *Why would `df.dropna()` be a disaster? Name two columns.* `CancellationCode` (97.8% empty) and any cause column such as `CarrierDelay` (77.0% empty): almost no rows would survive, and all on-time flights would be discarded.
8. *A completed flight has no `DepDelay`. Same as a cancelled flight's missing value?* No. A cancelled flight's gap is structural; a completed flight's gap would be a real data problem to flag and exclude. Our report found 0 such flights.
9. *Why can the implied-delay check only be trusted below 12 hours, and what happens to a flight delayed 14 hours?* Clock times only carry the time of day. A 14-hour (840-minute) delay wraps to (840 + 720) mod 1440 - 720 = -600, so it looks 10 hours early. That is why we trust BTS's delay minutes and build timestamps as scheduled time + delay.

**P1b (second set, to answer after running Cell 9)**
10. *My first clock check showed 467 "unexplained" rows; the real figure was 33. What was wrong and what is the lesson?* In pandas, `NaN != x` is True, so 434 cancelled flights with a `DepTime` but a missing `DepDelay` were counted as mismatches. Lesson: test your checks against missing values and decompose counts into explained groups.
11. *If the daylight-saving explanation holds, which delay do we trust and why?* BTS's `DepDelay`: it measures real elapsed minutes. Clock arithmetic ignores dates and clock changes and wraps after 12 hours.
12. *Why isn't 90.6% accuracy from Model B impressive, and what do we compare it against?* A one-line rule ("late if it departed late") already gets 90.6%. We compare against baselines (that rule, and "always on time" at about 76%) and use imbalance-aware metrics (precision, recall, ROC-AUC/PR-AUC), looking at where the model adds value beyond the rule, for example the 5.9% of on-time departures that still arrive late.

---

## 11. Decision log summary (full table in `decision_log.md`)

**Environment and storage:** Colab + Drive; Parquet for processed data; seed 42; time-based split.

**P1:** direct BTS download, raw zips untouched; CSV found dynamically; 46 of 110 columns via `usecols`, month by month; compact dtypes; same category list before concat; raw Parquet saved (131 MB vs 1,045 MB CSV); no cleaning yet.

**P1b:**
- 36-check read-only quality report saved to `reports/data_quality_report.csv`.
- No rows dropped for duplicates (none found).
- Status = Completed / Cancelled / Diverted; model populations defined by `status == 'Completed'`, not by missing values.
- Cancelled and diverted rows stay in the cleaned data, excluded from models, used for cancellation analysis.
- Delay-cause columns are analysis only (they follow the arrival delay, so they would leak the target).
- Extreme delays kept (up to 4,380 min); use medians or capped means in metrics.
- Hour-of-day computed from `CRSDepTime // 100` (modulo 24), not from `DepTimeBlk`.
- Timestamps built as scheduled time + delay, never from `hhmm` clock differences.
- Trust BTS `DepDelay`/`ArrDelay` over clock-recomputed delays.
- Repair `CRSElapsedTime` with the route median (20+ valid flights), flag in `crs_elapsed_fixed`.
- Leave `AirTime` unchanged.
- Keep the 133 cause-sum mismatches and the one `ArrDel15 = 1` row without causes.
- Judge Model B against simple baselines with imbalance-aware metrics.

**Still open:** confirm the daylight-saving explanation on all 18 rows; find the pattern behind the 133 cause mismatches; apply the `CRSElapsedTime` repair and check it flags only a handful of rows.

---

## 12. Limitations to put in the final write-up

- Only January–August 2026 data: no full year, no autumn/winter seasonality unless 2025 months are added; summer thunderstorm season is only in validation and test.
- No weather data. The weather delay cause and cancellation code B are the only weather proxies.
- `Reporting_Airline` is the reporting (operating) carrier. **To my knowledge** (not verified, please check the BTS documentation), flights flown by regional partners (for example OO, YX, MQ, OH) appear under those codes, not under UA, so UA's 559,304 flights may not be the full United network.
- The file contains 13 carriers, which may not be every US carrier.
- A few schedule fields are corrupted at source (see the `CRSElapsedTime` decision); a few thousand cancelled flights still carry departure information.
- Timestamps use local airport time; one clock-change night (2026-03-07/08) falls in the data.

---

## 13. What comes next

1. Run Cell 9, compare with the predictions in section 5.9, and share the output.
2. Answer self-test questions 10–12 and confirm the phase.
3. Then **P2: Exploratory Data Analysis** (hour, day of week, month, route, hub, carrier, delay cause, cancellations), followed by P3 (metrics and statistics), P4 (airport clustering), P5 (features and split), P6/P7 (Models A and B), P8 (explanation), P9 (dashboard and write-up).

---

# PART 2: Phases P1b (finished) to P9, run locally

**What changed since Part 1.** After the cleaning cell was written, the rest of the project was run on a local PC, as scripts instead of
Colab cells. Every script reads its inputs from disk, writes its outputs to disk, skips work that is already finished, and writes a log to `logs/`.
The same scripts run in Colab through `notebooks/00_run_in_colab.ipynb` (set the project folder in Drive and run the cells).
All numbers below were printed by those scripts (see `logs/` and `reports/`); "my arithmetic" marks a simple calculation from printed numbers.

```
scripts/00_download_data.py       P1   download the 8 zips (resumable, CRC-checked)
scripts/01_load_raw.py            P1   zips -> data/processed/flights_2026_raw.parquet
scripts/02_quality_and_clean.py   P1b  37 quality checks + cleaning rules -> flights_2026_clean.parquet
scripts/03_eda.py                 P2   EDA charts and tables, reports/eda_insights.md
scripts/04_metrics_stats.py       P3   metrics tables for the dashboard + statistics (reports/stats_results.md)
scripts/05_clustering.py          P4   KMeans airport profiles
scripts/06_features.py            P5   leakage-safe features + leakage test + time split
scripts/07_train_models.py A|B    P6/P7 baselines, logistic regression, random forest, XGBoost, calibration, bootstrap
scripts/08_ablation.py            which feature groups carry the signal
scripts/09_explain.py A|B         P8   SHAP
scripts/10_export_dashboard_data.py, 11_make_summary.py, 12_threshold_sensitivity.py   P9 helpers
src/                              shared code: config, data_io, features, metrics, modeling, utils
dashboard/app.py                  Streamlit "Ops Control Room"
```

Run order on a fresh machine (from the project folder; first `python -m venv .venv` and install `requirements.txt`):
`00 -> 01 -> 02 -> 03 -> 04 -> 05 -> 06 -> 07 A -> 07 B -> 09 A -> 09 B -> 10 -> 11`.

**Measured run times on a desktop PC (8 cores, 16 threads), fast profile:** load 8 zips 46 s; quality checks and cleaning about 40 s;
EDA about 30 s; features with the leakage test about 30 s; Model A in about 5.5 minutes (logistic regression 10 s, random forest 68 s, each XGBoost fit about 62 s);
Model B in about 8.5 minutes; SHAP about 1 to 2 minutes per model. My earlier estimate of 2 to 3.5 hours for model fitting was far too pessimistic.

---

## 15. P1b result: the cleaning rules as run

The local run reproduced the Colab numbers exactly: 4,728,732 rows, 131 MB raw Parquet, Completed / Cancelled / Diverted = 4,608,866 / 103,925 / 15,941.
37 checks ran, the same 5 were flagged. What the diagnostics added:

- **Daylight saving.** Of the 18 small clock mismatches, 17 fit the 60-minute clock change (gap 60 min on 14 rows, gap -1380 min on 3 rows, which is the same 60 minutes after a midnight wrap; dates 2026-03-07 (16 rows) and 2026-03-08 (1 row)). One row (2026-06-14, gap -13 min) is unexplained. A further 6,060 rows have a delay of 12 hours or more, which clock arithmetic cannot represent. Conclusion: trust BTS `DepDelay`.
- **`CRSElapsedTime` repair:** 45 rows (23 completed, 13 diverted, 9 cancelled) were set to the median of the same route; none were left empty.
- **Cause minutes:** the 133 rows where the five causes do not add up to the arrival delay have all five causes exactly 0 (the delay was never attributed).
- **Model populations:** `use_model_a` = `use_model_b` = 4,608,866 (no completed flight was lost). Columns added: `status`, `sched_dep_hour`, `sched_arr_hour`, `crs_elapsed_fixed`, `use_model_a`, `use_model_b`.

Answers to the last three Part 1 questions: (10) the check counted NaN as a mismatch because `NaN != x` is True in pandas, which inflated 33 real cases to 467; test checks against missing values.
(11) Trust BTS `DepDelay`: it measures real elapsed minutes, while clock arithmetic ignores dates and clock changes. (12) 90.6% is what a one-line rule gets, so a model must beat that baseline and be judged with PR-AUC, recall and precision.

---

## 16. P2: Exploratory data analysis (`scripts/03_eda.py`, charts in `images/eda_*.png`)

What it does: overall rates, time patterns, a fair carrier comparison, UA hubs, routes, delay causes, distance, correlation and cancellations.
Every sentence below is generated by the script from computed values (`reports/eda_insights.md`).

1. 23.6% of completed flights arrived 15+ minutes late and 2.2% of scheduled flights were cancelled; UA: 21.7% late, 1.2% cancelled.
2. A delayed flight arrives on average 74 minutes late but the median is 43: use medians for typical severity.
3. Departure delay rate rises from 11.0% for 05:00-09:59 departures to 37.5% at 20:00; late-aircraft delay is 20% of delay minutes in the morning and 48% in the evening. This is **delay propagation**: a late aircraft delays its later flights.
4. Month 7 had the highest departure delay rate (29.3%), month 2 the lowest (20.1%); Sunday is the worst weekday.
5. UA's raw departure delay rate is 19.6% (4th best of 13), and 0.85x the rate all carriers achieve at the same airports and hours. **Simpson's paradox idea:** raw rankings mix up *who* a carrier is with *where and when* it flies, so we compare each carrier with the expected rate at its own airports and hours (indirect standardisation).
6. UA hubs: ORD has the lowest departure on-time share (75.2%), LAX the highest (84.3%); EWR has the highest cancellation rate (2.81%); average taxi-out is longest at ORD (30.5 min).
7. Of 1,448 routes with 1,000+ flights, the worst is BUR-SFO (46.4% late arrivals) and the best SGU-SLC (7.9%). A minimum-volume rule is needed because 3 flights with 1 delay would look like 33%.
8. Delay minutes by cause: late aircraft 40.0%, carrier 32.9%, air traffic / airport (NAS) 20.5%, weather 6.4%, security 0.15%.
9. Distance has no simple effect on delays (highest for distance group 5 at 25.7%, shortest and longest groups both 22.1%).
10. Arrival delay and departure delay correlate at 0.97, which is why the at-departure model is so much stronger.
11. 67% of 103,925 cancellations were coded weather (B). The worst day, 2026-01-25, cancelled 46.5% of flights (8,681 flights). NK has the highest cancellation rate (7.5%).

**Concepts:** delay propagation, Simpson's paradox, minimum-volume filters, medians vs means for skewed data, correlation is not causation.
**Mistakes:** averaging rates of unequal groups; ranking tiny routes; reading the mean of a skewed variable as "typical"; forgetting that cause minutes only exist for flights delayed 15+ minutes.
**Interview questions.** (1) *Why can raw carrier rankings mislead?* Carriers fly different airports and hours; compare with the expected rate at the same airports and hours. (2) *Why do delays grow through the day?* Late aircraft carry delay forward, and congestion builds. (3) *Why use the median delay?* Delays are right-skewed; a few extreme values pull the mean up (74 vs 43 minutes here).
**Self-test.** (a) Why is UA's 19.6% not proof that UA is the 4th-best airline? Because of airport and hour mix. (b) What does the 20% to 48% rise in late-aircraft share tell a planner? Protect early rotations. (c) Why exclude small routes? Their rates are noise.

---

## 17. P3: Operational-health metrics and statistics (`src/metrics.py`, `scripts/04_metrics_stats.py`)

**Nine metrics, defined once** (`src/metrics.py`): arrival OTP and departure OTP (share of completed flights under 15 min late), average delay of delayed flights, delay minutes per flight, cancellation rate, diversion rate, completion factor (1 minus cancellation rate), taxi-out excess (taxi-out minus the median of the same airport and scheduled hour) and late-aircraft share of delay minutes.
Each has a weakness: OTP treats a 16-minute and a 6-hour delay alike; cancelling the worst flights would improve OTP; taxi-out excess depends on the chosen "typical" value (here the median).
The exported tables (`data/aggregates/`) carry raw counts so a BI tool can recompute every ratio exactly.

**Statistics (`reports/stats_results.md`):**
- **Bootstrap intervals for UA arrival OTP at each hub**, naive (resampling flights) and day-cluster (resampling whole days). Example: ORD 73.9%, naive 95% CI 73.6% to 74.3%, day-cluster 71.9% to 75.9%. The day-cluster intervals are 4.2x wider on average, because flights on the same day are not independent.
- **Two-proportion z-test, UA vs other carriers at ORD:** 24.79% vs 28.46% of departures delayed, difference -3.67 points (95% CI -4.06 to -3.28), z = -18.12, p = 2.35e-73, Cohen's h = -0.083 (small), about 10 delayed departures a day. The carriers fly different times and routes, so this is not a causal comparison.
- **Weekday effect on delay minutes (Kruskal-Wallis, not ANOVA because delays are skewed):** H = 2,948, p below 1e-300, epsilon-squared = 0.0059 (tiny). 18 of 21 pairwise tests are significant after Holm correction, yet the probability of superiority only ranges from 0.437 to 0.549.
- **Hour and delay (chi-square):** chi2 = 240,017, 23 degrees of freedom, Cramer's V = 0.228, delay rate from 7.7% (hour 5) to 37.5% (hour 20).
- **Significance is not practical significance:** Tuesday vs Wednesday differ by 0.26 percentage points, yet p = 0.00028, because 1.2 million flights are compared; the business impact is about 50 delayed departures on a day with about 18,967 completed flights.
- **Independence check:** for UA departures at ORD the day-to-day variance of the daily delay rate is 35.5 times what independent flights would give (design effect 35.5), so the 67,703 flights behave like about 1,908 independent ones.

**Concepts:** population vs sample, confidence interval, bootstrap, null hypothesis, p-value, effect size (Cohen's h, epsilon-squared, Cramer's V), multiple-comparison correction (Holm), design effect, why non-parametric tests suit skewed data.
**Mistakes:** treating p < 0.05 as "important"; ignoring dependence between flights; running many tests without correction; reporting a difference without its size.
**Interview questions.** (1) *With millions of rows everything is significant. What do you do?* Report the effect size, a confidence interval and the business impact. (2) *Why a day-cluster bootstrap?* Flights on the same day share weather and congestion; resampling days respects that and gives honest, wider intervals. (3) *Why Kruskal-Wallis?* Delay minutes are strongly right-skewed.
**Self-test.** (a) A p-value of 1e-70 with Cohen's h = 0.08: important? Detectable, not large. (b) What does a design effect of 35.5 mean? Positive correlation inside days; the effective sample size is about 1/35 of the flight count. (c) Why Holm? 21 pairwise tests would otherwise produce false positives.

---

## 18. P4: Airport clustering (`scripts/05_clustering.py`)

120 of 358 origin airports have 5,000+ flights (about 20 departures a day). Seven features (log volume, average departure delay clipped to -30..180 minutes, delay rate, taxi-out, cancellation rate, late-aircraft share, weather share) were standardised; k was chosen as the best silhouette among k = 3 to 6, which gave k = 5 (silhouette 0.231; k = 2 scores 0.306 but is too coarse to act on).

| Cluster | Name | Airports | UA hubs | Dep delay rate | Taxi-out | Cancel rate |
|---|---|---|---|---|---|---|
| 0 | small-volume / cancellation-prone | 43 | none | 21.4% | 16.5 | 2.82% |
| 1 | punctual / stable | 41 | IAD, LAX | 19.0% | 15.8 | 1.30% |
| 2 | high-delay / high-volume | 24 | IAH, DEN, SFO | 27.4% | 17.3 | 1.78% |
| 3 | long-taxi / cancellation-prone | 7 | ORD, EWR | 24.7% | 24.9 | 4.40% |
| 4 | weather-exposed / local-cause | 5 | none | 25.5% | 18.5 | 2.88% |

The names are generated by a rule from each cluster's most extreme standardised features, and `reports/cluster_profiles.csv` lists a typical action per profile (for example ground-flow work for the long-taxi profile).
The first two PCA axes explain 66% of the variance; PCA is only used to draw the clusters.
**Concepts:** KMeans (centroids, inertia), why scaling matters, elbow vs silhouette, PCA for plotting. **Mistakes:** forgetting to scale; treating clusters as truth; choosing k by the elbow alone.
**Interview questions.** (1) *How did you choose k?* Silhouette within an interpretable range plus the elbow; I said clusters are a tool. (2) *Why scale?* Large-valued features (flight counts) would dominate distances. (3) *What is PCA doing here?* It only gives a 2-D view of seven-dimensional data.

---

## 19. P5: Leakage-safe features and the time split (`src/features.py`, `scripts/06_features.py`)

**The rule:** a history feature for a flight on day D may use only flights from days strictly before D. Model A is the "day-before" model, so it never sees anything from day D itself.
**History features** (all computed with cumulative sums by key and day, then smoothed toward the network's past rate with strength 50): origin delay rate over the previous 7 days and previous day, origin cancellation rate (7 days), origin-by-scheduled-hour delay rate (28 days), carrier delay rate (30 days), route delay rate (30 days), network delay rate (previous day), plus the flight counts behind them.
**Schedule features:** month, day of week, day of month, scheduled departure and arrival hour, weekend flag, holiday-period flag (within 3 days of a short US holiday list), distance, scheduled elapsed time, and carrier / origin / destination codes.
**Model B adds:** departure delay, taxi-out, wheels-off hour and taxi-out excess (taxi-out minus the airport-hour's median over the previous 28 days).
**Leakage rules enforced in code:** `assert_no_leakage` checks the feature list against the forbidden columns of the brief before any model is trained.
**Proof of no leakage (`reports/leakage_test.txt`):** all outcomes from 2026-04-15 onwards were randomised and the features rebuilt: all 10 history features were unchanged for flights up to that date, while later flights did change (so the test is sensitive). Result: PASS.
**Split:** train Jan-May 2026 (2,807,426 flights), validation June (595,195), test Jul-Aug (1,206,245), strictly increasing in time (asserted). Departure delay rate: 21.7% / 26.5% / 28.0%.
**Why a random split would give falsely good results:** neighbours of every test flight (same day, same weather, same aircraft chain) would sit in the training set, so the model could recognise the day and look better than it is on genuinely new days.
**Mistakes:** history features computed on the whole dataset; scaling or encoding fitted on all data; tuning on the test set; shuffling time-ordered data.
**Interview questions.** (1) *How do you prove there is no leakage?* Perturb the future and show earlier features do not change. (2) *Why is the validation/test base rate different from training?* Seasonality: summer has more delays; it is a limitation and a calibration issue. (3) *Why smooth the historical rates?* Small counts give noisy rates; shrinking toward the network rate stabilises them.

---

## 20. P6: Model A, pre-departure risk (`scripts/07_train_models.py A`)

**Target:** `DepDel15`. **Features:** 22 (12 schedule + 10 history). **Models:** base rate, a rule (airport-hour history only), logistic regression (with and without class balancing), random forest (100 trees on 800,000 training rows), XGBoost (two depth settings tuned on June, early stopping on June), XGBoost with class weights, and XGBoost with isotonic calibration fitted on June.
Test results (July-August, scored once; threshold chosen on June at a cost ratio of 3:1):

| Model | Test ROC-AUC | Test PR-AUC | Brier |
|---|---|---|---|
| Base rate | 0.500 | 0.280 | 0.2055 |
| Rule: airport-hour history | 0.700 | 0.450 | 0.1820 |
| Logistic regression | 0.719 | 0.486 | 0.1776 |
| Logistic, class-balanced | 0.719 | 0.485 | 0.2597 |
| Random forest | 0.721 | 0.487 | 0.1779 |
| **XGBoost (depth 6)** | **0.723** | **0.492** | 0.1795 |
| XGBoost, class-weighted | 0.724 | 0.492 | 0.2719 |
| XGBoost, calibrated | 0.723 | 0.488 | 0.1779 |

- **Honest reading:** the schedule-and-history information supports a modest ranking (ROC-AUC about 0.72). XGBoost beats the random forest by 0.0023 (bootstrap 95% CI 0.0016 to 0.0029): real, but practically small. Logistic regression is almost as good.
- **Imbalance:** class weights do not improve ranking and ruin calibration (Brier 0.272 vs 0.180). The better tool is the threshold.
- **Calibration:** the raw model over-predicts on the test months (mean predicted 32.8% vs observed 28.0%, my arithmetic from the decile table). Reason: history rates are higher in summer, and the model learned in cooler months. Isotonic calibration on June reduces the Brier score to 0.1779.
- **Threshold (cost ratio assumption):** at 3:1 the alert threshold is 0.25: recall 80.7%, precision 38.5%, but 587 of every 1,000 flights are flagged. Cost ratio 1: threshold 0.52, 181 alerts per 1,000, precision 53.8%, recall 34.8%. Cost ratio 10: 932 alerts per 1,000. So Model A is best used to **rank**: the riskiest decile of flights is delayed 59.1% of the time and the safest decile 6.7% (28.0% overall).
- **Where the skill comes from:** top features by gain are the airport-hour delay rate (28 days), scheduled departure hour and the previous day's airport delay rate. Within a single scheduled hour the ROC-AUC is only about 0.61 to 0.67, so much of the skill is time-of-day.
- **UA hubs, test ROC-AUC:** DEN 0.716, ORD 0.693, IAD 0.686, EWR 0.670, IAH 0.658, LAX 0.655, SFO 0.650.

**Concepts:** supervised learning, train/validation/test, overfitting, bagging (random forest) vs boosting (XGBoost), class imbalance and the accuracy paradox, precision / recall / F1, ROC-AUC vs PR-AUC, thresholds from costs, calibration, bootstrap confidence intervals for a metric difference.
**Mistakes:** tuning on the test months; reporting accuracy; using 0.5 as the threshold by habit; claiming a model is better without an interval; trusting probabilities after a seasonal shift.
**Interview questions.** (1) *Why not accuracy?* 28% of test flights are delayed; "never late" would score about 72% and be useless. (2) *How did you pick the threshold?* From an assumed 3:1 cost of a missed delay vs a false alarm, chosen on June, with a sensitivity table. (3) *Is XGBoost really better than the random forest?* By 0.0023 AUC with a CI above zero, so yes, but not meaningfully.
**Self-test.** (a) Why is Model A's AUC "only" 0.72? No weather or same-day information; delays are partly random. (b) Why did class weights hurt the Brier score? They shift the predicted probabilities away from true frequencies. (c) Why recalibrate? Because the base rate moved from 21.7% to 28.0%.

---

## 21. P7: Model B, at-departure model (`scripts/07_train_models.py B`)

**Target:** `ArrDel15`. **Features:** the 22 Model A features plus departure delay, taxi-out, wheels-off hour and taxi-out excess (26). Nothing about the arrival is used (asserted in code).

| Model | Test ROC-AUC | Test PR-AUC | Recall | Precision |
|---|---|---|---|---|
| Rule: late departure means late arrival | 0.880 | 0.727 | 0.830 | 0.819 |
| Logistic regression | 0.967 | 0.951 | 0.902 | 0.845 |
| Random forest | 0.966 | 0.948 | 0.899 | 0.839 |
| **XGBoost (depth 8)** | **0.9705** | **0.955** | 0.906 | 0.842 |

XGBoost beats the random forest by 0.0046 (95% CI 0.0043 to 0.0050). Departure delay dominates (mean absolute SHAP 3.12; the next feature, distance, 0.65). Distance and scheduled duration matter because a long flight can make up time.
Why Model B is so much stronger than Model A: it knows the flight left late, and the departure delay already explains most of the arrival delay (correlation 0.97). Operationally it answers "this flight pushed back late: will it arrive late?" so downstream stations can react. Calibration is good (observed rates follow the predicted deciles closely).
UA hubs, test ROC-AUC: ORD 0.972, DEN 0.970, EWR 0.965, SFO 0.964, IAD 0.962, IAH 0.957, LAX 0.939.
**Interview question.** *Why is Model B so much better, and is that cheating?* Not cheating: the features are known at pushback. But a baseline rule already reaches 0.88, so the real value of the model is in the extra points over that rule.

### 21b. The "full" profile: does more tuning and more data help?

After the fast profile, both models were retrained with the `full` settings: the random forest on all 2.8 million training rows (250 trees, depth 18) instead of 800,000 rows (100 trees, depth 14), and six XGBoost settings tuned on June instead of two. Test months, scored once (`reports/results_model_*_full.csv`):

| | Fast profile | Full profile |
|---|---|---|
| Model A, XGBoost ROC-AUC / PR-AUC | 0.7231 / 0.4917 | 0.7229 / 0.4897 |
| Model A, random forest ROC-AUC | 0.7207 | 0.7216 |
| Model A, XGBoost minus forest (95% CI) | +0.0023 (0.0016 to 0.0029) | +0.0014 (0.0009 to 0.0020) |
| Model B, XGBoost ROC-AUC / PR-AUC | 0.9705 / 0.9549 | 0.9709 / 0.9555 |
| Model B, random forest ROC-AUC | 0.9657 | 0.9675 |
| Model B, XGBoost minus forest (95% CI) | +0.0046 (0.0043 to 0.0050) | +0.0032 (0.0029 to 0.0035) |
| Fit time, random forest (A / B) | 68 s / 87 s | 688 s / 724 s |
| Fit time, XGBoost (A / B) | 62 s / 128 s | 128 s / 325 s |

**Reading:** the best model changed by at most 0.0004 in ROC-AUC, and the random forest gained about 0.001 from ten times the compute. The limit is the information in the features (no weather, no same-day information), not the model or the tuning. That is why the project reports the fast-profile models as final (the dashboard and the summary use them) and keeps the full-profile results as evidence that tuning further would not change the story. Useful interview point: when more tuning does not help, look for new information, not new algorithms.

---

## 22. P8: Explanation and recommendations (`scripts/09_explain.py`)

**SHAP** gives each prediction a breakdown: how much each feature pushed the risk up or down from the average (in log-odds). The summary plot is the global view, the bar charts of one flight are local views. SHAP describes the *model*, not the real world.
Model A, global importance (mean |SHAP|): scheduled departure hour 0.267, airport-hour delay rate 0.243, route delay rate 0.176, previous-day airport delay rate 0.161, carrier delay rate 0.160. Local examples are in `reports/explanations_model_A.md` and `images/shap_local_*.png`.
**Recommendations** (each tied to a computed number, repeated in `reports/management_summary.md`): add buffer and watch the 20:00 hour (37.5% of departures delayed); protect first-wave departures and break tight rotations because late aircraft cause 40% of delay minutes; use the pre-departure risk ranking the evening before to place spare aircraft and crews; use the at-departure model to alert downstream stations; review ORD first (lowest UA departure on-time share, 75.2%, longest taxi-out).
**Risks:** prediction is not causation; one year of data; no weather or air-traffic data; drift (the summer base rate is higher than the training base rate); carriers are not treated differently by the model except through the carrier code and its delay history.

**Ablation: which information carries the signal** (`scripts/08_ablation.py`, `reports/ablation_results.csv`; one fixed XGBoost setting, test ROC-AUC on July-August):

| Model | Feature set | Features | Test ROC-AUC |
|---|---|---|---|
| A | schedule only | 12 | 0.704 |
| A | past delay history only | 10 | 0.709 |
| A | schedule + history (Model A) | 22 | 0.723 |
| B | departure delay alone | 1 | 0.934 |
| B | departure information only (delay, taxi-out, wheels-off hour, taxi excess) | 4 | 0.966 |
| B | schedule + history, no departure information | 22 | 0.705 |
| B | everything (Model B) | 26 | 0.970 |

Reading: for Model A, schedule and history each carry about the same signal (0.70 to 0.71) and together add only about 0.013 to 0.019. For Model B a single feature, the departure delay, reaches 0.934 (better than the hard rule "late departure means late arrival", 0.880, because it keeps the size of the delay); the other 22 features add only about 0.004 on top of the four departure features. Without departure information, predicting a late arrival is no better than Model A (0.705). This is the strongest evidence for the operational message: what a flight has done at pushback matters far more than anything known the day before.

---

## 23. P9: Dashboard, summary, GitHub

- **Streamlit dashboard** (`dashboard/app.py`, run with `.venv/Scripts/streamlit.exe run dashboard/app.py`): six tabs (network overview, UA hub health with Healthy / Watch / Critical pills from percentile thresholds, causes and propagation with a delay-wave chart and a calendar heat map, routes, airport profiles, model results with a flight-risk simulator). It reads only the small aggregated files. The simulator builds the same features as Model A, using history values frozen at 2026-08-31, and explains each prediction with XGBoost's own feature contributions.
- **Power BI:** a `.pbix` could not be built here; `reports/PowerBI_build_guide.md` lists the files, the star-schema relationships and the DAX measures.
- **Management summary:** `scripts/11_make_summary.py` writes `reports/management_summary.md` and reads every number from the output files.
- **GitHub:** the repository holds code, small result tables, charts and documents; the data and virtual environment are ignored.

---

## 24. What to say in an interview (all numbers from this project)

- *Problem:* predict delays and track operational health for an airline operations-control team, using 4.7 million BTS flights (Jan-Aug 2026), UA as focus.
- *Rigour:* leakage rules enforced in code, a perturbation test that proves history features use only the past, a time-based split, tuning on June only, test scored once.
- *Result:* the at-departure model reaches ROC-AUC 0.97 (the one-line rule reaches 0.88); the pre-departure model is a modest ranking tool (0.72). I report that honestly and explain why (no weather, summer shift, within-hour skill about 0.61-0.67).
- *What I would do next:* add weather and air-traffic data, add same-day information for a "two hours before departure" model, extend to a full year, monitor drift, recalibrate by season.
- *Limits I state up front:* one summer, no weather, UA means flights operated by UA (regional partners appear under other codes, to verify), threshold costs are assumptions.
