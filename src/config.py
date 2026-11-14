"""Project-wide settings. Every script imports paths and constants from here.

The project root defaults to the folder that contains `src/`. To run the same code in Google Colab,
set the environment variable FLIGHTPULSE_ROOT to the project folder in Drive, for example
    os.environ["FLIGHTPULSE_ROOT"] = "/content/drive/MyDrive/FlightDelayProject"
before importing this module.
"""
import os
from pathlib import Path

SEED = 42                                              # one seed for everything, as required by the brief

ROOT = Path(os.environ.get("FLIGHTPULSE_ROOT", Path(__file__).resolve().parents[1]))
RAW = ROOT / "data" / "raw"                            # monthly BTS zip files (never edited)
PROCESSED = ROOT / "data" / "processed"                # Parquet files derived from raw
AGG = ROOT / "data" / "aggregates"                     # small tables for the dashboard
REPORTS = ROOT / "reports"
IMAGES = ROOT / "images"
MODELS = ROOT / "models"                               # saved models
LOGS = ROOT / "logs"                                   # one log file per script run
for _p in (RAW, PROCESSED, AGG, REPORTS, IMAGES, MODELS, LOGS):
    _p.mkdir(parents=True, exist_ok=True)

YEAR = 2026
MONTHS = list(range(1, 9))                             # January to August
RAW_PARQUET = PROCESSED / "flights_2026_raw.parquet"
CLEAN_PARQUET = PROCESSED / "flights_2026_clean.parquet"
FEATURES_PARQUET = PROCESSED / "features_2026.parquet"

# Time-based split (never random): train on earlier months, validate on June, test on the latest months.
TRAIN_MONTHS = [1, 2, 3, 4, 5]
VAL_MONTHS = [6]
TEST_MONTHS = [7, 8]

# "fast" finishes within a few hours on an 8-core PC; "full" tunes more and uses more data for the forest.
PROFILE = os.environ.get("FLIGHTPULSE_PROFILE", "fast")
N_JOBS = int(os.environ.get("FLIGHTPULSE_JOBS", max(1, (os.cpu_count() or 2) - 2)))
