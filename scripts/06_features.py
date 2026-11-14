"""P5: build the modelling table with leakage-safe features, prove there is no leakage, label the time split.

Reads  data/processed/flights_2026_clean.parquet
Writes data/processed/features_2026.parquet (completed flights only), reports/leakage_test.txt

Run:  .venv/Scripts/python.exe scripts/06_features.py     (add --force to rebuild)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import CLEAN_PARQUET, FEATURES_PARQUET, REPORTS, SEED, TEST_MONTHS, TRAIN_MONTHS, VAL_MONTHS
from src.features import build_history, departure_features, schedule_features, taxi_out_excess
from src.utils import log, need, timed

if FEATURES_PARQUET.exists() and "--force" not in sys.argv:
    log(f"{FEATURES_PARQUET.name} already exists, skipping (use --force to rebuild)")
    sys.exit(0)
need(CLEAN_PARQUET, "Run scripts/02_quality_and_clean.py first.")

cols = ["FlightDate", "Month", "DayofMonth", "DayOfWeek", "Reporting_Airline", "Origin", "Dest",
        "sched_dep_hour", "sched_arr_hour", "Distance", "CRSElapsedTime", "DepDel15", "ArrDel15", "DepDelay",
        "TaxiOut", "WheelsOff", "Cancelled", "status", "use_model_a", "use_model_b"]
df = pd.read_parquet(CLEAN_PARQUET, columns=cols)
log(f"Loaded {len(df):,} rows (all flights; history features need cancelled flights too)")

# ------------------------------------------------------------------ proof of no leakage ----------------------
# Perturbation test: scramble every outcome from day D onwards, rebuild the history features, and check that
# the features of all flights on days <= D did not change. If anything from day D or later leaked into a flight
# on day <= D, its features would change. We also check the test is sensitive: flights AFTER D must change.
with timed("leakage (perturbation) test"):
    D = pd.Timestamp("2026-04-15")
    rng = np.random.default_rng(SEED)
    pert = df[["FlightDate", "Reporting_Airline", "Origin", "Dest", "sched_dep_hour",
               "DepDel15", "Cancelled", "status"]].copy()
    later = (pert["FlightDate"] >= D).to_numpy()
    n_later = int(later.sum())
    pert.loc[later, "DepDel15"] = rng.integers(0, 2, n_later).astype("float32")
    pert.loc[later, "Cancelled"] = rng.integers(0, 2, n_later).astype("int8")
    pert.loc[later, "status"] = rng.choice(["Completed", "Cancelled", "Diverted"], n_later)
    base = df[["FlightDate", "Reporting_Airline", "Origin", "Dest", "sched_dep_hour",
               "DepDel15", "Cancelled", "status"]]
    h_real = build_history(base)
    h_pert = build_history(pert)
    upto = (df["FlightDate"] <= D).to_numpy()
    after = (df["FlightDate"] > D).to_numpy()
    lines = []
    all_ok = True
    for c in h_real.columns:
        same_before = np.allclose(h_real.loc[upto, c].to_numpy(), h_pert.loc[upto, c].to_numpy(), equal_nan=True)
        changed_after = not np.allclose(h_real.loc[after, c].to_numpy(), h_pert.loc[after, c].to_numpy(), equal_nan=True)
        ok = same_before
        all_ok &= ok
        lines.append(f"{c:30s} unchanged for flights on/before {D.date()}: {same_before}   "
                     f"(sensitive: changes for later flights: {changed_after})")
    del pert, h_pert
    log("\n".join(lines))
    (REPORTS / "leakage_test.txt").write_text(
        f"Perturbation test, cutoff {D.date()}: all outcomes from the cutoff day onwards were randomised.\n"
        f"Passing means no flight on or before the cutoff day has a feature that depends on the cutoff day or later.\n\n"
        + "\n".join(lines) + f"\n\nRESULT: {'PASS' if all_ok else 'FAIL'}\n")
    assert all_ok, "LEAKAGE: a history feature changed when future outcomes were scrambled"
    log("LEAKAGE TEST PASSED")

# ------------------------------------------------------------------ the modelling table -----------------------
with timed("assemble feature table"):
    feats = pd.concat([schedule_features(df), h_real, departure_features(df)], axis=1)
    feats["taxi_out_excess"] = taxi_out_excess(df)
    feats["y_dep15"] = df["DepDel15"].astype("float32")
    feats["y_arr15"] = df["ArrDel15"].astype("float32")
    feats["use_model_a"] = df["use_model_a"]
    feats["use_model_b"] = df["use_model_b"]
    month = df["Month"]
    feats["split"] = np.select([month.isin(TRAIN_MONTHS), month.isin(VAL_MONTHS), month.isin(TEST_MONTHS)],
                               ["train", "val", "test"], default="none")
    for c in ["FlightDate", "Reporting_Airline", "Origin", "Dest"]:      # kept for evaluation by hub, carrier, hour
        feats[c] = df[c]
    feats = feats[feats["use_model_a"] == 1].reset_index(drop=True)

# Split integrity: strictly increasing in time, no overlap.
tr, va, te = (feats.loc[feats.split == s, "FlightDate"] for s in ["train", "val", "test"])
assert tr.max() < va.min() and va.max() < te.min(), "time split overlaps"
log(f"train {tr.min().date()}..{tr.max().date()} ({len(tr):,} rows) | val {va.min().date()}..{va.max().date()} "
    f"({len(va):,}) | test {te.min().date()}..{te.max().date()} ({len(te):,})")
for s in ["train", "val", "test"]:
    m = feats.split == s
    log(f"{s:5s} DepDel15 rate {feats.loc[m, 'y_dep15'].mean():.4f} | ArrDel15 rate {feats.loc[m, 'y_arr15'].mean():.4f}")
log("Feature missing share:\n" + (feats.isna().mean() * 100).round(2).loc[lambda s: s > 0].to_string())

feats.to_parquet(FEATURES_PARQUET, engine="pyarrow", compression="snappy", index=False)
log(f"Saved {FEATURES_PARQUET.name}: {len(feats):,} rows x {feats.shape[1]} columns, "
    f"{FEATURES_PARQUET.stat().st_size / 1e6:.0f} MB")
