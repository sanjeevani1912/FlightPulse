"""P9 helper: export the small lookup tables the dashboard's risk simulator needs.

Reads  data/processed/features_2026.parquet and flights_2026_clean.parquet
Writes dashboard/data/sim_lookup.json (history values as of the last day of data, category codes, route facts)

Run:  .venv/Scripts/python.exe scripts/10_export_dashboard_data.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.config import CLEAN_PARQUET, FEATURES_PARQUET, ROOT
from src.utils import log, need

need(FEATURES_PARQUET, "Run scripts/06_features.py first.")
out_dir = ROOT / "dashboard" / "data"
out_dir.mkdir(parents=True, exist_ok=True)

f = pd.read_parquet(FEATURES_PARQUET).sort_values("FlightDate")
last_day = f["FlightDate"].max()
log(f"History values are taken from the most recent flights (as of {last_day.date()})")

o = f.groupby("Origin", observed=True).last()[["origin_delay_rate_7d", "origin_flights_7d", "origin_delay_rate_1d", "origin_cancel_rate_7d"]]
oh = f.groupby(["Origin", "sched_dep_hour"], observed=True).last()[["origin_hour_delay_rate_28d", "origin_hour_flights_28d"]]
car = f.groupby("Reporting_Airline", observed=True).last()[["carrier_delay_rate_30d"]]
f["route"] = f.Origin.astype(str) + "-" + f.Dest.astype(str)
rt = f.groupby("route").last()[["route_delay_rate_30d", "route_flights_30d"]]
rt["distance"] = f.groupby("route").distance.median()
rt["crs_elapsed"] = f.groupby("route").crs_elapsed.median()
rt["flights"] = f.groupby("route").size()
net = float(f.iloc[-1]["network_delay_rate_1d"])

c = pd.read_parquet(CLEAN_PARQUET, columns=["Reporting_Airline", "Origin", "Dest"])
lookup = {
    "as_of": str(last_day.date()),
    "network_delay_rate_1d": net,
    "carrier_categories": list(c.Reporting_Airline.cat.categories),
    "origin_categories": list(c.Origin.cat.categories),
    "dest_categories": list(c.Dest.cat.categories),
    "origin": o.round(5).to_dict(orient="index"),
    "origin_hour": {f"{k[0]}|{int(k[1])}": v for k, v in oh.round(5).to_dict(orient="index").items()},
    "carrier": car.round(5).to_dict(orient="index"),
    "route": rt[rt.flights >= 20].round(5).to_dict(orient="index"),
}
(out_dir / "sim_lookup.json").write_text(json.dumps(lookup, default=float))
log(f"Saved dashboard/data/sim_lookup.json ({(out_dir / 'sim_lookup.json').stat().st_size / 1e6:.1f} MB): "
    f"{len(lookup['origin'])} airports, {len(lookup['route'])} routes, {len(lookup['carrier'])} carriers")
