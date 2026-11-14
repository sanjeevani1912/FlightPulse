"""Leakage-safe feature engineering for Model A (pre-departure) and Model B (at-departure).

THE RULE: a history feature for a flight on day D may use ONLY flights from days strictly before D.
(Model A is the "day-before" model: nothing that happens on day D itself is allowed in.)
The function `build_history` is tested in scripts/06_features.py by a perturbation test: we scramble every
outcome from day D onwards and check that the features of all flights up to day D do not change.
"""
import numpy as np
import pandas as pd

# A simple US holiday list for Jan-Aug 2026 (plus Labor Day), used for a +-3-day "holiday period" flag.
HOLIDAYS_2026 = ["2026-01-01", "2026-01-19", "2026-02-16", "2026-04-05", "2026-05-25",
                 "2026-06-19", "2026-07-04", "2026-09-07"]


def holiday_flag(dates: pd.Series, window: int = 3) -> pd.Series:
    """1 if the date is within +-window days of a listed holiday."""
    flag = np.zeros(len(dates), dtype=bool)
    d = dates.values.astype("datetime64[D]")
    for h in pd.to_datetime(HOLIDAYS_2026):
        flag |= np.abs((d - np.datetime64(h.date(), "D")).astype("int64")) <= window
    return pd.Series(flag.astype("int8"), index=dates.index)


def past_window_rate(day, key, outcome, valid, window, prior_k=50):
    """For every row: smoothed rate of `outcome` among flights with the same key in the previous `window` days.

    day      int array, day index of each row (0 = first day in the data)
    key      int array, key code of each row (airport, carrier, route ...)
    outcome  float array, 0/1 outcome of each row (only rows where `valid` is True are counted)
    valid    bool array, rows whose outcome counts as history (for example completed flights)
    window   number of previous days used (the current day is never included)
    prior_k  smoothing strength: the rate is pulled toward the network-wide past rate when counts are small

    Returns (rate, count): the smoothed rate and the number of flights behind it (float32 arrays).
    """
    n_days = int(day.max()) + 1
    n_keys = int(key.max()) + 1
    flat = key.astype(np.int64) * n_days + day
    cnt = np.bincount(flat[valid], minlength=n_keys * n_days).reshape(n_keys, n_days).astype(np.float64)
    pos = np.bincount(flat[valid], weights=outcome[valid], minlength=n_keys * n_days).reshape(n_keys, n_days)

    zero = np.zeros((n_keys, 1))
    cs_n = np.hstack([zero, np.cumsum(cnt, axis=1)])           # cs[:, t] = total over days 0..t-1
    cs_p = np.hstack([zero, np.cumsum(pos, axis=1)])
    t = np.arange(n_days)
    start = np.maximum(t - window, 0)
    win_n = cs_n[:, t] - cs_n[:, start]                        # days [t-window, t-1]: strictly before day t
    win_p = cs_p[:, t] - cs_p[:, start]

    # Network-wide rate over ALL days before t (also strictly past): used as the smoothing prior.
    tot_n = cs_n.sum(axis=0)[t]
    tot_p = cs_p.sum(axis=0)[t]
    with np.errstate(invalid="ignore", divide="ignore"):
        prior = np.where(tot_n > 0, tot_p / tot_n, np.nan)

    rate_tab = (win_p + prior_k * prior[None, :]) / (win_n + prior_k)
    rate = rate_tab[key, day].astype(np.float32)
    count = win_n[key, day].astype(np.float32)
    return rate, count


def build_history(df: pd.DataFrame) -> pd.DataFrame:
    """Past-only history features. `df` needs: FlightDate, Reporting_Airline, Origin, Dest, sched_dep_hour,
    DepDel15, Cancelled, status. Returns a DataFrame with the same index and the new feature columns."""
    day = (df["FlightDate"] - df["FlightDate"].min()).dt.days.to_numpy().astype(np.int64)
    completed = (df["status"] == "Completed").to_numpy()
    dep_del = df["DepDel15"].fillna(0).to_numpy().astype(np.float64)
    cancelled = df["Cancelled"].to_numpy().astype(np.float64)
    everything = np.ones(len(df), dtype=bool)

    origin = df["Origin"].cat.codes.to_numpy().astype(np.int64)
    carrier = df["Reporting_Airline"].cat.codes.to_numpy().astype(np.int64)
    pair = origin * 1000 + df["Dest"].cat.codes.to_numpy().astype(np.int64)      # one number per origin-dest pair
    _, route = np.unique(pair, return_inverse=True)                              # dense route codes 0..n_routes-1
    route = route.astype(np.int64)
    origin_hour = origin * 24 + df["sched_dep_hour"].to_numpy().astype(np.int64)
    net = np.zeros(len(df), dtype=np.int64)

    out = {}
    out["origin_delay_rate_7d"], out["origin_flights_7d"] = past_window_rate(day, origin, dep_del, completed, 7)
    out["origin_delay_rate_1d"], _ = past_window_rate(day, origin, dep_del, completed, 1)
    out["origin_cancel_rate_7d"], _ = past_window_rate(day, origin, cancelled, everything, 7)
    out["origin_hour_delay_rate_28d"], out["origin_hour_flights_28d"] = past_window_rate(day, origin_hour, dep_del, completed, 28)
    out["carrier_delay_rate_30d"], _ = past_window_rate(day, carrier, dep_del, completed, 30)
    out["route_delay_rate_30d"], out["route_flights_30d"] = past_window_rate(day, route, dep_del, completed, 30)
    out["network_delay_rate_1d"], _ = past_window_rate(day, net, dep_del, completed, 1)
    return pd.DataFrame(out, index=df.index)


def schedule_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features known from the schedule alone (no outcomes involved)."""
    out = pd.DataFrame(index=df.index)
    out["month"] = df["Month"].astype("int8")
    out["day_of_week"] = df["DayOfWeek"].astype("int8")
    out["day_of_month"] = df["DayofMonth"].astype("int8")
    out["sched_dep_hour"] = df["sched_dep_hour"].astype("int8")
    out["sched_arr_hour"] = df["sched_arr_hour"].astype("int8")
    out["is_weekend"] = df["DayOfWeek"].isin([6, 7]).astype("int8")
    out["holiday_period"] = holiday_flag(df["FlightDate"])
    out["distance"] = df["Distance"].astype("float32")
    out["crs_elapsed"] = df["CRSElapsedTime"].astype("float32")
    out["carrier_code"] = df["Reporting_Airline"].cat.codes.astype("int16")
    out["origin_code"] = df["Origin"].cat.codes.astype("int16")
    out["dest_code"] = df["Dest"].cat.codes.astype("int16")
    return out


def departure_features(df: pd.DataFrame) -> pd.DataFrame:
    """Information known at the moment of departure (Model B only). Nothing about the arrival."""
    out = pd.DataFrame(index=df.index)
    out["dep_delay"] = df["DepDelay"].astype("float32")
    out["taxi_out"] = df["TaxiOut"].astype("float32")
    out["wheels_off_hour"] = ((df["WheelsOff"] // 100) % 24).astype("float32")      # hour of take-off
    return out


def taxi_out_excess(df: pd.DataFrame) -> pd.Series:
    """TaxiOut minus the typical taxi-out at the same airport and scheduled hour over the PREVIOUS 28 days."""
    day = (df["FlightDate"] - df["FlightDate"].min()).dt.days.to_numpy().astype(np.int64)
    origin_hour = df["Origin"].cat.codes.to_numpy().astype(np.int64) * 24 + df["sched_dep_hour"].to_numpy().astype(np.int64)
    taxi = df["TaxiOut"].to_numpy().astype(np.float64)
    valid = ((df["status"] == "Completed") & df["TaxiOut"].notna()).to_numpy()
    typical, _ = past_window_rate(day, origin_hour, np.nan_to_num(taxi), valid, 28, prior_k=20)
    return pd.Series((taxi - typical).astype(np.float32), index=df.index)
