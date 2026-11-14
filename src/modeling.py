"""Shared modelling helpers: feature lists, metrics, threshold choice, bootstrap AUC, calibration."""
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, precision_recall_curve,
                             precision_score, recall_score, f1_score, roc_auc_score)

SCHEDULE_FEATURES = ["month", "day_of_week", "day_of_month", "sched_dep_hour", "sched_arr_hour", "is_weekend",
                     "holiday_period", "distance", "crs_elapsed", "carrier_code", "origin_code", "dest_code"]
HISTORY_FEATURES = ["origin_delay_rate_7d", "origin_flights_7d", "origin_delay_rate_1d", "origin_cancel_rate_7d",
                    "origin_hour_delay_rate_28d", "origin_hour_flights_28d", "carrier_delay_rate_30d",
                    "route_delay_rate_30d", "route_flights_30d", "network_delay_rate_1d"]
DEPARTURE_FEATURES = ["dep_delay", "taxi_out", "wheels_off_hour", "taxi_out_excess"]

MODEL_A_FEATURES = SCHEDULE_FEATURES + HISTORY_FEATURES
MODEL_B_FEATURES = MODEL_A_FEATURES + DEPARTURE_FEATURES

# Columns the models must NEVER see (leakage rules from the project brief). Checked by assert_no_leakage().
FORBIDDEN_A = {"DepTime", "DepDelay", "DepDelayMinutes", "TaxiOut", "WheelsOff", "WheelsOn", "TaxiIn", "ArrTime",
               "ArrDelay", "ArrDelayMinutes", "ArrDel15", "ActualElapsedTime", "AirTime", "dep_delay", "taxi_out",
               "wheels_off_hour", "taxi_out_excess", "y_dep15", "y_arr15",
               "CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay", "LateAircraftDelay"}
FORBIDDEN_B = {"ArrTime", "ArrDelay", "ArrDelayMinutes", "ArrDel15", "WheelsOn", "TaxiIn", "ActualElapsedTime", "AirTime",
               "y_dep15", "y_arr15", "CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay", "LateAircraftDelay"}


def assert_no_leakage(features, forbidden, name):
    bad = set(features) & forbidden
    assert not bad, f"{name} uses forbidden columns: {sorted(bad)}"


def metrics_at(y, p, threshold):
    """Precision, recall, F1, confusion counts at a given probability threshold."""
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(threshold=float(threshold), precision=float(precision_score(y, pred, zero_division=0)),
                recall=float(recall_score(y, pred)), f1=float(f1_score(y, pred)),
                tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn))


def pick_threshold_by_cost(y, p, cost_fn=3.0, cost_fp=1.0):
    """Business-cost threshold: a missed delay (false negative) costs `cost_fn`, a false alarm costs `cost_fp`.
    Chosen on VALIDATION data only. Returns the threshold that minimises total cost."""
    grid = np.linspace(0.02, 0.9, 89)
    costs = []
    for t in grid:
        pred = p >= t
        fn = np.sum((~pred) & (y == 1))
        fp = np.sum(pred & (y == 0))
        costs.append(cost_fn * fn + cost_fp * fp)
    return float(grid[int(np.argmin(costs))])


def evaluate(y, p, threshold):
    out = dict(roc_auc=float(roc_auc_score(y, p)), pr_auc=float(average_precision_score(y, p)),
               brier=float(brier_score_loss(y, p)), base_rate=float(np.mean(y)))
    out.update(metrics_at(y, p, threshold))
    return out


def bootstrap_auc_diff(y, p1, p2, n_boot=200, seed=42, max_n=300_000):
    """Bootstrap 95% CI for ROC-AUC of each model and for the difference (p2 - p1) on a subsample."""
    rng = np.random.default_rng(seed)
    n = len(y)
    if n > max_n:
        idx = rng.choice(n, max_n, replace=False)
        y, p1, p2 = y[idx], p1[idx], p2[idx]
        n = max_n
    a1, a2 = [], []
    for _ in range(n_boot):
        b = rng.integers(0, n, n)
        yb = y[b]
        if yb.min() == yb.max():
            continue
        a1.append(roc_auc_score(yb, p1[b])); a2.append(roc_auc_score(yb, p2[b]))
    a1, a2 = np.array(a1), np.array(a2)
    d = a2 - a1
    pct = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    return dict(auc_1_ci=pct(a1), auc_2_ci=pct(a2), diff_mean=float(d.mean()), diff_ci=pct(d), n=int(n))


def calibration_table(y, p, bins=10):
    """Mean predicted probability vs observed delay rate in equal-count bins (a calibration curve as a table)."""
    q = pd.qcut(p, bins, duplicates="drop")
    t = pd.DataFrame({"y": y, "p": p, "bin": q}).groupby("bin", observed=True).agg(
        mean_pred=("p", "mean"), observed=("y", "mean"), n=("y", "size")).reset_index(drop=True)
    return t


def segment_metrics(df, y_col, p_col, by, min_n=2000):
    """ROC-AUC and base rate by a segment column (hub, hour...), only for segments with enough flights."""
    rows = []
    for key, g in df.groupby(by, observed=True):
        if len(g) >= min_n and g[y_col].nunique() == 2:
            rows.append({by: key, "n": len(g), "base_rate": g[y_col].mean(), "roc_auc": roc_auc_score(g[y_col], g[p_col])})
    return pd.DataFrame(rows)


class Timer:
    def __init__(self):
        self.t = time.time()

    def lap(self):
        now = time.time()
        d, self.t = now - self.t, now
        return d


def save_json(obj, path):
    path.write_text(json.dumps(obj, indent=2, default=float))
