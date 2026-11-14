"""P6/P7 extra: how does the alert threshold change with the assumed cost of a missed delay?

Run:  .venv/Scripts/python.exe scripts/12_threshold_sensitivity.py A      (or B)
For each cost ratio (cost of a missed delay / cost of a false alarm) the threshold is chosen on June only, then scored on the
test months. Writes reports/threshold_sensitivity_model_<task>.csv. The ratios are assumptions, not facts about any airline.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json

import numpy as np
import pandas as pd

from src.config import FEATURES_PARQUET, MODELS, PROFILE, REPORTS
from src.modeling import metrics_at, pick_threshold_by_cost
from src.utils import log, need

task = (sys.argv[1] if len(sys.argv) > 1 else "A").upper()
USE, TARGET = ("use_model_a", "y_dep15") if task == "A" else ("use_model_b", "y_arr15")
summ = json.loads((REPORTS / f"model_{task}_{PROFILE}_summary.json").read_text())
z = np.load(MODELS / f"preds_{task}_{PROFILE}_{summ['best']['name']}.npz")
f = pd.read_parquet(FEATURES_PARQUET, columns=[USE, "split", TARGET])
f = f[f[USE] == 1]
yva, yte = f.loc[f.split == "val", TARGET].to_numpy(), f.loc[f.split == "test", TARGET].to_numpy()
assert len(yva) == len(z["val"]) and len(yte) == len(z["test"])

rows = []
for ratio in [1, 2, 3, 5, 10]:
    t = pick_threshold_by_cost(yva, z["val"], cost_fn=float(ratio), cost_fp=1.0)
    m = metrics_at(yte, z["test"], t)
    m.update(cost_ratio=ratio, alerts_per_1000_flights=1000 * (m["tp"] + m["fp"]) / len(yte))
    rows.append(m)
res = pd.DataFrame(rows)[["cost_ratio", "threshold", "precision", "recall", "f1", "alerts_per_1000_flights"]]
res.to_csv(REPORTS / f"threshold_sensitivity_model_{task}.csv", index=False)
log(f"Model {task} ({summ['best']['name']}): threshold chosen on June, scored on the test months\n" + res.round(3).to_string(index=False))
