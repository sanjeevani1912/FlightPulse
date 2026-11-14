"""P8: explain the XGBoost model with SHAP (global and local) and save the figures.

Run:  .venv/Scripts/python.exe scripts/09_explain.py A      (or B)
Needs models/xgb_model_<task>_<profile>.json and models/test_predictions_<task>_<profile>.parquet from 07_train_models.py.
SHAP values describe the MODEL, not the real world: they show what the model uses, not what causes delays.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import xgboost as xgb

from src.config import FEATURES_PARQUET, IMAGES, MODELS, PROFILE, REPORTS, SEED
from src.modeling import MODEL_A_FEATURES, MODEL_B_FEATURES
from src.utils import log, need, timed

task = (sys.argv[1] if len(sys.argv) > 1 else "A").upper()
FEATS, USE, TARGET = (MODEL_A_FEATURES, "use_model_a", "y_dep15") if task == "A" else (MODEL_B_FEATURES, "use_model_b", "y_arr15")
model_path = MODELS / f"xgb_model_{task}_{PROFILE}.json"
pred_path = MODELS / f"test_predictions_{task}_{PROFILE}.parquet"
need(model_path, "Run scripts/07_train_models.py first.")
need(pred_path, "Run scripts/07_train_models.py first.")

feats = pd.read_parquet(FEATURES_PARQUET)
te = feats[(feats[USE] == 1) & (feats.split == "test")].reset_index(drop=True)
pr = pd.read_parquet(pred_path)
assert len(te) == len(pr), "test rows and saved predictions are not aligned"
model = xgb.XGBClassifier(); model.load_model(model_path)
rng = np.random.default_rng(SEED)
idx = rng.choice(len(te), 20_000, replace=False)
X = te.loc[idx, FEATS].to_numpy(np.float32)
log(f"Explaining Model {task} on a random sample of {len(idx):,} test flights")

with timed("SHAP values"):
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X)                       # contributions in log-odds units
base = float(np.ravel(explainer.expected_value)[0])

order = np.argsort(-np.abs(sv).mean(axis=0))
imp = pd.DataFrame({"feature": np.array(FEATS)[order], "mean_abs_shap": np.abs(sv).mean(axis=0)[order]})
imp.to_csv(REPORTS / f"shap_importance_model_{task}.csv", index=False)
log("Global importance (mean |SHAP|), top 12:\n" + imp.head(12).round(4).to_string(index=False))

plt.figure(); shap.summary_plot(sv, X, feature_names=FEATS, show=False, max_display=15)
plt.title(f"Model {task}: SHAP summary (each dot is a flight)"); plt.tight_layout(); plt.savefig(IMAGES / f"shap_summary_model_{task}.png", dpi=130); plt.close()
plt.figure(); shap.summary_plot(sv, X, feature_names=FEATS, plot_type="bar", show=False, max_display=15)
plt.tight_layout(); plt.savefig(IMAGES / f"shap_bar_model_{task}.png", dpi=130); plt.close()
for f in imp.feature.head(3):
    plt.figure(figsize=(6.5, 4.5)); shap.dependence_plot(FEATS.index(f), sv, X, feature_names=FEATS, show=False, interaction_index=None)
    plt.title(f"Model {task}: effect of {f}"); plt.tight_layout(); plt.savefig(IMAGES / f"shap_dependence_model_{task}_{f}.png", dpi=130); plt.close()

# Three individual flights: a correct high-risk call, a false alarm, a missed delay (thresholds are simple quantiles).
meta = te.loc[idx, ["FlightDate", "Reporting_Airline", "Origin", "Dest", "sched_dep_hour"]].reset_index(drop=True)
y = te.loc[idx, TARGET].to_numpy(); p = pr["p_xgb"].to_numpy()[idx]
picks = {"correct high-risk": np.where((p >= 0.5) & (y == 1))[0], "false alarm": np.where((p >= 0.5) & (y == 0))[0],
         "missed delay": np.where((p <= 0.3) & (y == 1))[0]}      # most extreme example of each kind is shown
lines = [f"# Model {task} explanations", "", "## Global importance (mean |SHAP|)", "```", imp.head(10).round(4).to_string(index=False), "```", ""]
for title, cand in picks.items():
    if len(cand) == 0:
        continue
    i = int(cand[np.argmax(p[cand])] if title != "missed delay" else cand[np.argmin(p[cand])])
    contrib = pd.Series(sv[i], index=FEATS).sort_values(key=np.abs, ascending=False).head(8)[::-1]
    plt.figure(figsize=(7, 4)); plt.barh(contrib.index, contrib.values, color=["#F2546B" if v > 0 else "#2DD4BF" for v in contrib.values])
    m = meta.iloc[i]
    plt.title(f"{title}: {m.Reporting_Airline} {m.Origin}-{m.Dest} {pd.Timestamp(m.FlightDate).date()} {int(m.sched_dep_hour)}:00\n"
              f"predicted risk {p[i]:.0%}, actual {'delayed' if y[i] == 1 else 'on time'}", fontsize=9)
    plt.xlabel("SHAP value (red pushes risk up, teal pushes it down)"); plt.tight_layout()
    plt.savefig(IMAGES / f"shap_local_model_{task}_{title.replace(' ', '_')}.png", dpi=130); plt.close()
    lines += [f"## {title}", f"{m.Reporting_Airline} {m.Origin}-{m.Dest} on {pd.Timestamp(m.FlightDate).date()}, scheduled hour {int(m.sched_dep_hour)}; "
              f"predicted risk {p[i]:.1%}; actual: {'delayed 15+ min' if y[i] == 1 else 'on time'}.",
              "Top contributions: " + "; ".join(f"{k} {v:+.2f}" for k, v in contrib[::-1].items()), ""]
(REPORTS / f"explanations_model_{task}.md").write_text("\n".join(lines), encoding="utf-8")
log("\n".join(lines))
