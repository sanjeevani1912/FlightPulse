"""P6/P7 extra: which groups of features carry the signal? (ablation with one fixed XGBoost configuration)

Run:  .venv/Scripts/python.exe scripts/08_ablation.py
Writes reports/ablation_results.csv. Trained on Jan-May, early-stopped on June, scored on Jul-Aug (the test months are only scored,
never used to choose anything).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score

from src.config import FEATURES_PARQUET, N_JOBS, REPORTS, SEED
from src.modeling import DEPARTURE_FEATURES, HISTORY_FEATURES, SCHEDULE_FEATURES
from src.utils import log, need, timed

need(FEATURES_PARQUET, "Run scripts/06_features.py first.")
f = pd.read_parquet(FEATURES_PARQUET)
f = f[f.use_model_b == 1].reset_index(drop=True)
tr, va, te = (f[f.split == s] for s in ["train", "val", "test"])

CASES = [
    ("A", "schedule features only", SCHEDULE_FEATURES, "y_dep15"),
    ("A", "history features only", HISTORY_FEATURES, "y_dep15"),
    ("A", "schedule + history (Model A)", SCHEDULE_FEATURES + HISTORY_FEATURES, "y_dep15"),
    ("B", "departure delay only", ["dep_delay"], "y_arr15"),
    ("B", "departure features only (delay, taxi-out, wheels-off hour, taxi excess)", DEPARTURE_FEATURES, "y_arr15"),
    ("B", "schedule + history (no departure information)", SCHEDULE_FEATURES + HISTORY_FEATURES, "y_arr15"),
    ("B", "schedule + history + departure (Model B)", SCHEDULE_FEATURES + HISTORY_FEATURES + DEPARTURE_FEATURES, "y_arr15"),
]
rows = []
for model, name, feats, target in CASES:
    with timed(f"Model {model}: {name}"):
        m = xgb.XGBClassifier(n_estimators=400, learning_rate=0.1, max_depth=6, subsample=0.8, colsample_bytree=0.8, min_child_weight=20,
                              tree_method="hist", n_jobs=N_JOBS, random_state=SEED, eval_metric="auc", early_stopping_rounds=30)
        m.fit(tr[feats].to_numpy(np.float32), tr[target].to_numpy(), eval_set=[(va[feats].to_numpy(np.float32), va[target].to_numpy())], verbose=False)
        p = m.predict_proba(te[feats].to_numpy(np.float32))[:, 1]
        y = te[target].to_numpy()
    rows.append(dict(model=model, feature_set=name, n_features=len(feats), rounds=m.best_iteration,
                     test_roc_auc=roc_auc_score(y, p), test_pr_auc=average_precision_score(y, p), test_base_rate=y.mean()))
    log(f"   test ROC-AUC {rows[-1]['test_roc_auc']:.4f}, PR-AUC {rows[-1]['test_pr_auc']:.4f}")
res = pd.DataFrame(rows)
res.to_csv(REPORTS / "ablation_results.csv", index=False)
log("\n" + res.round(4).to_string(index=False))
