"""P6 / P7: train and evaluate Model A (pre-departure) or Model B (at-departure).

Run:  .venv/Scripts/python.exe scripts/07_train_models.py A      (or B)
Profile: set FLIGHTPULSE_PROFILE=fast (default, fits in a few hours) or full (more tuning, more data).

Time-based split: train Jan-May, validate June, test Jul-Aug. The test months are used ONCE, at the end, to
report results. Hyper-parameters, the probability threshold and the calibration are all chosen on June only.
Every fitted model caches its predictions in models/, so an interrupted run resumes where it stopped.
"""
import gc
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import FEATURES_PARQUET, MODELS, N_JOBS, PROFILE, REPORTS, SEED
from src.modeling import (DEPARTURE_FEATURES, FORBIDDEN_A, FORBIDDEN_B, MODEL_A_FEATURES, MODEL_B_FEATURES,
                          assert_no_leakage, bootstrap_auc_diff, calibration_table, evaluate, pick_threshold_by_cost,
                          save_json, segment_metrics)
from src.utils import log, need, timed

task = (sys.argv[1] if len(sys.argv) > 1 else "A").upper()
assert task in ("A", "B"), "usage: 07_train_models.py A|B"
need(FEATURES_PARQUET, "Run scripts/06_features.py first.")

if task == "A":
    FEATS, FORBIDDEN, TARGET, USE = MODEL_A_FEATURES, FORBIDDEN_A, "y_dep15", "use_model_a"
else:
    FEATS, FORBIDDEN, TARGET, USE = MODEL_B_FEATURES, FORBIDDEN_B, "y_arr15", "use_model_b"
assert_no_leakage(FEATS, FORBIDDEN, f"Model {task}")        # leakage rules from the brief, enforced in code
log(f"Model {task}: target {TARGET}, {len(FEATS)} features, profile '{PROFILE}', {N_JOBS} threads")

CFG = {
    "fast": dict(lr_rows=800_000, rf_rows=800_000, rf_trees=100, rf_depth=14, rf_leaf=100, xgb_rounds=400,
                 xgb_grid=[(6, 0.1), (8, 0.1)], n_boot=150),
    "full": dict(lr_rows=None, rf_rows=None, rf_trees=250, rf_depth=18, rf_leaf=50, xgb_rounds=1000,
                 xgb_grid=[(5, 0.05), (6, 0.05), (7, 0.05), (8, 0.05), (10, 0.05), (8, 0.1)], n_boot=300),
}[PROFILE]

feats = pd.read_parquet(FEATURES_PARQUET)
pop = feats[feats[USE] == 1].reset_index(drop=True)
del feats
gc.collect()
tr, va, te = (pop[pop.split == s] for s in ["train", "val", "test"])
Xtr, ytr = tr[FEATS].to_numpy(np.float32), tr[TARGET].to_numpy(np.float32)
Xva, yva = va[FEATS].to_numpy(np.float32), va[TARGET].to_numpy(np.float32)
Xte, yte = te[FEATS].to_numpy(np.float32), te[TARGET].to_numpy(np.float32)
log(f"rows: train {len(ytr):,} | val {len(yva):,} | test {len(yte):,}; positive rate "
    f"{ytr.mean():.3f} / {yva.mean():.3f} / {yte.mean():.3f}")
rng = np.random.default_rng(SEED)


def subsample(n):
    """Random subsample WITHIN the training months (this is not a split, it only limits the training size)."""
    if n is None or n >= len(ytr):
        return Xtr, ytr
    idx = rng.choice(len(ytr), n, replace=False)
    return Xtr[idx], ytr[idx]


preds = {}      # name -> dict(val=..., test=..., seconds=...)


def cached(name, fit_predict):
    """Fit a model (or load its cached predictions if an earlier run already finished it)."""
    path = MODELS / f"preds_{task}_{PROFILE}_{name}.npz"
    if path.exists():
        z = np.load(path)
        preds[name] = dict(val=z["val"], test=z["test"], seconds=float(z["seconds"]))
        log(f"{name}: loaded cached predictions ({preds[name]['seconds']:.0f} s originally)")
        return
    with timed(f"fit {name}"):
        t0 = time.time()
        val, test = fit_predict()
        sec = time.time() - t0
    np.savez(path, val=val, test=test, seconds=sec)
    preds[name] = dict(val=val, test=test, seconds=sec)
    log(f"{name}: validation ROC-AUC {roc_auc_score(yva, val):.4f}, PR-AUC {average_precision_score(yva, val):.4f}")


# ---------------------------------------------------------------- baselines -------------------------------------
base_rate = float(ytr.mean())
preds["baseline_base_rate"] = dict(val=np.full(len(yva), base_rate), test=np.full(len(yte), base_rate), seconds=0.0)
if task == "A":
    # Simple rule: use the airport-hour delay rate of the previous 28 days as the risk score.
    col = FEATS.index("origin_hour_delay_rate_28d")
    preds["baseline_rule"] = dict(val=np.nan_to_num(Xva[:, col], nan=base_rate),
                                  test=np.nan_to_num(Xte[:, col], nan=base_rate), seconds=0.0)
else:
    # Simple rule: "arrives late if it departed 15+ minutes late".
    col = FEATS.index("dep_delay")
    preds["baseline_rule"] = dict(val=(np.nan_to_num(Xva[:, col]) >= 15).astype(float),
                                  test=(np.nan_to_num(Xte[:, col]) >= 15).astype(float), seconds=0.0)


# ---------------------------------------------------------------- logistic regression ---------------------------
def fit_lr(class_weight):
    X, y = subsample(CFG["lr_rows"])
    keep = [i for i, f in enumerate(FEATS) if f not in ("carrier_code", "origin_code", "dest_code")]   # codes are not numeric
    car = FEATS.index("carrier_code")
    n_car = int(max(Xtr[:, car].max(), Xva[:, car].max(), Xte[:, car].max())) + 1

    def design(M):
        onehot = np.zeros((len(M), n_car), dtype=np.float32)
        onehot[np.arange(len(M)), M[:, car].astype(int)] = 1
        return np.hstack([M[:, keep], onehot])

    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression(max_iter=300, class_weight=class_weight, random_state=SEED))
    model.fit(design(X), y)
    return model.predict_proba(design(Xva))[:, 1], model.predict_proba(design(Xte))[:, 1]


cached("logreg", lambda: fit_lr(None))
cached("logreg_balanced", lambda: fit_lr("balanced"))


# ---------------------------------------------------------------- random forest ---------------------------------
def fit_rf():
    X, y = subsample(CFG["rf_rows"])
    rf = RandomForestClassifier(n_estimators=CFG["rf_trees"], max_depth=CFG["rf_depth"], min_samples_leaf=CFG["rf_leaf"],
                                max_features="sqrt", n_jobs=N_JOBS, random_state=SEED)
    rf.fit(X, y)                                  # scikit-learn's forest handles NaN (missing history) natively
    return rf.predict_proba(Xva)[:, 1], rf.predict_proba(Xte)[:, 1]


cached("random_forest", fit_rf)

# ---------------------------------------------------------------- XGBoost (light tuning on June) -----------------
best = {"pr": -1}
fitted = {}


def make_xgb(depth, lr, spw):
    return xgb.XGBClassifier(n_estimators=CFG["xgb_rounds"], learning_rate=lr, max_depth=depth, subsample=0.8,
                             colsample_bytree=0.8, min_child_weight=20, reg_lambda=1.0, tree_method="hist",
                             n_jobs=N_JOBS, random_state=SEED, eval_metric="auc", early_stopping_rounds=30)


for depth, lr in CFG["xgb_grid"]:
    name = f"xgb_d{depth}_lr{lr}"

    def fit_one(depth=depth, lr=lr, name=name):
        m = make_xgb(depth, lr, 1.0)
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        fitted[name] = m
        log(f"   {name}: best iteration {m.best_iteration}")
        return m.predict_proba(Xva)[:, 1], m.predict_proba(Xte)[:, 1]

    cached(name, fit_one)
    pr = average_precision_score(yva, preds[name]["val"])
    if pr > best["pr"]:
        best = dict(pr=pr, name=name, depth=depth, lr=lr)
log(f"Best XGBoost configuration on June: {best['name']} (validation PR-AUC {best['pr']:.4f})")


def fit_xgb_weighted():
    spw = float((ytr == 0).sum() / (ytr == 1).sum())                 # class-imbalance handling
    m = make_xgb(best["depth"], best["lr"], spw)
    m.set_params(scale_pos_weight=spw)
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    return m.predict_proba(Xva)[:, 1], m.predict_proba(Xte)[:, 1]


cached("xgb_weighted", fit_xgb_weighted)

# Final XGBoost model object (needed for feature importance and SHAP later): refit if only predictions were cached.
final_path = MODELS / f"xgb_model_{task}_{PROFILE}.json"
if best["name"] in fitted:
    fitted[best["name"]].save_model(final_path)
elif not final_path.exists():
    with timed("refit best XGBoost to save the model file"):
        m = make_xgb(best["depth"], best["lr"], 1.0)
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        m.save_model(final_path)
        fitted[best["name"]] = m
model = xgb.XGBClassifier()
model.load_model(final_path)

# ---------------------------------------------------------------- calibration (isotonic, fitted on June only) ------
iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(preds[best["name"]]["val"], yva)
preds["xgb_best_calibrated"] = dict(val=iso.predict(preds[best["name"]]["val"]), test=iso.predict(preds[best["name"]]["test"]),
                                    seconds=preds[best["name"]]["seconds"])
preds["xgb_best"] = preds[best["name"]]

# ---------------------------------------------------------------- results table (test months used once) ----------
rows = []
thresholds = {}
for name in ["baseline_base_rate", "baseline_rule", "logreg", "logreg_balanced", "random_forest", "xgb_best",
             "xgb_weighted", "xgb_best_calibrated"]:
    p_val, p_te = preds[name]["val"], preds[name]["test"]
    if name == "baseline_rule" and task == "B":
        t = 0.5
    elif name == "baseline_base_rate":
        t = 1.1                                          # never warns
    else:
        t = pick_threshold_by_cost(yva, p_val, cost_fn=3.0, cost_fp=1.0)   # chosen on June, never on the test months
    thresholds[name] = t
    r = dict(model=name, fit_seconds=round(preds[name]["seconds"], 1),
             val_roc_auc=roc_auc_score(yva, p_val) if np.ptp(p_val) > 0 else 0.5,
             val_pr_auc=average_precision_score(yva, p_val))
    r.update({f"test_{k}": v for k, v in evaluate(yte, p_te, t).items()})
    rows.append(r)
res = pd.DataFrame(rows)
res.to_csv(REPORTS / f"results_model_{task}_{PROFILE}.csv", index=False)
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
log(f"RESULTS Model {task} ({PROFILE}) on the TEST months (threshold = cost-based, chosen on June; FN costs 3x FP):\n" +
    res[["model", "fit_seconds", "val_roc_auc", "test_roc_auc", "test_pr_auc", "test_brier", "test_threshold",
         "test_precision", "test_recall", "test_f1"]].round(4).to_string(index=False))

# ---------------------------------------------------------------- bootstrap, calibration, segments, importance ----
with timed("bootstrap AUC difference XGBoost vs random forest"):
    bd = bootstrap_auc_diff(yte, preds["random_forest"]["test"], preds["xgb_best"]["test"], n_boot=CFG["n_boot"], seed=SEED)
log(f"Bootstrap (n={bd['n']:,}): RF AUC 95% CI {np.round(bd['auc_1_ci'], 4)}, XGB AUC 95% CI {np.round(bd['auc_2_ci'], 4)}, "
    f"XGB minus RF: {bd['diff_mean']:.4f}, 95% CI {np.round(bd['diff_ci'], 4)}")
save_json(dict(best=best, thresholds=thresholds, bootstrap_xgb_vs_rf=bd, base_rate_train=base_rate,
               n_train=len(ytr), n_val=len(yva), n_test=len(yte), profile=PROFILE), REPORTS / f"model_{task}_{PROFILE}_summary.json")

cal_raw = calibration_table(yte, preds["xgb_best"]["test"])
cal_iso = calibration_table(yte, preds["xgb_best_calibrated"]["test"])
cal_raw.to_csv(REPORTS / f"calibration_model_{task}_raw.csv", index=False)
cal_iso.to_csv(REPORTS / f"calibration_model_{task}_isotonic.csv", index=False)
log("Calibration on test (deciles), raw XGBoost:\n" + cal_raw.round(3).to_string(index=False))

imp = pd.Series(model.get_booster().get_score(importance_type="gain")).rename("gain")
imp.index = [FEATS[int(i[1:])] if i.startswith("f") and i[1:].isdigit() else i for i in imp.index]
imp = imp.sort_values(ascending=False)
imp.to_csv(REPORTS / f"feature_importance_gain_model_{task}.csv")
log("XGBoost feature importance (gain), top 12:\n" + imp.head(12).round(1).to_string())

out = te[["FlightDate", "Reporting_Airline", "Origin", "Dest", "sched_dep_hour"]].copy()
out["y"] = yte
out["p_xgb"] = preds["xgb_best"]["test"]
out["p_xgb_cal"] = preds["xgb_best_calibrated"]["test"]
out["p_rf"] = preds["random_forest"]["test"]
out["p_logreg"] = preds["logreg"]["test"]
out.reset_index(drop=True).to_parquet(MODELS / f"test_predictions_{task}_{PROFILE}.parquet", index=False)

hubs = ["ORD", "EWR", "IAH", "DEN", "SFO", "IAD", "LAX"]
ua = out[out.Reporting_Airline == "UA"]
seg_hub = segment_metrics(ua[ua.Origin.isin(hubs)], "y", "p_xgb", "Origin", min_n=1000)
seg_hour = segment_metrics(out, "y", "p_xgb", "sched_dep_hour", min_n=2000)
seg_car = segment_metrics(out, "y", "p_xgb", "Reporting_Airline", min_n=2000)
seg_hub.to_csv(REPORTS / f"segments_model_{task}_ua_hubs.csv", index=False)
seg_hour.to_csv(REPORTS / f"segments_model_{task}_hour.csv", index=False)
seg_car.to_csv(REPORTS / f"segments_model_{task}_carrier.csv", index=False)
log("Test ROC-AUC by UA hub:\n" + seg_hub.round(4).to_string(index=False))
log(f"Model {task} finished.")
