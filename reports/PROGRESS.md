# Project progress and how to resume

**Status (2026-11-14): everything is finished.** All phases P0 to P9 are done on the `fast` training profile (the final one). The `full` profile (more tuning, forest on all rows) and the ablation study also finished: they changed the best models by at most 0.0004 ROC-AUC (study guide section 21b; ablation in section 22). Nothing is running in the background any more.

| Phase | What | Where |
|---|---|---|
| P0 | Setup, folders, decision log | `decision_log.md`, `.gitignore` |
| P1 | Download and load 8 months, Parquet | `scripts/00_download_data.py`, `01_load_raw.py` |
| P1b | 37 quality checks and cleaning | `scripts/02_quality_and_clean.py`, `reports/data_quality_report.csv`, `cleaning_log.csv` |
| P2 | EDA | `scripts/03_eda.py`, `reports/eda_insights.md`, `images/eda_*.png` |
| P3 | Metrics and statistics | `src/metrics.py`, `scripts/04_metrics_stats.py`, `reports/stats_results.md` |
| P4 | Airport clustering | `scripts/05_clustering.py`, `reports/clustering_results.md` |
| P5 | Leakage-safe features, leakage test, time split | `src/features.py`, `scripts/06_features.py`, `reports/leakage_test.txt` |
| P6 / P7 | Models A and B | `scripts/07_train_models.py`, `reports/results_model_*_fast.csv` |
| P8 | SHAP and recommendations | `scripts/09_explain.py`, `reports/explanations_model_*.md` |
| P9 | Dashboard, Power BI guide, management summary | `dashboard/app.py`, `reports/PowerBI_build_guide.md`, `reports/management_summary.md` |

## If the PC was shut down in the middle of a run

Every script skips finished work, so just run the same command again from the project folder. Model fits cache their predictions in `models/preds_*.npz` and resume where they stopped.
Check `logs/` for the last lines of each script. Run order: `00, 01, 02, 03, 04, 05, 06, 07 A, 07 B, 09 A, 09 B, 10, 11` (see `README.md`).
The full profile: set the environment variable `FLIGHTPULSE_PROFILE=full` before `07_train_models.py` and `09_explain.py`.

## Files that exist for both profiles

Results tagged `_fast` or `_full` (`reports/results_model_*`, `model_*_summary.json`, `models/`) are kept separately. Untagged files (calibration, segments, feature and SHAP importance, `images/shap_*`) describe the fast-profile models, which are the final ones.

## Not done (candidates for next steps)

- A Power BI `.pbix` (guide only), Sep-Dec 2025 data (stretch scope), a same-day "Model A2".
- Verify in the BTS documentation that regional-partner flights are reported under the partner's carrier code.
- Review the study guide, decision log and results yourself before presenting: every number is traceable to `logs/` and `reports/`.
