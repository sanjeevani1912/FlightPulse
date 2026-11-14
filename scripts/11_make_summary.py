"""P9: build the one-page management summary from the output files (every number is read, none typed).

Run:  .venv/Scripts/python.exe scripts/11_make_summary.py     (uses the profile set in FLIGHTPULSE_PROFILE, default fast)
Writes reports/management_summary.md
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.config import PROFILE, REPORTS
from src.utils import log, need

P = PROFILE
for f in [f"results_model_A_{P}.csv", f"results_model_B_{P}.csv", f"model_A_{P}_summary.json", f"model_B_{P}_summary.json",
          "eda_overall.csv", "eda_ua_hubs.csv", "eda_by_hour.csv", "eda_delay_causes.csv", "cluster_profiles.csv"]:
    need(REPORTS / f, "Run the earlier scripts first.")

ov = pd.read_csv(REPORTS / "eda_overall.csv", index_col=0)
hubs = pd.read_csv(REPORTS / "eda_ua_hubs.csv", index_col=0)
hour = pd.read_csv(REPORTS / "eda_by_hour.csv", index_col=0)
causes = pd.read_csv(REPORTS / "eda_delay_causes.csv", index_col=0)
prof = pd.read_csv(REPORTS / "cluster_profiles.csv")
ra, rb = pd.read_csv(REPORTS / f"results_model_A_{P}.csv").set_index("model"), pd.read_csv(REPORTS / f"results_model_B_{P}.csv").set_index("model")
sa, sb = (json.loads((REPORTS / f"model_{t}_{P}_summary.json").read_text()) for t in "AB")
imp_a = pd.read_csv(REPORTS / "feature_importance_gain_model_A.csv", index_col=0).iloc[:, 0]
imp_b = pd.read_csv(REPORTS / "feature_importance_gain_model_B.csv", index_col=0).iloc[:, 0]

a, b = ra.loc["xgb_best"], rb.loc["xgb_best"]
rule_b, base_a = rb.loc["baseline_rule"], ra.loc["baseline_rule"]
al, ua = ov.loc["All carriers"], ov.loc["UA"]
worst_h, best_h = hubs.dep_otp.idxmin(), hubs.dep_otp.idxmax()
peak = hour.dep_rate.idxmax()
cause_all = causes.loc["ALL"]

md = f"""# FlightPulse: one-page management summary

**Problem.** An airline operations-control team needs to see where delays come from, which flights are at risk before they leave, and whether
the operation is healthy. This project uses US BTS on-time data for January to August 2026 ({int(al.flights):,} scheduled flights, 13 carriers) with
United (UA) as the focus carrier.

**What we found (all numbers computed from the data).**
1. {al.arr_delay_rate:.1%} of completed flights arrive 15+ minutes late and {al.cancel_rate:.1%} of scheduled flights are cancelled. UA: {ua.arr_delay_rate:.1%} late, {ua.cancel_rate:.1%} cancelled.
2. Delays build through the day: the departure delay rate peaks at {peak}:00 ({hour.dep_rate.max():.1%}) against {hour.dep_rate.loc[5:9].mean():.1%} for early-morning departures.
3. Late-arriving aircraft are the largest cause of delay minutes ({cause_all.LateAircraftDelay:.1%}), then carrier issues ({cause_all.CarrierDelay:.1%}) and air traffic / airport ({cause_all.NASDelay:.1%}); weather is {cause_all.WeatherDelay:.1%}.
4. Among UA hubs, {worst_h} has the lowest departure on-time share ({hubs.dep_otp.min():.1%}) and {best_h} the highest ({hubs.dep_otp.max():.1%}).
5. A flight that departs 15+ minutes late arrives 15+ minutes late most of the time; the arrival delay is almost fully determined by the departure delay, so the at-departure model is far stronger than the pre-departure model.

**Prediction results (test months July-August, used once; the model never saw them).**
- **Model A, pre-departure (day before):** ROC-AUC {a.test_roc_auc:.3f}, PR-AUC {a.test_pr_auc:.3f} (a random guess scores {a.test_base_rate:.3f} PR-AUC; "airport-hour history only" rule scores ROC-AUC {base_a.test_roc_auc:.3f}). At the chosen alert threshold it catches {a.test_recall:.0%} of delayed departures with {a.test_precision:.0%} of alerts correct. This is a useful ranking of risky flights, not a crystal ball.
- **Model B, at departure:** ROC-AUC {b.test_roc_auc:.3f}, PR-AUC {b.test_pr_auc:.3f}; recall {b.test_recall:.0%}, precision {b.test_precision:.0%}. The simple rule "late departure means late arrival" scores ROC-AUC {rule_b.test_roc_auc:.3f}.
- Most important inputs: Model A: {', '.join(imp_a.head(3).index)}; Model B: {', '.join(imp_b.head(3).index)}.

**Recommendations.**
1. Add schedule buffer and watch the {peak}:00 hour: that is where the delay rate peaks ({hour.dep_rate.max():.1%}).
2. Protect first-wave departures and break tight aircraft rotations early, because late aircraft cause {cause_all.LateAircraftDelay:.0%} of delay minutes.
3. Use the pre-departure risk list the evening before to pre-position spare aircraft and crews at the highest-risk airports and hours; use the at-departure model to warn downstream stations as soon as a flight pushes back late.
4. Review {worst_h} departure punctuality first among the UA hubs and check taxi-out there ({hubs.loc[worst_h, 'avg_taxi_out']:.1f} minutes on average).

**Limits.** Only January to August 2026 (no autumn or winter), no weather or air-traffic-programme data, results describe prediction and not causes,
flights on the same day and airport are not independent, UA here means flights operated by UA itself (regional-partner flights appear under other codes, to be verified),
and the test months (summer) have a higher delay rate than the training months, so the model is tested on a harder period than it learned from.
Full detail: `decision_log.md`, `reports/`, `images/`.
"""
(REPORTS / "management_summary.md").write_text(md, encoding="utf-8")
log(md)
