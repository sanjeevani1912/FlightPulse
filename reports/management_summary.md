# FlightPulse: one-page management summary

**Problem.** An airline operations-control team needs to see where delays come from, which flights are at risk before they leave, and whether
the operation is healthy. This project uses US BTS on-time data for January to August 2026 (4,728,732 scheduled flights, 13 carriers) with
United (UA) as the focus carrier.

**What we found (all numbers computed from the data).**
1. 23.6% of completed flights arrive 15+ minutes late and 2.2% of scheduled flights are cancelled. UA: 21.7% late, 1.2% cancelled.
2. Delays build through the day: the departure delay rate peaks at 20:00 (37.5%) against 11.0% for early-morning departures.
3. Late-arriving aircraft are the largest cause of delay minutes (40.0%), then carrier issues (32.9%) and air traffic / airport (20.5%); weather is 6.4%.
4. Among UA hubs, ORD has the lowest departure on-time share (75.2%) and LAX the highest (84.3%).
5. A flight that departs 15+ minutes late arrives 15+ minutes late most of the time; the arrival delay is almost fully determined by the departure delay, so the at-departure model is far stronger than the pre-departure model.

**Prediction results (test months July-August, used once; the model never saw them).**
- **Model A, pre-departure (day before):** ROC-AUC 0.723, PR-AUC 0.492 (a random guess scores 0.280 PR-AUC; "airport-hour history only" rule scores ROC-AUC 0.700). At the chosen alert threshold it catches 81% of delayed departures with 38% of alerts correct. This is a useful ranking of risky flights, not a crystal ball.
- **Model B, at departure:** ROC-AUC 0.971, PR-AUC 0.955; recall 91%, precision 84%. The simple rule "late departure means late arrival" scores ROC-AUC 0.880.
- Most important inputs: Model A: origin_hour_delay_rate_28d, sched_dep_hour, origin_delay_rate_1d; Model B: dep_delay, taxi_out_excess, wheels_off_hour.

**Recommendations.**
1. Add schedule buffer and watch the 20:00 hour: that is where the delay rate peaks (37.5%).
2. Protect first-wave departures and break tight aircraft rotations early, because late aircraft cause 40% of delay minutes.
3. Use the pre-departure risk list the evening before to pre-position spare aircraft and crews at the highest-risk airports and hours; use the at-departure model to warn downstream stations as soon as a flight pushes back late.
4. Review ORD departure punctuality first among the UA hubs and check taxi-out there (30.5 minutes on average).

**Limits.** Only January to August 2026 (no autumn or winter), no weather or air-traffic-programme data, results describe prediction and not causes,
flights on the same day and airport are not independent, UA here means flights operated by UA itself (regional-partner flights appear under other codes, to be verified),
and the test months (summer) have a higher delay rate than the training months, so the model is tested on a harder period than it learned from.
Full detail: `decision_log.md`, `reports/`, `images/`.
