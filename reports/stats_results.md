# Statistics results (computed by scripts/04_metrics_stats.py, seed 42)

## 1. UA arrival on-time performance at each hub (flights arriving at the hub)
Naive CI resamples flights (assumes independence). Day-cluster CI resamples whole days, because flights on the same day share weather and congestion; it is the more honest interval.

| Hub | Flights | Arrival OTP | Naive 95% CI | Day-cluster 95% CI |
|---|---|---|---|---|
| ORD | 67,265 | 73.9% | 73.6% to 74.3% | 71.9% to 75.9% |
| EWR | 43,547 | 80.0% | 79.6% to 80.4% | 78.3% to 81.8% |
| IAH | 48,817 | 83.7% | 83.4% to 84.0% | 82.2% to 85.1% |
| DEN | 71,626 | 82.6% | 82.3% to 82.9% | 81.1% to 84.1% |
| SFO | 41,520 | 67.6% | 67.2% to 68.1% | 65.5% to 69.6% |
| IAD | 24,727 | 84.3% | 83.8% to 84.7% | 83.1% to 85.5% |
| LAX | 19,974 | 81.9% | 81.3% to 82.4% | 80.8% to 83.0% |

The day-cluster intervals are 4.2x wider on average than the naive ones: treating flights as independent makes us look more certain than we are.

## 2. Is UA's departure-delay rate at ORD different from other carriers at ORD?
- UA: 24.79% of 67,703 departures delayed 15+ min; other carriers: 28.46% of 170,370.
- Difference -3.67 percentage points, 95% CI -4.06 to -3.28 (naive).
- z = -18.12, p = 2.35e-73. Cohen's h = -0.083 (rule of thumb: 0.2 small, 0.5 medium, 0.8 large).
- Business meaning: about 10.2 extra (or fewer) delayed UA departures per day at ORD relative to the other carriers' rate.
- Caveat: the carriers fly different times and routes, so this is not a like-for-like causal comparison.

## 3. Does weekday affect departure delay minutes?
Delays are strongly right-skewed, so an ANOVA (which assumes roughly normal data) is a poor choice; Kruskal-Wallis compares whole distributions by ranks.
- Random sample of 500,000 completed flights. H = 2948.0, p < 1e-300 (underflows to 0), epsilon-squared = 0.0059 (a tiny effect: weekday explains well under 1% of rank variation).

- Pairwise Mann-Whitney tests (21 pairs, 40,000 flights per day) with Holm correction for multiple comparisons: 18 pairs significant. Probability of superiority ranges 0.437 to 0.549 (0.5 means no difference).

## 4. Is delay rate related to the scheduled departure hour?
- Chi-square test of independence: chi2 = 240,017, dof = 23, p < 1e-300 (underflows to 0); Cramer's V = 0.228.
- Delay rate runs from 7.7% (hour 5) to 37.5% (hour 20); see images/eda_by_hour.png.

## 5. Statistical significance is not practical significance
- Tue vs Wed departure delay rates differ by only 0.26 percentage points, yet p = 0.00028 because the comparison uses 1,235,527 flights.
- Business impact: if the worse of the two days ran at the better day's rate there would be about 50 fewer delayed departures that day, out of roughly 18,967 completed flights a day network-wide. Tiny effect, but the p-value says 'significant'.
- With millions of rows almost any difference gives p near 0, so we judge differences by effect size, confidence interval and business impact.

## 6. Assumption check: are flights independent?
- UA departures at ORD: the day-to-day variance of the daily delay rate is 0.02419, but independent flights would give about 0.00068: a design effect of 35.5.
- With about 279 flights per day this means the 67,703 flights behave like roughly 1,908 independent ones for estimating the average delay rate.
- So naive p-values and confidence intervals are too optimistic; day-cluster bootstrap intervals (section 1) are more honest, and conclusions should lean on effect sizes.
