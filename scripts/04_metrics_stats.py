"""P3: operational-health metrics (aggregated tables for the dashboard) and statistics.

Reads  data/processed/flights_2026_clean.parquet
Writes data/aggregates/*.csv|parquet, reports/stats_results.md, images/stats_*.png

Run:  .venv/Scripts/python.exe scripts/04_metrics_stats.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportions_ztest

from src.config import AGG, CLEAN_PARQUET, IMAGES, REPORTS, SEED
from src.metrics import CAUSES, aggregate, prepare
from src.utils import log, need, timed

need(CLEAN_PARQUET, "Run scripts/02_quality_and_clean.py first.")
HUBS = ["ORD", "EWR", "IAH", "DEN", "SFO", "IAD", "LAX"]
rng = np.random.default_rng(SEED)

cols = ["FlightDate", "Month", "DayOfWeek", "Reporting_Airline", "Origin", "Dest", "sched_dep_hour", "Distance",
        "DepDelay", "ArrDelay", "ArrDelayMinutes", "DepDel15", "ArrDel15", "TaxiOut", "Cancelled", "Diverted", "status"] + CAUSES
df = pd.read_parquet(CLEAN_PARQUET, columns=cols)
log(f"Loaded {len(df):,} rows")

# =============================================================== A. metrics tables ==============================
with timed("metrics tables"):
    d = prepare(df)
    carrier_monthly = aggregate(d, ["Reporting_Airline", "Month"])
    carrier_monthly.to_csv(AGG / "carrier_monthly_metrics.csv", index=False)

    airport_daily = aggregate(d, ["Origin", "FlightDate"])
    airport_daily.to_parquet(AGG / "airport_daily_metrics.parquet", index=False)
    ua = d[d.Reporting_Airline == "UA"]
    aggregate(ua, ["Origin", "FlightDate"]).to_parquet(AGG / "ua_airport_daily_metrics.parquet", index=False)

    hour_block = pd.concat([aggregate(d, ["Reporting_Airline", "DayOfWeek", "sched_dep_hour"]).assign(airport="ALL"),
                            aggregate(ua[ua.Origin.isin(HUBS)], ["Origin", "DayOfWeek", "sched_dep_hour"])
                            .rename(columns={"Origin": "airport"}).assign(Reporting_Airline="UA")], ignore_index=True)
    hour_block.to_csv(AGG / "hour_block_metrics.csv", index=False)

    routes = aggregate(d.assign(route=d.Origin.astype(str) + "-" + d.Dest.astype(str)), ["route", "Reporting_Airline"])
    routes = routes[routes.flights >= 100]
    routes.to_csv(AGG / "route_metrics.csv", index=False)

    network = aggregate(d.assign(all="ALL"), "all")
    by_hub = aggregate(ua[ua.Origin.isin(HUBS)], "Origin")
    network.to_csv(REPORTS / "metrics_network.csv", index=False)
    by_hub.to_csv(REPORTS / "metrics_ua_hubs.csv", index=False)
    log("Network-wide metrics:\n" + network.round(4).T.to_string(header=False))
    log("UA hubs:\n" + by_hub.set_index("Origin")[["flights", "arr_otp", "dep_otp", "avg_delay_of_delayed", "delay_min_per_flight",
                                                    "cancel_rate", "taxi_out_excess", "late_aircraft_share"]].round(4).to_string())
    for f in ["carrier_monthly_metrics.csv", "hour_block_metrics.csv", "route_metrics.csv"]:
        log(f"   {f}: {len(pd.read_csv(AGG / f)):,} rows, {(AGG / f).stat().st_size / 1e3:.0f} KB")
    del d, ua

comp = df[df.status == "Completed"]
out = ["# Statistics results (computed by scripts/04_metrics_stats.py, seed 42)", ""]

# =============================================================== B. bootstrap CIs ================================
with timed("bootstrap confidence intervals"):
    out += ["## 1. UA arrival on-time performance at each hub (flights arriving at the hub)",
            "Naive CI resamples flights (assumes independence). Day-cluster CI resamples whole days, because flights on "
            "the same day share weather and congestion; it is the more honest interval.", "",
            "| Hub | Flights | Arrival OTP | Naive 95% CI | Day-cluster 95% CI |", "|---|---|---|---|---|"]
    rows = []
    for h in HUBS:
        x = comp[(comp.Reporting_Airline == "UA") & (comp.Dest == h)]
        ok = (x.ArrDel15 == 0).to_numpy()
        n, p = len(ok), ok.mean()
        naive = rng.binomial(n, p, 2000) / n                      # exact bootstrap distribution of a 0/1 mean
        per_day = x.assign(ok=ok).groupby("FlightDate").ok.agg(["sum", "size"])
        idx = rng.integers(0, len(per_day), (2000, len(per_day)))
        s, m = per_day["sum"].to_numpy()[idx].sum(axis=1), per_day["size"].to_numpy()[idx].sum(axis=1)
        clus = s / m
        lo1, hi1 = np.percentile(naive, [2.5, 97.5]); lo2, hi2 = np.percentile(clus, [2.5, 97.5])
        rows.append(dict(hub=h, n=n, otp=p, naive_lo=lo1, naive_hi=hi1, cl_lo=lo2, cl_hi=hi2))
        out.append(f"| {h} | {n:,} | {p:.1%} | {lo1:.1%} to {hi1:.1%} | {lo2:.1%} to {hi2:.1%} |")
    ci = pd.DataFrame(rows); ci.to_csv(REPORTS / "stats_ua_hub_arr_otp_ci.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 4.5)); y = np.arange(len(ci))
    ax.errorbar(ci.otp * 100, y + 0.15, xerr=[(ci.otp - ci.naive_lo) * 100, (ci.naive_hi - ci.otp) * 100], fmt="o", label="Naive (flights independent)")
    ax.errorbar(ci.otp * 100, y - 0.15, xerr=[(ci.otp - ci.cl_lo) * 100, (ci.cl_hi - ci.otp) * 100], fmt="s", label="Day-cluster bootstrap")
    ax.set_yticks(y); ax.set_yticklabels(ci.hub); ax.set_xlabel("Arrival on-time performance (%)"); ax.legend()
    ax.set_title("UA arrival OTP by hub with 95% confidence intervals"); plt.tight_layout(); plt.savefig(IMAGES / "stats_hub_ci.png", dpi=130); plt.close()
    wider = (ci.cl_hi - ci.cl_lo) / (ci.naive_hi - ci.naive_lo)
    out += ["", f"The day-cluster intervals are {wider.mean():.1f}x wider on average than the naive ones: "
                f"treating flights as independent makes us look more certain than we are.", ""]

# =============================================================== C. two-proportion test ==========================
with timed("two-proportion z-test"):
    o = comp[comp.Origin == "ORD"]
    a_, b_ = o[o.Reporting_Airline == "UA"].DepDel15, o[o.Reporting_Airline != "UA"].DepDel15
    k, n = np.array([a_.sum(), b_.sum()]), np.array([len(a_), len(b_)])
    z, p = proportions_ztest(k, n)
    p1, p2 = k / n; diff = p1 - p2
    se = np.sqrt(p1 * (1 - p1) / n[0] + p2 * (1 - p2) / n[1])
    h_eff = 2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p2))
    per_day = len(a_) / comp.FlightDate.nunique()
    out += ["## 2. Is UA's departure-delay rate at ORD different from other carriers at ORD?",
            f"- UA: {p1:.2%} of {n[0]:,} departures delayed 15+ min; other carriers: {p2:.2%} of {n[1]:,}.",
            f"- Difference {diff * 100:+.2f} percentage points, 95% CI {((diff - 1.96 * se) * 100):+.2f} to {((diff + 1.96 * se) * 100):+.2f} (naive).",
            f"- z = {z:.2f}, p = {p:.3g}. Cohen's h = {h_eff:.3f} (rule of thumb: 0.2 small, 0.5 medium, 0.8 large).",
            f"- Business meaning: about {abs(diff) * per_day:.1f} extra (or fewer) delayed UA departures per day at ORD relative to the other carriers' rate.",
            "- Caveat: the carriers fly different times and routes, so this is not a like-for-like causal comparison.", ""]

# =============================================================== D. day of week (Kruskal-Wallis) =================
with timed("Kruskal-Wallis by weekday"):
    samp = comp.sample(500_000, random_state=SEED)
    groups = [g.DepDelay.dropna().to_numpy() for _, g in samp.groupby("DayOfWeek")]
    H, pk = stats.kruskal(*groups)
    n_tot = sum(len(g) for g in groups)
    eps2 = H / (n_tot - 1)                                       # epsilon-squared effect size
    fmt_p = lambda v: "< 1e-300 (underflows to 0)" if v == 0 else f"{v:.3g}"
    out += ["## 3. Does weekday affect departure delay minutes?",
            "Delays are strongly right-skewed, so an ANOVA (which assumes roughly normal data) is a poor choice; "
            "Kruskal-Wallis compares whole distributions by ranks.",
            f"- Random sample of {n_tot:,} completed flights. H = {H:.1f}, p {('= ' + fmt_p(pk)) if pk else fmt_p(pk)}, epsilon-squared = {eps2:.4f} "
            f"(a tiny effect: weekday explains well under 1% of rank variation).", ""]
    names = {1: "Mon", 2: "Tue", 3: "Wed", 4: "Thu", 5: "Fri", 6: "Sat", 7: "Sun"}
    sub = {i + 1: g[:40_000] for i, g in enumerate(groups)}
    pairs, pv, eff = [], [], []
    for i in range(1, 8):
        for j in range(i + 1, 8):
            u, pp = stats.mannwhitneyu(sub[i], sub[j], alternative="two-sided")
            pairs.append(f"{names[i]}-{names[j]}"); pv.append(pp); eff.append(u / (len(sub[i]) * len(sub[j])))
    rej, p_adj, _, _ = multipletests(pv, method="holm")
    pw = pd.DataFrame(dict(pair=pairs, p_holm=p_adj, prob_superiority=eff, significant=rej))
    pw.to_csv(REPORTS / "stats_weekday_pairwise.csv", index=False)
    out += [f"- Pairwise Mann-Whitney tests ({len(pw)} pairs, 40,000 flights per day) with Holm correction for multiple "
            f"comparisons: {int(pw.significant.sum())} pairs significant. Probability of superiority ranges "
            f"{pw.prob_superiority.min():.3f} to {pw.prob_superiority.max():.3f} (0.5 means no difference).", ""]

# =============================================================== E. hour of day (chi-square) =====================
with timed("chi-square hour vs delay"):
    tab = pd.crosstab(comp.sched_dep_hour, comp.DepDel15)
    chi2, pc, dof, _ = stats.chi2_contingency(tab)
    v = np.sqrt(chi2 / (tab.values.sum() * (min(tab.shape) - 1)))
    rate = tab[1.0] / tab.sum(axis=1)
    out += ["## 4. Is delay rate related to the scheduled departure hour?",
            f"- Chi-square test of independence: chi2 = {chi2:,.0f}, dof = {dof}, p {('= ' + fmt_p(pc)) if pc else fmt_p(pc)}; Cramer's V = {v:.3f}.",
            f"- Delay rate runs from {rate.min():.1%} (hour {int(rate.idxmin())}) to {rate.max():.1%} (hour {int(rate.idxmax())}); see images/eda_by_hour.png.", ""]

# =============================================================== F. significance vs practical ====================
with timed("statistical vs practical significance"):
    dd = comp.groupby("DayOfWeek").DepDel15.agg(["sum", "size", "mean"])
    best = None
    for i in dd.index:
        for j in dd.index:
            if i < j:
                zz, pp = proportions_ztest(dd.loc[[i, j], "sum"].to_numpy(), dd.loc[[i, j], "size"].to_numpy())
                dif = abs(dd.loc[i, "mean"] - dd.loc[j, "mean"])
                if pp < 0.001 and (best is None or dif < best[2]):
                    best = (names[i], names[j], dif, pp, dd.loc[i, "size"] + dd.loc[j, "size"])
    if best:
        per_day_flights = comp.shape[0] / comp.FlightDate.nunique()
        out += ["## 5. Statistical significance is not practical significance",
                f"- {best[0]} vs {best[1]} departure delay rates differ by only {best[2] * 100:.2f} percentage points, yet p = {best[3]:.2g} "
                f"because the comparison uses {best[4]:,} flights.",
                f"- Business impact: if the worse of the two days ran at the better day's rate there would be about "
                f"{best[2] * per_day_flights:.0f} fewer delayed departures that day, out of roughly {per_day_flights:,.0f} completed flights a day "
                f"network-wide. Tiny effect, but the p-value says 'significant'.",
                "- With millions of rows almost any difference gives p near 0, so we judge differences by effect size, confidence interval and business impact.", ""]

# =============================================================== G. independence check ==========================
with timed("independence check"):
    x = comp[(comp.Reporting_Airline == "UA") & (comp.Origin == "ORD")]
    pdv = x.groupby("FlightDate").DepDel15.agg(["mean", "size"])
    p0 = x.DepDel15.mean()
    expected_var = (p0 * (1 - p0) / pdv["size"]).mean()          # variance of daily rates if flights were independent
    obs_var = pdv["mean"].var()
    deff = obs_var / expected_var
    m_bar = pdv["size"].mean()
    out += ["## 6. Assumption check: are flights independent?",
            f"- UA departures at ORD: the day-to-day variance of the daily delay rate is {obs_var:.5f}, but independent flights would give "
            f"about {expected_var:.5f}: a design effect of {deff:.1f}.",
            f"- With about {m_bar:.0f} flights per day this means the {len(x):,} flights behave like roughly {len(x) / deff:,.0f} independent ones "
            f"for estimating the average delay rate.",
            "- So naive p-values and confidence intervals are too optimistic; day-cluster bootstrap intervals (section 1) are more honest, "
            "and conclusions should lean on effect sizes.", ""]

(REPORTS / "stats_results.md").write_text("\n".join(out), encoding="utf-8")
log("\n".join(out))
