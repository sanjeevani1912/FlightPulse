"""P2: exploratory data analysis with business insights.

Reads  data/processed/flights_2026_clean.parquet
Writes images/eda_*.png, reports/eda_*.csv and reports/eda_insights.md (every number is computed here).

Run:  .venv/Scripts/python.exe scripts/03_eda.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import CLEAN_PARQUET, IMAGES, REPORTS, SEED
from src.utils import log, need, timed

need(CLEAN_PARQUET, "Run scripts/02_quality_and_clean.py first.")
sns.set_theme(style="whitegrid", context="notebook")
HUBS = ["ORD", "EWR", "IAH", "DEN", "SFO", "IAD", "LAX"]
CAUSES = ["CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay", "LateAircraftDelay"]
DOW = {1: "Mon", 2: "Tue", 3: "Wed", 4: "Thu", 5: "Fri", 6: "Sat", 7: "Sun"}
insights = []      # (text, number string) built from computed values only


def savefig(name):
    plt.tight_layout()
    plt.savefig(IMAGES / f"eda_{name}.png", dpi=130)
    plt.close()


cols = ["FlightDate", "Month", "DayOfWeek", "Reporting_Airline", "Origin", "Dest", "sched_dep_hour", "Distance",
        "DistanceGroup", "CRSElapsedTime", "DepDelay", "ArrDelay", "DepDel15", "ArrDel15", "TaxiOut", "TaxiIn", "AirTime",
        "Cancelled", "Diverted", "CancellationCode", "status"] + CAUSES
df = pd.read_parquet(CLEAN_PARQUET, columns=cols)
comp = df[df.status == "Completed"]
ua_all, ua = df[df.Reporting_Airline == "UA"], comp[comp.Reporting_Airline == "UA"]
log(f"Loaded {len(df):,} flights ({len(comp):,} completed, {len(ua):,} completed UA)")

# ------------------------------------------------------------------ 1. overall ---------------------------------
with timed("1. overall rates"):
    def overall(a, c):
        late = c[c.ArrDel15 == 1]
        return dict(flights=len(a), dep_delay_rate=c.DepDel15.mean(), arr_delay_rate=c.ArrDel15.mean(),
                    avg_arr_delay_of_delayed=late.ArrDelay.mean(), median_arr_delay_of_delayed=late.ArrDelay.median(),
                    cancel_rate=a.Cancelled.mean(), divert_rate=a.Diverted.mean())
    ov = pd.DataFrame({"All carriers": overall(df, comp), "UA": overall(ua_all, ua)}).T
    ov.to_csv(REPORTS / "eda_overall.csv")
    log("\n" + ov.round(4).to_string())
    insights.append(f"Across all 13 carriers {ov.loc['All carriers', 'arr_delay_rate']:.1%} of completed flights arrived "
                    f"15+ minutes late and {ov.loc['All carriers', 'cancel_rate']:.1%} of scheduled flights were cancelled; "
                    f"UA: {ov.loc['UA', 'arr_delay_rate']:.1%} late, {ov.loc['UA', 'cancel_rate']:.1%} cancelled.")
    insights.append(f"A delayed flight arrives on average {ov.loc['All carriers', 'avg_arr_delay_of_delayed']:.0f} minutes late "
                    f"but the median is {ov.loc['All carriers', 'median_arr_delay_of_delayed']:.0f}: a few very long delays pull "
                    f"the mean up, so use medians for typical severity.")

# ------------------------------------------------------------------ 2. time patterns ---------------------------
with timed("2. time patterns"):
    hour = comp.groupby("sched_dep_hour").agg(flights=("DepDel15", "size"), dep_rate=("DepDel15", "mean"),
                                              arr_rate=("ArrDel15", "mean"))
    hour_ua = ua.groupby("sched_dep_hour").agg(flights=("DepDel15", "size"), dep_rate=("DepDel15", "mean"))
    hour.join(hour_ua, rsuffix="_ua").to_csv(REPORTS / "eda_by_hour.csv")
    late_c = comp[comp.ArrDel15 == 1]
    la = late_c.groupby("sched_dep_hour")[CAUSES].sum()
    la_share = la["LateAircraftDelay"] / la.sum(axis=1)
    peak = int(hour.dep_rate.idxmax()); early = hour.loc[5:9, "dep_rate"].mean()
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(hour.index, hour.dep_rate * 100, marker="o", label="All carriers")
    ax.plot(hour_ua.index, hour_ua.dep_rate * 100, marker="o", label="UA")
    ax2 = ax.twinx(); ax2.plot(la_share.index, la_share * 100, color="grey", ls="--", label="Late-aircraft share of delay minutes")
    ax.set_xlabel("Scheduled departure hour"); ax.set_ylabel("Departures delayed 15+ min (%)"); ax2.set_ylabel("Late-aircraft share (%)")
    ax.set_title(f"Delays build through the day: {hour.dep_rate.iloc[:].min():.0%} at the best hour, {hour.dep_rate.max():.0%} at {peak}:00")
    ax.legend(loc="upper left"); ax2.legend(loc="lower right"); ax2.grid(False)
    savefig("by_hour")
    insights.append(f"Departure delay rate rises from {early:.1%} for 05:00-09:59 departures to {hour.dep_rate.max():.1%} at "
                    f"{peak}:00 (all carriers), and late-aircraft delay is {la_share.loc[5:9].mean():.0%} of delay minutes in the "
                    f"morning versus {la_share.loc[17:21].mean():.0%} in the evening: delays propagate down the aircraft's day.")

    dow = comp.groupby("DayOfWeek").agg(dep_rate=("DepDel15", "mean"), arr_rate=("ArrDel15", "mean"), flights=("DepDel15", "size"))
    dow.index = [DOW[i] for i in dow.index]; dow.to_csv(REPORTS / "eda_by_dow.csv")
    mon = comp.groupby("Month").agg(dep_rate=("DepDel15", "mean"), arr_rate=("ArrDel15", "mean"), flights=("DepDel15", "size"))
    mon_ua = ua.groupby("Month").agg(dep_rate=("DepDel15", "mean"))
    mon.join(mon_ua, rsuffix="_ua").to_csv(REPORTS / "eda_by_month.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    sns.barplot(x=dow.index, y=dow.dep_rate * 100, ax=axes[0], color="#4C8DFF"); axes[0].set_ylabel("Departures delayed 15+ min (%)")
    axes[0].set_title(f"Worst weekday: {dow.dep_rate.idxmax()} ({dow.dep_rate.max():.1%}); best: {dow.dep_rate.idxmin()} ({dow.dep_rate.min():.1%})")
    axes[1].plot(mon.index, mon.dep_rate * 100, marker="o", label="All carriers"); axes[1].plot(mon_ua.index, mon_ua.dep_rate * 100, marker="o", label="UA")
    axes[1].set_xlabel("Month (2026)"); axes[1].set_title(f"Worst month: {int(mon.dep_rate.idxmax())} ({mon.dep_rate.max():.1%}); best: {int(mon.dep_rate.idxmin())} ({mon.dep_rate.min():.1%})")
    axes[1].legend(); savefig("by_dow_month")
    insights.append(f"Month {int(mon.dep_rate.idxmax())} had the highest departure delay rate ({mon.dep_rate.max():.1%}) and month "
                    f"{int(mon.dep_rate.idxmin())} the lowest ({mon.dep_rate.min():.1%}); {dow.dep_rate.idxmax()} is the worst weekday.")

# ------------------------------------------------------------------ 3. carriers (fair comparison) --------------
with timed("3. carrier comparison"):
    car = comp.groupby("Reporting_Airline", observed=True).agg(flights=("DepDel15", "size"), dep_rate=("DepDel15", "mean"),
                                                               arr_rate=("ArrDel15", "mean"))
    car["cancel_rate"] = df.groupby("Reporting_Airline", observed=True).Cancelled.mean()
    # Simpson's-paradox guard: compare each carrier with what the NETWORK achieves at the same airports and hours.
    net_rate = comp.groupby(["Origin", "sched_dep_hour"], observed=True).DepDel15.transform("mean")
    tmp = pd.DataFrame({"carrier": comp.Reporting_Airline, "actual": comp.DepDel15, "expected": net_rate})
    adj = tmp.groupby("carrier", observed=True).agg(actual=("actual", "mean"), expected=("expected", "mean"))
    car["expected_dep_rate_same_airports_hours"] = adj["expected"]
    car["observed_over_expected"] = adj["actual"] / adj["expected"]
    car = car.sort_values("dep_rate"); car.to_csv(REPORTS / "eda_by_carrier.csv")
    del tmp, net_rate
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    cols_ = ["#F2546B" if c == "UA" else "#8FA3BF" for c in car.index]
    axes[0].barh(car.index.astype(str), car.dep_rate * 100, color=cols_); axes[0].set_xlabel("Departures delayed 15+ min (%)")
    axes[0].set_title("Raw delay rate by carrier (UA highlighted)")
    s = car.sort_values("observed_over_expected")
    axes[1].barh(s.index.astype(str), s.observed_over_expected, color=["#F2546B" if c == "UA" else "#8FA3BF" for c in s.index])
    axes[1].axvline(1, color="k", lw=1); axes[1].set_xlabel("Observed / expected delay rate at the same airports and hours")
    axes[1].set_title("Fair comparison: below 1 = better than the network would do")
    savefig("carriers")
    u = car.loc["UA"]
    insights.append(f"UA's raw departure delay rate is {u.dep_rate:.1%} (rank {int(car.dep_rate.rank().loc['UA'])} of {len(car)} from best). "
                    f"Compared with what all carriers achieve at the same airports and hours it is {u.observed_over_expected:.2f}x the "
                    f"expected rate, so raw rankings partly reflect where and when each carrier flies.")

# ------------------------------------------------------------------ 4. UA hubs -------------------------------
with timed("4. UA hubs"):
    hub_rows = []
    for h in HUBS:
        c = ua[ua.Origin == h]; a = ua_all[ua_all.Origin == h]
        hub_rows.append(dict(hub=h, flights=len(a), dep_otp=1 - c.DepDel15.mean(), arr_otp=1 - c.ArrDel15.mean(),
                             cancel_rate=a.Cancelled.mean(), avg_taxi_out=c.TaxiOut.mean(), median_dep_delay=c.DepDelay.median()))
    hubs = pd.DataFrame(hub_rows).set_index("hub"); hubs.to_csv(REPORTS / "eda_ua_hubs.csv")
    log("\n" + hubs.round(4).to_string())
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, col, ttl in zip(axes, ["dep_otp", "cancel_rate", "avg_taxi_out"],
                            ["Departure on-time (<15 min) share", "Cancellation rate", "Average taxi-out (min)"]):
        v = hubs[col] * (100 if col != "avg_taxi_out" else 1)
        sns.barplot(x=hubs.index, y=v, ax=ax, color="#4C8DFF"); ax.set_title(ttl); ax.set_xlabel("")
    savefig("ua_hubs")
    insights.append(f"Among UA hubs, {hubs.dep_otp.idxmin()} has the lowest departure on-time share ({hubs.dep_otp.min():.1%}) and "
                    f"{hubs.dep_otp.idxmax()} the highest ({hubs.dep_otp.max():.1%}); {hubs.cancel_rate.idxmax()} has the highest "
                    f"cancellation rate ({hubs.cancel_rate.max():.2%}); average taxi-out is longest at {hubs.avg_taxi_out.idxmax()} "
                    f"({hubs.avg_taxi_out.max():.1f} min).")

# ------------------------------------------------------------------ 5. routes -------------------------------
with timed("5. routes"):
    rt = comp.assign(route=comp.Origin.astype(str) + "-" + comp.Dest.astype(str)).groupby("route").agg(
        flights=("DepDel15", "size"), dep_rate=("DepDel15", "mean"), arr_rate=("ArrDel15", "mean"), distance=("Distance", "mean"))
    rt = rt[rt.flights >= 1000].sort_values("arr_rate", ascending=False)     # minimum volume: tiny samples are noise
    rt.to_csv(REPORTS / "eda_routes_min1000.csv")
    top = pd.concat([rt.head(10), rt.tail(10)])
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(top.index.tolist(), (top.arr_rate * 100).to_numpy(), color=["#F2546B"] * 10 + ["#2DD4BF"] * 10); ax.invert_yaxis()
    ax.set_xlabel("Arrivals delayed 15+ min (%)"); ax.set_title(f"Worst and best routes (min. 1,000 flights; {len(rt)} routes qualify)")
    savefig("routes")
    insights.append(f"Of {len(rt)} routes with at least 1,000 flights, the worst is {rt.index[0]} ({rt.arr_rate.iloc[0]:.1%} late arrivals) "
                    f"and the best is {rt.index[-1]} ({rt.arr_rate.iloc[-1]:.1%}); small routes are excluded because 3 flights with 1 delay "
                    f"would look like 33%.")

# ------------------------------------------------------------------ 6. delay causes ---------------------------
with timed("6. delay causes"):
    tot = late_c[CAUSES].sum()
    share = (tot / tot.sum()).rename("share_of_delay_minutes")
    ua_late = ua[ua.ArrDel15 == 1]
    hub_cause = pd.DataFrame({h: (lambda x: x / x.sum())(ua_late[ua_late.Origin == h][CAUSES].sum()) for h in HUBS}).T
    pd.concat([share.to_frame().T.rename(index={"share_of_delay_minutes": "ALL"}), hub_cause]).to_csv(REPORTS / "eda_delay_causes.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    share.sort_values().plot.barh(ax=axes[0], color="#4C8DFF"); axes[0].set_title("Share of delay minutes by cause (all carriers)")
    hub_cause.mul(100).plot.bar(stacked=True, ax=axes[1], colormap="tab10"); axes[1].set_ylabel("% of delay minutes")
    axes[1].set_title("UA hubs: delay-cause mix (arrivals delayed 15+ min)"); axes[1].legend(fontsize=7)
    savefig("delay_causes")
    insights.append(f"Late-arriving aircraft cause {share['LateAircraftDelay']:.1%} of delay minutes, carrier issues "
                    f"{share['CarrierDelay']:.1%}, airport/air-traffic (NAS) {share['NASDelay']:.1%}, weather {share['WeatherDelay']:.1%}, "
                    f"security {share['SecurityDelay']:.2%}. Cause minutes exist only for flights that arrived 15+ minutes late.")

# ------------------------------------------------------------------ 7. distance, duration ---------------------
with timed("7. distance and scheduled duration"):
    dg = comp.groupby("DistanceGroup").agg(flights=("DepDel15", "size"), dep_rate=("DepDel15", "mean"), arr_rate=("ArrDel15", "mean"))
    dg.to_csv(REPORTS / "eda_by_distance_group.csv")
    fig, ax = plt.subplots(figsize=(9, 4)); ax.plot(dg.index, dg.dep_rate * 100, marker="o", label="Departure"); ax.plot(dg.index, dg.arr_rate * 100, marker="o", label="Arrival")
    ax.set_xlabel("Distance group (1 = shortest, 250-mile steps)"); ax.set_ylabel("Delayed 15+ min (%)"); ax.legend()
    ax.set_title("Delay rate by distance group"); savefig("distance")
    insights.append(f"Distance has no simple effect on departure delays: the rate is highest for distance group {int(dg.dep_rate.idxmax())} "
                    f"({dg.dep_rate.max():.1%}), lowest for group {int(dg.dep_rate.idxmin())} ({dg.dep_rate.min():.1%}), and almost "
                    f"identical for the shortest ({dg.dep_rate.iloc[0]:.1%}) and longest ({dg.dep_rate.iloc[-1]:.1%}) groups.")

# ------------------------------------------------------------------ 8. correlation ----------------------------
with timed("8. correlation heatmap"):
    samp = comp.sample(500_000, random_state=SEED)[["sched_dep_hour", "Distance", "CRSElapsedTime", "DepDelay", "ArrDelay",
                                                    "TaxiOut", "TaxiIn", "AirTime", "DayOfWeek", "Month"]].astype("float32")
    corr = samp.corr(); corr.to_csv(REPORTS / "eda_correlation.csv")
    plt.figure(figsize=(8, 6.5)); sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", center=0)
    plt.title("Correlation of numeric columns (correlation is not causation)"); savefig("correlation")
    insights.append(f"Arrival delay is almost the same thing as departure delay (correlation {corr.loc['DepDelay', 'ArrDelay']:.2f}), "
                    f"which is why Model B, that knows the departure delay, is so much stronger than Model A.")

# ------------------------------------------------------------------ 9. cancellations ----------------------------
with timed("9. cancellations"):
    canc = df[df.Cancelled == 1]
    by_code = canc.CancellationCode.value_counts().rename({"A": "A carrier", "B": "B weather", "C": "C NAS", "D": "D security"})
    cm = df.groupby("Month").Cancelled.mean(); cc = df.groupby("Reporting_Airline", observed=True).Cancelled.mean().sort_values(ascending=False)
    daily = df.groupby("FlightDate").Cancelled.agg(["mean", "sum"]).sort_values("mean", ascending=False)
    by_code.to_csv(REPORTS / "eda_cancel_by_code.csv"); cc.to_csv(REPORTS / "eda_cancel_by_carrier.csv"); daily.head(15).to_csv(REPORTS / "eda_worst_cancel_days.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].bar(cm.index, cm.values * 100, color="#4C8DFF"); axes[0].set_title("Cancellation rate by month (%)")
    cc.mul(100).plot.bar(ax=axes[1], color="#8FA3BF"); axes[1].set_title("By carrier (%)")
    by_code.plot.bar(ax=axes[2], color="#F5B84B"); axes[2].set_title("Cancellations by reason")
    savefig("cancellations")
    insights.append(f"{by_code.iloc[0] / by_code.sum():.0%} of {len(canc):,} cancellations were coded '{by_code.index[0]}'. The worst single day was "
                    f"{daily.index[0].date()} with {daily['mean'].iloc[0]:.1%} of flights cancelled ({int(daily['sum'].iloc[0]):,} flights); "
                    f"{cc.index[0]} has the highest cancellation rate ({cc.iloc[0]:.1%}).")

# ------------------------------------------------------------------ insights file ----------------------------
md = ["# EDA: top insights (every number computed by scripts/03_eda.py)", ""]
md += [f"{i + 1}. {t}" for i, t in enumerate(insights)]
md += ["", "Charts are in `images/eda_*.png`, tables in `reports/eda_*.csv`.",
       "Caveats: one year of data (Jan-Aug 2026), no weather data, correlation is not causation, and flights on the same day "
       "and airport are not independent observations."]
(REPORTS / "eda_insights.md").write_text("\n".join(md), encoding="utf-8")
log("\n".join(md))
