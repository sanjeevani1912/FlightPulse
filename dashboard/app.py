"""FlightPulse: an "Ops Control Room" dashboard for the BTS 2026 on-time data.

Run:  .venv/Scripts/streamlit.exe run dashboard/app.py
Every number on screen is read from the files produced by the analysis scripts (data/aggregates, reports, models).
Limits are shown in the product: Jan-Aug 2026 only, no weather data, predictions are not causation.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.features import holiday_flag
from src.modeling import MODEL_A_FEATURES

AGG, REPORTS, MODELS, IMAGES = ROOT / "data" / "aggregates", ROOT / "reports", ROOT / "models", ROOT / "images"
HUBS = ["ORD", "EWR", "IAH", "DEN", "SFO", "IAD", "LAX"]
GOOD, WATCH, BAD, ACCENT, MUTED = "#2DD4BF", "#F5B84B", "#F2546B", "#4C8DFF", "#8FA3BF"
CAUSE_NAMES = {"CarrierDelay_min": "Carrier", "WeatherDelay_min": "Weather", "NASDelay_min": "Air traffic / airport (NAS)",
               "SecurityDelay_min": "Security", "LateAircraftDelay_min": "Late aircraft"}
PROFILE = "fast"

st.set_page_config(page_title="FlightPulse: Ops Control Room", layout="wide", page_icon="✈")
st.markdown("""
<style>
.block-container {padding-top: 1.2rem;}
.card {background:#121C30; border:1px solid #22314D; border-radius:12px; padding:14px 16px;}
.kpi {font-size:30px; font-weight:700; line-height:1.1;}
.label {font-size:12px; color:#8FA3BF;}
.pill {display:inline-block; padding:2px 10px; border-radius:999px; font-size:12px; font-weight:600; color:#0B1220;}
</style>""", unsafe_allow_html=True)


@st.cache_data
def load_csv(path):
    return pd.read_csv(path)


@st.cache_data
def load_parquet(path):
    return pd.read_parquet(path)


def need_files(*paths):
    missing = [str(p.relative_to(ROOT)) for p in paths if not p.exists()]
    if missing:
        st.error("Missing files: " + ", ".join(missing) + ". Run the analysis scripts in scripts/ first.")
        st.stop()


def theme(fig, height=360):
    fig.update_layout(template="plotly_dark", paper_bgcolor="#0B1220", plot_bgcolor="#121C30", height=height,
                      margin=dict(l=10, r=10, t=50, b=10), font=dict(family="Inter, sans-serif", size=13))
    return fig


def kpi(col, title, value, delta=None, good_when_up=True, fmt="{:.1%}"):
    d = ""
    if delta is not None and not np.isnan(delta):
        better = (delta > 0) == good_when_up
        d = f"<span style='color:{GOOD if better else BAD}; font-size:13px'>{'▲' if delta > 0 else '▼'} {abs(delta) * 100:.1f} pts vs network</span>"
    col.markdown(f"<div class='card'><div class='label'>{title}</div><div class='kpi'>{fmt.format(value)}</div>{d}</div>", unsafe_allow_html=True)


need_files(AGG / "carrier_monthly_metrics.csv", AGG / "ua_airport_daily_metrics.parquet", AGG / "airport_daily_metrics.parquet",
           AGG / "hour_block_metrics.csv", AGG / "route_metrics.csv")
cm = load_csv(AGG / "carrier_monthly_metrics.csv")
ua_daily = load_parquet(AGG / "ua_airport_daily_metrics.parquet")
all_daily = load_parquet(AGG / "airport_daily_metrics.parquet")
hb = load_csv(AGG / "hour_block_metrics.csv")
routes = load_csv(AGG / "route_metrics.csv")

st.title("✈ FlightPulse: Ops Control Room")
st.caption("US BTS on-time performance, January to August 2026. Focus carrier: United (UA). "
           "Limits: one year of data, no weather data, model output is prediction, not causation.")

with st.sidebar:
    st.header("Filters")
    carriers = sorted(cm.Reporting_Airline.unique())
    carrier = st.selectbox("Carrier", carriers, index=carriers.index("UA"))
    m_lo, m_hi = st.slider("Months (2026)", 1, 8, (1, 8))
    st.markdown("---")
    st.caption("Definitions: OTP = share of completed flights less than 15 min late. Taxi-out excess = taxi-out minus the typical "
               "taxi-out at that airport and hour. Late-aircraft share = late-aircraft delay minutes / all cause minutes. "
               "Cause minutes exist only for flights that arrived 15+ min late.")

sel = cm[(cm.Month >= m_lo) & (cm.Month <= m_hi)]


def roll(df):
    s = df[["flights", "completed", "cancelled", "arr_otp", "dep_otp", "avg_delay_of_delayed", "delay_min_per_flight", "taxi_out_excess"]].copy()
    w = s.completed
    return dict(flights=s.flights.sum(), arr_otp=(s.arr_otp * w).sum() / w.sum(), dep_otp=(s.dep_otp * w).sum() / w.sum(),
                cancel=s.cancelled.sum() / s.flights.sum(), delayed=(s.avg_delay_of_delayed * w).sum() / w.sum(),
                pain=(s.delay_min_per_flight * w).sum() / w.sum())


tabs = st.tabs(["Network overview", "UA hub health", "Causes and propagation", "Routes", "Airport profiles", "Model and risk"])

# ------------------------------------------------------------------ 1. network overview ----------------------
with tabs[0]:
    me, net = roll(sel[sel.Reporting_Airline == carrier]), roll(sel)
    c = st.columns(5)
    kpi(c[0], "Arrival OTP", me["arr_otp"], me["arr_otp"] - net["arr_otp"])
    kpi(c[1], "Departure OTP", me["dep_otp"], me["dep_otp"] - net["dep_otp"])
    kpi(c[2], "Cancellation rate", me["cancel"], me["cancel"] - net["cancel"], good_when_up=False, fmt="{:.2%}")
    c[3].markdown(f"<div class='card'><div class='label'>Avg delay of late flights</div><div class='kpi'>{me['delayed']:.0f} min</div>"
                  f"<span class='label'>network {net['delayed']:.0f} min</span></div>", unsafe_allow_html=True)
    c[4].markdown(f"<div class='card'><div class='label'>Flights</div><div class='kpi'>{me['flights']:,.0f}</div>"
                  f"<span class='label'>network {net['flights']:,.0f}</span></div>", unsafe_allow_html=True)
    month_me = cm[cm.Reporting_Airline == carrier].set_index("Month").arr_otp
    month_net = cm.assign(w=cm.completed * cm.arr_otp).groupby("Month").apply(lambda g: g.w.sum() / g.completed.sum(), include_groups=False)
    fig = go.Figure()
    fig.add_scatter(x=month_me.index, y=month_me * 100, name=carrier, mode="lines+markers", line=dict(color=ACCENT, width=3))
    fig.add_scatter(x=month_net.index, y=month_net * 100, name="All carriers", mode="lines+markers", line=dict(color=MUTED, dash="dot"))
    worst = month_me.idxmin()
    fig.update_layout(title=f"{carrier} arrival OTP by month: lowest in month {worst} ({month_me.min():.1%})", yaxis_title="Arrival OTP (%)", xaxis_title="Month")
    left, right = st.columns(2)
    left.plotly_chart(theme(fig), width="stretch")
    comp = sel.groupby("Reporting_Airline").apply(lambda g: pd.Series(roll(g)), include_groups=False).sort_values("arr_otp")
    fig2 = go.Figure(go.Bar(y=comp.index, x=comp.arr_otp * 100, orientation="h", marker_color=[ACCENT if i == carrier else MUTED for i in comp.index]))
    fig2.update_layout(title=f"Carrier ranking by arrival OTP (months {m_lo}-{m_hi})", xaxis_title="Arrival OTP (%)")
    right.plotly_chart(theme(fig2), width="stretch")
    st.info(f"Insight: {carrier} arrival OTP is {me['arr_otp']:.1%} against {net['arr_otp']:.1%} for the network "
            f"({(me['arr_otp'] - net['arr_otp']) * 100:+.1f} points). Raw rankings partly reflect where and when a carrier flies, "
            f"see the fair comparison in reports/eda_by_carrier.csv.")

# ------------------------------------------------------------------ 2. hub health ----------------------------
with tabs[1]:
    ua_daily["Month"] = pd.to_datetime(ua_daily.FlightDate).dt.month
    all_daily["Month"] = pd.to_datetime(all_daily.FlightDate).dt.month
    u = ua_daily[(ua_daily.Month >= m_lo) & (ua_daily.Month <= m_hi)]
    net_air = all_daily[(all_daily.Month >= m_lo) & (all_daily.Month <= m_hi)].groupby("Origin").apply(
        lambda g: (g.dep_otp * g.completed).sum() / g.completed.sum(), include_groups=False)
    flights_per_air = all_daily.groupby("Origin").flights.sum()
    ref = net_air[flights_per_air.reindex(net_air.index) >= 5000]
    p25, p50 = ref.quantile(0.25), ref.quantile(0.5)
    st.caption(f"Status thresholds come from the distribution of {len(ref)} airports with 5,000+ flights: Healthy = departure OTP at or above the "
               f"median ({p50:.1%}), Critical = at or below the 25th percentile ({p25:.1%}), otherwise Watch.")
    grid = st.columns(4)
    for i, h in enumerate(HUBS):
        x = u[u.Origin == h]
        if x.empty:
            continue
        dep, arr = (x.dep_otp * x.completed).sum() / x.completed.sum(), (x.arr_otp * x.completed).sum() / x.completed.sum()
        canc, taxi = x.cancelled.sum() / x.flights.sum(), (x.taxi_out_excess * x.completed).sum() / x.completed.sum()
        level, color = ("Healthy", GOOD) if dep >= p50 else (("Critical", BAD) if dep <= p25 else ("Watch", WATCH))
        spark = x.sort_values("FlightDate").dep_otp.rolling(7, min_periods=1).mean()
        f = go.Figure(go.Scatter(y=spark, mode="lines", line=dict(color=color, width=2))).update_layout(
            height=60, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="#121C30", plot_bgcolor="#121C30",
            xaxis=dict(visible=False), yaxis=dict(visible=False))
        with grid[i % 4]:
            st.markdown(f"<div class='card'><b style='font-size:20px'>{h}</b> <span class='pill' style='background:{color}'>{level}</span><br>"
                        f"<span class='label'>Departure OTP</span> <b>{dep:.1%}</b> &nbsp; <span class='label'>Arrival OTP</span> <b>{arr:.1%}</b><br>"
                        f"<span class='label'>Cancel rate</span> <b>{canc:.2%}</b> &nbsp; <span class='label'>Taxi-out excess</span> <b>{taxi:+.1f} min</b></div>",
                        unsafe_allow_html=True)
            st.plotly_chart(f, width="stretch", config={"displayModeBar": False})
    hub = st.selectbox("Drill down into a hub", HUBS)
    x = hb[(hb.Reporting_Airline == "UA") & (hb.airport == hub)].groupby("sched_dep_hour").apply(
        lambda g: pd.Series({"dep_otp": (g.dep_otp * g.completed).sum() / g.completed.sum(), "flights": g.flights.sum()}), include_groups=False)
    d1, d2 = st.columns(2)
    fig = go.Figure(go.Bar(x=x.index, y=x.dep_otp * 100, marker_color=ACCENT)).update_layout(
        title=f"{hub}: UA departure OTP by scheduled hour (all months)", xaxis_title="Hour", yaxis_title="Departure OTP (%)")
    d1.plotly_chart(theme(fig), width="stretch")
    cause = ua_daily[ua_daily.Origin == hub][list(CAUSE_NAMES)].sum().rename(CAUSE_NAMES)
    fig = px.pie(values=cause.values, names=cause.index, hole=0.55, title=f"{hub}: delay minutes by cause (UA)",
                 color_discrete_sequence=px.colors.sequential.Blues_r)
    d2.plotly_chart(theme(fig), width="stretch")

# ------------------------------------------------------------------ 3. causes and propagation ----------------
with tabs[2]:
    allc = hb[hb.airport == "ALL"]
    sub = allc[allc.Reporting_Airline == carrier]
    byh = sub.groupby("sched_dep_hour").apply(lambda g: pd.Series({
        "dep_otp": (g.dep_otp * g.completed).sum() / g.completed.sum(),
        "late_share": g.LateAircraftDelay_min.sum() / sum(g[c].sum() for c in CAUSE_NAMES)}), include_groups=False)
    fig = go.Figure()
    fig.add_bar(x=byh.index, y=(1 - byh.dep_otp) * 100, name="Departures delayed 15+ min (%)", marker_color=ACCENT)
    fig.add_scatter(x=byh.index, y=byh.late_share * 100, name="Late-aircraft share of delay minutes (%)", yaxis="y2", line=dict(color=BAD, width=3))
    peak = (1 - byh.dep_otp).idxmax()
    fig.update_layout(title=f"The delay wave for {carrier}: delays peak at {peak}:00 and late aircraft take a growing share",
                      yaxis=dict(title="Delayed (%)"), yaxis2=dict(title="Late-aircraft share (%)", overlaying="y", side="right"), xaxis_title="Scheduled departure hour")
    st.plotly_chart(theme(fig, 420), width="stretch")
    tot = cm[(cm.Reporting_Airline == carrier) & (cm.Month >= m_lo) & (cm.Month <= m_hi)][list(CAUSE_NAMES)].sum().rename(CAUSE_NAMES)
    fig = px.bar(x=tot.values, y=tot.index, orientation="h", title=f"{carrier}: delay minutes by cause (flights that arrived 15+ min late)")
    fig.update_traces(marker_color=ACCENT)
    cA, cB = st.columns(2)
    cA.plotly_chart(theme(fig), width="stretch")
    airports = sorted(all_daily.Origin.unique())
    ap = cB.selectbox("Calendar heatmap airport", airports, index=airports.index("ORD"))
    d = all_daily[all_daily.Origin == ap].copy(); d["date"] = pd.to_datetime(d.FlightDate)
    d["week"] = d.date.dt.isocalendar().week.astype(int); d["dow"] = d.date.dt.day_of_week
    piv = d.pivot_table(index="dow", columns="week", values="arr_otp")
    fig = go.Figure(go.Heatmap(z=piv.values * 100, x=piv.columns, y=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], colorscale="RdYlGn", colorbar_title="OTP %"))
    fig.update_layout(title=f"{ap}: daily arrival OTP (all carriers), weeks of 2026", xaxis_title="ISO week")
    cB.plotly_chart(theme(fig, 320), width="stretch")

# ------------------------------------------------------------------ 4. routes --------------------------------
with tabs[3]:
    min_n = st.slider("Minimum flights per route (small routes are noise: 3 flights with 1 delay would look like 33%)", 100, 3000, 1000, 100)
    mode = st.radio("Show", ["Worst routes", "Best routes"], horizontal=True)
    r = routes.groupby("route").apply(lambda g: pd.Series({"flights": g.flights.sum(), "arr_otp": (g.arr_otp * g.completed).sum() / g.completed.sum()}), include_groups=False)
    r = r[r.flights >= min_n].sort_values("arr_otp", ascending=(mode == "Worst routes")).head(15)
    fig = go.Figure(go.Bar(y=r.index, x=r.arr_otp * 100, orientation="h", marker_color=BAD if mode == "Worst routes" else GOOD))
    fig.update_layout(title=f"{mode.lower()} by arrival OTP (routes with at least {min_n:,} flights)", xaxis_title="Arrival OTP (%)", yaxis=dict(autorange="reversed"))
    st.plotly_chart(theme(fig, 480), width="stretch")
    st.dataframe(r.assign(arr_otp=(r.arr_otp * 100).round(1)).rename(columns={"arr_otp": "Arrival OTP %"}), width="stretch")

# ------------------------------------------------------------------ 5. airport profiles -----------------------
with tabs[4]:
    need_files(REPORTS / "airport_clusters.csv", REPORTS / "cluster_profiles.csv")
    ac, prof = load_csv(REPORTS / "airport_clusters.csv"), load_csv(REPORTS / "cluster_profiles.csv")
    fig = px.scatter(ac, x="pca_x", y="pca_y", color="cluster_name", hover_name="Origin", size="flights", size_max=22,
                     hover_data=["dep_delay_rate", "avg_taxi_out", "cancel_rate"], title="Airport operational profiles (KMeans, PCA view)")
    for h in HUBS:
        row = ac[ac.Origin == h]
        if len(row):
            fig.add_annotation(x=row.pca_x.iloc[0], y=row.pca_y.iloc[0], text=h, showarrow=False, font=dict(color="white", size=11), yshift=14)
    st.plotly_chart(theme(fig, 520), width="stretch")
    st.dataframe(prof[["cluster_id", "cluster_name", "airports", "ua_hubs", "dep_delay_rate", "avg_taxi_out", "cancel_rate", "actions"]].round(3), width="stretch")
    st.caption("Clusters are a thinking tool, not truth; see reports/clustering_results.md for how k was chosen.")
    a1, a2 = st.columns(2)
    p1 = a1.selectbox("Airport 1", ac.Origin, index=int(ac.index[ac.Origin == "ORD"][0]) if (ac.Origin == "ORD").any() else 0)
    p2 = a2.selectbox("Airport 2", ac.Origin, index=int(ac.index[ac.Origin == "DEN"][0]) if (ac.Origin == "DEN").any() else 1)
    feat = ["log_volume", "avg_dep_delay", "dep_delay_rate", "avg_taxi_out", "cancel_rate", "late_aircraft_share", "weather_share"]
    z = (ac[feat] - ac[feat].mean()) / ac[feat].std()
    fig = go.Figure()
    for p in (p1, p2):
        fig.add_bar(x=feat, y=z[ac.Origin == p].iloc[0].values, name=p)
    fig.update_layout(barmode="group", title="Standardised comparison (0 = average airport)")
    st.plotly_chart(theme(fig, 340), width="stretch")

# ------------------------------------------------------------------ 6. model and risk -------------------------
with tabs[5]:
    res_a, res_b = REPORTS / f"results_model_A_{PROFILE}.csv", REPORTS / f"results_model_B_{PROFILE}.csv"
    if not res_a.exists():
        st.warning("Model results are not available yet. Run scripts/07_train_models.py A and B.")
    else:
        st.subheader("Test-set performance (July-August 2026, used once)")
        cols = ["model", "test_roc_auc", "test_pr_auc", "test_precision", "test_recall", "test_f1", "test_threshold"]
        ca, cb = st.columns(2)
        ca.markdown("**Model A: pre-departure (day-before) risk**"); ca.dataframe(pd.read_csv(res_a)[cols].round(3), width="stretch")
        if res_b.exists():
            cb.markdown("**Model B: at-departure (will it arrive late?)**"); cb.dataframe(pd.read_csv(res_b)[cols].round(3), width="stretch")
        for name in ["shap_bar_model_A.png", "shap_summary_model_A.png"]:
            if (IMAGES / name).exists():
                st.image(str(IMAGES / name), caption=name.replace("_", " ").replace(".png", ""))
    model_path, lookup_path = MODELS / f"xgb_model_A_{PROFILE}.json", ROOT / "dashboard" / "data" / "sim_lookup.json"
    st.subheader("Flight risk simulator (Model A)")
    if model_path.exists() and lookup_path.exists():
        import xgboost as xgb

        @st.cache_resource
        def load_model():
            m = xgb.XGBClassifier(); m.load_model(model_path); return m

        lk = json.loads(lookup_path.read_text())
        model = load_model()
        s1, s2, s3, s4, s5 = st.columns(5)
        car = s1.selectbox("Carrier ", lk["carrier_categories"], index=lk["carrier_categories"].index("UA"), key="sc")
        org = s2.selectbox("Origin ", lk["origin_categories"], index=lk["origin_categories"].index("ORD"), key="so")
        dst = s3.selectbox("Destination ", lk["dest_categories"], index=lk["dest_categories"].index("LAX"), key="sd")
        day = s4.date_input("Date", pd.Timestamp("2026-09-15"))
        hour = s5.slider("Scheduled departure hour", 0, 23, 17)
        route = lk["route"].get(f"{org}-{dst}")

        def build(h):
            ts = pd.Timestamp(day)
            o, oh = lk["origin"].get(org), lk["origin_hour"].get(f"{org}|{h}")
            if route is None or o is None or oh is None or car not in lk["carrier"]:
                return None
            arr_h = int((h * 60 + route["crs_elapsed"]) // 60 % 24)
            row = dict(month=ts.month, day_of_week=ts.day_of_week + 1, day_of_month=ts.day, sched_dep_hour=h, sched_arr_hour=arr_h,
                       is_weekend=int(ts.day_of_week >= 5), holiday_period=int(holiday_flag(pd.Series([ts])).iloc[0]), distance=route["distance"],
                       crs_elapsed=route["crs_elapsed"], carrier_code=lk["carrier_categories"].index(car), origin_code=lk["origin_categories"].index(org),
                       dest_code=lk["dest_categories"].index(dst), origin_delay_rate_7d=o["origin_delay_rate_7d"], origin_flights_7d=o["origin_flights_7d"],
                       origin_delay_rate_1d=o["origin_delay_rate_1d"], origin_cancel_rate_7d=o["origin_cancel_rate_7d"],
                       origin_hour_delay_rate_28d=oh["origin_hour_delay_rate_28d"], origin_hour_flights_28d=oh["origin_hour_flights_28d"],
                       carrier_delay_rate_30d=lk["carrier"][car]["carrier_delay_rate_30d"], route_delay_rate_30d=route["route_delay_rate_30d"],
                       route_flights_30d=route["route_flights_30d"], network_delay_rate_1d=lk["network_delay_rate_1d"])
            return pd.DataFrame([row])[MODEL_A_FEATURES].astype("float32")

        X = build(hour)
        if X is None:
            st.warning("That carrier/route/hour combination has too little history in the data to build the features.")
        else:
            p = float(model.predict_proba(X.to_numpy())[0, 1])
            level, color = ("Low", GOOD) if p < 0.2 else (("Medium", WATCH) if p < 0.4 else ("High", BAD))
            g1, g2 = st.columns([1, 2])
            g = go.Figure(go.Indicator(mode="gauge+number", value=p * 100, number=dict(suffix="%"), title=dict(text=f"Risk of a 15+ min departure delay: {level}"),
                                       gauge=dict(axis=dict(range=[0, 100]), bar=dict(color=color))))
            g1.plotly_chart(theme(g, 300), width="stretch")
            contrib = model.get_booster().predict(xgb.DMatrix(X.to_numpy(), feature_names=None), pred_contribs=True)[0][:-1]
            top = pd.Series(contrib, index=MODEL_A_FEATURES).sort_values(key=np.abs, ascending=False).head(6)[::-1]
            fig = go.Figure(go.Bar(x=top.values, y=top.index, orientation="h", marker_color=[BAD if v > 0 else GOOD for v in top.values]))
            fig.update_layout(title="Why: top factors (red raises the risk, teal lowers it; log-odds)")
            g2.plotly_chart(theme(fig, 300), width="stretch")
            hrs = [(h, float(model.predict_proba(build(h).to_numpy())[0, 1])) for h in range(5, 24) if build(h) is not None]
            fig = go.Figure(go.Scatter(x=[a for a, _ in hrs], y=[b * 100 for _, b in hrs], mode="lines+markers", line=dict(color=ACCENT)))
            fig.update_layout(title="What if I move the departure? Predicted risk by scheduled hour (same route and date)", xaxis_title="Hour", yaxis_title="Risk (%)")
            st.plotly_chart(theme(fig, 300), width="stretch")
            st.caption(f"History features are the values as of {lk['as_of']} (the last day in the data), so the date mainly changes the calendar features. "
                       "Prediction, not certainty: the model has no weather or air-traffic information and was trained on one year of data.")
    else:
        st.info("The simulator needs models/xgb_model_A_fast.json and dashboard/data/sim_lookup.json (run scripts 07 and 10).")
