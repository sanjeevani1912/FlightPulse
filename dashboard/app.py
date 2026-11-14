"""FlightPulse: an operations-control dashboard for the BTS 2026 on-time data (light, professional theme).

Run:  .venv/Scripts/streamlit.exe run dashboard/app.py     (run it from the project folder so .streamlit/config.toml is used)
Every number on screen is read from the files produced by the analysis scripts (data/aggregates, reports, models).
Limits are shown in the product: Jan-Aug 2026 only, no weather data, predictions are not causation.

The previous dark version is kept in git: `git checkout before-ui-redesign -- dashboard .streamlit` restores it.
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
from PIL import Image, ImageDraw

from src.features import holiday_flag
from src.modeling import MODEL_A_FEATURES

AGG, REPORTS, MODELS, IMAGES = ROOT / "data" / "aggregates", ROOT / "reports", ROOT / "models", ROOT / "images"
HUBS = ["ORD", "EWR", "IAH", "DEN", "SFO", "IAD", "LAX"]
PROFILE = "fast"

# ---- design tokens: one restrained blue palette, neutral greys, three status colours ----
NAVY, BLUE, SKY, SLATE = "#0A2540", "#0B5CAD", "#5AA9E6", "#8A96A8"
INK, MUTED, LINE, GRID = "#1A2B3F", "#5B6B7F", "#E3E8EF", "#EDF1F6"
GOOD, GOOD_BG = "#1B7F5C", "#E3F4EC"
WATCH, WATCH_BG = "#8A5A00", "#FFF1CF"
BAD, BAD_BG = "#B93A32", "#FBE5E3"
CLUSTER_COLORS = ["#0B5CAD", "#5AA9E6", "#1B7F5C", "#D99A00", "#7A5FD0", "#B93A32"]
CAUSE_NAMES = {"CarrierDelay_min": "Carrier", "WeatherDelay_min": "Weather", "NASDelay_min": "Air traffic / airport (NAS)",
               "SecurityDelay_min": "Security", "LateAircraftDelay_min": "Late aircraft"}
MODEL_LABELS = {"baseline_base_rate": "Base rate", "baseline_rule": "Simple rule", "logreg": "Logistic regression",
                "logreg_balanced": "Logistic (class-balanced)", "random_forest": "Random forest", "xgb_best": "XGBoost",
                "xgb_weighted": "XGBoost (class-weighted)", "xgb_best_calibrated": "XGBoost (calibrated)"}


def make_icon():
    """A small blue tile with a white arrow-head: the browser-tab icon (no emoji)."""
    im = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((2, 2, 62, 62), radius=14, fill=(11, 92, 173, 255))
    d.polygon([(14, 34), (50, 14), (36, 50), (31, 37)], fill=(255, 255, 255, 255))
    return im


st.set_page_config(page_title="FlightPulse | Operations control dashboard", layout="wide", page_icon=make_icon())

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, .stApp, .stMarkdown, p, label, h1, h2, h3, h4, input, textarea, [data-baseweb="tab"], [data-testid="stMarkdownContainer"]
    {{ font-family: 'Inter', 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif; }}
/* keep Streamlit's own icon font, otherwise icons show up as raw text such as "keyboard_double_arrow_right" */
[data-testid="stIconMaterial"], .material-icons, .material-symbols-rounded, [class*="material-symbols"], [data-testid="stExpanderToggleIcon"]
    {{ font-family: 'Material Symbols Rounded', 'Material Icons' !important; }}
.stApp {{ background: #F4F6FA; color: {INK}; }}
.block-container {{ padding-top: 1.2rem; padding-bottom: 3rem; max-width: 1320px; }}
#MainMenu, footer {{ visibility: hidden; }}
header[data-testid="stHeader"] {{ background: transparent; }}
section[data-testid="stSidebar"] {{ background: #FFFFFF; border-right: 1px solid {LINE}; }}
section[data-testid="stSidebar"] .block-container {{ padding-top: 1.4rem; }}
.side-brand {{ font-size: 19px; font-weight: 700; color: {NAVY}; letter-spacing: -0.01em; }}
.side-brand span {{ color: {BLUE}; }}
.side-sub {{ font-size: 12px; color: {MUTED}; margin: 2px 0 14px; }}
.side-label {{ font-size: 11px; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; color: {MUTED}; margin: 12px 0 6px; }}

.hero {{ background: linear-gradient(120deg, {NAVY} 0%, #0B3F7A 55%, {BLUE} 100%); color: #fff; border-radius: 14px;
         padding: 22px 28px 18px; margin-bottom: 16px; }}
.hero h1 {{ font-size: 27px; font-weight: 700; margin: 0; letter-spacing: -0.015em; color: #fff; padding: 0; }}
.hero p {{ margin: 6px 0 0; font-size: 14px; color: rgba(255,255,255,.82); }}
.chip {{ display: inline-block; background: rgba(255,255,255,.12); border: 1px solid rgba(255,255,255,.24); border-radius: 999px;
         padding: 3px 12px; margin: 12px 8px 0 0; font-size: 12px; color: #fff; }}

.stTabs [data-baseweb="tab-list"] {{ gap: 4px; border-bottom: 1px solid {LINE}; }}
.stTabs [data-baseweb="tab"] {{ padding: 10px 16px; font-weight: 600; font-size: 14px; color: {MUTED}; }}
.stTabs [aria-selected="true"] {{ color: {BLUE}; }}
.stTabs [data-baseweb="tab-highlight"] {{ background-color: {BLUE}; height: 3px; }}

div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > div[data-testid="stVerticalBlock"]) {{ border-radius: 12px; }}
[data-testid="stVerticalBlockBorderWrapper"] {{ background: #FFFFFF; border-color: {LINE} !important; border-radius: 12px; box-shadow: 0 1px 2px rgba(16,24,40,.04); }}

.kpi-card {{ background: #fff; border: 1px solid {LINE}; border-radius: 12px; padding: 16px 18px; box-shadow: 0 1px 2px rgba(16,24,40,.04); height: 100%; }}
.kpi-label {{ font-size: 11.5px; font-weight: 600; letter-spacing: .06em; text-transform: uppercase; color: {MUTED}; }}
.kpi-value {{ font-size: 30px; font-weight: 700; color: {NAVY}; line-height: 1.15; margin-top: 6px; letter-spacing: -0.01em; }}
.kpi-sub {{ font-size: 12.5px; margin-top: 5px; color: {MUTED}; min-height: 18px; }}
.pos {{ color: {GOOD}; font-weight: 600; }} .neg {{ color: {BAD}; font-weight: 600; }} .neu {{ color: {MUTED}; font-weight: 600; }}

.section-title {{ font-size: 18px; font-weight: 650; color: {NAVY}; margin: 22px 0 2px; letter-spacing: -0.005em; }}
.section-sub {{ font-size: 13.5px; color: {MUTED}; margin: 0 0 12px; }}
.insight {{ background: #EEF5FD; border-left: 4px solid {BLUE}; border-radius: 8px; padding: 12px 16px; color: {INK}; font-size: 14px; margin-top: 12px; }}
.note {{ font-size: 12.5px; color: {MUTED}; margin: 4px 0 10px; }}
.pill {{ display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; }}
.hub-head {{ display: flex; align-items: center; justify-content: space-between; margin-bottom: 8px; }}
.hub-name {{ font-size: 20px; font-weight: 700; color: {NAVY}; letter-spacing: -0.01em; }}
.hub-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px 14px; }}
.hub-grid div {{ font-size: 11.5px; color: {MUTED}; line-height: 1.25; }}
.hub-grid b {{ display: block; font-size: 16px; color: {INK}; font-weight: 650; }}
.footer {{ font-size: 12px; color: {MUTED}; border-top: 1px solid {LINE}; margin-top: 28px; padding-top: 12px; }}
[data-testid="stMetricValue"] {{ color: {NAVY}; }}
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
        st.error("Missing files: " + ", ".join(missing) + ". Run the analysis scripts in scripts/ first (see reports/HOW_TO_RUN.md).")
        st.stop()


def theme(fig, height=360, legend=True, bottom=None):
    """One chart style everywhere: white panel, light grid, left-aligned title, restrained colours.
    The legend sits at the bottom edge of the figure (never on top of the title) and the bottom margin reserves room for it."""
    b = bottom if bottom is not None else (88 if legend else 16)
    fig.update_layout(template="plotly_white", height=height, paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
                      margin=dict(l=14, r=14, t=58, b=b), colorway=[BLUE, SKY, SLATE, "#1B7F5C", "#D99A00"],
                      font=dict(family="Inter, Segoe UI, Arial, sans-serif", size=12.5, color=INK),
                      title=dict(x=0.0, xanchor="left", y=0.97, yanchor="top", font=dict(size=15, color=NAVY)),
                      legend=dict(orientation="h", xref="container", x=0, xanchor="left", yref="container", y=0, yanchor="bottom",
                                  font=dict(size=11.5), title_text="") if legend else dict(),
                      showlegend=legend, hoverlabel=dict(bgcolor=NAVY, font_color="#FFFFFF", bordercolor=NAVY))
    fig.update_xaxes(showline=True, linecolor="#D5DCE6", gridcolor=GRID, zeroline=False, title_font=dict(size=12, color=MUTED))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, title_font=dict(size=12, color=MUTED))
    return fig


def show(fig, height=360, legend=True, bottom=None):
    st.plotly_chart(theme(fig, height, legend, bottom), width="stretch", config={"displayModeBar": False})


def section(title, sub=""):
    st.markdown(f"<div class='section-title'>{title}</div>" + (f"<div class='section-sub'>{sub}</div>" if sub else ""), unsafe_allow_html=True)


def pill(level):
    fg, bg = {"Healthy": (GOOD, GOOD_BG), "Watch": (WATCH, WATCH_BG), "Critical": (BAD, BAD_BG)}[level]
    return f"<span class='pill' style='color:{fg};background:{bg}'>{level}</span>"


def delta_html(delta_pts, good_when_up=True, suffix="vs network"):
    if delta_pts is None or np.isnan(delta_pts):
        return ""
    cls = "neu" if abs(delta_pts) < 0.05 else ("pos" if (delta_pts > 0) == good_when_up else "neg")
    return f"<span class='{cls}'>{delta_pts:+.1f} pts</span> {suffix}"


def kpi(col, label, value, sub=""):
    col.markdown(f"<div class='kpi-card'><div class='kpi-label'>{label}</div><div class='kpi-value'>{value}</div><div class='kpi-sub'>{sub}</div></div>",
                 unsafe_allow_html=True)


need_files(AGG / "carrier_monthly_metrics.csv", AGG / "ua_airport_daily_metrics.parquet", AGG / "airport_daily_metrics.parquet",
           AGG / "hour_block_metrics.csv", AGG / "route_metrics.csv")
cm = load_csv(AGG / "carrier_monthly_metrics.csv")
ua_daily = load_parquet(AGG / "ua_airport_daily_metrics.parquet")
all_daily = load_parquet(AGG / "airport_daily_metrics.parquet")
hb = load_csv(AGG / "hour_block_metrics.csv")
routes = load_csv(AGG / "route_metrics.csv")

# ------------------------------------------------------------------ sidebar ----------------------------------
with st.sidebar:
    st.markdown("<div class='side-brand'>Flight<span>Pulse</span></div><div class='side-sub'>Operations control analytics</div>", unsafe_allow_html=True)
    st.markdown("<div class='side-label'>Airline</div>", unsafe_allow_html=True)
    carriers = sorted(cm.Reporting_Airline.unique())
    carrier = st.selectbox("Airline", carriers, index=carriers.index("UA"), label_visibility="collapsed")
    st.markdown("<div class='side-label'>Months of 2026</div>", unsafe_allow_html=True)
    m_lo, m_hi = st.slider("Months", 1, 8, (1, 8), label_visibility="collapsed")
    st.markdown("---")
    with st.expander("Definitions", expanded=False):
        st.markdown("**OTP (on-time performance):** share of completed flights less than 15 minutes late.  \n"
                    "**Taxi-out excess:** taxi-out minus the typical taxi-out at that airport and scheduled hour.  \n"
                    "**Late-aircraft share:** late-aircraft delay minutes divided by all cause minutes.  \n"
                    "Cause minutes exist only for flights that arrived 15 or more minutes late.")
    st.caption("Source: US Bureau of Transportation Statistics, Reporting Carrier On-Time Performance. "
               "One year of data, no weather data. Model output is prediction, not causation.")

sel = cm[(cm.Month >= m_lo) & (cm.Month <= m_hi)]
total_flights = int(cm.flights.sum())

st.markdown(f"""<div class='hero'>
<h1>FlightPulse</h1>
<p>Where delays come from, which flights are at risk, and how healthy the operation is.</p>
<span class='chip'>US BTS on-time performance</span><span class='chip'>January to August 2026</span>
<span class='chip'>{total_flights:,} flights</span><span class='chip'>Focus airline: United (UA)</span></div>""", unsafe_allow_html=True)


def roll(df):
    s = df[["flights", "completed", "cancelled", "arr_otp", "dep_otp", "avg_delay_of_delayed", "delay_min_per_flight", "taxi_out_excess"]].copy()
    w = s.completed
    return dict(flights=s.flights.sum(), arr_otp=(s.arr_otp * w).sum() / w.sum(), dep_otp=(s.dep_otp * w).sum() / w.sum(),
                cancel=s.cancelled.sum() / s.flights.sum(), delayed=(s.avg_delay_of_delayed * w).sum() / w.sum(),
                pain=(s.delay_min_per_flight * w).sum() / w.sum())


tabs = st.tabs(["Overview", "Hub health", "Causes and propagation", "Routes", "Airport profiles", "Model and risk"])

# ------------------------------------------------------------------ 1. overview ------------------------------
with tabs[0]:
    me, net = roll(sel[sel.Reporting_Airline == carrier]), roll(sel)
    section(f"{carrier} at a glance", f"Months {m_lo} to {m_hi}. Each card compares the airline with the whole network.")
    c = st.columns(5)
    kpi(c[0], "Arrival OTP", f"{me['arr_otp']:.1%}", delta_html((me["arr_otp"] - net["arr_otp"]) * 100))
    kpi(c[1], "Departure OTP", f"{me['dep_otp']:.1%}", delta_html((me["dep_otp"] - net["dep_otp"]) * 100))
    kpi(c[2], "Cancellation rate", f"{me['cancel']:.2%}", delta_html((me["cancel"] - net["cancel"]) * 100, good_when_up=False))
    kpi(c[3], "Avg delay, late flights", f"{me['delayed']:.0f} min", f"network {net['delayed']:.0f} min")
    kpi(c[4], "Flights", f"{me['flights']:,.0f}", f"network {net['flights']:,.0f}")
    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
    month_me = cm[cm.Reporting_Airline == carrier].set_index("Month").arr_otp
    month_net = cm.assign(w=cm.completed * cm.arr_otp).groupby("Month").apply(lambda g: g.w.sum() / g.completed.sum(), include_groups=False)
    left, right = st.columns(2)
    with left.container(border=True):
        fig = go.Figure()
        fig.add_scatter(x=month_me.index, y=month_me * 100, name=carrier, mode="lines+markers", line=dict(color=BLUE, width=3), marker=dict(size=7))
        fig.add_scatter(x=month_net.index, y=month_net * 100, name="All airlines", mode="lines+markers", line=dict(color=SLATE, width=2, dash="dot"), marker=dict(size=5))
        fig.update_layout(title=f"{carrier} arrival OTP by month: lowest in month {month_me.idxmin()} ({month_me.min():.1%})", yaxis_title="Arrival OTP (%)", xaxis_title="Month of 2026")
        fig.update_xaxes(dtick=1)
        show(fig, 380)
    comp = sel.groupby("Reporting_Airline").apply(lambda g: pd.Series(roll(g)), include_groups=False).sort_values("arr_otp")
    with right.container(border=True):
        fig2 = go.Figure(go.Bar(y=comp.index, x=comp.arr_otp * 100, orientation="h", marker_color=[BLUE if i == carrier else "#C5CEDB" for i in comp.index],
                                text=[f"{v:.1f}%" for v in comp.arr_otp * 100], textposition="outside", cliponaxis=False))
        fig2.update_layout(title=f"Airlines ranked by arrival OTP (months {m_lo} to {m_hi})", xaxis_title="Arrival OTP (%)")
        fig2.update_xaxes(range=[max(0, comp.arr_otp.min() * 100 - 8), comp.arr_otp.max() * 100 + 5])
        show(fig2, 380, legend=False)
    st.markdown(f"<div class='insight'><b>Reading this page.</b> {carrier} arrival OTP is {me['arr_otp']:.1%} against {net['arr_otp']:.1%} for the network "
                f"({(me['arr_otp'] - net['arr_otp']) * 100:+.1f} points). Raw rankings partly reflect where and when an airline flies; "
                f"a fair comparison is in <code>reports/eda_by_carrier.csv</code>.</div>", unsafe_allow_html=True)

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
    section("United hub health", "One card per hub for the selected months, with a 7-day trend of departure on-time performance.")
    st.markdown(f"<div class='note'>Status is set from the distribution of {len(ref)} airports with 5,000 or more flights: <b>Healthy</b> = departure OTP at or above the median "
                f"({p50:.1%}); <b>Critical</b> = at or below the 25th percentile ({p25:.1%}); otherwise <b>Watch</b>.</div>", unsafe_allow_html=True)
    grid = st.columns(4)
    for i, h in enumerate(HUBS):
        x = u[u.Origin == h]
        if x.empty:
            continue
        dep, arr = (x.dep_otp * x.completed).sum() / x.completed.sum(), (x.arr_otp * x.completed).sum() / x.completed.sum()
        canc, taxi = x.cancelled.sum() / x.flights.sum(), (x.taxi_out_excess * x.completed).sum() / x.completed.sum()
        level = "Healthy" if dep >= p50 else ("Critical" if dep <= p25 else "Watch")
        line_color = {"Healthy": GOOD, "Watch": "#D99A00", "Critical": BAD}[level]
        spark = x.sort_values("FlightDate").dep_otp.rolling(7, min_periods=1).mean() * 100
        f = go.Figure(go.Scatter(y=spark, mode="lines", line=dict(color=line_color, width=2)))
        f.update_layout(height=62, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF", showlegend=False,
                        xaxis=dict(visible=False), yaxis=dict(visible=False))
        with grid[i % 4]:
            with st.container(border=True):
                st.markdown(f"<div class='hub-head'><span class='hub-name'>{h}</span>{pill(level)}</div>"
                            f"<div class='hub-grid'><div>Departure OTP<b>{dep:.1%}</b></div><div>Arrival OTP<b>{arr:.1%}</b></div>"
                            f"<div>Cancellation rate<b>{canc:.2%}</b></div><div>Taxi-out excess<b>{taxi:+.1f} min</b></div></div>", unsafe_allow_html=True)
                st.plotly_chart(f, width="stretch", config={"displayModeBar": False})
    section("Drill down", "Hour-by-hour punctuality and the mix of delay causes for one hub (all months).")
    hub = st.selectbox("Select a hub", HUBS)
    xh = hb[(hb.Reporting_Airline == "UA") & (hb.airport == hub)].groupby("sched_dep_hour").apply(
        lambda g: pd.Series({"dep_otp": (g.dep_otp * g.completed).sum() / g.completed.sum(), "flights": g.flights.sum()}), include_groups=False)
    d1, d2 = st.columns(2)
    with d1.container(border=True):
        fig = go.Figure(go.Bar(x=xh.index, y=xh.dep_otp * 100, marker_color=BLUE))
        fig.update_layout(title=f"{hub}: UA departures on time, by scheduled hour", xaxis_title="Scheduled hour", yaxis_title="Departure OTP (%)")
        show(fig, 340, legend=False)
    cause = ua_daily[ua_daily.Origin == hub][list(CAUSE_NAMES)].sum().rename(CAUSE_NAMES).sort_values()
    with d2.container(border=True):
        fig = go.Figure(go.Bar(y=cause.index, x=cause.values / cause.sum() * 100, orientation="h", marker_color=BLUE,
                               text=[f"{v:.0f}%" for v in cause.values / cause.sum() * 100], textposition="outside", cliponaxis=False))
        fig.update_layout(title=f"{hub}: share of UA delay minutes by cause", xaxis_title="Share of delay minutes (%)")
        show(fig, 340, legend=False)

# ------------------------------------------------------------------ 3. causes and propagation ----------------
with tabs[2]:
    allc = hb[hb.airport == "ALL"]
    sub = allc[allc.Reporting_Airline == carrier]
    byh = sub.groupby("sched_dep_hour").apply(lambda g: pd.Series({
        "dep_otp": (g.dep_otp * g.completed).sum() / g.completed.sum(),
        "late_share": g.LateAircraftDelay_min.sum() / sum(g[c].sum() for c in CAUSE_NAMES)}), include_groups=False)
    section(f"How delays build and spread ({carrier})", "Delays rise through the day because a late aircraft delays its later flights.")
    peak = (1 - byh.dep_otp).idxmax()
    with st.container(border=True):
        fig = go.Figure()
        fig.add_bar(x=byh.index, y=(1 - byh.dep_otp) * 100, name="Departures delayed 15+ min (%)", marker_color=SKY)
        fig.add_scatter(x=byh.index, y=byh.late_share * 100, name="Late-aircraft share of delay minutes (%)", yaxis="y2", line=dict(color=NAVY, width=3))
        fig.update_layout(title=f"The delay wave for {carrier}: delays peak at {peak}:00 and late aircraft take a growing share",
                          yaxis=dict(title="Departures delayed (%)"), yaxis2=dict(title="Late-aircraft share (%)", overlaying="y", side="right", showgrid=False),
                          xaxis_title="Scheduled departure hour")
        show(fig, 400)
    tot = cm[(cm.Reporting_Airline == carrier) & (cm.Month >= m_lo) & (cm.Month <= m_hi)][list(CAUSE_NAMES)].sum().rename(CAUSE_NAMES).sort_values()
    cA, cB = st.columns(2)
    with cA.container(border=True):
        fig = go.Figure(go.Bar(y=tot.index, x=tot.values / 1e6, orientation="h", marker_color=BLUE,
                               text=[f"{v / tot.sum():.0%}" for v in tot.values], textposition="outside", cliponaxis=False))
        fig.update_layout(title=f"{carrier}: delay minutes by cause (flights 15+ min late)", xaxis_title="Delay minutes (millions)")
        show(fig, 360, legend=False)
    airports = sorted(all_daily.Origin.unique())
    with cB.container(border=True):
        ap = st.selectbox("Airport for the calendar view", airports, index=airports.index("ORD"))
        d = all_daily[all_daily.Origin == ap].copy()
        d["date"] = pd.to_datetime(d.FlightDate)
        d["week"] = d.date.dt.isocalendar().week.astype(int)
        d["dow"] = d.date.dt.day_of_week
        piv = d.pivot_table(index="dow", columns="week", values="arr_otp")
        fig = go.Figure(go.Heatmap(z=piv.values * 100, x=piv.columns, y=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
                                   colorscale=[[0, "#B93A32"], [0.5, "#F6F1E4"], [1, "#1B7F5C"]], colorbar=dict(title="OTP %", thickness=12), xgap=2, ygap=2))
        fig.update_layout(title=f"{ap}: daily arrival OTP, all airlines", xaxis_title="Week of 2026")
        fig.update_yaxes(autorange="reversed")       # Monday at the top, like a calendar
        show(fig, 300, legend=False)
    st.markdown("<div class='note'>Cause minutes are only recorded for flights that arrived 15 or more minutes late.</div>", unsafe_allow_html=True)

# ------------------------------------------------------------------ 4. routes --------------------------------
with tabs[3]:
    section("Best and worst routes", "Small routes are noise: 3 flights with 1 delay would look 33% late, so routes need a minimum volume.")
    with st.container(border=True):
        k1, k2 = st.columns([3, 2])
        min_n = k1.slider("Minimum flights per route", 100, 3000, 1000, 100)
        mode = k2.radio("Show", ["Worst routes", "Best routes"], horizontal=True)
    r = routes.groupby("route").apply(lambda g: pd.Series({"flights": g.flights.sum(), "arr_otp": (g.arr_otp * g.completed).sum() / g.completed.sum()}), include_groups=False)
    r = r[r.flights >= min_n].sort_values("arr_otp", ascending=(mode == "Worst routes")).head(15)
    c1, c2 = st.columns([3, 2])
    with c1.container(border=True):
        fig = go.Figure(go.Bar(y=r.index, x=r.arr_otp * 100, orientation="h", marker_color=BAD if mode == "Worst routes" else GOOD,
                               text=[f"{v:.1f}%" for v in r.arr_otp * 100], textposition="outside", cliponaxis=False))
        fig.update_layout(title=f"{mode} by arrival OTP (at least {min_n:,} flights)", xaxis_title="Arrival OTP (%)", yaxis=dict(autorange="reversed"))
        show(fig, 500, legend=False)
    with c2.container(border=True):
        st.dataframe(r.assign(arr_otp=(r.arr_otp * 100).round(1), flights=r.flights.astype(int)).rename(columns={"arr_otp": "Arrival OTP %", "flights": "Flights"}),
                     width="stretch", height=480)

# ------------------------------------------------------------------ 5. airport profiles -----------------------
with tabs[4]:
    need_files(REPORTS / "airport_clusters.csv", REPORTS / "cluster_profiles.csv")
    ac, prof = load_csv(REPORTS / "airport_clusters.csv"), load_csv(REPORTS / "cluster_profiles.csv")
    section("Airport operating profiles", "120 airports with 5,000 or more flights, grouped by how they behave (KMeans). A tool for thinking, not a truth.")
    with st.container(border=True):
        fig = px.scatter(ac, x="pca_x", y="pca_y", color="cluster_name", hover_name="Origin", size="flights", size_max=22,
                         hover_data=["dep_delay_rate", "avg_taxi_out", "cancel_rate"], color_discrete_sequence=CLUSTER_COLORS,
                         title="Airports in two dimensions (PCA), coloured by profile; United hubs labelled")
        for h in HUBS:
            row = ac[ac.Origin == h]
            if len(row):
                fig.add_annotation(x=row.pca_x.iloc[0], y=row.pca_y.iloc[0], text=f"<b>{h}</b>", showarrow=False, font=dict(color=NAVY, size=11), yshift=15)
        fig.update_layout(xaxis_title="Component 1", yaxis_title="Component 2", legend_title_text="")
        show(fig, 600, bottom=150)
    with st.container(border=True):
        st.markdown("**What each profile means**")
        st.dataframe(prof[["cluster_id", "cluster_name", "airports", "ua_hubs", "dep_delay_rate", "avg_taxi_out", "cancel_rate", "actions"]].rename(columns={
            "cluster_id": "Cluster", "cluster_name": "Profile", "airports": "Airports", "ua_hubs": "UA hubs", "dep_delay_rate": "Dep. delay rate",
            "avg_taxi_out": "Taxi-out (min)", "cancel_rate": "Cancel rate", "actions": "Typical action"}).round(3), width="stretch", hide_index=True)
    with st.container(border=True):
        a1, a2 = st.columns(2)
        p1 = a1.selectbox("Airport 1", ac.Origin, index=int(ac.index[ac.Origin == "ORD"][0]) if (ac.Origin == "ORD").any() else 0)
        p2 = a2.selectbox("Airport 2", ac.Origin, index=int(ac.index[ac.Origin == "LAX"][0]) if (ac.Origin == "LAX").any() else 1)
        feat = ["log_volume", "avg_dep_delay", "dep_delay_rate", "avg_taxi_out", "cancel_rate", "late_aircraft_share", "weather_share"]
        names = ["Volume", "Avg departure delay", "Delay rate", "Taxi-out", "Cancellation rate", "Late-aircraft share", "Weather share"]
        z = (ac[feat] - ac[feat].mean()) / ac[feat].std()
        fig = go.Figure()
        for p, col in zip((p1, p2), (BLUE, SLATE)):
            fig.add_bar(x=names, y=z[ac.Origin == p].iloc[0].values, name=p, marker_color=col)
        fig.update_layout(barmode="group", title="Compared with the average airport (0 = average, in standard deviations)")
        show(fig, 340)

# ------------------------------------------------------------------ 6. model and risk -------------------------
with tabs[5]:
    res_a, res_b = REPORTS / f"results_model_A_{PROFILE}.csv", REPORTS / f"results_model_B_{PROFILE}.csv"
    section("Model performance", "Scored once on the July and August test months. ROC-AUC: 0.5 is a coin flip, 1.0 is perfect.")
    if not res_a.exists():
        st.warning("Model results are not available yet. Run scripts/07_train_models.py A and B.")
    else:
        cols = ["model", "test_roc_auc", "test_pr_auc", "test_precision", "test_recall", "test_f1", "test_threshold"]
        nice = {"model": "Model", "test_roc_auc": "ROC-AUC", "test_pr_auc": "PR-AUC", "test_precision": "Precision", "test_recall": "Recall",
                "test_f1": "F1", "test_threshold": "Alert threshold"}

        def table(path):
            t = pd.read_csv(path)[cols].copy()
            t["model"] = t["model"].map(MODEL_LABELS).fillna(t["model"])
            return t.rename(columns=nice).round(3)

        ca, cb = st.columns(2)
        with ca.container(border=True):
            st.markdown("**Model A: day-before departure risk**")
            st.caption("Knows the schedule and recent delay history. A ranking tool, not an alarm.")
            st.dataframe(table(res_a), width="stretch", hide_index=True)
        if res_b.exists():
            with cb.container(border=True):
                st.markdown("**Model B: arrival risk at pushback**")
                st.caption("Also knows the departure delay and taxi-out. Strong, but the simple rule is already 0.88.")
                st.dataframe(table(res_b), width="stretch", hide_index=True)
        imgs = [n for n in ["shap_bar_model_A.png", "shap_summary_model_A.png"] if (IMAGES / n).exists()]
        if imgs:
            with st.container(border=True):
                st.markdown("**What drives Model A (SHAP)**")
                i1, i2 = st.columns(2)
                for col, name in zip((i1, i2), imgs):
                    col.image(str(IMAGES / name), width="stretch")
    model_path, lookup_path = MODELS / f"xgb_model_A_{PROFILE}.json", ROOT / "dashboard" / "data" / "sim_lookup.json"
    section("Flight risk simulator", "Model A's estimate that a scheduled flight leaves 15 or more minutes late. Prediction, not certainty.")
    if model_path.exists() and lookup_path.exists():
        import xgboost as xgb

        @st.cache_resource
        def load_model():
            m = xgb.XGBClassifier()
            m.load_model(model_path)
            return m

        lk = json.loads(lookup_path.read_text())
        model = load_model()
        with st.container(border=True):
            s1, s2, s3, s4, s5 = st.columns(5)
            car = s1.selectbox("Airline", lk["carrier_categories"], index=lk["carrier_categories"].index("UA"), key="sc")
            org = s2.selectbox("Origin", lk["origin_categories"], index=lk["origin_categories"].index("ORD"), key="so")
            dst = s3.selectbox("Destination", lk["dest_categories"], index=lk["dest_categories"].index("LAX"), key="sd")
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
            st.warning("That airline, route and hour combination has too little history in the data to build the inputs.")
        else:
            p = float(model.predict_proba(X.to_numpy())[0, 1])
            level, bar = ("Low", GOOD) if p < 0.2 else (("Medium", "#D99A00") if p < 0.4 else ("High", BAD))
            g1, g2 = st.columns([1, 2])
            with g1.container(border=True):
                g = go.Figure(go.Indicator(mode="gauge+number", value=p * 100, number=dict(suffix="%", font=dict(size=38, color=NAVY)),
                                           title=dict(text=f"Estimated risk of a 15+ minute delay<br><span style='font-size:13px;color:{MUTED}'>Rating: {level}</span>"),
                                           gauge=dict(axis=dict(range=[0, 100], tickcolor=SLATE), bar=dict(color=bar, thickness=0.28), bgcolor="#FFFFFF", borderwidth=0,
                                                      steps=[dict(range=[0, 20], color=GOOD_BG), dict(range=[20, 40], color=WATCH_BG), dict(range=[40, 100], color=BAD_BG)])))
                show(g, 330, legend=False)
            contrib = model.get_booster().predict(xgb.DMatrix(X.to_numpy(), feature_names=None), pred_contribs=True)[0][:-1]
            top = pd.Series(contrib, index=MODEL_A_FEATURES).sort_values(key=np.abs, ascending=False).head(6)[::-1]
            with g2.container(border=True):
                fig = go.Figure(go.Bar(x=top.values, y=[n.replace("_", " ") for n in top.index], orientation="h", marker_color=[BAD if v > 0 else GOOD for v in top.values]))
                fig.update_layout(title="Why: the six inputs that move this flight's risk most (red raises it, green lowers it)", xaxis_title="Effect on risk (log-odds)")
                show(fig, 330, legend=False)
            hrs = [(h, float(model.predict_proba(build(h).to_numpy())[0, 1])) for h in range(5, 24) if build(h) is not None]
            with st.container(border=True):
                fig = go.Figure(go.Scatter(x=[a for a, _ in hrs], y=[b * 100 for _, b in hrs], mode="lines+markers", line=dict(color=BLUE, width=3), marker=dict(size=7)))
                fig.add_vline(x=hour, line_dash="dot", line_color=SLATE)
                fig.update_layout(title="What if the departure moves? Estimated risk by scheduled hour (same route and date)", xaxis_title="Scheduled hour", yaxis_title="Risk (%)")
                show(fig, 320, legend=False)
            st.markdown(f"<div class='note'>Rating bands (below 20%, 20 to 40%, above 40%) are display choices, not validated risk levels. Recent-history inputs are frozen at "
                        f"{lk['as_of']}, the last day in the data, so changing the date mainly changes the calendar inputs. There is no weather information.</div>", unsafe_allow_html=True)
    else:
        st.info("The simulator needs models/xgb_model_A_fast.json and dashboard/data/sim_lookup.json (run scripts 07 and 10).")

st.markdown("<div class='footer'>FlightPulse. Data: US Bureau of Transportation Statistics, January to August 2026. "
            "Every figure is computed from the project's output files; see decision_log.md for definitions and limitations.</div>", unsafe_allow_html=True)
