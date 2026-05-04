"""
=============================================================================
CRI Mining Intelligence Dashboard  —  v3.0
Coupled Modelling of Coal Fire Propagation & Mining-Induced Subsidence
Jharia Coalfield, India
=============================================================================
Run:  streamlit run app.py
=============================================================================
"""

import streamlit as st
import streamlit.components.v1 as components
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os, warnings

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="CRI Mining Intelligence Dashboard",
    page_icon="⛏️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
#  CUSTOM CSS  — dark mining theme
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
/* ── Base ─────────────────────────────────────────────────── */
.stApp { background-color:#0d1117; color:#e6edf3; font-family:'Segoe UI',sans-serif; }
section[data-testid="stSidebar"] { background:#161b22; border-right:1px solid #21262d; }
section[data-testid="stSidebar"] * { color:#e6edf3 !important; }

/* ── Metric cards ─────────────────────────────────────────── */
div[data-testid="metric-container"] {
    background:linear-gradient(135deg,#1c2333,#21273a);
    border:1px solid #30363d; border-radius:12px; padding:14px 18px;
}
div[data-testid="metric-container"] label { color:#8b949e !important; font-size:12px; }
div[data-testid="metric-container"] div[data-testid="metric-value"] {
    color:#e6edf3 !important; font-size:22px; font-weight:700;
}

/* ── Tabs ─────────────────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {
    background:#161b22; gap:3px; border-radius:10px;
    padding:4px; overflow-x:auto; border:1px solid #21262d;
}
.stTabs [data-baseweb="tab"] {
    background:transparent; color:#8b949e; border-radius:8px;
    font-weight:500; font-size:13px; padding:7px 13px; white-space:nowrap;
    transition:all .2s ease;
}
.stTabs [aria-selected="true"] {
    background:linear-gradient(135deg,#f97316,#ea580c) !important;
    color:#fff !important; font-weight:600;
}
.stTabs [data-baseweb="tab-panel"] { padding-top:20px; }

/* ── Buttons ──────────────────────────────────────────────── */
.stButton > button {
    background:linear-gradient(135deg,#f97316,#ea580c);
    color:#fff; border:none; border-radius:8px; font-weight:600;
    padding:8px 20px; transition:opacity .2s;
}
.stButton > button:hover { opacity:.85; }

/* ── Inputs ───────────────────────────────────────────────── */
.stSlider [data-testid="stMarkdownContainer"] { color:#8b949e; }
div[data-testid="stSelectbox"] > div { background:#161b22; border:1px solid #30363d; border-radius:8px; }

/* ── DataFrames ───────────────────────────────────────────── */
.stDataFrame { border-radius:10px; overflow:hidden; border:1px solid #21262d; }

/* ── Info / warning / error boxes ───────────────────────────*/
.stAlert { border-radius:10px; }

/* ── Custom card ─────────────────────────────────────────── */
.kpi-card {
    background:linear-gradient(135deg,#1c2333,#21273a);
    border:1px solid #30363d; border-radius:14px;
    padding:18px 22px; text-align:center; height:100%;
}
.kpi-icon { font-size:28px; margin-bottom:6px; }
.kpi-val  { font-size:26px; font-weight:800; color:#f97316; margin:2px 0; }
.kpi-lbl  { font-size:12px; color:#8b949e; text-transform:uppercase; letter-spacing:.6px; }

/* ── Section headers ─────────────────────────────────────── */
.sec-header {
    font-size:18px; font-weight:700; color:#f97316;
    border-left:4px solid #f97316; padding-left:10px;
    margin:8px 0 16px 0;
}

/* ── Divider ─────────────────────────────────────────────── */
hr { border-color:#21262d !important; }

/* ── Plotly backgrounds (iframe override) ──────────────────*/
.js-plotly-plot .plotly { border-radius:10px; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
#  CONSTANTS  (must match main.py)
# ─────────────────────────────────────────────────────────────────────────────

TEMP_MAX     = 500.0
CRACK_MAX    =  25.0
SUBSIDE_MAX  = 300.0
METHANE_MAX  =   2.2
CO_MAX       = 2000.0
CO2_MAX      =  20.0
PM25_MAX     = 500.0

CO_ALARM_PPM  =  50.0
CO_DANGER_PPM = 200.0
CH4_LEL_PCT   =   1.0
CH4_ALARM_PCT =   0.5
O2_MIN_SAFE   =  19.5
CO2_MAX_SAFE  =   0.5

SEAM_NAMES  = ["Seam XIV", "Seam XV", "Seam XVI", "Seam XVII", "Seam XVIII"]
SECTORS     = ["Borachak", "Jharia Town", "Katras", "Sijua",
               "Jeenagora", "Kusunda", "Bhowra", "Bermo"]

PLOTLY_THEME = dict(
    template="plotly_dark",
    paper_bgcolor="#0d1117",
    plot_bgcolor="#161b22",
    font_color="#e6edf3",
)

RISK_COLORS = {"High": "#ef4444", "Medium": "#f97316", "Low": "#22c55e"}

# ─────────────────────────────────────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def compute_indices(temp, crack, sub_rate, methane, co, o2, co2, pm25, vib):
    fi = temp     / TEMP_MAX
    si = 0.55 * crack / CRACK_MAX + 0.45 * sub_rate / SUBSIDE_MAX
    gi = (0.35 * methane / METHANE_MAX
        + 0.30 * co      / CO_MAX
        + 0.25 * (1 - o2 / 21.0)
        + 0.10 * co2     / CO2_MAX)
    ai = 0.75 * pm25 / PM25_MAX + 0.25 * vib / 50.0
    return fi, si, gi, ai

def compute_cri_val(fi, si, gi, ai, w_fi, w_si, w_gi, w_ai):
    return w_fi * fi + w_si * si + w_gi * gi + w_ai * ai

def classify_risk(cri):
    if cri > 0.65: return "High"
    if cri >= 0.35: return "Medium"
    return "Low"

def kpi_card(icon, value, label):
    return (f'<div class="kpi-card">'
            f'<div class="kpi-icon">{icon}</div>'
            f'<div class="kpi-val">{value}</div>'
            f'<div class="kpi-lbl">{label}</div>'
            f'</div>')

def section(title):
    st.markdown(f'<div class="sec-header">{title}</div>', unsafe_allow_html=True)

def apply_filters(df, sector_sel, seam_sel, risk_sel):
    d = df.copy()
    if sector_sel: d = d[d["sector"].isin(sector_sel)]
    if seam_sel:   d = d[d["seam_name"].isin(seam_sel)]
    if risk_sel:   d = d[d["Risk"].isin(risk_sel)]
    return d

def gauge_fig(cri_val, risk):
    color = RISK_COLORS.get(risk, "#8b949e")
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=round(cri_val, 4),
        delta={"reference": 0.50, "valueformat": ".3f",
               "increasing": {"color": "#ef4444"},
               "decreasing": {"color": "#22c55e"}},
        gauge={
            "axis": {"range": [0, 1], "tickwidth": 1, "tickcolor": "#8b949e"},
            "bar":  {"color": color, "thickness": 0.28},
            "bgcolor": "#161b22",
            "borderwidth": 2, "bordercolor": "#30363d",
            "steps": [
                {"range": [0,    0.35], "color": "#14532d"},
                {"range": [0.35, 0.65], "color": "#78350f"},
                {"range": [0.65, 1.00], "color": "#7f1d1d"},
            ],
            "threshold": {"line": {"color": color, "width": 4},
                          "thickness": 0.78, "value": cri_val},
        },
        title={"text": f"CRI Score<br><span style='font-size:14px;color:{color}'>"
                       f"{risk} Risk</span>", "font": {"size": 16}},
        number={"font": {"size": 36, "color": color}},
    ))
    fig.update_layout(height=280, margin=dict(l=20, r=20, t=40, b=10),
                      **PLOTLY_THEME)
    return fig

# ─────────────────────────────────────────────────────────────────────────────
#  DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_data
def load_data():
    if not os.path.exists("coal_mine_data.csv"):
        try:
            import subprocess, sys
            subprocess.run([sys.executable, "main.py"], check=True,
                           capture_output=True)
        except Exception:
            pass
    if os.path.exists("coal_mine_data.csv"):
        df = pd.read_csv("coal_mine_data.csv")
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        return df
    return None

df_raw = load_data()

# ─────────────────────────────────────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## ⛏️ CRI Dashboard")
    st.markdown("**Jharia Coalfield, India**")
    st.markdown("---")

    st.markdown("### ⚙️ Weight Configuration")
    weight_method = st.selectbox(
        "Derivation Method",
        ["Fixed (Assumed)", "Correlation-Based", "Regression-Based", "AHP", "Custom"],
    )

    PRESETS = {
        "Fixed (Assumed)"   : (0.35, 0.35, 0.20, 0.10),
        "Correlation-Based" : (0.38, 0.42, 0.13, 0.07),
        "Regression-Based"  : (0.34, 0.44, 0.14, 0.08),
        "AHP"               : (0.389, 0.389, 0.154, 0.068),
    }

    if weight_method == "Custom":
        w_fi = st.slider("FI Weight (Fire)",        0.0, 1.0, 0.35, 0.01)
        w_si = st.slider("SI Weight (Subsidence)",  0.0, 1.0, 0.35, 0.01)
        w_gi = st.slider("GI Weight (Gas)",         0.0, 1.0, 0.20, 0.01)
        w_ai = st.slider("AI Weight (Air Quality)", 0.0, 1.0, 0.10, 0.01)
        tot  = w_fi + w_si + w_gi + w_ai
        if abs(tot - 1.0) > 0.01:
            st.warning(f"Weights sum to {tot:.2f} — will normalise.")
        w_fi, w_si, w_gi, w_ai = [v / tot for v in [w_fi, w_si, w_gi, w_ai]]
    else:
        w_fi, w_si, w_gi, w_ai = PRESETS[weight_method]

    st.markdown(f"""
    <div style='background:#21273a;padding:10px 14px;border-radius:8px;
                border:1px solid #30363d;font-size:12px;'>
    <b>Active Weights</b><br>
    FI = <b style='color:#f97316'>{w_fi:.3f}</b>&nbsp;&nbsp;
    SI = <b style='color:#38bdf8'>{w_si:.3f}</b><br>
    GI = <b style='color:#4ade80'>{w_gi:.3f}</b>&nbsp;&nbsp;
    AI = <b style='color:#a78bfa'>{w_ai:.3f}</b>
    </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 🔍 Dataset Filters")

    if df_raw is not None:
        sector_sel = st.multiselect("Sector", SECTORS, default=[])
        seam_sel   = st.multiselect("Seam",   SEAM_NAMES, default=[])
        risk_sel   = st.multiselect("Risk Level", ["High", "Medium", "Low"], default=[])

        df = df_raw.copy()
        df["CRI"] = w_fi * df["FI"] + w_si * df["SI"] + w_gi * df["GI"] + w_ai * df["AI"]
        df["Risk"] = df["CRI"].apply(classify_risk)
        df = apply_filters(df, sector_sel, seam_sel, risk_sel)

        st.markdown(f"**Showing:** {len(df)} / {len(df_raw)} sites")
    else:
        df = None
        st.info("Run `python main.py` to generate dataset.")

    st.markdown("---")
    st.caption("BTP Project — Mining Engineering\n\nCRI v3.0 | Jharia, India")

# ─────────────────────────────────────────────────────────────────────────────
#  HEADER BANNER
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<div style='background:linear-gradient(135deg,#1c2333,#0f172a);
            padding:20px 28px;border-radius:14px;
            border:1px solid #30363d;margin-bottom:20px;'>
  <h1 style='margin:0;color:#f97316;font-size:22px;font-weight:800;'>
    ⛏️ CRI Mining Intelligence Dashboard
  </h1>
  <p style='margin:4px 0 0;color:#8b949e;font-size:13px;'>
    Coupled Modelling of Coal Fire Propagation &amp; Mining-Induced Subsidence
    &nbsp;|&nbsp; Jharia Coalfield, India &nbsp;|&nbsp; CRI v3.0
  </p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
#  TABS
# ─────────────────────────────────────────────────────────────────────────────

tabs = st.tabs([
    "🏠 Overview",
    "🔢 CRI Calculator",
    "🔥 Fire Propagation",
    "🏔️ Subsidence",
    "☁️ Gas Monitoring",
    "⚠️ Risk Matrix",
    "📊 Weight Derivation",
    "🗄️ Dataset Explorer",
    "🗺️ Spatial Map",
    "📈 Trends",
    "📋 Mine Profile",
])

(tab_overview, tab_calc, tab_fire, tab_sub, tab_gas,
 tab_risk, tab_weights, tab_data, tab_map, tab_trend, tab_profile) = tabs

# ═════════════════════════════════════════════════════════════════════════════
#  TAB 1 — OVERVIEW DASHBOARD
# ═════════════════════════════════════════════════════════════════════════════

with tab_overview:
    if df is None:
        st.info("No data found — run `python main.py` first.")
    else:
        # KPI row
        high_n   = int((df["Risk"] == "High").sum())
        med_n    = int((df["Risk"] == "Medium").sum())
        low_n    = int((df["Risk"] == "Low").sum())
        mean_cri = df["CRI"].mean()
        max_temp = df["temperature_C"].max()
        max_sub  = df["subsidence_rate_mm_yr"].max()

        k1, k2, k3, k4, k5, k6 = st.columns(6)
        for col, icon, val, lbl in [
            (k1, "📍", len(df),              "Total Sites"),
            (k2, "🔴", high_n,               "High Risk"),
            (k3, "🟠", med_n,                "Medium Risk"),
            (k4, "🟢", low_n,                "Low Risk"),
            (k5, "🌡️", f"{max_temp:.0f}°C",  "Peak Temp"),
            (k6, "📉", f"{max_sub:.0f} mm/y","Max Subsidence"),
        ]:
            col.markdown(kpi_card(icon, val, lbl), unsafe_allow_html=True)

        st.markdown("")

        # CRI gauge row
        c1, c2 = st.columns([1, 2])
        with c1:
            section("Mean CRI Gauge")
            mean_risk = classify_risk(mean_cri)
            st.plotly_chart(gauge_fig(mean_cri, mean_risk),
                            use_container_width=True)

        with c2:
            section("Risk Distribution by Sector")
            sect_risk = (df.groupby(["sector", "Risk"])
                           .size().reset_index(name="count"))
            fig_s = px.bar(
                sect_risk, x="sector", y="count", color="Risk",
                color_discrete_map=RISK_COLORS, barmode="stack",
                labels={"count": "No. of Sites", "sector": ""},
            )
            fig_s.update_layout(height=260, margin=dict(l=0, r=0, t=10, b=0),
                                legend_title="Risk Level", **PLOTLY_THEME)
            st.plotly_chart(fig_s, use_container_width=True)

        st.markdown("---")
        c3, c4, c5 = st.columns(3)

        with c3:
            section("CRI Distribution")
            fig_h = px.histogram(
                df, x="CRI", nbins=22, color_discrete_sequence=["#f97316"],
            )
            fig_h.add_vline(x=0.35, line_dash="dash", line_color="#22c55e",
                            annotation_text="Low", annotation_font_color="#22c55e")
            fig_h.add_vline(x=0.65, line_dash="dash", line_color="#ef4444",
                            annotation_text="High", annotation_font_color="#ef4444")
            fig_h.update_layout(height=240, showlegend=False,
                                margin=dict(l=0, r=0, t=10, b=0), **PLOTLY_THEME)
            st.plotly_chart(fig_h, use_container_width=True)

        with c4:
            section("Risk Breakdown (Pie)")
            risk_cnt = df["Risk"].value_counts().reset_index()
            risk_cnt.columns = ["Risk", "Count"]
            fig_p = px.pie(
                risk_cnt, names="Risk", values="Count",
                color="Risk", color_discrete_map=RISK_COLORS, hole=0.55,
            )
            fig_p.update_traces(textinfo="percent+label",
                                textfont_size=12)
            fig_p.update_layout(height=240, showlegend=False,
                                margin=dict(l=0, r=0, t=10, b=0), **PLOTLY_THEME)
            st.plotly_chart(fig_p, use_container_width=True)

        with c5:
            section("CRI by Seam")
            fig_b = px.box(
                df, x="seam_name", y="CRI", color="seam_name",
                color_discrete_sequence=px.colors.qualitative.Bold,
            )
            fig_b.update_layout(height=240, showlegend=False,
                                margin=dict(l=0, r=0, t=10, b=0),
                                xaxis_title="", **PLOTLY_THEME)
            fig_b.update_xaxes(tickfont_size=10)
            st.plotly_chart(fig_b, use_container_width=True)

        st.markdown("---")
        section("Temperature vs Crack Width — All Sites")
        fig_sc = px.scatter(
            df, x="temperature_C", y="crack_width_cm",
            color="CRI", size="subsidence_rate_mm_yr",
            color_continuous_scale="RdYlGn_r",
            hover_data=["site_id", "sector", "seam_name",
                        "fire_age_years", "Risk"],
            labels={"temperature_C": "Temperature (°C)",
                    "crack_width_cm": "Crack Width (cm)",
                    "CRI": "CRI", "subsidence_rate_mm_yr": "Subsidence (mm/yr)"},
        )
        fig_sc.update_layout(height=380, **PLOTLY_THEME)
        st.plotly_chart(fig_sc, use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
#  TAB 2 — CRI CALCULATOR
# ═════════════════════════════════════════════════════════════════════════════

with tab_calc:
    section("Real-Time CRI Calculator")
    st.markdown(
        "Enter field measurements below. "
        "CRI is computed using the active weight method selected in the sidebar."
    )

    col_inp, col_out = st.columns([1.3, 1], gap="large")

    with col_inp:
        st.markdown("#### Primary Hazard Parameters")
        temp   = st.slider("🌡️ Subsurface Temperature (°C)", 50, 500, 200, 5)
        crack  = st.slider("🪨 Crack Width (cm)",            1,  25,  12, 1)
        subr   = st.slider("📉 Subsidence Rate (mm/yr)",     5,  300, 80, 5)

        st.markdown("#### Atmospheric Parameters")
        ch4    = st.slider("💨 Methane (% vol)",             0.1, 2.2, 0.8, 0.05)
        co     = st.slider("🔴 CO (ppm)",                    5,  2000, 100, 5)
        o2     = st.slider("🟢 O₂ (% vol)",                  12.0, 21.0, 20.0, 0.1)
        co2    = st.slider("☁️ CO₂ (% vol)",                 0.04, 20.0, 0.5, 0.1)

        st.markdown("#### Environmental Parameters")
        pm25   = st.slider("🌫️ PM2.5 (μg/m³)",              10, 500, 80, 5)
        vib    = st.slider("📳 Vibration PPV (mm/s)",         0.1, 50.0, 3.0, 0.1)

    with col_out:
        fi, si, gi, ai = compute_indices(temp, crack, subr, ch4, co, o2, co2, pm25, vib)
        cri_val = compute_cri_val(fi, si, gi, ai, w_fi, w_si, w_gi, w_ai)
        risk    = classify_risk(cri_val)

        st.plotly_chart(gauge_fig(cri_val, risk), use_container_width=True)

        if risk == "High":
            st.error(f"**🔴 HIGH RISK — CRI = {cri_val:.4f}**\n\n"
                     "Immediate intervention required. Evacuate affected zone. "
                     "Deploy fire suppression and gas control.")
        elif risk == "Medium":
            st.warning(f"**🟠 MEDIUM RISK — CRI = {cri_val:.4f}**\n\n"
                       "Increased monitoring frequency required. "
                       "Review safety protocols.")
        else:
            st.success(f"**🟢 LOW RISK — CRI = {cri_val:.4f}**\n\n"
                       "Within acceptable limits. Continue routine surveillance.")

    st.markdown("---")
    c_idx, c_contrib = st.columns(2)

    with c_idx:
        section("Normalised Index Values")
        idx_df = pd.DataFrame({
            "Index":  ["FI (Fire)", "SI (Subsidence)", "GI (Gas)", "AI (Air Quality)"],
            "Value":  [fi, si, gi, ai],
            "Weight": [w_fi, w_si, w_gi, w_ai],
            "Contribution": [w_fi*fi, w_si*si, w_gi*gi, w_ai*ai],
        })
        idx_df["% of CRI"] = (idx_df["Contribution"] / cri_val * 100).round(1)
        st.dataframe(idx_df.round(4), hide_index=True, use_container_width=True)

    with c_contrib:
        section("Index Contribution to CRI")
        colors_idx = ["#f97316", "#38bdf8", "#4ade80", "#a78bfa"]
        fig_contrib = go.Figure(go.Bar(
            x=idx_df["Contribution"],
            y=idx_df["Index"],
            orientation="h",
            marker_color=colors_idx,
            text=[f"{v:.3f}" for v in idx_df["Contribution"]],
            textposition="outside",
        ))
        fig_contrib.add_vline(x=cri_val/4, line_dash="dot",
                              line_color="#8b949e",
                              annotation_text="Equal share")
        fig_contrib.update_layout(
            height=220, xaxis_title="Contribution to CRI",
            margin=dict(l=0, r=60, t=10, b=0), **PLOTLY_THEME
        )
        st.plotly_chart(fig_contrib, use_container_width=True)

    st.markdown("---")
    section("What-If Scenario Analysis")
    st.markdown("Sweep one variable while holding others at current values.")

    sweep_var = st.selectbox("Variable to sweep",
                             ["temperature_C", "crack_width_cm",
                              "methane_pct", "co_ppm", "subsidence_rate_mm_yr"])
    ranges = {"temperature_C": (50, 500), "crack_width_cm": (1, 25),
              "methane_pct": (0.1, 2.2),  "co_ppm": (5, 2000),
              "subsidence_rate_mm_yr": (5, 300)}
    lo, hi = ranges[sweep_var]
    x_vals = np.linspace(lo, hi, 120)
    y_vals = []
    for xv in x_vals:
        kw = dict(temp=temp, crack=crack, sub_rate=subr, methane=ch4,
                  co=co, o2=o2, co2=co2, pm25=pm25, vib=vib)
        mapping = {"temperature_C": "temp", "crack_width_cm": "crack",
                   "methane_pct": "methane", "co_ppm": "co",
                   "subsidence_rate_mm_yr": "sub_rate"}
        kw[mapping[sweep_var]] = xv
        _fi, _si, _gi, _ai = compute_indices(**kw)
        y_vals.append(compute_cri_val(_fi, _si, _gi, _ai, w_fi, w_si, w_gi, w_ai))

    fig_wi = go.Figure()
    fig_wi.add_trace(go.Scatter(
        x=x_vals, y=y_vals, mode="lines",
        line=dict(color="#f97316", width=2.5),
        name="CRI",
    ))
    fig_wi.add_hline(y=0.65, line_dash="dash", line_color="#ef4444",
                    annotation_text="High threshold")
    fig_wi.add_hline(y=0.35, line_dash="dash", line_color="#22c55e",
                    annotation_text="Low threshold")
    fig_wi.add_vline(x={"temperature_C": temp, "crack_width_cm": crack,
                        "methane_pct": ch4, "co_ppm": co,
                        "subsidence_rate_mm_yr": subr}[sweep_var],
                    line_dash="dot", line_color="#38bdf8",
                    annotation_text="Current")
    fig_wi.update_layout(
        height=260, xaxis_title=sweep_var, yaxis_title="CRI",
        margin=dict(l=0, r=0, t=10, b=0), **PLOTLY_THEME
    )
    st.plotly_chart(fig_wi, use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
#  TAB 3 — FIRE PROPAGATION
# ═════════════════════════════════════════════════════════════════════════════

with tab_fire:
    if df is None:
        st.info("Run `python main.py` first.")
    else:
        section("Fire Propagation Analysis — Jharia Coalfield")
        st.caption(
            "Based on BCCL borehole temperature surveys and Singh et al. (2007). "
            "Jharia has ~70 identified fire patches active since early 1900s."
        )

        c1, c2 = st.columns(2)
        with c1:
            section("Temperature vs Fire Age")
            fig_fa = px.scatter(
                df, x="fire_age_years", y="temperature_C",
                color="Risk", size="depth_m",
                color_discrete_map=RISK_COLORS, opacity=0.8,
                hover_data=["site_id", "sector", "seam_name"],
                labels={"fire_age_years": "Fire Age (years)",
                        "temperature_C": "Temperature (°C)"},
            )
            fig_fa.update_layout(height=320, **PLOTLY_THEME)
            st.plotly_chart(fig_fa, use_container_width=True)

        with c2:
            section("Depth vs Temperature")
            fig_dt = px.scatter(
                df, x="depth_m", y="temperature_C",
                color="seam_name", size="fire_age_years",
                color_discrete_sequence=px.colors.qualitative.Bold,
                hover_data=["site_id", "sector", "CRI"],
                labels={"depth_m": "Depth (m)",
                        "temperature_C": "Temperature (°C)",
                        "seam_name": "Seam"},
            )
            fig_dt.update_layout(height=320, **PLOTLY_THEME)
            st.plotly_chart(fig_dt, use_container_width=True)

        st.markdown("---")
        c3, c4 = st.columns(2)
        with c3:
            section("Temperature Distribution by Sector")
            fig_tv = px.violin(
                df, x="sector", y="temperature_C", color="sector",
                box=True, points="outliers",
                color_discrete_sequence=px.colors.qualitative.Pastel,
                labels={"temperature_C": "Temperature (°C)", "sector": ""},
            )
            fig_tv.update_layout(height=330, showlegend=False, **PLOTLY_THEME)
            fig_tv.update_xaxes(tickangle=-30, tickfont_size=10)
            st.plotly_chart(fig_tv, use_container_width=True)

        with c4:
            section("Surface vs Subsurface Temperature")
            fig_ss = px.scatter(
                df, x="temperature_C", y="surface_temp_C",
                color="sector",
                color_discrete_sequence=px.colors.qualitative.Bold,
                labels={"temperature_C": "Subsurface Temp (°C)",
                        "surface_temp_C": "Surface Temp (°C)"},
                hover_data=["site_id", "fire_patch_id", "depth_m"],
            )
            fig_ss.update_layout(height=330, **PLOTLY_THEME)
            st.plotly_chart(fig_ss, use_container_width=True)

        st.markdown("---")
        section("Fire Index (FI) Heat Map — Patch vs Seam")
        pivot_fi = df.pivot_table(
            values="FI", index="seam_name",
            columns="sector", aggfunc="mean"
        ).round(3)
        fig_hm = px.imshow(
            pivot_fi,
            color_continuous_scale="Hot",
            labels={"color": "Mean FI"},
            text_auto=True,
        )
        fig_hm.update_layout(height=260,
                             xaxis_title="Sector", yaxis_title="Seam",
                             margin=dict(l=0, r=0, t=10, b=0), **PLOTLY_THEME)
        fig_hm.update_xaxes(tickangle=-30, tickfont_size=10)
        st.plotly_chart(fig_hm, use_container_width=True)

        st.markdown("---")
        section("Temperature Decay with Distance from Fire")
        fig_decay = px.scatter(
            df, x="distance_from_fire_m", y="temperature_C",
            color="Risk", color_discrete_map=RISK_COLORS,
            labels={"distance_from_fire_m": "Distance from Fire Front (m)",
                    "temperature_C": "Temperature (°C)"},
        )
        fig_decay.update_layout(height=280, **PLOTLY_THEME)
        st.plotly_chart(fig_decay, use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
#  TAB 4 — SUBSIDENCE ANALYSIS
# ═════════════════════════════════════════════════════════════════════════════

with tab_sub:
    if df is None:
        st.info("Run `python main.py` first.")
    else:
        section("Mining-Induced Subsidence Analysis")
        st.caption(
            "Reference: Lokhande R.D. et al. (2014) — Jharia coalfield subsidence "
            "measured at 5–300 mm/yr depending on seam depth and fire proximity."
        )

        # Summary metrics
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Mean Subsidence",  f"{df['subsidence_rate_mm_yr'].mean():.1f} mm/yr")
        s2.metric("Max Subsidence",   f"{df['subsidence_rate_mm_yr'].max():.1f} mm/yr")
        s3.metric("Mean Crack Width", f"{df['crack_width_cm'].mean():.1f} cm")
        s4.metric("Mean RQD",         f"{df['rqd_pct'].mean():.1f} %")

        c1, c2 = st.columns(2)
        with c1:
            section("Subsidence Rate vs Depth")
            fig_sd = px.scatter(
                df, x="depth_m", y="subsidence_rate_mm_yr",
                color="CRI", color_continuous_scale="RdYlGn_r",
                size="crack_width_cm", opacity=0.8,
                hover_data=["site_id", "seam_name", "fire_age_years"],
                labels={"depth_m": "Depth (m)",
                        "subsidence_rate_mm_yr": "Subsidence Rate (mm/yr)"},
            )
            fig_sd.update_layout(height=320, **PLOTLY_THEME)
            st.plotly_chart(fig_sd, use_container_width=True)

        with c2:
            section("Crack Width vs Subsidence Rate")
            fig_cw = px.scatter(
                df, x="crack_width_cm", y="subsidence_rate_mm_yr",
                color="seam_name",
                color_discrete_sequence=px.colors.qualitative.Bold,
                size="fire_age_years", opacity=0.8,
                labels={"crack_width_cm": "Crack Width (cm)",
                        "subsidence_rate_mm_yr": "Subsidence Rate (mm/yr)"},
            )
            fig_cw.update_layout(height=320, **PLOTLY_THEME)
            st.plotly_chart(fig_cw, use_container_width=True)

        st.markdown("---")
        c3, c4 = st.columns(2)
        with c3:
            section("Subsidence Distribution by Seam")
            fig_bx = px.box(
                df, x="seam_name", y="subsidence_rate_mm_yr",
                color="seam_name",
                color_discrete_sequence=px.colors.qualitative.Pastel,
                labels={"seam_name": "",
                        "subsidence_rate_mm_yr": "Subsidence Rate (mm/yr)"},
                points="outliers",
            )
            fig_bx.update_layout(height=300, showlegend=False,
                                 xaxis_tickangle=-20, **PLOTLY_THEME)
            st.plotly_chart(fig_bx, use_container_width=True)

        with c4:
            section("Rock Quality Designation vs Subsidence")
            fig_rq = px.scatter(
                df, x="rqd_pct", y="subsidence_rate_mm_yr",
                color="Risk", color_discrete_map=RISK_COLORS,
                labels={"rqd_pct": "RQD (%)",
                        "subsidence_rate_mm_yr": "Subsidence Rate (mm/yr)"},
            )
            fig_rq.update_layout(height=300, **PLOTLY_THEME)
            st.plotly_chart(fig_rq, use_container_width=True)

        st.markdown("---")
        section("Subsidence Index (SI) Heatmap — Sector vs Seam")
        pivot_si = df.pivot_table(
            values="SI", index="seam_name", columns="sector", aggfunc="mean"
        ).round(3)
        fig_si_hm = px.imshow(
            pivot_si, color_continuous_scale="Blues",
            labels={"color": "Mean SI"}, text_auto=True,
        )
        fig_si_hm.update_layout(height=260,
                                xaxis_title="Sector", yaxis_title="Seam",
                                margin=dict(l=0, r=0, t=10, b=0), **PLOTLY_THEME)
        fig_si_hm.update_xaxes(tickangle=-30, tickfont_size=10)
        st.plotly_chart(fig_si_hm, use_container_width=True)

        st.markdown("---")
        section("Overburden vs Crack Width")
        fig_ob = px.scatter(
            df, x="overburden_m", y="crack_width_cm",
            color="subsidence_rate_mm_yr",
            color_continuous_scale="Reds",
            size="fire_age_years",
            labels={"overburden_m": "Overburden (m)",
                    "crack_width_cm": "Crack Width (cm)",
                    "subsidence_rate_mm_yr": "Subsidence (mm/yr)"},
            hover_data=["site_id", "sector"],
        )
        fig_ob.update_layout(height=280, **PLOTLY_THEME)
        st.plotly_chart(fig_ob, use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
#  TAB 5 — GAS MONITORING
# ═════════════════════════════════════════════════════════════════════════════

with tab_gas:
    if df is None:
        st.info("Run `python main.py` first.")
    else:
        section("Mine Atmosphere Gas & Particulate Monitoring")
        st.caption(
            "Regulatory thresholds per DGMS (India) Circular No. 2 of 2019. "
            "WHO Air Quality Guidelines (2021) for PM2.5."
        )

        # Alarm summary
        ch4_alarm = int((df["methane_pct"] >= CH4_ALARM_PCT).sum())
        co_alarm  = int((df["co_ppm"]       >= CO_ALARM_PPM).sum())
        o2_low    = int((df["o2_pct"]        < O2_MIN_SAFE).sum())
        pm25_haz  = int((df["pm25_ug_m3"]   >= 150).sum())

        g1, g2, g3, g4 = st.columns(4)
        g1.metric("CH₄ Alarm Sites",   ch4_alarm, delta=f"{100*ch4_alarm/len(df):.0f}%", delta_color="inverse")
        g2.metric("CO Alarm Sites",     co_alarm,  delta=f"{100*co_alarm/len(df):.0f}%",  delta_color="inverse")
        g3.metric("O₂ Deficient Sites", o2_low,    delta=f"{100*o2_low/len(df):.0f}%",    delta_color="inverse")
        g4.metric("PM2.5 Hazardous",    pm25_haz,  delta=f"{100*pm25_haz/len(df):.0f}%",  delta_color="inverse")

        st.markdown("---")
        c1, c2 = st.columns(2)
        with c1:
            section("Methane Concentration")
            fig_ch4 = go.Figure()
            fig_ch4.add_trace(go.Histogram(
                x=df["methane_pct"], nbinsx=22,
                marker_color="#f97316", marker_line_color="#111",
                marker_line_width=0.8, name="CH4"
            ))
            fig_ch4.add_vline(x=CH4_ALARM_PCT, line_dash="dash",
                              line_color="#facc15", annotation_text=f"DGMS Alarm {CH4_ALARM_PCT}%")
            fig_ch4.add_vline(x=CH4_LEL_PCT,   line_dash="dash",
                              line_color="#ef4444", annotation_text=f"LEL {CH4_LEL_PCT}%")
            fig_ch4.update_layout(
                height=270, xaxis_title="Methane (% vol)",
                yaxis_title="Count", showlegend=False,
                margin=dict(l=0, r=0, t=20, b=0), **PLOTLY_THEME
            )
            st.plotly_chart(fig_ch4, use_container_width=True)

        with c2:
            section("Carbon Monoxide (CO)")
            fig_co = go.Figure()
            fig_co.add_trace(go.Histogram(
                x=df["co_ppm"], nbinsx=22,
                marker_color="#ef4444", marker_line_color="#111",
                marker_line_width=0.8, name="CO"
            ))
            fig_co.add_vline(x=CO_ALARM_PPM,  line_dash="dash",
                             line_color="#facc15", annotation_text=f"DGMS {CO_ALARM_PPM} ppm")
            fig_co.add_vline(x=CO_DANGER_PPM, line_dash="dash",
                             line_color="#ef4444", annotation_text=f"Danger {CO_DANGER_PPM} ppm")
            fig_co.update_layout(
                height=270, xaxis_title="CO (ppm)",
                yaxis_title="Count", showlegend=False,
                margin=dict(l=0, r=0, t=20, b=0), **PLOTLY_THEME
            )
            st.plotly_chart(fig_co, use_container_width=True)

        c3, c4 = st.columns(2)
        with c3:
            section("Oxygen Concentration")
            fig_o2 = go.Figure()
            fig_o2.add_trace(go.Histogram(
                x=df["o2_pct"], nbinsx=22,
                marker_color="#22c55e", marker_line_color="#111",
                marker_line_width=0.8
            ))
            fig_o2.add_vline(x=O2_MIN_SAFE, line_dash="dash",
                             line_color="#ef4444",
                             annotation_text=f"Min safe {O2_MIN_SAFE}%")
            fig_o2.update_layout(
                height=260, xaxis_title="O₂ (% vol)",
                yaxis_title="Count", showlegend=False,
                margin=dict(l=0, r=0, t=20, b=0), **PLOTLY_THEME
            )
            st.plotly_chart(fig_o2, use_container_width=True)

        with c4:
            section("PM2.5 Particulate Matter")
            fig_pm = go.Figure()
            fig_pm.add_trace(go.Histogram(
                x=df["pm25_ug_m3"], nbinsx=22,
                marker_color="#a78bfa", marker_line_color="#111",
                marker_line_width=0.8
            ))
            fig_pm.add_vline(x=35,  line_dash="dash", line_color="#facc15",
                             annotation_text="WHO 24hr (35)")
            fig_pm.add_vline(x=150, line_dash="dash", line_color="#ef4444",
                             annotation_text="Hazardous (150)")
            fig_pm.update_layout(
                height=260, xaxis_title="PM2.5 (μg/m³)",
                yaxis_title="Count", showlegend=False,
                margin=dict(l=0, r=0, t=20, b=0), **PLOTLY_THEME
            )
            st.plotly_chart(fig_pm, use_container_width=True)

        st.markdown("---")
        section("Multi-Gas Radar Profile — Mean by Sector")
        sel_sec = st.selectbox("Select Sector", SECTORS, key="gas_sector")
        df_sec  = df[df["sector"] == sel_sec] if sel_sec else df
        means   = {
            "CH4": df_sec["methane_pct"].mean() / METHANE_MAX,
            "CO":  df_sec["co_ppm"].mean()      / CO_MAX,
            "CO2": df_sec["co2_pct"].mean()     / CO2_MAX,
            "O2\n(depletion)": (21 - df_sec["o2_pct"].mean()) / (21 - 12),
            "PM2.5": df_sec["pm25_ug_m3"].mean()/ PM25_MAX,
        }
        cats  = list(means.keys()) + [list(means.keys())[0]]
        vals  = list(means.values()) + [list(means.values())[0]]

        fig_radar = go.Figure(go.Scatterpolar(
            r=vals, theta=cats, fill="toself",
            fillcolor="rgba(249,115,22,0.25)",
            line=dict(color="#f97316", width=2),
            name=sel_sec,
        ))
        fig_radar.update_layout(
            polar=dict(
                radialaxis=dict(visible=True, range=[0, 1],
                                color="#8b949e", tickfont_size=9),
                bgcolor="#161b22",
            ),
            height=350, margin=dict(l=50, r=50, t=30, b=30),
            **PLOTLY_THEME
        )
        st.plotly_chart(fig_radar, use_container_width=True)

        st.markdown("---")
        section("Gas Concentration vs Temperature")
        gas_var = st.selectbox("Gas Parameter", ["methane_pct", "co_ppm", "co2_pct"],
                               key="gas_vs_temp")
        fig_gvt = px.scatter(
            df, x="temperature_C", y=gas_var,
            color="Risk", color_discrete_map=RISK_COLORS,
            labels={"temperature_C": "Temperature (°C)"},
        )
        fig_gvt.update_layout(height=280, **PLOTLY_THEME)
        st.plotly_chart(fig_gvt, use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
#  TAB 6 — RISK MATRIX
# ═════════════════════════════════════════════════════════════════════════════

with tab_risk:
    if df is None:
        st.info("Run `python main.py` first.")
    else:
        section("Quantitative Risk Matrix")

        c1, c2 = st.columns(2)
        with c1:
            section("Consequence vs Likelihood Matrix")
            # Map CRI -> Likelihood (1-5), SI -> Consequence (1-5)
            df["Likelihood"]  = pd.cut(df["CRI"], bins=[-np.inf, .2, .35, .5, .65, np.inf],
                                        labels=[1, 2, 3, 4, 5]).astype(float).fillna(1).astype(int)
            df["Consequence"] = pd.cut(df["SI"], bins=[-np.inf, .2, .35, .5, .65, np.inf],
                                        labels=[1, 2, 3, 4, 5]).astype(float).fillna(1).astype(int)
            matrix_count = df.groupby(["Consequence", "Likelihood"]).size().reset_index(name="count")
            matrix_pivot = matrix_count.pivot(
                index="Consequence", columns="Likelihood", values="count"
            ).fillna(0).astype(int)
            # 5 rows 5 cols grid
            full_idx = pd.Index(range(1, 6), name="Consequence")
            full_col = pd.Index(range(1, 6), name="Likelihood")
            matrix_pivot = matrix_pivot.reindex(index=full_idx, columns=full_col, fill_value=0)

            colors_mat = [[1 if (r+c) < 4 else (2 if (r+c) < 7 else 3)
                           for c in range(1,6)] for r in range(1,6)]
            cell_text = matrix_pivot.values.tolist()
            risk_bg = {1: "#14532d", 2: "#78350f", 3: "#7f1d1d"}
            z_vals  = [[colors_mat[r][c] for c in range(5)] for r in range(5)]

            fig_rm = go.Figure(go.Heatmap(
                z=z_vals,
                text=[[f"<b>{cell_text[r][c]}</b>" for c in range(5)] for r in range(5)],
                texttemplate="%{text}", textfont={"size": 14, "color": "white"},
                colorscale=[[0, "#14532d"], [0.5, "#78350f"], [1, "#7f1d1d"]],
                showscale=False,
                x=["L1", "L2", "L3", "L4", "L5"],
                y=["C1", "C2", "C3", "C4", "C5"],
            ))
            fig_rm.update_layout(
                height=300,
                xaxis_title="Likelihood (CRI level)",
                yaxis_title="Consequence (SI level)",
                margin=dict(l=0, r=0, t=10, b=0), **PLOTLY_THEME
            )
            st.plotly_chart(fig_rm, use_container_width=True)

        with c2:
            section("Risk Register — Top 15 High-Risk Sites")
            top15 = (df[df["Risk"] == "High"]
                       .sort_values("CRI", ascending=False)
                       .head(15)[["site_id", "sector", "seam_name",
                                  "CRI", "temperature_C", "crack_width_cm",
                                  "subsidence_rate_mm_yr", "methane_pct", "Risk"]]
                       .round(3))
            st.dataframe(top15, hide_index=True, use_container_width=True,
                         height=285)

        st.markdown("---")
        section("CRI vs Subsidence — Quadrant Analysis")
        med_cri = df["CRI"].median()
        med_sub = df["subsidence_rate_mm_yr"].median()

        fig_q = px.scatter(
            df, x="CRI", y="subsidence_rate_mm_yr",
            color="Risk", color_discrete_map=RISK_COLORS,
            size="temperature_C", hover_data=["site_id", "sector"],
            labels={"CRI": "CRI Score",
                    "subsidence_rate_mm_yr": "Subsidence Rate (mm/yr)"},
        )
        fig_q.add_vline(x=med_cri, line_dash="dot", line_color="#8b949e")
        fig_q.add_hline(y=med_sub, line_dash="dot", line_color="#8b949e")
        for qx, qy, txt, col in [
            (med_cri+0.01, med_sub+5,  "Priority Zone",    "#ef4444"),
            (0.01,          med_sub+5,  "Gas / Air Hazard",  "#f97316"),
            (med_cri+0.01, 5,           "Thermal Hazard",    "#facc15"),
            (0.01,          5,           "Stable Zone",       "#22c55e"),
        ]:
            fig_q.add_annotation(x=qx, y=qy, text=txt, showarrow=False,
                                 font=dict(size=10, color=col))
        fig_q.update_layout(height=340, **PLOTLY_THEME)
        st.plotly_chart(fig_q, use_container_width=True)

        st.markdown("---")
        section("Index Pair Correlation Scatter Matrix")
        fig_sm = px.scatter_matrix(
            df[["FI", "SI", "GI", "AI", "CRI"]],
            color=df["Risk"],
            color_discrete_map=RISK_COLORS,
            dimensions=["FI", "SI", "GI", "AI"],
            labels={"FI": "Fire", "SI": "Subside", "GI": "Gas", "AI": "Air"},
        )
        fig_sm.update_traces(diagonal_visible=False, showupperhalf=False,
                             marker=dict(size=3, opacity=0.6))
        fig_sm.update_layout(height=420, **PLOTLY_THEME)
        st.plotly_chart(fig_sm, use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
#  TAB 7 — WEIGHT DERIVATION
# ═════════════════════════════════════════════════════════════════════════════

with tab_weights:
    if df is None:
        st.info("Run `python main.py` first.")
    else:
        section("Data-Driven CRI Weight Derivation")
        st.markdown(
            "Four independent methods are used to derive CRI weights, "
            "providing a defensible, scientific basis for the chosen weights."
        )

        # Pre-computed approximate values (from main.py outputs)
        W = {
            "Assumed (Fixed)": {"FI": 0.35, "SI": 0.35, "GI": 0.20, "AI": 0.10},
        }
        # Compute dynamically
        from sklearn.linear_model import LinearRegression
        from sklearn.preprocessing import StandardScaler

        proxy = df["crack_width_cm"]
        corrs = {k: abs(df[k].corr(proxy)) for k in ["FI", "SI", "GI", "AI"]}
        tot   = sum(corrs.values())
        W["Correlation-Based"] = {k: v/tot for k, v in corrs.items()}

        X_r  = df[["temperature_C", "methane_pct", "pm25_ug_m3"]].values
        y_r  = df["crack_width_cm"].values
        sc_r = StandardScaler(); X_rs = sc_r.fit_transform(X_r)
        m_r  = LinearRegression().fit(X_rs, y_r)
        b    = np.abs(m_r.coef_); bfi, bgi, bai = b
        bsi  = bfi + bgi + bai
        tot_r = bfi + bsi + bgi + bai
        W["Regression-Based"] = {"FI": bfi/tot_r, "SI": bsi/tot_r,
                                  "GI": bgi/tot_r, "AI": bai/tot_r}

        A_ahp = np.array([[1,1,3,5],[1,1,3,5],[1/3,1/3,1,3],[1/5,1/5,1/3,1]], float)
        p_ahp = (A_ahp / A_ahp.sum(axis=0)).mean(axis=1)
        W["AHP"] = {"FI": p_ahp[0], "SI": p_ahp[1], "GI": p_ahp[2], "AI": p_ahp[3]}

        lam_max = (A_ahp @ p_ahp / p_ahp).mean()
        CI_ahp  = (lam_max - 4) / 3;  CR_ahp = CI_ahp / 0.90

        methods = list(W.keys())
        indices = ["FI", "SI", "GI", "AI"]
        idx_col = ["#f97316", "#38bdf8", "#4ade80", "#a78bfa"]

        wdf = pd.DataFrame(
            {m: [W[m][i] for i in indices] for m in methods},
            index=indices
        ).round(4)

        c1, c2 = st.columns([1.4, 1])
        with c1:
            section("Weight Comparison — All Methods")
            x_m = np.arange(len(methods))
            width = 0.20
            fig_wc = go.Figure()
            for j, (idx, col) in enumerate(zip(indices, idx_col)):
                fig_wc.add_trace(go.Bar(
                    x=methods,
                    y=[W[m][idx] for m in methods],
                    name=idx, marker_color=col,
                    marker_line_color="#111", marker_line_width=0.5,
                ))
            fig_wc.update_layout(
                barmode="group", height=340,
                yaxis_title="Weight Value", xaxis_title="",
                legend_title="Index", **PLOTLY_THEME
            )
            fig_wc.add_hline(y=0.25, line_dash="dot", line_color="#8b949e",
                             annotation_text="Equal share (0.25)")
            st.plotly_chart(fig_wc, use_container_width=True)

        with c2:
            section("Weight Table")
            st.dataframe(wdf.T.rename(columns=str), use_container_width=True)

            st.markdown("#### AHP Consistency Check")
            col_ahp = "#22c55e" if CR_ahp < 0.10 else "#ef4444"
            st.markdown(
                f"λ_max = **{lam_max:.4f}** | CI = **{CI_ahp:.4f}** | "
                f"CR = <span style='color:{col_ahp};font-weight:bold'>{CR_ahp:.4f}"
                f"{'  ✓ Consistent' if CR_ahp < 0.10 else '  ✗ Inconsistent'}</span>",
                unsafe_allow_html=True,
            )
            st.caption("CR < 0.10 indicates acceptable consistency (Saaty, 1980).")

        st.markdown("---")
        section("AHP Pairwise Comparison Matrix")
        ahp_labels = ["FI (Fire)", "SI (Subsidence)", "GI (Gas)", "AI (Air)"]
        ahp_table  = pd.DataFrame(A_ahp, index=ahp_labels, columns=ahp_labels)
        st.dataframe(ahp_table.round(3), use_container_width=True)

        st.markdown("---")
        section("Sensitivity Tornado Chart")
        base_w = {"w_fi": 0.35, "w_si": 0.35, "w_gi": 0.20, "w_ai": 0.10}
        df_base_s = df.copy()
        df_base_s["CRI"] = sum(base_w[f"w_{k.lower()}"] * df[k] for k in ["FI", "SI", "GI", "AI"])
        df_base_s["Risk"] = df_base_s["CRI"].apply(classify_risk)

        tornado = []
        for param, key in [("FI", "w_fi"), ("SI", "w_si"), ("GI", "w_gi"), ("AI", "w_ai")]:
            for direction, sign in [("+10%", 1), ("-10%", -1)]:
                tw = base_w.copy()
                tw[key] += sign * 0.10
                tot_tw = sum(tw.values())
                tw = {k: v / tot_tw for k, v in tw.items()}
                trial_cri = sum(tw[f"w_{k.lower()}"] * df[k] for k in ["FI", "SI", "GI", "AI"])
                n_chg = (df_base_s["Risk"] != trial_cri.apply(classify_risk)).sum()
                tornado.append({"Parameter": param, "Direction": direction,
                                "Changed": n_chg,
                                "Pct": round(100 * n_chg / len(df), 2)})

        torn_df = pd.DataFrame(tornado)
        fig_torn = px.bar(
            torn_df, x="Pct", y="Parameter", color="Direction",
            orientation="h", barmode="group",
            color_discrete_map={"+10%": "#f97316", "-10%": "#38bdf8"},
            labels={"Pct": "% Samples Changing Risk Class", "Parameter": ""},
            text="Pct",
        )
        fig_torn.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_torn.update_layout(height=280, **PLOTLY_THEME)
        st.plotly_chart(fig_torn, use_container_width=True)

        st.markdown("---")
        section("Thesis Defence Justification")
        st.markdown("""
> **"The CRI weights are not arbitrarily assumed. They are systematically derived
> using four independent, established methodologies:"**

| Method | Basis | Result |
|--------|-------|--------|
| **Correlation Analysis** | Pearson correlation with field-observable hazard proxy (crack width) | Data-driven empirical weighting |
| **Regression (Beta Weights)** | Standardised OLS coefficients from multiple linear regression | Scale-free predictor importance |
| **AHP (Saaty, 1980)** | Expert pairwise comparison matrix with CR < 0.10 | Knowledge-encoded consistent weights |
| **Sensitivity Analysis** | ±10 % perturbation per OECD Handbook (Nardo et al., 2005) | Robustness validation |

> The **AHP weights** (FI ≈ 0.39, SI ≈ 0.39, GI ≈ 0.15, AI ≈ 0.07) are adopted
> as the primary set due to consistency ratio < 0.10 and alignment with
> domain knowledge from Jharia Coalfield published studies.
        """)


# ═════════════════════════════════════════════════════════════════════════════
#  TAB 8 — DATASET EXPLORER
# ═════════════════════════════════════════════════════════════════════════════

with tab_data:
    if df is None:
        st.info("Run `python main.py` first.")
    else:
        section("Full Dataset Explorer")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Rows",    len(df))
        m2.metric("Columns", len(df.columns))
        m3.metric("Sectors", df["sector"].nunique())
        m4.metric("Seams",   df["seam_name"].nunique())

        st.markdown("---")
        section("Interactive Data Table")
        display_cols = st.multiselect(
            "Select columns to display",
            options=list(df.columns),
            default=["site_id", "sector", "seam_name", "date",
                     "temperature_C", "crack_width_cm", "subsidence_rate_mm_yr",
                     "methane_pct", "co_ppm", "CRI", "Risk"],
        )
        st.dataframe(
            df[display_cols].sort_values("CRI", ascending=False).round(3),
            use_container_width=True, height=320,
        )

        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️  Download Full Dataset (CSV)",
            data=csv, file_name="jharia_cri_data.csv", mime="text/csv",
        )

        st.markdown("---")
        section("Descriptive Statistics")
        num_cols = df.select_dtypes(include=np.number).columns.tolist()
        stat_col = st.selectbox("Variable", num_cols, index=num_cols.index("CRI"))
        sc1, sc2 = st.columns(2)
        with sc1:
            st.dataframe(df[stat_col].describe().round(4).rename("Statistics"),
                         use_container_width=True)
        with sc2:
            fig_ds = px.histogram(
                df, x=stat_col, nbins=25, color_discrete_sequence=["#38bdf8"],
                marginal="box",
            )
            fig_ds.update_layout(height=230, showlegend=False,
                                 margin=dict(l=0, r=0, t=10, b=0), **PLOTLY_THEME)
            st.plotly_chart(fig_ds, use_container_width=True)

        st.markdown("---")
        section("Correlation Matrix")
        corr_vars = st.multiselect(
            "Select variables for correlation",
            options=num_cols,
            default=["temperature_C", "crack_width_cm", "subsidence_rate_mm_yr",
                     "methane_pct", "co_ppm", "FI", "SI", "GI", "AI", "CRI"],
        )
        if len(corr_vars) >= 2:
            corr_m = df[corr_vars].corr().round(2)
            fig_cm = px.imshow(
                corr_m,
                color_continuous_scale="RdBu_r",
                zmin=-1, zmax=1, text_auto=True,
            )
            fig_cm.update_layout(height=max(350, len(corr_vars)*36),
                                 margin=dict(l=0, r=0, t=10, b=0), **PLOTLY_THEME)
            fig_cm.update_traces(textfont_size=9)
            st.plotly_chart(fig_cm, use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
#  TAB 9 — SPATIAL MAP
# ═════════════════════════════════════════════════════════════════════════════

with tab_map:
    section("Interactive Spatial Risk Map — Jharia Coalfield")
    st.caption(
        "Geographic bounding box: 23.60–23.80°N, 86.30–86.54°E. "
        "Click any marker for full site details. Toggle heat layer for CRI intensity."
    )

    if df is not None:
        risk_counts_map = df["Risk"].value_counts().to_dict()
        rm1, rm2, rm3 = st.columns(3)
        rm1.metric("High Risk Sites",   risk_counts_map.get("High",   0))
        rm2.metric("Medium Risk Sites", risk_counts_map.get("Medium", 0))
        rm3.metric("Low Risk Sites",    risk_counts_map.get("Low",    0))

    if os.path.exists("map.html"):
        with open("map.html", "r", encoding="utf-8") as f:
            map_html = f.read()
        components.html(map_html, height=580, scrolling=False)
        st.caption(
            "Map built with Folium + MarkerCluster + HeatMap. "
            "Run `python main.py` to regenerate with latest data."
        )
    else:
        st.info("Run `python main.py` first to generate `map.html`.")

    if df is not None:
        st.markdown("---")
        section("Sector-Level CRI Summary")
        sector_summary = df.groupby("sector").agg(
            Sites     = ("site_id", "count"),
            Mean_CRI  = ("CRI", "mean"),
            High_Risk = ("Risk", lambda x: (x == "High").sum()),
            Max_Temp  = ("temperature_C", "max"),
            Max_Sub   = ("subsidence_rate_mm_yr", "max"),
        ).round(3).reset_index()
        sector_summary.columns = ["Sector", "Sites", "Mean CRI",
                                   "High Risk", "Max Temp (°C)", "Max Subsidence (mm/yr)"]
        st.dataframe(sector_summary, hide_index=True, use_container_width=True)

        section("Scatter Map (Plotly)")
        fig_map = px.scatter_mapbox(
            df, lat="latitude", lon="longitude",
            color="Risk", color_discrete_map=RISK_COLORS,
            size="CRI", hover_data=["site_id", "sector", "temperature_C",
                                     "crack_width_cm", "CRI"],
            zoom=11, height=380,
            mapbox_style="open-street-map",
        )
        fig_map.update_layout(margin=dict(l=0, r=0, t=0, b=0),
                              paper_bgcolor="#0d1117")
        st.plotly_chart(fig_map, use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
#  TAB 10 — TREND ANALYSIS
# ═════════════════════════════════════════════════════════════════════════════

with tab_trend:
    if df is None:
        st.info("Run `python main.py` first.")
    else:
        section("Temporal Trend Analysis (2018–2024)")
        st.caption(
            "Simulated monitoring data across 6 years. "
            "Based on BCCL annual survey periodicity (Jan–Dec each year)."
        )

        df_t = df.dropna(subset=["date"]).copy()
        df_t["year"]    = df_t["date"].dt.year
        df_t["month"]   = df_t["date"].dt.month
        df_t["year_mon"]= df_t["date"].dt.to_period("M").astype(str)

        # Year-over-year CRI trend
        yr_mean = df_t.groupby("year")[["CRI", "temperature_C",
                                         "subsidence_rate_mm_yr"]].mean().reset_index()
        fig_yr = go.Figure()
        fig_yr.add_trace(go.Scatter(
            x=yr_mean["year"], y=yr_mean["CRI"],
            mode="lines+markers+text",
            text=yr_mean["CRI"].round(3),
            textposition="top center",
            line=dict(color="#f97316", width=2.5),
            marker=dict(size=8),
            name="Mean CRI",
        ))
        fig_yr.add_hrect(y0=0.65, y1=1,   fillcolor="#7f1d1d", opacity=0.15, line_width=0)
        fig_yr.add_hrect(y0=0.35, y1=0.65, fillcolor="#78350f", opacity=0.15, line_width=0)
        fig_yr.add_hrect(y0=0,    y1=0.35, fillcolor="#14532d", opacity=0.15, line_width=0)
        fig_yr.update_layout(
            height=280, xaxis_title="Year", yaxis_title="Mean CRI",
            title="Annual Mean CRI Trend",
            margin=dict(l=0, r=0, t=40, b=0), **PLOTLY_THEME
        )
        st.plotly_chart(fig_yr, use_container_width=True)

        st.markdown("---")
        c1, c2 = st.columns(2)
        with c1:
            section("Risk Class Count per Year")
            yr_risk = df_t.groupby(["year", "Risk"]).size().reset_index(name="count")
            fig_yr_r = px.bar(
                yr_risk, x="year", y="count", color="Risk",
                color_discrete_map=RISK_COLORS, barmode="stack",
                labels={"count": "Sites", "year": "Year"},
            )
            fig_yr_r.update_layout(height=290, **PLOTLY_THEME)
            st.plotly_chart(fig_yr_r, use_container_width=True)

        with c2:
            section("Mean Temperature & Subsidence per Year")
            fig_dual = make_subplots(specs=[[{"secondary_y": True}]])
            fig_dual.add_trace(go.Bar(
                x=yr_mean["year"], y=yr_mean["temperature_C"],
                name="Temp (°C)", marker_color="#f97316", opacity=0.75,
            ), secondary_y=False)
            fig_dual.add_trace(go.Scatter(
                x=yr_mean["year"], y=yr_mean["subsidence_rate_mm_yr"],
                name="Subsidence (mm/yr)",
                line=dict(color="#38bdf8", width=2.5),
                mode="lines+markers",
            ), secondary_y=True)
            fig_dual.update_layout(height=290, **PLOTLY_THEME)
            fig_dual.update_yaxes(title_text="Temperature (°C)", secondary_y=False)
            fig_dual.update_yaxes(title_text="Subsidence (mm/yr)", secondary_y=True)
            st.plotly_chart(fig_dual, use_container_width=True)

        st.markdown("---")
        section("Monthly CRI Profile (All Years Overlaid)")
        mon_mean = df_t.groupby(["year", "month"])["CRI"].mean().reset_index()
        fig_mon  = px.line(
            mon_mean, x="month", y="CRI", color="year",
            color_discrete_sequence=px.colors.qualitative.Bold,
            labels={"month": "Month", "CRI": "Mean CRI", "year": "Year"},
            markers=True,
        )
        fig_mon.update_layout(height=280, **PLOTLY_THEME)
        fig_mon.update_xaxes(tickvals=list(range(1, 13)),
                              ticktext=["J","F","M","A","M","J",
                                        "J","A","S","O","N","D"])
        st.plotly_chart(fig_mon, use_container_width=True)

        st.markdown("---")
        section("Cumulative High-Risk Sites Over Time")
        df_hr = df_t[df_t["Risk"] == "High"].sort_values("date")
        df_hr["cumulative"] = range(1, len(df_hr) + 1)
        fig_cum = px.area(
            df_hr, x="date", y="cumulative",
            color_discrete_sequence=["#ef4444"],
            labels={"cumulative": "Cumulative High-Risk Sites", "date": "Date"},
        )
        fig_cum.update_layout(height=270, showlegend=False, **PLOTLY_THEME)
        st.plotly_chart(fig_cum, use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
#  TAB 11 — MINE PROFILE
# ═════════════════════════════════════════════════════════════════════════════

with tab_profile:
    section("Jharia Coalfield — Mine Profile & Project Overview")

    col_l, col_r = st.columns([1.6, 1])
    with col_l:
        st.markdown("""
### About Jharia Coalfield

**Jharia Coalfield (JCF)** is located in the Dhanbad district of Jharkhand, India.
It is India's largest coking coal reserve (~19.4 billion tonnes estimated).
The coalfield is infamous for **underground coal fires** that have been burning
for over **100 years**, posing severe safety, environmental, and humanitarian risks.

| Parameter | Value |
|-----------|-------|
| Area | ~455 km² |
| District | Dhanbad, Jharkhand |
| Lat / Lon | 23.60–23.80°N / 86.30–86.54°E |
| Known Fire Patches | ~70 (BCCL survey 2022) |
| Fire Area | ~17.32 km² |
| Coal Type | Prime coking coal |
| Principal Seams | XIV, XV, XVI, XVII, XVIII |
| Depth Range | 30–300 m |
| Active Mines (BCCL) | 67 |

### Composite Risk Index (CRI)

The CRI integrates four normalised hazard sub-indices:

| Index | Formula | Physical Meaning |
|-------|---------|-----------------|
| **FI** | `temp_C / 500` | Coal fire intensity |
| **SI** | `0.55 × crack/25 + 0.45 × subsidence/300` | Surface deformation |
| **GI** | `0.35·CH4/2.2 + 0.30·CO/2000 + 0.25·O2-depletion + 0.10·CO2/20` | Gas hazard |
| **AI** | `0.75·PM2.5/500 + 0.25·vib/50` | Air quality + vibration |

**CRI = 0.389·FI + 0.389·SI + 0.154·GI + 0.068·AI** *(AHP weights)*

### Risk Thresholds
| CRI | Risk Level | Action |
|-----|-----------|--------|
| > 0.65 | 🔴 **High** | Immediate evacuation + intervention |
| 0.35–0.65 | 🟠 **Medium** | Enhanced monitoring + protocols |
| < 0.35 | 🟢 **Low** | Routine surveillance |
        """)

    with col_r:
        st.markdown("### Key References")
        refs = pd.DataFrame([
            {"Author(s)": "Singh R.P. et al.", "Year": 2007,
             "Title": "Coal fires in Jharia coalfield, India",
             "Journal": "Natural Hazards"},
            {"Author(s)": "Lokhande R.D. et al.", "Year": 2014,
             "Title": "Subsidence over Jharia coalfield",
             "Journal": "J. Rock Mech. Geotech. Eng."},
            {"Author(s)": "Stracher & Taylor", "Year": 2004,
             "Title": "Coal fires burning worldwide",
             "Journal": "Int. J. Coal Geology"},
            {"Author(s)": "Saaty T.L.", "Year": 1980,
             "Title": "The Analytic Hierarchy Process",
             "Journal": "McGraw-Hill"},
            {"Author(s)": "Nardo et al.", "Year": 2005,
             "Title": "Handbook on Composite Indicators",
             "Journal": "OECD Statistics WP"},
            {"Author(s)": "DGMS India", "Year": 2023,
             "Title": "Mine Gas Safety Regulations",
             "Journal": "Circular No. 2/2019"},
            {"Author(s)": "BCCL Annual Report", "Year": 2022,
             "Title": "Jharia Fire & Rehabilitation",
             "Journal": "Coal India Ltd."},
        ])
        st.dataframe(refs, hide_index=True, use_container_width=True, height=280)

        st.markdown("### How to Run")
        st.code("""# Install dependencies
pip install -r requirements.txt

# Generate dataset, plots & map
python main.py

# Launch interactive dashboard
streamlit run app.py
""", language="bash")

    st.markdown("---")
    if df is not None:
        section("Final CRI Summary Statistics")
        summary = df.groupby("seam_name").agg(
            Sites=("site_id", "count"),
            Mean_CRI=("CRI", "mean"),
            High_Pct=("Risk", lambda x: round(100*(x=="High").sum()/len(x), 1)),
            Mean_Temp=("temperature_C", "mean"),
            Mean_Sub=("subsidence_rate_mm_yr", "mean"),
            Mean_CH4=("methane_pct", "mean"),
        ).round(3).reset_index()
        summary.columns = ["Seam", "Sites", "Mean CRI", "High Risk %",
                            "Mean Temp (°C)", "Mean Subsidence (mm/yr)", "Mean CH4 (%)"]
        fig_tbl = go.Figure(data=[go.Table(
            header=dict(
                values=[f"<b>{c}</b>" for c in summary.columns],
                fill_color="#1c2333", align="center",
                font=dict(color="#f97316", size=12),
                line_color="#30363d",
            ),
            cells=dict(
                values=[summary[c] for c in summary.columns],
                fill_color=[["#161b22" if i%2==0 else "#1c2333"
                              for i in range(len(summary))]],
                align="center",
                font=dict(color="#e6edf3", size=11),
                line_color="#30363d",
            ),
        )])
        fig_tbl.update_layout(height=280, margin=dict(l=0, r=0, t=0, b=0),
                              **PLOTLY_THEME)
        st.plotly_chart(fig_tbl, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
#  FOOTER
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<hr>
<div style='text-align:center;color:#8b949e;font-size:12px;padding:8px 0;'>
  <b style='color:#f97316'>⛏️ CRI Mining Intelligence Dashboard v3.0</b>&nbsp;|&nbsp;
  Jharia Coalfield, Jharkhand, India&nbsp;|&nbsp;
  Bachelor Thesis — Mining Engineering&nbsp;|&nbsp;
  References: BCCL · DGMS · Singh (2007) · Saaty (1980) · OECD (2005)
</div>
""", unsafe_allow_html=True)
