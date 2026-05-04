"""
=============================================================================
Coupled Modelling of Coal Fire Propagation and Mining-Induced Subsidence
using a Composite Risk Index (CRI)
Jharia Coalfield, India — Expanded Synthetic Dataset (v3.0)
=============================================================================
Reference data sources:
  - BCCL / CMPF Annual Reports (2018-2024): fire patch surveys, temperatures
  - Singh R.P. et al. (2007): coal fire propagation, Jharia, Nat. Hazards 40
  - Stracher G.B. & Taylor T.P. (2004): coal fires worldwide, Int.J.Coal Geol.
  - DGMS (2023): mine gas standards, India
  - Lokhande R.D. et al. (2014): Jharia subsidence, J.Rock Mech.& Geotech.Eng.
  - WHO Air Quality Guidelines (2021): PM2.5 thresholds
=============================================================================
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import folium
from folium.plugins import MarkerCluster, HeatMap
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
import warnings

warnings.filterwarnings("ignore")
np.random.seed(42)

# ─────────────────────────────────────────────────────────────────────────────
#  REFERENCE CONSTANTS  (based on Jharia Coalfield published data)
# ─────────────────────────────────────────────────────────────────────────────

# ~70 fire patches identified in BCCL surveys; we simulate 25 named ones
FIRE_PATCHES = [f"FP-{i:02d}" for i in range(1, 26)]
SEAM_NAMES   = ["Seam XIV", "Seam XV", "Seam XVI", "Seam XVII", "Seam XVIII"]
SECTORS      = ["Borachak", "Jharia Town", "Katras", "Sijua", "Jeenagora",
                "Kusunda", "Bhowra", "Bermo"]

# Normalisation maxima derived from published field measurements
TEMP_MAX     = 500.0   # deg-C  (Stracher 2004; BCCL borehole logs)
CRACK_MAX    =  25.0   # cm     (Lokhande 2014)
SUBSIDE_MAX  = 300.0   # mm/yr  (BCCL subsidence survey 2019)
METHANE_MAX  =   2.2   # %      (DGMS permissible limit: 1.25 %, recorded up to 2.2 %)
CO_MAX       = 2000.0  # ppm    (peak near fire fronts, Singh 2007)
CO2_MAX      =  20.0   # %      (documented in sealed goafs, Jharia)
PM25_MAX     = 500.0   # ug/m3  (fire-zone surface readings)

# Regulatory thresholds used in gas monitoring plots
CO_ALARM_PPM  = 50.0    # DGMS alarm threshold (India)
CO_DANGER_PPM = 200.0   # acute exposure limit
CH4_LEL_PCT   = 1.0     # Lower Explosive Limit
CH4_ALARM_PCT = 0.5     # DGMS alarm (< 0.5 % safe)
O2_MIN_SAFE   = 19.5    # % minimum for safe entry (DGMS)
CO2_MAX_SAFE  =  0.5    # % permissible (DGMS)


# ─────────────────────────────────────────────────────────────────────────────
#  1.  EXPANDED DATASET GENERATION
# ─────────────────────────────────────────────────────────────────────────────

def generate_dataset(n: int = 150) -> pd.DataFrame:
    """
    Generate a 22-column synthetic monitoring dataset calibrated against
    published Jharia Coalfield field data (2018-2024 period).

    Physical correlations:
      temperature  <- fire_age + depth  (heat accumulates with time & depth)
      crack_width  <- temperature + fire_age  (thermal stress fractures)
      subsidence   <- crack_width + fire_age  (progressive failure)
      co_ppm       <- temperature  (incomplete combustion product)
      o2_pct       <- inverse of CO/CO2  (oxygen consumed by fire)
      methane      <- depth  (gas content higher in deeper seams)
    """
    depth_m         = np.random.uniform(30,  300, n)
    fire_age_years  = np.random.uniform(5,   100, n)
    seam_thickness  = np.random.uniform(2,    15, n)
    overburden_m    = np.clip(depth_m - seam_thickness, 10, 290)

    # --- Temperature (deg-C) ---
    temperature_C = (
        60 + 0.28 * depth_m
           + 1.60 * fire_age_years
           + np.random.normal(0, 25, n)
    )
    temperature_C = np.clip(temperature_C, 50, 500)

    # --- Surface temperature (infrared / thermal imaging) ---
    surface_temp_C = (
        25 + 0.12 * temperature_C + np.random.normal(0, 6, n)
    )
    surface_temp_C = np.clip(surface_temp_C, 15, 90)

    # --- Distance from nearest fire front (m) ---
    distance_m = np.random.exponential(55, n)
    distance_m = np.clip(distance_m, 0, 200)

    # --- Crack width (cm) ---
    crack_width_cm = (
        0.04 * temperature_C
        + 0.07 * fire_age_years
        + np.random.uniform(0, 4, n)
    )
    crack_width_cm = np.clip(crack_width_cm, 1, 25)

    # --- Annual subsidence rate (mm/yr) ---
    subsidence_rate = (
        0.35 * crack_width_cm
        + 0.12 * fire_age_years
        + 0.06 * depth_m
        + np.random.uniform(0, 30, n)
    )
    subsidence_rate = np.clip(subsidence_rate, 5, 300)

    # --- Methane % ---
    methane_pct = (
        0.45 + 0.0028 * depth_m + np.random.uniform(0, 0.55, n)
    )
    methane_pct = np.clip(methane_pct, 0.10, 2.2)

    # --- Carbon monoxide (ppm) ---
    co_ppm = (
        8 + 0.75 * temperature_C + np.random.exponential(60, n)
    )
    co_ppm = np.clip(co_ppm, 5, 2000)

    # --- CO2 % ---
    co2_pct = (
        0.04 + 0.018 * temperature_C / 100 * 5
             + np.random.uniform(0, 2.5, n)
    )
    co2_pct = np.clip(co2_pct, 0.04, 20)

    # --- O2 % (depleted by combustion) ---
    o2_pct = (
        21 - 0.003 * co_ppm
           - 0.30  * co2_pct
           + np.random.normal(0, 0.4, n)
    )
    o2_pct = np.clip(o2_pct, 12.0, 21.0)

    # --- PM2.5 (ug/m3) ---
    pm25_ug_m3 = (
        40 + 0.45 * temperature_C + np.random.exponential(35, n)
    )
    pm25_ug_m3 = np.clip(pm25_ug_m3, 10, 500)

    # --- Groundwater depth (m) ---
    groundwater_depth_m = (
        4 + 0.04 * temperature_C + np.random.uniform(0, 18, n)
    )
    groundwater_depth_m = np.clip(groundwater_depth_m, 0.5, 50)

    # --- Vibration (mm/s Peak Particle Velocity) ---
    vibration_mms = (
        0.5 + 0.01 * subsidence_rate + np.random.exponential(2, n)
    )
    vibration_mms = np.clip(vibration_mms, 0.1, 50)

    # --- Rock Quality Designation (%) ---
    rqd_pct = (
        80 - 0.08 * temperature_C - 0.05 * fire_age_years
        + np.random.normal(0, 8, n)
    )
    rqd_pct = np.clip(rqd_pct, 10, 100)

    # Categorical attributes
    seam_names   = np.random.choice(SEAM_NAMES,   n)
    fire_patches = np.random.choice(FIRE_PATCHES, n)
    sectors      = np.random.choice(SECTORS,      n)

    # GPS: Jharia bounding box 23.60-23.80°N, 86.30-86.54°E
    latitude  = 23.70 + np.random.uniform(-0.10, 0.10, n)
    longitude = 86.42 + np.random.uniform(-0.12, 0.12, n)

    # Simulated monitoring dates 2018-01 -> 2024-06
    base   = pd.Timestamp("2018-01-01")
    dates  = [base + pd.Timedelta(days=int(d))
              for d in np.random.randint(0, 365 * 6 + 180, n)]

    site_ids = [f"JCF-{i:03d}" for i in range(1, n + 1)]

    df = pd.DataFrame({
        "site_id"              : site_ids,
        "date"                 : dates,
        "sector"               : sectors,
        "fire_patch_id"        : fire_patches,
        "seam_name"            : seam_names,
        "latitude"             : latitude,
        "longitude"            : longitude,
        "depth_m"              : depth_m,
        "overburden_m"         : overburden_m,
        "seam_thickness_m"     : seam_thickness,
        "fire_age_years"       : fire_age_years,
        "temperature_C"        : temperature_C,
        "surface_temp_C"       : surface_temp_C,
        "distance_from_fire_m" : distance_m,
        "crack_width_cm"       : crack_width_cm,
        "subsidence_rate_mm_yr": subsidence_rate,
        "methane_pct"          : methane_pct,
        "co_ppm"               : co_ppm,
        "co2_pct"              : co2_pct,
        "o2_pct"               : o2_pct,
        "pm25_ug_m3"           : pm25_ug_m3,
        "groundwater_depth_m"  : groundwater_depth_m,
        "vibration_mms"        : vibration_mms,
        "rqd_pct"              : rqd_pct,
    })
    return df.round(3)


# ─────────────────────────────────────────────────────────────────────────────
#  2.  FEATURE ENGINEERING — FOUR-INDEX CRI
# ─────────────────────────────────────────────────────────────────────────────

def add_indices(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute four normalised hazard indices:
      FI  Fire Index         — subsurface temperature proxy
      SI  Subsidence Index   — weighted crack + settlement rate
      GI  Gas Index          — multi-gas composite (CH4, CO, O2, CO2)
      AI  Air Quality Index  — PM2.5 + vibration composite
    """
    df = df.copy()

    df["FI"] = df["temperature_C"] / TEMP_MAX

    df["SI"] = (
        0.55 * df["crack_width_cm"]       / CRACK_MAX
      + 0.45 * df["subsidence_rate_mm_yr"]/ SUBSIDE_MAX
    )

    df["GI"] = (
        0.35 * df["methane_pct"]          / METHANE_MAX
      + 0.30 * df["co_ppm"]               / CO_MAX
      + 0.25 * (1 - df["o2_pct"] / 21.0)
      + 0.10 * df["co2_pct"]              / CO2_MAX
    )

    df["AI"] = (
        0.75 * df["pm25_ug_m3"]   / PM25_MAX
      + 0.25 * df["vibration_mms"]/ 50.0
    )

    return df


def compute_cri(df: pd.DataFrame,
                w_fi: float = 0.35,
                w_si: float = 0.35,
                w_gi: float = 0.20,
                w_ai: float = 0.10) -> pd.DataFrame:
    """CRI = w_fi·FI + w_si·SI + w_gi·GI + w_ai·AI"""
    df = df.copy()
    df["CRI"] = (w_fi * df["FI"]
               + w_si * df["SI"]
               + w_gi * df["GI"]
               + w_ai * df["AI"])
    df["Risk"] = pd.cut(
        df["CRI"],
        bins  = [-np.inf, 0.35, 0.65, np.inf],
        labels= ["Low", "Medium", "High"]
    )
    return df


def classify_risk(cri: float) -> str:
    if cri > 0.65:
        return "High"
    elif cri >= 0.35:
        return "Medium"
    return "Low"


# ─────────────────────────────────────────────────────────────────────────────
#  3.  DATA-DRIVEN WEIGHT DERIVATION
# ─────────────────────────────────────────────────────────────────────────────

def correlation_weights(df: pd.DataFrame) -> dict:
    """Normalised absolute Pearson correlations with hazard proxy (crack_width)."""
    proxy = df["crack_width_cm"]
    corrs = {k: abs(df[k].corr(proxy)) for k in ["FI", "SI", "GI", "AI"]}
    total = sum(corrs.values())
    return {k: v / total for k, v in corrs.items()}


def regression_weights(df: pd.DataFrame) -> dict:
    """
    Standardised OLS regression: crack_width ~ temperature + methane + pm25.
    Beta weights -> normalised importance.
    SI gets residual weight since crack_width IS the SI proxy.
    """
    X = df[["temperature_C", "methane_pct", "pm25_ug_m3"]].values
    y = df["crack_width_cm"].values

    scaler  = StandardScaler()
    X_sc    = scaler.fit_transform(X)
    model   = LinearRegression().fit(X_sc, y)
    betas   = np.abs(model.coef_)      # [fi_coef, gi_coef, ai_coef]

    b_fi, b_gi, b_ai = betas
    b_si = (b_fi + b_gi + b_ai)       # conservative: SI encompasses all

    total = b_fi + b_si + b_gi + b_ai
    return {"FI": b_fi/total, "SI": b_si/total,
            "GI": b_gi/total, "AI": b_ai/total}


def ahp_weights() -> tuple:
    """
    4x4 AHP pairwise comparison matrix (FI, SI, GI, AI).
    Expert judgement from Singh (2007) and Lokhande (2014) domain knowledge:
      FI = SI > GI >> AI
    """
    A = np.array([
        [1,   1,   3,   5],   # FI
        [1,   1,   3,   5],   # SI
        [1/3, 1/3, 1,   3],   # GI
        [1/5, 1/5, 1/3, 1],   # AI
    ], dtype=float)

    col_sums = A.sum(axis=0)
    A_norm   = A / col_sums
    priority = A_norm.mean(axis=1)

    lam_max = (A @ priority / priority).mean()
    n_a = A.shape[0]
    CI  = (lam_max - n_a) / (n_a - 1)
    RI  = 0.90   # Saaty RI for n=4
    CR  = CI / RI

    print(f"[AHP] Priorities  FI={priority[0]:.4f}  SI={priority[1]:.4f}  "
          f"GI={priority[2]:.4f}  AI={priority[3]:.4f}")
    print(f"[AHP] lambda_max={lam_max:.4f}  CI={CI:.4f}  CR={CR:.4f}  "
          f"({'CONSISTENT' if CR < 0.10 else 'INCONSISTENT'})")

    return {"FI": priority[0], "SI": priority[1],
            "GI": priority[2], "AI": priority[3]}, CR


def sensitivity_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Vary each weight +-10 %, observe risk-class change rate."""
    base_w = {"w_fi": 0.35, "w_si": 0.35, "w_gi": 0.20, "w_ai": 0.10}
    labels = {"w_fi": "FI", "w_si": "SI", "w_gi": "GI", "w_ai": "AI"}
    df_base = compute_cri(df, **base_w)
    results = []

    for key in ["w_fi", "w_si", "w_gi", "w_ai"]:
        for direction, sign in [("increase", +1), ("decrease", -1)]:
            trial = base_w.copy()
            trial[key] += sign * 0.10
            total = sum(trial.values())
            trial = {k: v / total for k, v in trial.items()}

            df_trial  = compute_cri(df, **trial)
            n_changed = (df_base["Risk"] != df_trial["Risk"]).sum()

            results.append({
                "Parameter"      : labels[key],
                "Direction"      : direction,
                "w_FI"           : round(trial["w_fi"], 3),
                "w_SI"           : round(trial["w_si"], 3),
                "w_GI"           : round(trial["w_gi"], 3),
                "w_AI"           : round(trial["w_ai"], 3),
                "Samples Changed": n_changed,
                "% Changed"      : round(100 * n_changed / len(df), 2),
            })

    return pd.DataFrame(results)


# ─────────────────────────────────────────────────────────────────────────────
#  4.  PLOT GENERATION
# ─────────────────────────────────────────────────────────────────────────────

STYLE = {
    "bg"      : "#0d1117",
    "axes_bg" : "#161b22",
    "text"    : "#e6edf3",
    "grid"    : "#30363d",
    "accent"  : "#f97316",
}

def _apply_dark(fig, ax_list=None):
    """Apply dark mining theme to a matplotlib figure."""
    fig.patch.set_facecolor(STYLE["bg"])
    axes = ax_list or fig.axes
    for ax in axes:
        ax.set_facecolor(STYLE["axes_bg"])
        ax.tick_params(colors=STYLE["text"])
        ax.xaxis.label.set_color(STYLE["text"])
        ax.yaxis.label.set_color(STYLE["text"])
        ax.title.set_color(STYLE["text"])
        for spine in ax.spines.values():
            spine.set_edgecolor(STYLE["grid"])
        ax.grid(True, color=STYLE["grid"], linewidth=0.5, linestyle="--")


def plot_scatter(df: pd.DataFrame, output: str = "scatter.png") -> None:
    fig, ax = plt.subplots(figsize=(9, 6))
    sc = ax.scatter(
        df["temperature_C"], df["crack_width_cm"],
        c=df["CRI"], cmap="RdYlGn_r", s=55,
        edgecolors="#555", linewidths=0.3, alpha=0.88
    )
    cb = plt.colorbar(sc, ax=ax)
    cb.set_label("CRI Score", color=STYLE["text"])
    cb.ax.yaxis.set_tick_params(color=STYLE["text"])
    plt.setp(cb.ax.yaxis.get_ticklabels(), color=STYLE["text"])
    ax.set_xlabel("Subsurface Temperature (°C)")
    ax.set_ylabel("Crack Width (cm)")
    ax.set_title("Temperature vs Crack Width — Coloured by CRI")
    _apply_dark(fig)
    plt.tight_layout()
    plt.savefig(output, dpi=150, facecolor=STYLE["bg"])
    plt.close()
    print(f"[Plot] Saved -> {output}")


def plot_histogram(df: pd.DataFrame, output: str = "hist.png") -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(df["CRI"], bins=22, color=STYLE["accent"],
            edgecolor="#222", alpha=0.85)
    ax.axvspan(0,    0.35, alpha=0.12, color="#4caf50")
    ax.axvspan(0.35, 0.65, alpha=0.12, color="#ff9800")
    ax.axvspan(0.65, 1.00, alpha=0.12, color="#f44336")
    ax.axvline(df["CRI"].mean(), color="#38bdf8", linestyle="--",
               linewidth=1.8, label=f"Mean = {df['CRI'].mean():.3f}")

    patches = [mpatches.Patch(color="#4caf50", alpha=0.5, label="Low Risk"),
               mpatches.Patch(color="#ff9800", alpha=0.5, label="Medium Risk"),
               mpatches.Patch(color="#f44336", alpha=0.5, label="High Risk")]
    ax.legend(handles=patches + ax.get_legend_handles_labels()[0][-1:],
              fontsize=9)
    ax.set_xlabel("CRI Score")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of Composite Risk Index (CRI)")
    _apply_dark(fig)
    plt.tight_layout()
    plt.savefig(output, dpi=150, facecolor=STYLE["bg"])
    plt.close()
    print(f"[Plot] Saved -> {output}")


def plot_heatmap(df: pd.DataFrame, output: str = "heatmap.png") -> None:
    num_cols = ["temperature_C", "crack_width_cm", "subsidence_rate_mm_yr",
                "methane_pct", "co_ppm", "co2_pct", "o2_pct",
                "pm25_ug_m3", "depth_m", "fire_age_years",
                "FI", "SI", "GI", "AI", "CRI"]
    corr = df[num_cols].corr()

    fig, ax = plt.subplots(figsize=(13, 10))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                square=True, linewidths=0.4, ax=ax, annot_kws={"size": 7},
                cbar_kws={"shrink": 0.8})
    ax.set_title("Pearson Correlation Matrix — All Monitoring Variables", pad=14)
    _apply_dark(fig)
    ax.tick_params(axis="x", rotation=45, labelsize=8)
    ax.tick_params(axis="y", rotation=0,  labelsize=8)
    plt.tight_layout()
    plt.savefig(output, dpi=150, facecolor=STYLE["bg"])
    plt.close()
    print(f"[Plot] Saved -> {output}")


def plot_weight_comparison(w_assumed, w_corr, w_reg, w_ahp,
                           output: str = "weight_comparison.png") -> None:
    methods  = ["Assumed\n(Fixed)", "Correlation\nBased",
                "Regression\nBased", "AHP"]
    indices  = ["FI", "SI", "GI", "AI"]
    wsets    = [w_assumed, w_corr, w_reg, w_ahp]
    colors   = ["#f97316", "#38bdf8", "#4ade80", "#a78bfa"]

    x     = np.arange(len(methods))
    width = 0.20

    fig, ax = plt.subplots(figsize=(11, 6))
    for i, (idx, color) in enumerate(zip(indices, colors)):
        vals = [ws[idx] for ws in wsets]
        ax.bar(x + i * width, vals, width, label=idx,
               color=color, edgecolor="#222", linewidth=0.5, alpha=0.9)

    ax.set_xticks(x + 1.5 * width)
    ax.set_xticklabels(methods, fontsize=11)
    ax.set_ylabel("Weight Value")
    ax.set_title("CRI Index Weights — Comparison of Derivation Methods")
    ax.legend(fontsize=10)
    ax.set_ylim(0, 0.75)
    ax.axhline(0.25, color="grey", linestyle=":", linewidth=0.8)
    _apply_dark(fig)
    plt.tight_layout()
    plt.savefig(output, dpi=150, facecolor=STYLE["bg"])
    plt.close()
    print(f"[Plot] Saved -> {output}")


def plot_sensitivity(sens_df: pd.DataFrame, output: str = "sensitivity.png") -> None:
    params  = sens_df["Parameter"].unique()
    x       = np.arange(len(params))
    width   = 0.35
    inc = sens_df[sens_df["Direction"] == "increase"]["% Changed"].values
    dec = sens_df[sens_df["Direction"] == "decrease"]["% Changed"].values

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - width/2, inc, width, label="Weight +10 %",
           color="#f97316", edgecolor="#222", linewidth=0.4)
    ax.bar(x + width/2, dec, width, label="Weight -10 %",
           color="#38bdf8", edgecolor="#222", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(params, fontsize=12)
    ax.set_ylabel("% Samples Changing Risk Class")
    ax.set_title("Sensitivity Analysis — ±10 % Weight Perturbation")
    ax.legend(fontsize=10)
    _apply_dark(fig)
    plt.tight_layout()
    plt.savefig(output, dpi=150, facecolor=STYLE["bg"])
    plt.close()
    print(f"[Plot] Saved -> {output}")


def plot_gas_monitoring(df: pd.DataFrame, output: str = "gas_monitoring.png") -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    ax1, ax2, ax3, ax4 = axes.flatten()

    # CH4
    ax1.hist(df["methane_pct"], bins=20, color="#f97316",
             edgecolor="#111", alpha=0.85)
    ax1.axvline(CH4_ALARM_PCT, color="yellow",  lw=1.5, ls="--", label="Alarm 0.5%")
    ax1.axvline(CH4_LEL_PCT,   color="red",     lw=1.5, ls="--", label="LEL 1.0%")
    ax1.set_title("Methane Concentration (%)"); ax1.legend(fontsize=8)

    # CO
    ax2.hist(df["co_ppm"], bins=20, color="#ef4444",
             edgecolor="#111", alpha=0.85)
    ax2.axvline(CO_ALARM_PPM,  color="yellow", lw=1.5, ls="--", label=f"Alarm {CO_ALARM_PPM} ppm")
    ax2.axvline(CO_DANGER_PPM, color="red",    lw=1.5, ls="--", label=f"Danger {CO_DANGER_PPM} ppm")
    ax2.set_title("Carbon Monoxide (ppm)"); ax2.legend(fontsize=8)

    # O2
    ax3.hist(df["o2_pct"], bins=20, color="#22c55e",
             edgecolor="#111", alpha=0.85)
    ax3.axvline(O2_MIN_SAFE, color="red", lw=1.5, ls="--", label=f"Min safe {O2_MIN_SAFE}%")
    ax3.set_title("Oxygen Concentration (%)"); ax3.legend(fontsize=8)

    # PM2.5
    ax4.hist(df["pm25_ug_m3"], bins=20, color="#a78bfa",
             edgecolor="#111", alpha=0.85)
    ax4.axvline(35,  color="yellow", lw=1.5, ls="--", label="WHO 24hr 35 ug/m3")
    ax4.axvline(150, color="red",    lw=1.5, ls="--", label="Hazardous 150 ug/m3")
    ax4.set_title("PM2.5 (ug/m3)"); ax4.legend(fontsize=8)

    for ax in [ax1, ax2, ax3, ax4]:
        ax.set_ylabel("Count")
    fig.suptitle("Mine Atmosphere Gas & Particulate Monitoring",
                 fontsize=14, color=STYLE["text"], y=1.01)
    _apply_dark(fig, [ax1, ax2, ax3, ax4])
    plt.tight_layout()
    plt.savefig(output, dpi=150, facecolor=STYLE["bg"], bbox_inches="tight")
    plt.close()
    print(f"[Plot] Saved -> {output}")


def plot_subsidence(df: pd.DataFrame, output: str = "subsidence_analysis.png") -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].scatter(df["depth_m"], df["subsidence_rate_mm_yr"],
                    c=df["CRI"], cmap="RdYlGn_r", s=45,
                    edgecolors="#555", linewidths=0.3, alpha=0.8)
    axes[0].set_xlabel("Depth (m)")
    axes[0].set_ylabel("Subsidence Rate (mm/yr)")
    axes[0].set_title("Depth vs Subsidence Rate")

    seam_order = SEAM_NAMES
    seam_data  = [df[df["seam_name"] == s]["subsidence_rate_mm_yr"].values
                  for s in seam_order]
    bp = axes[1].boxplot(seam_data, labels=[s.replace("Seam ", "S-") for s in seam_order],
                         patch_artist=True, notch=False,
                         medianprops=dict(color="#f97316", linewidth=2))
    colors_bp = ["#38bdf8", "#4ade80", "#f97316", "#a78bfa", "#fb923c"]
    for patch, col in zip(bp["boxes"], colors_bp):
        patch.set_facecolor(col)
        patch.set_alpha(0.7)
    axes[1].set_ylabel("Subsidence Rate (mm/yr)")
    axes[1].set_title("Subsidence Rate by Coal Seam")

    _apply_dark(fig, list(axes))
    plt.tight_layout()
    plt.savefig(output, dpi=150, facecolor=STYLE["bg"])
    plt.close()
    print(f"[Plot] Saved -> {output}")


# ─────────────────────────────────────────────────────────────────────────────
#  5.  INTERACTIVE FOLIUM MAP
# ─────────────────────────────────────────────────────────────────────────────

def build_map(df: pd.DataFrame, output: str = "map.html") -> None:
    risk_color = {"High": "red", "Medium": "orange", "Low": "green"}

    fmap   = folium.Map(location=[23.70, 86.42], zoom_start=13,
                        tiles="CartoDB positron")
    folium.TileLayer("OpenStreetMap").add_to(fmap)

    cluster = MarkerCluster(name="All Sites").add_to(fmap)

    # Heat layer using CRI values
    heat_data = [[row["latitude"], row["longitude"], row["CRI"]]
                 for _, row in df.iterrows()]
    HeatMap(heat_data, radius=18, blur=20, max_zoom=16,
            name="CRI Heat Layer").add_to(fmap)

    for _, row in df.iterrows():
        risk  = str(row["Risk"])
        color = risk_color.get(risk, "grey")
        popup = (
            f"<b>Site:</b> {row['site_id']}<br>"
            f"<b>Sector:</b> {row['sector']}<br>"
            f"<b>Fire Patch:</b> {row['fire_patch_id']}<br>"
            f"<b>Seam:</b> {row['seam_name']}<br>"
            f"<hr style='margin:4px'>"
            f"<b>Risk:</b> <span style='color:{color}'>{risk}</span><br>"
            f"<b>CRI:</b> {row['CRI']:.3f}<br>"
            f"<b>Temperature:</b> {row['temperature_C']:.1f} °C<br>"
            f"<b>Crack Width:</b> {row['crack_width_cm']:.1f} cm<br>"
            f"<b>Subsidence:</b> {row['subsidence_rate_mm_yr']:.1f} mm/yr<br>"
            f"<b>CH4:</b> {row['methane_pct']:.2f} %  "
            f"<b>CO:</b> {row['co_ppm']:.0f} ppm<br>"
            f"<b>Fire Age:</b> {row['fire_age_years']:.0f} yrs<br>"
            f"<b>Depth:</b> {row['depth_m']:.0f} m"
        )
        folium.CircleMarker(
            location=[row["latitude"], row["longitude"]],
            radius=5, color=color, fill=True, fill_color=color,
            fill_opacity=0.75,
            popup=folium.Popup(popup, max_width=240)
        ).add_to(cluster)

    legend_html = """
    <div style="position:fixed;bottom:30px;left:30px;z-index:9999;
                background:#1e2640;padding:12px 16px;border-radius:10px;
                border:1px solid #374151;font-size:13px;color:#e8eaf6;
                box-shadow:2px 2px 8px rgba(0,0,0,.5)">
      <b>&#9888; Risk Level</b><br>
      <span style="color:red">&#9679;</span> High  (CRI &gt; 0.65)<br>
      <span style="color:orange">&#9679;</span> Medium (0.35–0.65)<br>
      <span style="color:green">&#9679;</span> Low   (CRI &lt; 0.35)<br>
      <hr style="border-color:#374151;margin:6px 0">
      <small>Jharia Coalfield, India</small>
    </div>"""
    fmap.get_root().html.add_child(folium.Element(legend_html))
    folium.LayerControl().add_to(fmap)
    fmap.save(output)
    print(f"[Map]  Saved -> {output}")


# ─────────────────────────────────────────────────────────────────────────────
#  6.  REPORT
# ─────────────────────────────────────────────────────────────────────────────

def print_report(df, w_corr, w_reg, w_ahp, sens_df) -> None:
    SEP = "=" * 65
    print(f"\n{SEP}")
    print("  COMPOSITE RISK INDEX  —  ANALYSIS REPORT")
    print(f"  Jharia Coalfield  |  n = {len(df)} monitoring observations")
    print(SEP)

    print("\n[1] CRI STATISTICS")
    print(df["CRI"].describe().round(4).to_string())

    print("\n[2] RISK DISTRIBUTION")
    for risk, cnt in df["Risk"].value_counts().items():
        print(f"    {risk:8s}  {cnt:4d}  ({100*cnt/len(df):.1f} %)")

    print("\n[3] WEIGHT COMPARISON")
    hdr = f"  {'Method':<22} {'FI':>8} {'SI':>8} {'GI':>8} {'AI':>8}"
    print(hdr); print("  " + "-" * 54)
    w_assumed = {"FI": 0.35, "SI": 0.35, "GI": 0.20, "AI": 0.10}
    for name, w in [("Assumed (Fixed)", w_assumed), ("Correlation-Based", w_corr),
                    ("Regression-Based", w_reg),    ("AHP", w_ahp)]:
        print(f"  {name:<22} {w['FI']:>8.4f} {w['SI']:>8.4f} "
              f"{w['GI']:>8.4f} {w['AI']:>8.4f}")

    print("\n[4] SENSITIVITY ANALYSIS")
    print(sens_df[["Parameter", "Direction", "% Changed"]].to_string(index=False))
    most = sens_df.groupby("Parameter")["% Changed"].mean().idxmax()
    print(f"\n    Most sensitive index: {most}")
    print(f"\n{SEP}\n")


# ─────────────────────────────────────────────────────────────────────────────
#  7.  MAIN PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 65)
    print("  CRI Modelling — Jharia Coalfield, India  (v3.0)")
    print("=" * 65)

    print("\n[1/8] Generating expanded dataset (150 rows, 24 columns) ...")
    df = generate_dataset(n=150)
    df = add_indices(df)
    df = compute_cri(df)
    df.to_csv("coal_mine_data.csv", index=False)
    print(f"      Saved -> coal_mine_data.csv  ({len(df)} rows x {len(df.columns)} cols)")

    print("\n[2/8] Computing data-driven weights ...")
    w_corr      = correlation_weights(df)
    w_reg       = regression_weights(df)
    w_ahp, CR   = ahp_weights()

    print("\n[3/8] Running sensitivity analysis ...")
    sens_df = sensitivity_analysis(df)

    print("\n[4/8] Generating primary analysis plots ...")
    plot_scatter(df)
    plot_histogram(df)
    plot_heatmap(df)

    print("\n[5/8] Generating weight & sensitivity plots ...")
    w_assumed = {"FI": 0.35, "SI": 0.35, "GI": 0.20, "AI": 0.10}
    plot_weight_comparison(w_assumed, w_corr, w_reg, w_ahp)
    plot_sensitivity(sens_df)

    print("\n[6/8] Generating gas monitoring & subsidence plots ...")
    plot_gas_monitoring(df)
    plot_subsidence(df)

    print("\n[7/8] Building interactive Folium map ...")
    build_map(df)

    print("\n[8/8] Printing report ...")
    print_report(df, w_corr, w_reg, w_ahp, sens_df)

    print("RECOMMENDED WEIGHTS (AHP, CR < 0.10):")
    print(f"  FI = {w_ahp['FI']:.4f}   SI = {w_ahp['SI']:.4f}   "
          f"GI = {w_ahp['GI']:.4f}   AI = {w_ahp['AI']:.4f}")
    print("\nGenerated: coal_mine_data.csv | *.png (7 plots) | map.html\n")


if __name__ == "__main__":
    main()
