"""
app_grid.py — Algeria Green Hydrogen LCOH Grid Map
Run: streamlit run app_grid.py
"""

import warnings
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Algeria H₂ LCOH Map",
    page_icon="🇩🇿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Theme ─────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@300;400;500;600&display=swap');

:root {
    --bg:      #0b0f1a;
    --bg2:     #111827;
    --bg3:     #1a2236;
    --border:  #1f2d45;
    --amber:   #e8a020;
    --teal:    #22d4b8;
    --blue:    #3b82f6;
    --red:     #ef4444;
    --green:   #22c55e;
    --text:    #cbd5e1;
    --muted:   #475569;
    --white:   #f1f5f9;
}

html, body, [data-testid="stAppViewContainer"] {
    background: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'IBM Plex Sans', sans-serif;
}
[data-testid="stSidebar"] {
    background: var(--bg2) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] * { color: var(--text) !important; }

h1, h2, h3 { font-family: 'IBM Plex Sans', sans-serif !important; color: var(--white) !important; font-weight: 600 !important; }

/* Metrics */
[data-testid="metric-container"] {
    background: var(--bg3) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    padding: 14px 18px !important;
}
[data-testid="metric-container"] label {
    color: var(--muted) !important;
    font-size: 10px !important;
    letter-spacing: .1em;
    text-transform: uppercase;
    font-family: 'IBM Plex Mono', monospace;
}
[data-testid="metric-container"] [data-testid="stMetricValue"] {
    color: var(--amber) !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 1.45rem !important;
    font-weight: 600 !important;
}
[data-testid="metric-container"] [data-testid="stMetricDelta"] {
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 11px !important;
}

/* Buttons */
.stButton > button {
    background: var(--amber) !important;
    color: #0b0f1a !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-weight: 600 !important;
    font-size: 12px !important;
    letter-spacing: .06em !important;
    border: none !important;
    border-radius: 7px !important;
    padding: 10px 20px !important;
    width: 100% !important;
    transition: opacity .15s !important;
}
.stButton > button:hover { opacity: .85 !important; }

/* Selectbox */
[data-testid="stSelectbox"] > div > div {
    background: var(--bg3) !important;
    border: 1px solid var(--border) !important;
    color: var(--white) !important;
    border-radius: 7px !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 12px !important;
}

/* Sliders */
[data-testid="stSlider"] > div > div > div {
    background: var(--border) !important;
}
[data-testid="stSlider"] [data-testid="stTickBarMin"],
[data-testid="stSlider"] [data-testid="stTickBarMax"] {
    color: var(--muted) !important;
    font-size: 10px !important;
    font-family: 'IBM Plex Mono', monospace !important;
}

/* Tabs */
[data-testid="stTabs"] button {
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 11px !important;
    color: var(--muted) !important;
    letter-spacing: .08em !important;
    text-transform: uppercase !important;
}
[data-testid="stTabs"] button[aria-selected="true"] {
    color: var(--amber) !important;
    border-bottom: 2px solid var(--amber) !important;
}

/* Dataframe */
[data-testid="stDataFrame"] { border: 1px solid var(--border) !important; border-radius: 8px !important; }

/* Download button */
[data-testid="stDownloadButton"] > button {
    background: transparent !important;
    color: var(--teal) !important;
    border: 1px solid var(--teal) !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 11px !important;
    border-radius: 7px !important;
}
[data-testid="stDownloadButton"] > button:hover {
    background: var(--teal) !important;
    color: #0b0f1a !important;
}

/* Number input */
[data-testid="stNumberInput"] input {
    background: var(--bg3) !important;
    border: 1px solid var(--border) !important;
    color: var(--white) !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 12px !important;
    border-radius: 7px !important;
}

/* Info/warn boxes */
.info-box {
    background: rgba(34,212,184,.08);
    border-left: 3px solid var(--teal);
    border-radius: 0 8px 8px 0;
    padding: 10px 14px;
    margin: 6px 0;
    font-size: 12px;
    line-height: 1.5;
}
.warn-box {
    background: rgba(239,68,68,.08);
    border-left: 3px solid var(--red);
    border-radius: 0 8px 8px 0;
    padding: 10px 14px;
    margin: 6px 0;
    font-size: 12px;
    color: #fca5a5;
    line-height: 1.5;
}
.section-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 10px;
    letter-spacing: .12em;
    color: var(--muted);
    text-transform: uppercase;
    border-bottom: 1px solid var(--border);
    padding-bottom: 5px;
    margin: 18px 0 10px 0;
}
.badge {
    display: inline-block;
    background: rgba(232,160,32,.15);
    color: var(--amber);
    font-family: 'IBM Plex Mono', monospace;
    font-size: 10px;
    padding: 2px 8px;
    border-radius: 4px;
    letter-spacing: .06em;
}

#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 1.2rem !important; }
</style>
""", unsafe_allow_html=True)

# ── Plotly base theme ──────────────────────────────────────────────────────────
PLOT_BASE = dict(
    paper_bgcolor="#111827",
    plot_bgcolor="#0b0f1a",
    font=dict(family="IBM Plex Mono, monospace", color="#94a3b8", size=11),
    margin=dict(l=12, r=12, t=36, b=12),
)

# ── Paths ──────────────────────────────────────────────────────────────────────
import pathlib
DATA_DIR   = pathlib.Path(__file__).parent / "data"
GRID_PATH  = DATA_DIR / "lcoh_grid.csv"
STATS_PATH = DATA_DIR / "grid_cf_stats.csv"


# ═══════════════════════════════════════════════════════════════════════════════
#  HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def ensure_cell_id(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "cell_id" not in df.columns:
        df["cell_id"] = df["lat"].round(4).astype(str) + "_" + df["lon"].round(4).astype(str)
    df["cell_id"] = df["cell_id"].astype(str)
    return df


def detect_resolution(df: pd.DataFrame) -> float:
    lons = np.sort(df["lon"].unique())
    return float(np.round(np.median(np.diff(lons)), 4)) if len(lons) > 1 else 1.0


def make_complete_grid(df: pd.DataFrame, resolution: float) -> pd.DataFrame:
    half = resolution / 2.0
    lats = np.round(np.arange(
        np.floor(df["lat"].min() / resolution) * resolution,
        np.ceil(df["lat"].max()  / resolution) * resolution + half,
        resolution), 6)
    lons = np.round(np.arange(
        np.floor(df["lon"].min() / resolution) * resolution,
        np.ceil(df["lon"].max()  / resolution) * resolution + half,
        resolution), 6)
    full = pd.DataFrame(
        [(round(float(la), 4), round(float(lo), 4)) for la in lats for lo in lons],
        columns=["lat", "lon"],
    )
    full["cell_id"] = full["lat"].astype(str) + "_" + full["lon"].astype(str)
    df2 = df.copy()
    df2["lat"] = df2["lat"].round(4)
    df2["lon"] = df2["lon"].round(4)
    merged = full.merge(df2, on=["lat", "lon"], how="left", suffixes=("", "_d"))
    if "cell_id_d" in merged.columns:
        merged.drop(columns=["cell_id_d"], inplace=True)
    return merged


@st.cache_data
def build_geojson(lats, lons, cell_ids, resolution: float) -> dict:
    half = resolution / 2.0
    features = []
    for lat, lon, cid in zip(lats, lons, cell_ids):
        features.append({
            "type": "Feature",
            "id": str(cid),
            "properties": {},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[
                    [lon - half, lat - half],
                    [lon + half, lat - half],
                    [lon + half, lat + half],
                    [lon - half, lat + half],
                    [lon - half, lat - half],
                ]],
            },
        })
    return {"type": "FeatureCollection", "features": features}


# ═══════════════════════════════════════════════════════════════════════════════
#  DATA LOADING
# ═══════════════════════════════════════════════════════════════════════════════

@st.cache_data
def load_grid() -> pd.DataFrame:
    if not GRID_PATH.exists():
        return pd.DataFrame()
    df = pd.read_csv(GRID_PATH)
    df = df[df["lcoh_usd_per_kg"].notna() & (df["lcoh_usd_per_kg"] < 50)]
    return ensure_cell_id(df)


@st.cache_data
def load_stats() -> pd.DataFrame:
    if not STATS_PATH.exists():
        return pd.DataFrame()
    return ensure_cell_id(pd.read_csv(STATS_PATH, index_col=0))


# ═══════════════════════════════════════════════════════════════════════════════
#  FINANCIAL RESCALING
# ═══════════════════════════════════════════════════════════════════════════════

def rescale_lcoh(
    base_df, new_discount, new_lifetime, new_solar_capex,
    new_elec_capex, new_elec_eff, new_grid_price, new_dzd_usd,
    base_discount=0.08, base_lifetime=25, base_solar_capex=600.0,
    base_elec_capex=700.0, base_elec_eff=55.0,
    base_grid_price=9.0,  base_dzd_usd=134.5,
) -> pd.DataFrame:
    df = base_df.copy()

    def crf(r, n):
        return (1 / n) if r == 0 else r * (1 + r) ** n / ((1 + r) ** n - 1)

    crf_r  = crf(new_discount, new_lifetime) / crf(base_discount, base_lifetime)
    sol_r  = new_solar_capex / base_solar_capex
    elec_r = (new_elec_capex * (new_elec_eff / base_elec_eff)) / base_elec_capex
    grid_r = (new_grid_price / new_dzd_usd) / (base_grid_price / base_dzd_usd)

    df["cost_solar_sc"] = df["cost_solar"]       * crf_r * sol_r
    df["cost_wind_sc"]  = df["cost_wind"]         * crf_r
    df["cost_elec_sc"]  = df["cost_electrolyzer"] * crf_r * elec_r
    df["cost_h2t_sc"]   = df["cost_h2_storage"]   * crf_r
    df["cost_bat_sc"]   = df["cost_battery"]      * crf_r
    df["cost_grid_sc"]  = df["cost_grid"]         * grid_r

    df["total_scaled"] = (
        df["cost_solar_sc"] + df["cost_wind_sc"] + df["cost_elec_sc"]
        + df["cost_h2t_sc"] + df["cost_bat_sc"]  + df["cost_grid_sc"]
    )
    h2_kg = df["h2_produced_kg"].replace(0, np.nan)
    df["lcoh_scaled"]     = df["total_scaled"] / h2_kg
    df["lcoh_dzd_scaled"] = df["lcoh_scaled"] * new_dzd_usd
    return df


# ═══════════════════════════════════════════════════════════════════════════════
#  MAP BUILDER
# ═══════════════════════════════════════════════════════════════════════════════

COLORSCALES = {
    "RdYlGn (reversed)": "RdYlGn_r",
    "Viridis":            "Viridis",
    "Plasma":             "Plasma",
    "Turbo":              "Turbo",
    "Spectral (rev)":     "Spectral_r",
    "YlOrRd":             "YlOrRd",
    "Blues":              "Blues",
    "Cividis":            "Cividis",
}


def make_grid_map(
    df_data: pd.DataFrame,
    col_name: str,
    col_label: str,
    cs: str,
    title: str,
    opacity: float = 0.65,
    height: int = 620,
    mapbox_style: str = "carto-darkmatter",
    zoom: float = 4.2,
    center_lat: float = 28.0,
    center_lon: float = 2.5,
) -> go.Figure:
    resolution = detect_resolution(df_data)

    full_grid = make_complete_grid(df_data, resolution)
    geo_bg = build_geojson(
        tuple(full_grid["lat"].round(4)),
        tuple(full_grid["lon"].round(4)),
        tuple(full_grid["cell_id"]),
        resolution,
    )

    df_plot = df_data[df_data[col_name].notna()].copy()
    df_plot["cell_id"] = df_plot["cell_id"].astype(str)
    geo_data = build_geojson(
        tuple(df_plot["lat"].round(4)),
        tuple(df_plot["lon"].round(4)),
        tuple(df_plot["cell_id"]),
        resolution,
    )

    flh   = df_plot.get("solar_full_load_hours", pd.Series(dtype=float))
    renew = df_plot.get("pct_renewable",         pd.Series(dtype=float))
    elec  = df_plot.get("electrolyzer_utilization_pct", pd.Series(dtype=float))

    flh   = flh.reindex(df_plot.index).fillna(0)
    renew = renew.reindex(df_plot.index).fillna(0)
    elec  = elec.reindex(df_plot.index).fillna(0)

    hover = (
        "<b>📍 " + df_plot["lat"].round(2).astype(str) + "°N, "
        + df_plot["lon"].round(2).astype(str) + "°E</b><br>"
        + "<span style='color:#94a3b8'>" + col_label + ":</span> <b>"
        + df_plot[col_name].round(3).astype(str) + "</b><br>"
        + "Solar FLH: " + flh.round(0).astype(str) + " h/yr<br>"
        + "Renew. share: " + renew.round(1).astype(str) + "%<br>"
        + "Elec. util: " + elec.round(1).astype(str) + "%"
    )

    fig = go.Figure()

    # Layer 1 — transparent grid outline
    fig.add_trace(go.Choroplethmapbox(
        geojson=geo_bg,
        locations=full_grid["cell_id"],
        z=[0] * len(full_grid),
        colorscale=[[0, "rgba(0,0,0,0)"], [1, "rgba(0,0,0,0)"]],
        showscale=False,
        marker_opacity=1.0,
        marker_line_width=0.6,
        marker_line_color="rgba(100,140,200,0.25)",
        hoverinfo="skip",
        name="",
    ))

    # Layer 2 — colored data cells
    fig.add_trace(go.Choroplethmapbox(
        geojson=geo_data,
        locations=df_plot["cell_id"],
        z=df_plot[col_name],
        colorscale=cs,
        zmin=float(df_plot[col_name].quantile(0.02)),
        zmax=float(df_plot[col_name].quantile(0.98)),
        marker_opacity=opacity,
        marker_line_width=0.6,
        marker_line_color="rgba(100,140,200,0.25)",
        colorbar=dict(
            title=dict(text=col_label, font=dict(color="#94a3b8", size=10)),
            tickfont=dict(color="#94a3b8", size=10),
            bgcolor="#111827",
            bordercolor="#1f2d45",
            borderwidth=1,
            thickness=13,
            len=0.75,
            x=1.01,
        ),
        text=hover,
        hoverinfo="text",
        name=col_label,
    ))

    fig.update_layout(
        **PLOT_BASE,
        mapbox=dict(
            style=mapbox_style,
            center=dict(lat=center_lat, lon=center_lon),
            zoom=zoom,
        ),
        height=height,
        showlegend=False,
        title=dict(
            text=title,
            font=dict(color="#e8a020", size=13, family="IBM Plex Mono"),
            x=0.01, y=0.98,
        ),
    )
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown(
        "<h2 style='margin:0 0 2px 0;font-size:18px'>🇩🇿 Algeria H₂</h2>"
        "<div style='font-size:11px;color:#475569;font-family:IBM Plex Mono,monospace;"
        "letter-spacing:.05em;margin-bottom:16px'>LCOH GRID EXPLORER</div>",
        unsafe_allow_html=True,
    )

    grid_df  = load_grid()
    stats_df = load_stats()
    has_data = len(grid_df) > 0

    if has_data:
        st.markdown(
            f"<div class='info-box'>✅ Grid loaded &mdash; <b>{len(grid_df):,} cells</b></div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            "<div class='warn-box'>⚠️ No grid data found.<br>"
            "Run: <code>python atlite_grid.py</code><br>"
            "Then: <code>python pypsa_grid.py</code></div>",
            unsafe_allow_html=True,
        )

    # ── Display ──────────────────────────────────────────────────────────────
    st.markdown("<div class='section-label'>🗺️ Map Display</div>", unsafe_allow_html=True)

    map_metric = st.selectbox(
        "Color cells by",
        options=[
            "LCOH (USD/kg H₂)",
            "LCOH (DZD/kg H₂)",
            "Solar Full Load Hours",
            "Wind CF Mean",
            "Renewable Share (%)",
            "Electrolyzer Utilization (%)",
            "Solar Capacity (kW)",
            "Electrolyzer Capacity (kW)",
        ],
        label_visibility="collapsed",
    )

    colorscale_name = st.selectbox("Color scale", list(COLORSCALES.keys()), index=0)
    colorscale = COLORSCALES[colorscale_name]

    mapbox_style = st.selectbox(
        "Map style",
        ["carto-darkmatter", "carto-positron", "open-street-map", "white-bg"],
        index=0,
    )

    cell_opacity = st.slider("Cell opacity", 0.10, 1.0, 0.65, 0.05,
                             help="Lower = see the base map through cells")

    # ── Financials ───────────────────────────────────────────────────────────
    st.markdown("<div class='section-label'>💰 Financial Assumptions</div>", unsafe_allow_html=True)

    col_a, col_b = st.columns(2)
    with col_a:
        discount_rate = st.slider("WACC (%)", 3, 20, 8, 1) / 100
    with col_b:
        project_lifetime = st.slider("Lifetime (yr)", 10, 30, 25, 1)

    col_c, col_d = st.columns(2)
    with col_c:
        grid_price_dzd = st.slider("Grid (DZD/kWh)", 3.0, 25.0, 9.0, 0.5)
    with col_d:
        dzd_to_usd = st.number_input("DZD/USD", value=134.5, step=1.0, min_value=1.0)

    # ── Technology ───────────────────────────────────────────────────────────
    st.markdown("<div class='section-label'>⚙️ Technology Costs</div>", unsafe_allow_html=True)

    solar_capex     = st.slider("Solar CAPEX (USD/kW)",             200,  1500, 600,  25)
    elec_capex      = st.slider("Electrolyzer CAPEX (USD/kW)",      200,  2000, 700,  50)
    elec_efficiency = st.slider("Electrolyzer efficiency (kWh/kg)", 40.0, 80.0, 55.0, 1.0)

    st.markdown("<br>", unsafe_allow_html=True)
    apply_btn = st.button("⟳  APPLY & RECALCULATE", use_container_width=True)

    # ── Export ───────────────────────────────────────────────────────────────
    st.markdown("<div class='section-label'>📥 Export</div>", unsafe_allow_html=True)
    if has_data:
        st.download_button(
            "⬇  Download full grid CSV",
            data=grid_df.to_csv(index=False),
            file_name="algeria_lcoh_grid.csv",
            mime="text/csv",
            use_container_width=True,
        )


# ═══════════════════════════════════════════════════════════════════════════════
#  NO DATA — ONBOARDING SCREEN
# ═══════════════════════════════════════════════════════════════════════════════

st.markdown(
    "<h1 style='font-size:22px;margin-bottom:4px'>🇩🇿 Algeria — Green Hydrogen LCOH Grid</h1>"
    "<p style='color:#475569;font-size:13px;margin-top:0;font-family:IBM Plex Mono,monospace'>"
    "Spatial Levelised Cost of Hydrogen &nbsp;·&nbsp; ERA5 Weather &nbsp;·&nbsp; PyPSA Optimisation</p>",
    unsafe_allow_html=True,
)

if not has_data:
    st.markdown("---")
    c1, c2, c3 = st.columns(3)
    for col, step, cmd, desc in zip(
        [c1, c2, c3],
        ["Step 1", "Step 2", "Step 3"],
        ["Register at cds.climate.copernicus.eu", "python atlite_grid.py", "python pypsa_grid.py"],
        ["Get a free CDS API key.", "Download ERA5 weather data (~2–4 GB, once only).",
         "Run PyPSA optimisation (~9 min, once only)."],
    ):
        with col:
            st.markdown(
                f"<div class='info-box'><b>{step}</b><br><br><code>{cmd}</code><br><br>{desc}</div>",
                unsafe_allow_html=True,
            )
    st.info("Refresh the page after running both scripts.")
    st.stop()


# ═══════════════════════════════════════════════════════════════════════════════
#  RESCALING
# ═══════════════════════════════════════════════════════════════════════════════

if "scaled_df" not in st.session_state or apply_btn:
    with st.spinner("Rescaling LCOH with new parameters…"):
        st.session_state.scaled_df = rescale_lcoh(
            grid_df, discount_rate, project_lifetime, solar_capex,
            elec_capex, elec_efficiency, grid_price_dzd, dzd_to_usd,
        )

scaled_df = st.session_state.scaled_df
valid = scaled_df[scaled_df["lcoh_scaled"].notna() & (scaled_df["lcoh_scaled"] < 50)].copy()


# ═══════════════════════════════════════════════════════════════════════════════
#  KPI ROW
# ═══════════════════════════════════════════════════════════════════════════════

lcoh_min  = valid["lcoh_scaled"].min()
lcoh_mean = valid["lcoh_scaled"].mean()
lcoh_max  = valid["lcoh_scaled"].max()
lcoh_base = grid_df["lcoh_usd_per_kg"].mean()
delta_pct = (lcoh_mean - lcoh_base) / lcoh_base * 100

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("🏆 Min LCOH",    f"${lcoh_min:.2f}/kg",  help="Lowest cost cell in the grid")
k2.metric("📊 Mean LCOH",   f"${lcoh_mean:.2f}/kg", delta=f"{delta_pct:+.1f}% vs base",
          help="Grid-wide average (vs base scenario)")
k3.metric("📈 Max LCOH",    f"${lcoh_max:.2f}/kg",  help="Highest cost cell")
k4.metric("🔢 Grid Cells",  f"{len(valid):,}",       help="Valid optimised cells")
k5.metric("♻️ Max Renew.",  f"{valid['pct_renewable'].max():.0f}%",
          help="Highest renewable share cell")

st.markdown("---")


# ═══════════════════════════════════════════════════════════════════════════════
#  METRIC MAP
# ═══════════════════════════════════════════════════════════════════════════════

METRIC_MAP = {
    "LCOH (USD/kg H₂)":            ("lcoh_scaled",                  "LCOH USD/kg"),
    "LCOH (DZD/kg H₂)":            ("lcoh_dzd_scaled",              "LCOH DZD/kg"),
    "Solar Full Load Hours":        ("solar_full_load_hours",        "FLH h/yr"),
    "Wind CF Mean":                 ("wind_cf_mean",                 "Wind CF"),
    "Renewable Share (%)":          ("pct_renewable",                "Renew. %"),
    "Electrolyzer Utilization (%)": ("electrolyzer_utilization_pct", "Elec. util %"),
    "Solar Capacity (kW)":          ("solar_capacity_kw",            "Solar kW"),
    "Electrolyzer Capacity (kW)":   ("electrolyzer_capacity_kw",     "Elec. kW"),
}

col_name, col_label = METRIC_MAP[map_metric]
if col_name not in scaled_df.columns:
    col_name, col_label = "lcoh_usd_per_kg", "LCOH USD/kg"


# ═══════════════════════════════════════════════════════════════════════════════
#  TABS
# ═══════════════════════════════════════════════════════════════════════════════

tab1, tab2, tab3, tab4 = st.tabs(["🗺️  LCOH MAP", "☀️  SOLAR RESOURCE", "📊  STATISTICS", "📋  COST BREAKDOWN"])


# ── Tab 1: LCOH Map ────────────────────────────────────────────────────────────
with tab1:
    fig_map = make_grid_map(
        scaled_df, col_name, col_label, colorscale,
        f"Algeria — {map_metric}",
        opacity=cell_opacity,
        height=620,
        mapbox_style=mapbox_style,
    )
    st.plotly_chart(fig_map, use_container_width=True)

    st.markdown("<div class='section-label'>🏆 Top 10 Lowest-LCOH Cells</div>",
                unsafe_allow_html=True)

    display_best = ["lat", "lon", "lcoh_scaled", "lcoh_dzd_scaled",
                    "solar_full_load_hours", "wind_cf_mean", "pct_renewable"]
    display_best = [c for c in display_best if c in valid.columns]
    best_n = valid.nsmallest(10, "lcoh_scaled")[display_best].copy()
    best_n.columns = [
        {"lat": "Lat °N", "lon": "Lon °E", "lcoh_scaled": "LCOH USD/kg",
         "lcoh_dzd_scaled": "LCOH DZD/kg", "solar_full_load_hours": "Solar FLH",
         "wind_cf_mean": "Wind CF", "pct_renewable": "Renew. %"}.get(c, c)
        for c in display_best
    ]
    st.dataframe(
        best_n.round({"LCOH USD/kg": 3, "LCOH DZD/kg": 0,
                      "Solar FLH": 0, "Wind CF": 3, "Renew. %": 1}),
        use_container_width=True, hide_index=True,
    )


# ── Tab 2: Solar Resource ──────────────────────────────────────────────────────
with tab2:
    src_df = stats_df if len(stats_df) > 0 else scaled_df

    if "solar_full_load_hours" in src_df.columns and "wind_cf_mean" in src_df.columns:
        col_left, col_right = st.columns(2)

        with col_left:
            st.markdown("<div class='section-label'>☀️ Solar Full Load Hours</div>",
                        unsafe_allow_html=True)
            st.plotly_chart(
                make_grid_map(src_df, "solar_full_load_hours", "FLH h/yr",
                              "YlOrRd", "Solar PV Full Load Hours (ERA5)",
                              opacity=cell_opacity, height=440, mapbox_style=mapbox_style),
                use_container_width=True,
            )

        with col_right:
            st.markdown("<div class='section-label'>💨 Wind Capacity Factor</div>",
                        unsafe_allow_html=True)
            st.plotly_chart(
                make_grid_map(src_df, "wind_cf_mean", "Wind CF",
                              "Blues", "Wind CF — Vestas V112 3 MW (ERA5)",
                              opacity=cell_opacity, height=440, mapbox_style=mapbox_style),
                use_container_width=True,
            )

        # Joint scatter: Solar FLH vs Wind CF coloured by latitude
        if len(src_df) > 0:
            st.markdown("<div class='section-label'>☀️ + 💨 Solar vs Wind Resource</div>",
                        unsafe_allow_html=True)
            fig_sw = go.Figure(go.Scatter(
                x=src_df["solar_full_load_hours"],
                y=src_df["wind_cf_mean"],
                mode="markers",
                marker=dict(
                    color=src_df["lat"], colorscale="Viridis", size=7,
                    line=dict(color="#0b0f1a", width=0.5),
                    colorbar=dict(title="Lat °N", thickness=12,
                                  tickfont=dict(color="#94a3b8")),
                ),
                hovertemplate="Solar FLH: %{x:.0f} h/yr<br>Wind CF: %{y:.3f}<extra></extra>",
            ))
            fig_sw.update_layout(
                **PLOT_BASE, height=280,
                xaxis=dict(title="Solar Full Load Hours (h/yr)", gridcolor="#1f2d45"),
                yaxis=dict(title="Wind Capacity Factor",          gridcolor="#1f2d45"),
                title=dict(text="Solar FLH vs Wind CF (coloured by latitude)",
                           font=dict(color="#e8a020")),
            )
            st.plotly_chart(fig_sw, use_container_width=True)
    else:
        st.info("Run `atlite_grid.py` first to generate resource maps.")


# ── Tab 3: Statistics ──────────────────────────────────────────────────────────
with tab3:
    # LCOH distribution
    st.markdown("<div class='section-label'>LCOH Distribution</div>", unsafe_allow_html=True)
    fig_hist = go.Figure(go.Histogram(
        x=valid["lcoh_scaled"],
        nbinsx=35,
        marker=dict(color="#e8a020", line=dict(color="#0b0f1a", width=0.5)),
        hovertemplate="LCOH: $%{x:.2f}/kg<br>Cells: %{y}<extra></extra>",
    ))
    for pct, label, clr in [
        (valid["lcoh_scaled"].min(),             "Min",  "#22d4b8"),
        (valid["lcoh_scaled"].mean(),            "Mean", "#3b82f6"),
        (valid["lcoh_scaled"].quantile(0.25),    "P25",  "#94a3b8"),
        (valid["lcoh_scaled"].quantile(0.75),    "P75",  "#94a3b8"),
    ]:
        fig_hist.add_vline(x=pct, line_dash="dot", line_color=clr, line_width=1.2,
                           annotation_text=f"{label}: ${pct:.2f}",
                           annotation_font=dict(color=clr, size=10))
    fig_hist.update_layout(
        **PLOT_BASE,
        xaxis=dict(title="LCOH (USD/kg H₂)", gridcolor="#1f2d45"),
        yaxis=dict(title="Grid Cells",         gridcolor="#1f2d45"),
        height=300,
        title=dict(text="LCOH Distribution Across Algeria",
                   font=dict(color="#e8a020")),
    )
    st.plotly_chart(fig_hist, use_container_width=True)

    # Scatter plots
    s1, s2 = st.columns(2)
    with s1:
        st.markdown("<div class='section-label'>LCOH vs Latitude</div>", unsafe_allow_html=True)
        fig_lat = go.Figure(go.Scatter(
            x=valid["lat"], y=valid["lcoh_scaled"], mode="markers",
            marker=dict(color=valid["lcoh_scaled"], colorscale="RdYlGn_r",
                        size=7, line=dict(color="#0b0f1a", width=0.4), showscale=False),
            hovertemplate="Lat: %{x:.1f}°N<br>LCOH: $%{y:.3f}/kg<extra></extra>",
        ))
        fig_lat.update_layout(
            **PLOT_BASE, height=300,
            xaxis=dict(title="Latitude (°N)", gridcolor="#1f2d45"),
            yaxis=dict(title="LCOH (USD/kg)", gridcolor="#1f2d45"),
        )
        st.plotly_chart(fig_lat, use_container_width=True)

    with s2:
        st.markdown("<div class='section-label'>LCOH vs Solar FLH</div>", unsafe_allow_html=True)
        fig_flh = go.Figure(go.Scatter(
            x=valid["solar_full_load_hours"], y=valid["lcoh_scaled"], mode="markers",
            marker=dict(color=valid["lat"], colorscale="Plasma", size=7,
                        line=dict(color="#0b0f1a", width=0.4),
                        colorbar=dict(title="Lat °N", thickness=10,
                                      tickfont=dict(color="#94a3b8"))),
            hovertemplate="FLH: %{x:.0f} h/yr<br>LCOH: $%{y:.3f}/kg<extra></extra>",
        ))
        fig_flh.update_layout(
            **PLOT_BASE, height=300,
            xaxis=dict(title="Solar Full Load Hours (h/yr)", gridcolor="#1f2d45"),
            yaxis=dict(title="LCOH (USD/kg)",                gridcolor="#1f2d45"),
        )
        st.plotly_chart(fig_flh, use_container_width=True)

    # Full grid table
    st.markdown("<div class='section-label'>Full Grid Results</div>", unsafe_allow_html=True)
    all_cols = ["lat", "lon", "lcoh_scaled", "lcoh_dzd_scaled",
                "solar_full_load_hours", "wind_cf_mean", "pct_renewable",
                "solar_capacity_kw", "electrolyzer_capacity_kw",
                "electrolyzer_utilization_pct"]
    all_cols = [c for c in all_cols if c in valid.columns]
    rename_map = {
        "lcoh_scaled": "LCOH USD/kg", "lcoh_dzd_scaled": "LCOH DZD/kg",
        "solar_full_load_hours": "Solar FLH", "wind_cf_mean": "Wind CF",
        "pct_renewable": "Renew. %", "solar_capacity_kw": "Solar kW",
        "electrolyzer_capacity_kw": "Elec. kW",
        "electrolyzer_utilization_pct": "Elec. util %",
    }
    tbl = valid[all_cols].rename(columns=rename_map).sort_values("LCOH USD/kg")
    st.dataframe(tbl.round(3), use_container_width=True, hide_index=True)

    # Download rescaled results
    st.download_button(
        "⬇  Download rescaled results CSV",
        data=tbl.to_csv(index=False),
        file_name="algeria_lcoh_rescaled.csv",
        mime="text/csv",
    )


# ── Tab 4: Cost Breakdown ──────────────────────────────────────────────────────
with tab4:
    cost_cols = {
        "cost_solar_sc":  "Solar PV",
        "cost_wind_sc":   "Wind",
        "cost_elec_sc":   "Electrolyzer",
        "cost_h2t_sc":    "H₂ Storage",
        "cost_bat_sc":    "Battery",
        "cost_grid_sc":   "Grid",
    }
    available = {k: v for k, v in cost_cols.items() if k in valid.columns}

    if available:
        st.markdown("<div class='section-label'>Mean Annualised Cost Breakdown (USD/kg H₂)</div>",
                    unsafe_allow_html=True)

        mean_costs = {v: valid[k].mean() / valid["h2_produced_kg"].mean()
                      for k, v in available.items()
                      if "h2_produced_kg" in valid.columns}

        if mean_costs:
            colors = ["#e8a020", "#22d4b8", "#3b82f6", "#a855f7", "#22c55e", "#ef4444"]
            fig_pie = go.Figure(go.Pie(
                labels=list(mean_costs.keys()),
                values=list(mean_costs.values()),
                hole=0.45,
                marker=dict(colors=colors[:len(mean_costs)],
                            line=dict(color="#0b0f1a", width=2)),
                textfont=dict(family="IBM Plex Mono", size=11, color="#f1f5f9"),
                hovertemplate="%{label}<br>$%{value:.4f}/kg — %{percent}<extra></extra>",
            ))
            fig_pie.update_layout(
                **PLOT_BASE, height=360,
                legend=dict(font=dict(color="#94a3b8", size=11),
                            bgcolor="rgba(0,0,0,0)", borderwidth=0),
                title=dict(text="Cost Component Share (mean across all cells)",
                           font=dict(color="#e8a020")),
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        # Stacked bar — top 20 lowest LCOH cells
        st.markdown("<div class='section-label'>Top 20 Cells — Stacked Cost Components</div>",
                    unsafe_allow_html=True)

        top20 = valid.nsmallest(20, "lcoh_scaled").copy()
        h2    = top20["h2_produced_kg"].replace(0, np.nan)
        x_labels = top20["lat"].round(1).astype(str) + "°N / " + top20["lon"].round(1).astype(str) + "°E"

        fig_bar = go.Figure()
        for (col_k, label), color in zip(available.items(), colors):
            if col_k in top20.columns:
                fig_bar.add_trace(go.Bar(
                    name=label,
                    x=x_labels,
                    y=(top20[col_k] / h2).round(4),
                    marker_color=color,
                    hovertemplate=label + ": $%{y:.4f}/kg<extra></extra>",
                ))
        fig_bar.update_layout(
            **PLOT_BASE,
            barmode="stack",
            height=340,
            xaxis=dict(title="Cell (lat / lon)", gridcolor="#1f2d45",
                       tickfont=dict(size=9), tickangle=45),
            yaxis=dict(title="LCOH (USD/kg)", gridcolor="#1f2d45"),
            legend=dict(font=dict(color="#94a3b8", size=10), bgcolor="rgba(0,0,0,0)"),
            title=dict(text="Cost Breakdown — 20 Lowest-LCOH Cells",
                       font=dict(color="#e8a020")),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    else:
        st.info("Cost component columns (`cost_solar`, `cost_wind`, …) not found in your grid CSV. "
                "Make sure `pypsa_grid.py` exports them.")