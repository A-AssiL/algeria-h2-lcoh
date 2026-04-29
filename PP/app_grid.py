"""
app_grid.py — Algeria Green Hydrogen LCOH Grid Map
Run: streamlit run app_grid.py

================================================================================
OVERVIEW
================================================================================
This Streamlit application provides an interactive visualization and analysis
tool for Algeria's green hydrogen production potential. It maps the Levelised
Cost of Hydrogen (LCOH) across a spatial grid of locations.

DATA PIPELINE:
1. atlite_grid.py - Downloads ERA5 weather data, calculates capacity factors
2. pypsa_grid.py  - Runs PyPSA optimisation for each grid cell
3. app_grid.py    - This file, visualises results interactively

DEPENDENCIES:
- streamlit>=1.28, plotly>=5.18, pandas>=2.0, numpy>=1.24
"""

# ==============================================================================
# IMPORTS
# ==============================================================================
import warnings
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st

warnings.filterwarnings("ignore")

# ==============================================================================
# PAGE CONFIGURATION
# ==============================================================================
# Configure Streamlit page appearance
# - page_title: Browser tab title
# - page_icon: Emoji favicon
# - layout: "wide" gives more horizontal space
# - initial_sidebar_state: "expanded" shows sidebar on load

st.set_page_config(
    page_title="Algeria H₂ LCOH Map",
    page_icon="🇩🇿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==============================================================================
# CUSTOM CSS STYLING
# ==============================================================================
# Define the application's visual theme using CSS variables.
# Creates a dark-mode aesthetic inspired by financial terminals.
#
# Color Palette:
#   --bg:       Main background (deep navy/black)
#   --bg2:      Sidebar background
#   --bg3:      Card/component background
#   --border:   Subtle borders
#   --amber:    Primary accent (gold) - key metrics
#   --teal:     Secondary accent - positive indicators
#   --blue:     Info/link color
#   --red:      Error/warning color
#   --green:    Success/positive color
#   --text:     Primary text
#   --muted:    Secondary/subtle text
#   --white:    High-contrast text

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

# ==============================================================================
# PLOTLY BASE THEME
# ==============================================================================
# Default styling for all Plotly charts - ensures visual consistency.
#   - paper_bgcolor: Background outside margins
#   - plot_bgcolor: Background inside margins
#   - font: Default font family and color
#   - margin: Padding around chart (l, r, t, b)

PLOT_BASE = dict(
    paper_bgcolor="#111827",
    plot_bgcolor="#0b0f1a",
    font=dict(family="IBM Plex Mono, monospace", color="#94a3b8", size=11),
    margin=dict(l=12, r=12, t=36, b=12),
)

# ==============================================================================
# DATA FILE PATHS
# ==============================================================================
# Define paths to input data files generated by preprocessing scripts.
# Expected structure:
#   project/
#   ├── app_grid.py          # This file
#   ├── atlite_grid.py       # Weather data processing
#   ├── pypsa_grid.py        # Optimisation
#   └── data/
#       ├── grid_cf_stats.csv    # Capacity factor statistics
#       └── lcoh_grid.csv        # LCOH optimisation results

import pathlib
DATA_DIR   = pathlib.Path(__file__).parent / "data"
GRID_PATH  = DATA_DIR / "lcoh_grid.csv"
STATS_PATH = DATA_DIR / "grid_cf_stats.csv"


# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================
# Utility functions for data processing, grid management, and visualization.

def ensure_cell_id(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure each grid cell has a unique identifier.
    
    The cell_id is a string combining lat/lon (e.g., "28.0_2.5").
    Used for merging data from different sources and map rendering.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame with 'lat' and 'lon' columns.
    
    Returns
    -------
    pd.DataFrame
        DataFrame with 'cell_id' column added (if not present).
    """
    df = df.copy()
    if "cell_id" not in df.columns:
        # Create cell_id from rounded lat/lon to avoid floating point issues
        df["cell_id"] = df["lat"].round(4).astype(str) + "_" + df["lon"].round(4).astype(str)
    df["cell_id"] = df["cell_id"].astype(str)
    return df


def detect_resolution(df: pd.DataFrame) -> float:
    """
    Detect the grid resolution (cell size) from the data.
    
    Calculated as the median spacing between adjacent longitude values.
    Used to properly size map markers and determine cell boundaries.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame with 'lon' column.
    
    Returns
    -------
    float
        Grid resolution in degrees (typically ~0.2° for 20km grid).
    """
    lons = np.sort(df["lon"].unique())
    return float(np.round(np.median(np.diff(lons)), 4)) if len(lons) > 1 else 1.0


def make_complete_grid(df: pd.DataFrame, resolution: float) -> pd.DataFrame:
    """
    Create a complete rectangular grid from sparse data points.
    
    Fills gaps in data by generating all possible lat/lon combinations
    within the bounding box (e.g., for cells missing due to land mask).
    
    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame with 'lat' and 'lon' columns (may be sparse).
    resolution : float
        Grid resolution in degrees.
    
    Returns
    -------
    pd.DataFrame
        Complete grid with all lat/lon combinations, NaN for missing cells.
    """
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
    """
    Build GeoJSON FeatureCollection for choropleth mapping.
    
    Converts grid cell coordinates into GeoJSON format for Plotly's
    Choroplethmapbox trace type. Each cell becomes a polygon (square).
    
    Parameters
    ----------
    lats, lons, cell_ids : tuple
        Latitude, longitude, and unique IDs for each cell.
    resolution : float
        Grid resolution in degrees (determines polygon size).
    
    Returns
    -------
    dict
        GeoJSON FeatureCollection with polygon geometries.
    """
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


# ==============================================================================
# DATA LOADING FUNCTIONS
# ==============================================================================
# Functions to load preprocessed grid data from CSV files.
# Cached with @st.cache_data to avoid reloading on every interaction.

@st.cache_data
def load_grid() -> pd.DataFrame:
    """
    Load the LCOH optimisation results from PyPSA.
    
    Returns
    -------
    pd.DataFrame
        Grid data with columns:
        - lat, lon: Geographic coordinates
        - lcoh_usd_per_kg: Levelised cost of hydrogen ($/kg)
        - solar_full_load_hours: Solar PV capacity factor
        - wind_cf_mean: Wind capacity factor
        - pct_renewable: % of electricity from renewables
        - Various cost components
    
    Filtering
    ---------
    - Removes rows with missing LCOH values
    - Removes rows where LCOH > $50/kg (outliers/unrealistic)
    """
    if not GRID_PATH.exists():
        return pd.DataFrame()
    df = pd.read_csv(GRID_PATH)
    df = df[df["lcoh_usd_per_kg"].notna() & (df["lcoh_usd_per_kg"] < 50)]
    return ensure_cell_id(df)


@st.cache_data
def load_stats() -> pd.DataFrame:
    """
    Load capacity factor statistics from ERA5 weather data.
    
    Returns
    -------
    pd.DataFrame
        Statistics data with solar/wind resource quality metrics.
    """
    if not STATS_PATH.exists():
        return pd.DataFrame()
    return ensure_cell_id(pd.read_csv(STATS_PATH, index_col=0))


# ==============================================================================
# FINANCIAL RESCALING
# ==============================================================================
# Recalculate LCOH with different financial assumptions.
# Allows users to explore sensitivity to cost and financing parameters.

def rescale_lcoh(
    base_df, new_discount, new_lifetime, new_solar_capex,
    new_elec_capex, new_elec_eff, new_grid_price, new_dzd_usd,
    base_discount=0.08, base_lifetime=25, base_solar_capex=600.0,
    base_elec_capex=700.0, base_elec_eff=55.0,
    base_grid_price=9.0,  base_dzd_usd=134.5,
) -> pd.DataFrame:
    """
    Recalculate LCOH with modified financial and technology parameters.
    
    Applies scaling factors to base case costs. Does NOT re-run PyPSA
    optimisation - simply adjusts existing cost components proportionally.
    
    Parameters
    ----------
    base_df : pd.DataFrame
        Original grid data from PyPSA optimisation.
    new_discount : float
        New discount rate (WACC) as decimal (e.g., 0.08 for 8%).
    new_lifetime : int
        New project lifetime in years.
    new_solar_capex : float
        New solar CAPEX in USD/kW.
    new_elec_capex : float
        New electrolyzer CAPEX in USD/kW.
    new_elec_eff : float
        New electrolyzer efficiency in kWh/kg H2.
    new_grid_price : float
        New grid electricity price in DZD/kWh.
    new_dzd_usd : float
        New DZD to USD exchange rate.
    base_* : float
        Original (baseline) parameter values for scaling.
    
    Returns
    -------
    pd.DataFrame
        DataFrame with additional columns:
        - cost_solar_sc, cost_wind_sc, cost_elec_sc, cost_h2t_sc,
          cost_bat_sc, cost_grid_sc: Scaled cost components
        - total_scaled: Total annual cost
        - lcoh_scaled: LCOH in USD/kg
        - lcoh_dzd_scaled: LCOH in DZD/kg
    
    Scaling Methodology
    -------------------
    1. CRF ratio: crf_r = CRF(new) / CRF(base)
    2. Solar: cost × crf_r × (new_capex / base_capex)
    3. Wind: cost × crf_r
    4. Electrolyzer: cost × crf_r × (new_capex × new_eff / base_capex × base_eff)
    5. Grid: cost × (new_price / new_dzd) / (base_price / base_dzd)
    6. LCOH = total_annual_cost / hydrogen_produced_kg
    """
    df = base_df.copy()

    def crf(r, n):
        """Capital Recovery Factor: r(1+r)^n / [(1+r)^n - 1]"""
        return (1 / n) if r == 0 else r * (1 + r) ** n / ((1 + r) ** n - 1)

    # Ratio of new to base CRF (captures discount rate + lifetime effect)
    crf_r  = crf(new_discount, new_lifetime) / crf(base_discount, base_lifetime)
    # Solar CAPEX scaling factor
    sol_r  = new_solar_capex / base_solar_capex
    # Electrolyzer scaling: CAPEX × efficiency ratio
    elec_r = (new_elec_capex * (new_elec_eff / base_elec_eff)) / base_elec_capex
    # Grid electricity cost scaling (in USD terms)
    grid_r = (new_grid_price / new_dzd_usd) / (base_grid_price / base_dzd_usd)

    # Apply scaling factors to each cost component
    df["cost_solar_sc"] = df["cost_solar"]       * crf_r * sol_r
    df["cost_wind_sc"]  = df["cost_wind"]         * crf_r
    df["cost_elec_sc"]  = df["cost_electrolyzer"] * crf_r * elec_r
    df["cost_h2t_sc"]   = df["cost_h2_storage"]   * crf_r
    df["cost_bat_sc"]   = df["cost_battery"]      * crf_r
    df["cost_grid_sc"]  = df["cost_grid"]         * grid_r

    # Calculate total scaled cost and LCOH
    df["total_scaled"] = (
        df["cost_solar_sc"] + df["cost_wind_sc"] + df["cost_elec_sc"]
        + df["cost_h2t_sc"] + df["cost_bat_sc"]  + df["cost_grid_sc"]
    )
    h2_kg = df["h2_produced_kg"].replace(0, np.nan)
    df["lcoh_scaled"]     = df["total_scaled"] / h2_kg
    df["lcoh_dzd_scaled"] = df["lcoh_scaled"] * new_dzd_usd
    return df


# ==============================================================================
# MAP BUILDER
# ==============================================================================
# Functions to create interactive maps of grid data using Plotly.

# Color scales available for map visualization.
# _r suffix indicates reversed scale (low values = green, high = red).
COLORSCALES = {
    "RdYlGn (reversed)": "RdYlGn_r",  # Green=low, Red=high (good for LCOH)
    "Viridis":            "Viridis",   # Perceptually uniform, colorblind-friendly
    "Plasma":             "Plasma",   # Blue-pink-yellow
    "Turbo":              "Turbo",    # Rainbow alternative
    "Spectral (rev)":     "Spectral_r", # Red-blue diverging
    "YlOrRd":             "YlOrRd",   # Yellow-Orange-Red (good for solar)
    "Blues":              "Blues",    # Sequential blue (good for wind)
    "Cividis":            "Cividis",  # Colorblind-friendly, dark background optimal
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
    """
    Create an interactive choropleth map of grid data.
    
    Parameters
    ----------
    df_data : pd.DataFrame
        Grid data with lat, lon, and metric columns.
    col_name : str
        Column name of the metric to display (e.g., 'lcoh_scaled').
    col_label : str
        Display label for the metric (e.g., 'LCOH USD/kg').
    cs : str
        Plotly colorscale name (from COLORSCALES dict).
    title : str
        Map title displayed in the chart.
    opacity : float
        Marker opacity (0-1). Lower = more transparent.
    height : int
        Chart height in pixels.
    mapbox_style : str
        Mapbox style: "carto-darkmatter", "carto-positron",
        "open-street-map", or "white-bg".
    zoom : float
        Initial zoom level (higher = more zoomed in).
    center_lat, center_lon : float
        Initial map center coordinates.
    
    Returns
    -------
    go.Figure
        Plotly figure ready for display in Streamlit.
    
    Hover Information
    ----------------
    Each cell shows on hover:
    - Geographic coordinates (lat/lon)
    - Selected metric value
    - Solar full-load hours
    - Wind capacity factor
    - Renewable electricity share
    - Electrolyzer utilization
    """
    resolution = detect_resolution(df_data)

    # Create complete grid (including empty cells) for background
    full_grid = make_complete_grid(df_data, resolution)
    geo_bg = build_geojson(
        tuple(full_grid["lat"].round(4)),
        tuple(full_grid["lon"].round(4)),
        tuple(full_grid["cell_id"]),
        resolution,
    )

    # Filter to rows with valid data for the selected metric
    df_plot = df_data[df_data[col_name].notna()].copy()
    df_plot["cell_id"] = df_plot["cell_id"].astype(str)
    geo_data = build_geojson(
        tuple(df_plot["lat"].round(4)),
        tuple(df_plot["lon"].round(4)),
        tuple(df_plot["cell_id"]),
        resolution,
    )

    # Get additional metrics for hover text
    flh   = df_plot.get("solar_full_load_hours", pd.Series(dtype=float))
    renew = df_plot.get("pct_renewable",         pd.Series(dtype=float))
    elec  = df_plot.get("electrolyzer_utilization_pct", pd.Series(dtype=float))

    flh   = flh.reindex(df_plot.index).fillna(0)
    renew = renew.reindex(df_plot.index).fillna(0)
    elec  = elec.reindex(df_plot.index).fillna(0)

    # Build hover text for each cell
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

    # Layer 1 — transparent grid outline (shows cell boundaries)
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


# ==============================================================================
# SIDEBAR CONTROLS
# ==============================================================================
# The sidebar contains all user input controls for adjusting display
# and financial parameters. Wrapped in st.sidebar context.

with st.sidebar:
    # Header with title and subtitle
    st.markdown(
        "<h2 style='margin:0 0 2px 0;font-size:18px'>🇩🇿 Algeria H₂</h2>"
        "<div style='font-size:11px;color:#475569;font-family:IBM Plex Mono,monospace;"
        "letter-spacing:.05em;margin-bottom:16px'>LCOH GRID EXPLORER</div>",
        unsafe_allow_html=True,
    )

    # Load data files (cached)
    grid_df  = load_grid()
    stats_df = load_stats()
    has_data = len(grid_df) > 0

    # Display data availability status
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

    # ── Map Display Controls ─────────────────────────────────────────────────
    st.markdown("<div class='section-label'>🗺️ Map Display</div>", unsafe_allow_html=True)

    # Metric selector: what data to display on the map
    map_metric = st.selectbox(
        "Color cells by",
        options=[
            "LCOH (USD/kg H₂)",        # Primary cost metric
            "LCOH (DZD/kg H₂)",       # Local currency
            "Solar Full Load Hours",  # Solar resource quality
            "Wind CF Mean",           # Wind resource quality
            "Renewable Share (%)",    # Green electricity fraction
            "Electrolyzer Utilization (%)",  # Electrolyzer operating fraction
            "Solar Capacity (kW)",    # Installed solar capacity
            "Electrolyzer Capacity (kW)",   # Installed electrolyzer capacity
        ],
        label_visibility="collapsed",
    )

    # Color scale selector
    colorscale_name = st.selectbox("Color scale", list(COLORSCALES.keys()), index=0)
    colorscale = COLORSCALES[colorscale_name]

    # Base map style selector
    mapbox_style = st.selectbox(
        "Map style",
        ["carto-darkmatter", "carto-positron", "open-street-map", "white-bg"],
        index=0,
    )

    # Cell opacity slider (transparency)
    cell_opacity = st.slider("Cell opacity", 0.10, 1.0, 0.65, 0.05,
                             help="Lower = see the base map through cells")

    # ── Financial Assumptions ──────────────────────────────────────────────
    st.markdown("<div class='section-label'>💰 Financial Assumptions</div>", unsafe_allow_html=True)

    col_a, col_b = st.columns(2)
    with col_a:
        # Weighted Average Cost of Capital (discount rate)
        # Higher WACC = higher LCOH (more interest paid over project life)
        discount_rate = st.slider("WACC (%)", 3, 20, 8, 1) / 100
    with col_b:
        # Project lifetime in years
        # Longer lifetime = lower annual cost = lower LCOH
        project_lifetime = st.slider("Lifetime (yr)", 10, 30, 25, 1)

    col_c, col_d = st.columns(2)
    with col_c:
        # Grid electricity price in Algerian Dinar per kWh
        grid_price_dzd = st.slider("Grid (DZD/kWh)", 3.0, 25.0, 9.0, 0.5)
    with col_d:
        # Exchange rate: DZD per USD
        dzd_to_usd = st.number_input("DZD/USD", value=134.5, step=1.0, min_value=1.0)

    # ── Technology Cost Parameters ─────────────────────────────────────────
    st.markdown("<div class='section-label'>⚙️ Technology Costs</div>", unsafe_allow_html=True)

    # Solar PV CAPEX in USD per kW
    solar_capex     = st.slider("Solar CAPEX (USD/kW)",             200,  1500, 600,  25)
    # Electrolyzer CAPEX in USD per kW
    elec_capex      = st.slider("Electrolyzer CAPEX (USD/kW)",      200,  2000, 700,  50)
    # Electrolyzer efficiency: kWh electricity per kg H2 (lower = better)
    elec_efficiency = st.slider("Electrolyzer efficiency (kWh/kg)", 40.0, 80.0, 55.0, 1.0)

    st.markdown("<br>", unsafe_allow_html=True)
    # Apply button triggers LCOH recalculation
    apply_btn = st.button("⟳  APPLY & RECALCULATE", use_container_width=True)

    # ── Data Export ─────────────────────────────────────────────────────────
    st.markdown("<div class='section-label'>📥 Export</div>", unsafe_allow_html=True)
    if has_data:
        st.download_button(
            "⬇  Download full grid CSV",
            data=grid_df.to_csv(index=False),
            file_name="algeria_lcoh_grid.csv",
            mime="text/csv",
            use_container_width=True,
        )


# ==============================================================================
# PAGE HEADER
# ==============================================================================
# Main title and description displayed at the top of the app.

st.markdown(
    "<h1 style='font-size:22px;margin-bottom:4px'>🇩🇿 Algeria — Green Hydrogen LCOH Grid</h1>"
    "<p style='color:#475569;font-size:13px;margin-top:0;font-family:IBM Plex Mono,monospace'>"
    "Spatial Levelised Cost of Hydrogen &nbsp;·&nbsp; ERA5 Weather &nbsp;·&nbsp; PyPSA Optimisation</p>",
    unsafe_allow_html=True,
)


# ==============================================================================
# NO DATA — ONBOARDING SCREEN
# ==============================================================================
# Displayed when data files don't exist yet.
# Provides clear instructions on how to generate the required data.

if not has_data:
    st.markdown("---")
    
    # Three-column layout for step-by-step instructions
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


# ==============================================================================
# LCOH RESCALING
# ==============================================================================
# Recalculate LCOH when parameters change or on first load.
# Uses Streamlit session state to cache the rescaled data.

if "scaled_df" not in st.session_state or apply_btn:
    with st.spinner("Rescaling LCOH with new parameters…"):
        st.session_state.scaled_df = rescale_lcoh(
            grid_df, discount_rate, project_lifetime, solar_capex,
            elec_capex, elec_efficiency, grid_price_dzd, dzd_to_usd,
        )

# Get the rescaled data from session state
scaled_df = st.session_state.scaled_df

# Filter to valid cells (have calculated LCOH and within reasonable range)
valid = scaled_df[scaled_df["lcoh_scaled"].notna() & (scaled_df["lcoh_scaled"] < 50)].copy()


# ==============================================================================
# KEY PERFORMANCE INDICATORS
# ==============================================================================
# Summary metrics displayed in a row at the top of the main content area.
# These give quick insight into the overall grid performance.

# Calculate statistics from valid cells
lcoh_min  = valid["lcoh_scaled"].min()      # Best (lowest) LCOH
lcoh_mean = valid["lcoh_scaled"].mean()     # Average LCOH
lcoh_max  = valid["lcoh_scaled"].max()      # Worst (highest) LCOH
lcoh_base = grid_df["lcoh_usd_per_kg"].mean()  # Original base LCOH
delta_pct = (lcoh_mean - lcoh_base) / lcoh_base * 100  # % change from base

# Display five KPI metrics in a row
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("🏆 Min LCOH",    f"${lcoh_min:.2f}/kg",  help="Lowest cost cell in the grid")
k2.metric("📊 Mean LCOH",   f"${lcoh_mean:.2f}/kg", delta=f"{delta_pct:+.1f}% vs base",
          help="Grid-wide average (vs base scenario)")
k3.metric("📈 Max LCOH",    f"${lcoh_max:.2f}/kg",  help="Highest cost cell")
k4.metric("🔢 Grid Cells",  f"{len(valid):,}",       help="Valid optimised cells")
k5.metric("♻️ Max Renew.",  f"{valid['pct_renewable'].max():.0f}%",
          help="Highest renewable share cell")

st.markdown("---")


# ==============================================================================
# METRIC MAPPING
# ==============================================================================
# Map display names to DataFrame column names.
# Allows user to select from friendly names while code uses actual column names.

# Dictionary: UI display name -> (DataFrame column, display label)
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

# Get column names for the selected metric
col_name, col_label = METRIC_MAP[map_metric]

# Fallback to base LCOH if scaled column doesn't exist
if col_name not in scaled_df.columns:
    col_name, col_label = "lcoh_usd_per_kg", "LCOH USD/kg"


# ==============================================================================
# TAB INTERFACE
# ==============================================================================
# Main content organized into four tabs:
# 1. LCOH Map - Interactive map of hydrogen costs
# 2. Solar Resource - Solar and wind resource quality maps
# 3. Statistics - Distribution charts and analysis
# 4. Cost Breakdown - Pie charts and bar charts of cost components

tab1, tab2, tab3, tab4 = st.tabs(["🗺️  LCOH MAP", "☀️  SOLAR RESOURCE", "📊  STATISTICS", "📋  COST BREAKDOWN"])


# ==============================================================================
# TAB 1: LCOH MAP
# ==============================================================================
# Interactive map showing LCOH across Algeria with top 10 lowest-LCOH cells table.

with tab1:
    # Create and display the main LCOH map
    fig_map = make_grid_map(
        scaled_df, col_name, col_label, colorscale,
        f"Algeria — {map_metric}",
        opacity=cell_opacity,
        height=620,
        mapbox_style=mapbox_style,
    )
    st.plotly_chart(fig_map, use_container_width=True)

    # Display top 10 lowest-LCOH cells as a table
    st.markdown("<div class='section-label'>🏆 Top 10 Lowest-LCOH Cells</div>",
                unsafe_allow_html=True)

    # Define columns to display
    display_best = ["lat", "lon", "lcoh_scaled", "lcoh_dzd_scaled",
                    "solar_full_load_hours", "wind_cf_mean", "pct_renewable"]
    display_best = [c for c in display_best if c in valid.columns]
    
    # Get top 10 cells and rename columns for display
    best_n = valid.nsmallest(10, "lcoh_scaled")[display_best].copy()
    best_n.columns = [
        {"lat": "Lat °N", "lon": "Lon °E", "lcoh_scaled": "LCOH USD/kg",
         "lcoh_dzd_scaled": "LCOH DZD/kg", "solar_full_load_hours": "Solar FLH",
         "wind_cf_mean": "Wind CF", "pct_renewable": "Renew. %"}.get(c, c)
        for c in display_best
    ]
    
    # Display the dataframe with appropriate rounding
    st.dataframe(
        best_n.round({"LCOH USD/kg": 3, "LCOH DZD/kg": 0,
                      "Solar FLH": 0, "Wind CF": 3, "Renew. %": 1}),
        use_container_width=True, hide_index=True,
    )


# ==============================================================================
# TAB 2: SOLAR RESOURCE
# ==============================================================================
# Maps showing solar and wind resource quality plus scatter plot comparison.

with tab2:
    # Use stats_df if available, otherwise fall back to scaled_df
    src_df = stats_df if len(stats_df) > 0 else scaled_df

    if "solar_full_load_hours" in src_df.columns and "wind_cf_mean" in src_df.columns:
        col_left, col_right = st.columns(2)

        # Solar Full Load Hours map
        with col_left:
            st.markdown("<div class='section-label'>☀️ Solar Full Load Hours</div>",
                        unsafe_allow_html=True)
            st.plotly_chart(
                make_grid_map(src_df, "solar_full_load_hours", "FLH h/yr",
                              "YlOrRd", "Solar PV Full Load Hours (ERA5)",
                              opacity=cell_opacity, height=440, mapbox_style=mapbox_style),
                use_container_width=True,
            )

        # Wind Capacity Factor map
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


# ==============================================================================
# TAB 3: STATISTICS
# ==============================================================================
# LCOH distribution histogram, scatter plots, and full data table.

with tab3:
    # ── LCOH Distribution Histogram ─────────────────────────────────────────
    st.markdown("<div class='section-label'>LCOH Distribution</div>", unsafe_allow_html=True)
    
    # Create histogram of LCOH values across all grid cells
    fig_hist = go.Figure(go.Histogram(
        x=valid["lcoh_scaled"],
        nbinsx=35,
        marker=dict(color="#e8a020", line=dict(color="#0b0f1a", width=0.5)),
        hovertemplate="LCOH: $%{x:.2f}/kg<br>Cells: %{y}<extra></extra>",
    ))
    
    # Add vertical lines for key statistics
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

    # ── Scatter Plots ───────────────────────────────────────────────────────
    s1, s2 = st.columns(2)
    
    with s1:
        # LCOH vs Latitude scatter plot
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
        # LCOH vs Solar FLH scatter plot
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

    # ── Full Grid Table ───────────────────────────────────────────────────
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


# ==============================================================================
# TAB 4: COST BREAKDOWN
# ==============================================================================
# Pie chart of cost components and stacked bar chart for top 20 cells.

with tab4:
    # Map of cost column names to display labels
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
        # ── Cost Component Pie Chart ─────────────────────────────────────
        st.markdown("<div class='section-label'>Mean Annualised Cost Breakdown (USD/kg H₂)</div>",
                    unsafe_allow_html=True)

        # Calculate mean cost per kg H2 for each component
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

        # ── Stacked Bar Chart for Top 20 Cells ─────────────────────────────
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