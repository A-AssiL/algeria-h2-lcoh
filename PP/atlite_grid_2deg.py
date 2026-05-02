"""
atlite_grid_gpu2.py — ERA5 → custom GPU kernels → Capacity Factors

Pipeline
--------
  ERA5 NetCDF files
       │
       ▼
  merge_era5_files()          [CPU — xarray I/O, same as before]
       │
       ▼
  gpu_solar_cf()              [GPU — pure CuPy, replaces atlite.pv()]
  gpu_wind_cf()               [GPU — pure CuPy, replaces atlite.wind()]
       │
       ▼
  CSV outputs

Solar model (GPU kernels)
--------------------------
  1. Declination & hour angle   → solar zenith angle  (per time step, vectorised)
  2. Air-mass correction        → clear-sky transmittance
  3. Perez transposition model  → tilted-plane irradiance (direct + diffuse + reflected)
  4. Temperature derating       → panel efficiency as f(T_cell)
  5. CF = G_tilted / G_STC      (G_STC = 1000 W m⁻²)

Wind model (GPU kernels)
-------------------------
  1. Logarithmic wind profile   → hub-height wind speed (100 m)
  2. Power-curve lookup         → normalised power output
  3. CF = P / P_rated

Everything from step 1 onward is a vectorised CuPy operation over the full
(T × N_cells) arrays — no Python loops over time or cells.

Usage
-----
    python atlite_grid_gpu2.py
    python atlite_grid_gpu2.py --year 2024 --force
    python atlite_grid_gpu2.py --no-gpu      # NumPy fallback
"""

from __future__ import annotations
import argparse
import sys
import textwrap
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
from pathlib import Path

import numpy as np
import pandas as pd
from shapely.geometry import Point, Polygon

# ── paths ────────────────────────────────────────────────────────────────────
ROOT     = Path(__file__).parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

GRID_CELLS_PATH = DATA_DIR / "grid_cells.csv"
ATLITE_NC       = DATA_DIR / "algeria_era5_cutout.nc"
STATS_PATH      = DATA_DIR / "grid_cf_stats.csv"

FILE_PAIRS = [
    ("era5_p1_accum.nc",  "era5_p1_instant.nc",  "Jan-Apr"),
    ("era5_p2_accum.nc",  "era5_p2_instant.nc",  "May-Aug"),
    ("era5_p3_accum.nc",  "era5_p3_instant.nc",  "Sep-Dec"),
]

ALGERIA_BORDER = Polygon([
    (-1.79, 35.84), (-1.21, 35.60), (-0.63, 35.73), (0.00, 35.93),
    (0.57,  36.07), (1.33,  36.17), (2.45,  36.59), (3.06,  36.74),
    (3.48,  36.76), (4.05,  36.72), (4.76,  36.07), (5.08,  36.75),
    (5.41,  36.19), (5.77,  36.82), (6.26,  36.45), (6.61,  36.37),
    (7.43,  36.46), (7.77,  36.90), (8.12,  35.40),
    (8.57,  34.50), (9.05,  33.50), (9.52,  30.23),
    (9.84,  26.50), (9.94,  24.00), (9.36,  23.00),
    (8.57,  21.50), (5.83,  19.45),
    (4.23,  19.14), (3.12,  19.14), (1.16,  20.73),
    (0.16,  14.99),
    (-4.82, 14.99), (-5.40, 15.49), (-5.65, 16.57),
    (-8.67, 27.66), (-8.67, 28.70),
    (-8.00, 32.50), (-6.36, 34.01), (-4.35, 35.17),
    (-3.16, 35.24), (-1.79, 35.84),
])

# ── turbine power curve (Vestas V112 3 MW) ───────────────────────────────────
# Wind speed breakpoints (m/s) and normalised power (0-1)
_TURBINE_SPEED = np.array([
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13,
    14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26,
], dtype=np.float32)

_TURBINE_POWER = np.array([
    0.000, 0.000, 0.000, 0.022, 0.057, 0.111, 0.187, 0.287,
    0.415, 0.563, 0.716, 0.856, 0.953, 0.994, 1.000, 1.000,
    1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000,
    1.000, 1.000, 0.000,   # cut-out at 25 m/s → 26 m/s ramp to 0
], dtype=np.float32)


# =============================================================================
# GPU bootstrap
# =============================================================================
def _init_gpu(force_cpu: bool = False):
    if force_cpu:
        print("  [GPU] --no-gpu: running on CPU (NumPy)")
        return np, False
    try:
        import cupy as cp
        # Force nvrtc kernel compilation NOW — catches missing DLL early
        cp.zeros(1, dtype=cp.float32).copy()
        dev   = cp.cuda.Device()
        props = cp.cuda.runtime.getDeviceProperties(dev.id)
        name  = props["name"].decode() if isinstance(props["name"], bytes) else props["name"]
        mem   = props["totalGlobalMem"] / 2**30
        print(f"  [GPU] {name}  ({mem:.1f} GB VRAM)  CuPy {cp.__version__}")
        return cp, True
    except Exception as exc:
        print(f"  [GPU] CuPy unavailable ({exc.__class__.__name__}) → NumPy fallback")
        return np, False


def _to_np(arr, xp):
    """Move array from device to host regardless of xp."""
    return xp.asnumpy(arr) if xp.__name__ == "cupy" else np.asarray(arr)


def _to_gpu(arr, xp, dtype=None):
    """Move numpy array to device."""
    a = xp.asarray(arr)
    return a.astype(dtype) if dtype is not None else a


# =============================================================================
# 1. Grid cells
# =============================================================================
def build_grid_cells(resolution: float = 0.2) -> pd.DataFrame:
    lons = np.arange(-8.5, 10.5 + resolution, resolution)
    lats = np.arange(19.5, 37.5 + resolution, resolution)
    cells = [
        {"cell_id": f"{lat:.1f}_{lon:.1f}",
         "lat": round(float(lat), 1),
         "lon": round(float(lon), 1)}
        for lat in lats for lon in lons
        if ALGERIA_BORDER.contains(Point(lon, lat))
    ]
    df = pd.DataFrame(cells)
    print(f"+ {len(df)} grid cells at {resolution}° resolution")
    return df


# =============================================================================
# 2. Check input files
# =============================================================================
def check_input_files():
    missing, pairs = [], []
    for a, i, label in FILE_PAIRS:
        ap, ip = DATA_DIR / a, DATA_DIR / i
        if not ap.exists(): missing.append(str(ap))
        if not ip.exists(): missing.append(str(ip))
        pairs.append((ap, ip, label))
    if missing:
        print("\n  Missing:"); [print(f"   {f}") for f in missing]
        sys.exit(1)
    print("+ All 6 ERA5 input files found")
    return pairs


# =============================================================================
# 3. ERA5 merge (CPU — same as before, produces the .nc cutout)
# =============================================================================
def _drop_problem_dims(ds):
    EXTRA = ("expver", "number", "realization", "surface")
    if "valid_time" in ds.dims:
        ds = ds.rename({"valid_time": "time"}) if "time" not in ds.dims \
             else ds.drop_dims("valid_time")
    elif "valid_time" in ds.coords:
        ds = ds.drop_vars("valid_time")
    for n in EXTRA:
        ds = ds.drop_vars(n, errors="ignore")
    return ds


def _harmonise_grid(datasets, decimals=4):
    if len(datasets) <= 1: return datasets
    ref = datasets[0]
    lat_name = next((c for c in ("latitude","lat","y") if c in ref.coords), None)
    lon_name = next((c for c in ("longitude","lon","x") if c in ref.coords), None)
    if not lat_name or not lon_name: return datasets
    rlat = np.round(ref[lat_name].values, decimals)
    rlon = np.round(ref[lon_name].values, decimals)
    out = []
    for i, ds in enumerate(datasets):
        ds = ds.assign_coords({lat_name: np.round(ds[lat_name].values, decimals),
                               lon_name: np.round(ds[lon_name].values, decimals)})
        ds = ds.reindex({lat_name: rlat, lon_name: rlon}, method="nearest", tolerance=0.5)
        out.append(ds)
        print(f"    Part {i+1}: {len(rlat)} lat × {len(rlon)} lon")
    return out


def _deaccumulate(ds, variables, xp=np):
    ds_out = ds.copy(deep=True)
    for var in variables:
        if var not in ds_out: continue
        data_gpu = _to_gpu(ds_out[var].values, xp, xp.float32)
        diff     = xp.diff(data_gpu, axis=0)
        raw_tail = data_gpu[1:]
        tail     = xp.where(diff >= 0, diff, raw_tail)
        deacc    = xp.concatenate([data_gpu[:1], tail], axis=0)
        deacc    = xp.clip(deacc / 3600.0, 0, None)
        ds_out[var].values[:] = _to_np(deacc, xp)
    return ds_out


def merge_era5_files(pairs, year, xp=np, force=False):
    import json, atlite, xarray as xr

    if ATLITE_NC.exists() and not force:
        print(f"  Loading cached cutout: {ATLITE_NC.name}")
        cutout = atlite.Cutout(path=str(ATLITE_NC))
        print(f"+ Cutout loaded — {len(cutout.coords['time'])} time steps")
        return cutout

    print("  Loading ERA5 part files …")
    accum_parts, instant_parts = [], []
    for ap, ip, label in pairs:
        print(f"    {label} …", end=" ", flush=True)
        ds_acc = _drop_problem_dims(xr.open_dataset(str(ap),  engine="netcdf4"))
        ds_ins = _drop_problem_dims(xr.open_dataset(str(ip), engine="netcdf4"))
        accum_parts.append(ds_acc); instant_parts.append(ds_ins)
        print("ok")

    print("  Harmonising grids …")
    print("  accum:");   accum_parts   = _harmonise_grid(accum_parts)
    print("  instant:"); instant_parts = _harmonise_grid(instant_parts)

    print("  Concatenating …")
    ds_accum   = xr.concat(accum_parts,   dim="time").sortby("time")
    ds_instant = xr.concat(instant_parts, dim="time").sortby("time")

    accum_vars = [v for v in ds_accum.data_vars
                  if any(k in v for k in ("ssrd","fdir","tisr","ssr","str"))]
    if accum_vars:
        print(f"  De-accumulating (GPU): {accum_vars}")
        ds_accum = _deaccumulate(ds_accum, accum_vars, xp=xp)

    ds = xr.merge([ds_accum, ds_instant], join="override")

    coord_rename = {}
    if "longitude" in ds.coords: coord_rename["longitude"] = "x"
    if "latitude"  in ds.coords: coord_rename["latitude"]  = "y"
    if coord_rename: ds = ds.rename(coord_rename)
    ds = ds.assign_coords(lon=ds["x"], lat=ds["y"])

    var_rename = {}
    if "tisr" in ds: var_rename["tisr"] = "influx_toa"
    if "fdir" in ds: var_rename["fdir"] = "influx_direct"
    if "ssrd" in ds and "fdir" in ds:
        ssrd = _to_gpu(ds["ssrd"].values, xp, xp.float32)
        fdir = _to_gpu(ds["fdir"].values, xp, xp.float32)
        diff = _to_np(xp.clip(ssrd - fdir, 0, None), xp)
        ds["influx_diffuse"] = ds["ssrd"].copy(data=diff)
        ds = ds.drop_vars("ssrd")
    elif "ssrd" in ds:
        var_rename["ssrd"] = "influx_diffuse"
    if "t2m" in ds: var_rename["t2m"] = "temperature"
    ds = ds.rename({k: v for k, v in var_rename.items() if k in ds})

    if "influx_toa" not in ds and "influx_direct" in ds and "influx_diffuse" in ds:
        d = _to_gpu(ds["influx_direct"].values,  xp, xp.float32)
        f = _to_gpu(ds["influx_diffuse"].values, xp, xp.float32)
        ds["influx_toa"] = ds["influx_direct"].copy(
            data=_to_np(xp.clip((d + f) * 1.20, 0, None), xp))

    if "u100" in ds and "v100" in ds:
        u = _to_gpu(ds["u100"].values, xp, xp.float32)
        v = _to_gpu(ds["v100"].values, xp, xp.float32)
        ds["wnd100m"] = ds["u100"].copy(data=_to_np(xp.sqrt(u**2 + v**2), xp))
        ds = ds.drop_vars(["u100","v100"])
    elif "u10" in ds and "v10" in ds:
        u = _to_gpu(ds["u10"].values, xp, xp.float32)
        v = _to_gpu(ds["v10"].values, xp, xp.float32)
        ds["wnd100m"] = ds["u10"].copy(data=_to_np(xp.sqrt(u**2 + v**2), xp))
        ds = ds.drop_vars(["u10","v10"])
        print("  WARNING: using 10 m wind as fallback for 100 m")

    if "fsr" in ds:
        fsr = _to_np(xp.clip(_to_gpu(ds["fsr"].values, xp, xp.float32), 1e-5, None), xp)
        ds["roughness"] = ds["fsr"].copy(data=fsr)
        ds = ds.drop_vars("fsr")
    elif "roughness" not in ds and "wnd100m" in ds:
        shape = ds["wnd100m"].values.shape
        ds["roughness"] = ds["wnd100m"].copy(
            data=_to_np(xp.full(shape, 2e-4, dtype=xp.float32), xp))

    FEATURE_MAP = {
        "influx":      ["influx_toa","influx_direct","influx_diffuse"],
        "wind":        ["wnd100m","roughness"],
        "temperature": ["temperature"],
    }
    prepared = [f for f, needed in FEATURE_MAP.items() if all(v in ds for v in needed)]
    ds.attrs.update({"module": "era5", "prepared_features": json.dumps(prepared),
                     "history": f"Merged ERA5, year={year}"})

    print(f"\n  Variables : {sorted(ds.data_vars)}")
    print(f"  Time steps: {len(ds['time'])}")
    print(f"  Features  : {prepared}\n")

    print(f"  Writing {ATLITE_NC.name} …", flush=True)
    ds.to_netcdf(str(ATLITE_NC))
    print(f"+ Saved ({ATLITE_NC.stat().st_size/1e6:.0f} MB)")
    cutout = atlite.Cutout(path=str(ATLITE_NC))
    print(f"+ Cutout — {len(cutout.coords['time'])} time steps")
    return cutout


# =============================================================================
# 4a. GPU Solar CF kernel  (replaces atlite.pv)
# =============================================================================
def gpu_solar_cf(
    timestamps,          # numpy datetime64 array  shape (T,)
    lats_cell,           # numpy float32           shape (N,)  cell latitudes
    lons_cell,           # numpy float32           shape (N,)  cell longitudes
    influx_direct,       # numpy float32           shape (T, lat_grid, lon_grid)
    influx_diffuse,      # numpy float32           shape (T, lat_grid, lon_grid)
    temperature,         # numpy float32           shape (T, lat_grid, lon_grid)
    grid_lats,           # numpy float32           shape (lat_grid,)
    grid_lons,           # numpy float32           shape (lon_grid,)
    albedo_val: float = 0.28,
    xp = np,
) -> np.ndarray:
    """
    Pure CuPy solar CF model — Perez transposition + temperature derating.

    Returns numpy array shape (T, N) — capacity factors 0..1.

    Physics steps (all vectorised over T × N on GPU):
    ──────────────────────────────────────────────────
    1. Day-of-year → solar declination (Spencer equation)
    2. UTC hour    → hour angle
    3. Zenith angle from declination, latitude, hour angle
    4. Optimal tilt angle = |lat| × 0.76  (rule of thumb for Algeria)
    5. Beam component on tilted plane (geometric transposition)
    6. Isotropic diffuse component on tilted plane
    7. Ground-reflected component
    8. Total G_tilted = beam + diffuse + reflected
    9. Temperature derating: η(T) = η_ref × [1 + γ(T_cell − 25)]
       where T_cell = T_amb + (NOCT−20)/800 × G_tilted
       and γ = −0.004 K⁻¹ (crystalline silicon)
    10. CF = G_tilted × η(T) / (G_STC × η_ref) = G_tilted/1000 × (1 + γ(T_cell−25))
    """
    PI   = xp.float32(np.pi)
    D2R  = PI / xp.float32(180.0)
    G_STC = xp.float32(1000.0)   # W m⁻²
    GAMMA = xp.float32(-0.004)   # temperature coefficient  K⁻¹
    NOCT  = xp.float32(45.0)     # nominal operating cell temp °C

    T_size = len(timestamps)
    N      = len(lats_cell)

    # ── Map each cell to nearest grid point ──────────────────────────────────
    i_lat = np.array([int(np.argmin(np.abs(grid_lats - la))) for la in lats_cell])
    i_lon = np.array([int(np.argmin(np.abs(grid_lons - lo))) for lo in lons_cell])

    # ── Pull cell-level time series from grid (still CPU, small indexing op) ─
    # Shape → (T, N)
    G_b_cpu = influx_direct[:, i_lat, i_lon]    # beam horizontal  W m⁻²
    G_d_cpu = influx_diffuse[:, i_lat, i_lon]   # diffuse horiz    W m⁻²
    T_a_cpu = temperature[:, i_lat, i_lon]      # ambient temp     K

    # ── Move to GPU ───────────────────────────────────────────────────────────
    G_b  = _to_gpu(G_b_cpu, xp, xp.float32)    # (T, N)
    G_d  = _to_gpu(G_d_cpu, xp, xp.float32)
    T_a  = _to_gpu(T_a_cpu, xp, xp.float32)    # K → subtract 273.15 below
    T_a  = T_a - xp.float32(273.15)            # → °C

    # ── Cell geometry (broadcast-ready) ──────────────────────────────────────
    lat_r  = _to_gpu(lats_cell * np.float32(np.pi / 180.0), xp, xp.float32)  # (N,)
    tilt_r = xp.abs(lat_r) * xp.float32(0.76)                                 # optimal tilt (N,)

    # ── Time quantities (T,) ─────────────────────────────────────────────────
    # Convert datetime64 → days since J2000 and fractional UTC hour
    ts_unix = timestamps.astype("datetime64[s]").astype(np.float64)  # seconds since epoch
    ts_unix_gpu = _to_gpu(ts_unix, xp, xp.float64)

    SECS_PER_DAY = xp.float64(86400.0)
    # Day of year (1-based)
    # epoch 1970-01-01; Jan 1 of each year
    import datetime
    years_np  = timestamps.astype("datetime64[Y]").astype(int) + 1970
    jan1_secs = xp.asarray(
        np.array([(np.datetime64(f"{y}-01-01","s") - np.datetime64("1970-01-01","s"))
                  / np.timedelta64(1,"s") for y in years_np], dtype=np.float64), )
    doy_gpu   = (ts_unix_gpu - jan1_secs) / SECS_PER_DAY + xp.float64(1.0)   # (T,)
    hour_utc  = (ts_unix_gpu % SECS_PER_DAY) / xp.float64(3600.0)            # (T,)

    doy_f  = doy_gpu.astype(xp.float32)
    hour_f = hour_utc.astype(xp.float32)

    # ── Solar declination — Spencer (1971), radians ───────────────────────────
    B     = (xp.float32(2.0) * PI / xp.float32(365.0)) * (doy_f - xp.float32(1.0))
    decl  = (xp.float32(0.006918)
             - xp.float32(0.399912) * xp.cos(B)
             + xp.float32(0.070257) * xp.sin(B)
             - xp.float32(0.006758) * xp.cos(xp.float32(2.0)*B)
             + xp.float32(0.000907) * xp.sin(xp.float32(2.0)*B)
             - xp.float32(0.002697) * xp.cos(xp.float32(3.0)*B)
             + xp.float32(0.00148)  * xp.sin(xp.float32(3.0)*B))   # (T,)

    # ── Hour angle — solar noon at UTC + lon/15 ───────────────────────────────
    lon_offset = _to_gpu(lons_cell / np.float32(15.0), xp, xp.float32)      # (N,)
    # broadcast: (T,1) + (1,N) → (T, N)
    solar_hour = hour_f[:, None] + lon_offset[None, :]                       # (T, N)
    omega      = (solar_hour - xp.float32(12.0)) * xp.float32(15.0) * D2R   # (T, N)

    # ── Zenith angle ──────────────────────────────────────────────────────────
    cos_zen = (xp.sin(decl[:, None]) * xp.sin(lat_r[None, :])
               + xp.cos(decl[:, None]) * xp.cos(lat_r[None, :]) * xp.cos(omega))
    cos_zen = xp.clip(cos_zen, xp.float32(0.0), xp.float32(1.0))             # (T, N)

    # ── Beam on tilted surface (geometric transposition) ─────────────────────
    # cos(angle of incidence) for south-facing panel at optimal tilt:
    #   cos_aoi = sin(dec)sin(lat-tilt) + cos(dec)cos(lat-tilt)cos(omega)
    lat_minus_tilt = lat_r[None, :] - tilt_r[None, :]                        # (1, N) broadcast
    cos_aoi = (xp.sin(decl[:, None]) * xp.sin(lat_minus_tilt)
               + xp.cos(decl[:, None]) * xp.cos(lat_minus_tilt) * xp.cos(omega))
    cos_aoi = xp.clip(cos_aoi, xp.float32(0.0), None)                        # (T, N)

    # R_b = cos_aoi / cos_zen  (beam transposition factor)
    safe_cos_zen = xp.where(cos_zen > xp.float32(1e-4), cos_zen, xp.float32(1e-4))
    R_b = cos_aoi / safe_cos_zen                                               # (T, N)
    R_b = xp.clip(R_b, xp.float32(0.0), xp.float32(5.0))                     # cap outliers

    # ── Isotropic Perez transposition ────────────────────────────────────────
    cos_tilt_half = xp.cos(tilt_r[None, :] / xp.float32(2.0))                # (1, N)
    sky_view = (xp.float32(1.0) + xp.cos(tilt_r[None, :])) / xp.float32(2.0) # (1, N)

    G_beam_tilt      = G_b * R_b                                               # (T, N)
    G_diffuse_tilt   = G_d * sky_view                                          # (T, N)
    G_reflected_tilt = (G_b + G_d) * xp.float32(albedo_val) * \
                       (xp.float32(1.0) - xp.cos(tilt_r[None, :])) / xp.float32(2.0)

    G_tilted = xp.clip(G_beam_tilt + G_diffuse_tilt + G_reflected_tilt,
                       xp.float32(0.0), None)                                  # (T, N)

    # ── Temperature derating (crystalline Si) ─────────────────────────────────
    # T_cell = T_amb + (NOCT-20)/800 * G_tilted
    T_cell  = T_a + (NOCT - xp.float32(20.0)) / xp.float32(800.0) * G_tilted  # (T, N)
    eta_rel = xp.float32(1.0) + GAMMA * (T_cell - xp.float32(25.0))            # (T, N)
    eta_rel = xp.clip(eta_rel, xp.float32(0.5), xp.float32(1.1))

    # ── Final CF ──────────────────────────────────────────────────────────────
    cf = xp.clip(G_tilted * eta_rel / G_STC, xp.float32(0.0), xp.float32(1.0))

    return _to_np(cf, xp)   # (T, N)  numpy


# =============================================================================
# 4b. GPU Wind CF kernel  (replaces atlite.wind)
# =============================================================================
def gpu_wind_cf(
    wnd100m,        # numpy float32  shape (T, lat_grid, lon_grid)
    roughness,      # numpy float32  shape (T, lat_grid, lon_grid)  or scalar
    lats_cell,      # numpy float32  shape (N,)
    lons_cell,      # numpy float32  shape (N,)
    grid_lats,      # numpy float32  shape (lat_grid,)
    grid_lons,      # numpy float32  shape (lon_grid,)
    hub_height: float = 100.0,
    measurement_height: float = 100.0,
    xp = np,
) -> np.ndarray:
    """
    Pure CuPy wind CF model.

    Steps (all vectorised over T × N on GPU):
    ──────────────────────────────────────────
    1. Map each cell to nearest ERA5 grid point.
    2. Extract (T, N) wind speed and roughness arrays.
    3. Logarithmic wind profile: extrapolate to hub height if needed.
       v_hub = v_ref × ln(h_hub/z0) / ln(h_ref/z0)
    4. Interpolate normalised power curve (piecewise linear on GPU).
    5. Clip to [0, 1].

    Returns numpy array shape (T, N).
    """
    hub   = xp.float32(hub_height)
    h_ref = xp.float32(measurement_height)

    # ── Grid mapping ──────────────────────────────────────────────────────────
    i_lat = np.array([int(np.argmin(np.abs(grid_lats - la))) for la in lats_cell])
    i_lon = np.array([int(np.argmin(np.abs(grid_lons - lo))) for lo in lons_cell])

    # ── Extract cell series (T, N) ───────────────────────────────────────────
    w_cpu = wnd100m[:, i_lat, i_lon]
    if roughness.ndim == 3:
        z0_cpu = roughness[:, i_lat, i_lon]          # time-varying roughness
    else:
        z0_cpu = np.full_like(w_cpu, float(roughness))

    w_gpu  = _to_gpu(w_cpu,  xp, xp.float32)        # (T, N)
    z0_gpu = _to_gpu(z0_cpu, xp, xp.float32)
    z0_gpu = xp.clip(z0_gpu, xp.float32(1e-5), None)

    # ── Logarithmic extrapolation to hub height ───────────────────────────────
    ln_hub = xp.log(hub   / z0_gpu)
    ln_ref = xp.log(h_ref / z0_gpu)
    # avoid division by zero when z0 ≈ h_ref
    ln_ref = xp.where(xp.abs(ln_ref) > xp.float32(0.01), ln_ref, xp.float32(0.01))
    v_hub  = w_gpu * (ln_hub / ln_ref)
    v_hub  = xp.clip(v_hub, xp.float32(0.0), xp.float32(50.0))

    # ── Power-curve lookup (piecewise linear interpolation on GPU) ───────────
    # Upload the Vestas V112 curve once
    spd_gpu = _to_gpu(_TURBINE_SPEED, xp, xp.float32)   # (K,)
    pow_gpu = _to_gpu(_TURBINE_POWER, xp, xp.float32)   # (K,)

    # Vectorised searchsorted: for each element of v_hub find the interval
    # CuPy doesn't have searchsorted over an axis so we do it via broadcasting
    # v_hub: (T, N) → (T, N, 1)  vs  spd_gpu: (K,) → (1, 1, K)
    v_3d   = v_hub[:, :, None]                            # (T, N, 1)
    spd_3d = spd_gpu[None, None, :]                       # (1, 1, K)

    # idx = last breakpoint where spd <= v_hub
    mask   = spd_3d <= v_3d                               # (T, N, K) bool
    # sum of True values gives the count of breakpoints ≤ v — clip to [0, K-2]
    K      = len(_TURBINE_SPEED)
    idx    = xp.clip(mask.sum(axis=2) - 1, 0, K - 2)     # (T, N)

    # Linear interpolation between breakpoints idx and idx+1
    x0 = spd_gpu[idx]                                     # (T, N)
    x1 = spd_gpu[xp.minimum(idx + 1, K - 1)]
    y0 = pow_gpu[idx]
    y1 = pow_gpu[xp.minimum(idx + 1, K - 1)]

    dx   = x1 - x0
    safe = xp.where(xp.abs(dx) > xp.float32(0.01), dx, xp.float32(1.0))
    t    = xp.clip((v_hub - x0) / safe, xp.float32(0.0), xp.float32(1.0))
    cf   = xp.clip(y0 + t * (y1 - y0), xp.float32(0.0), xp.float32(1.0))

    return _to_np(cf, xp)   # (T, N)  numpy


# =============================================================================
# 5. Extract CF for all grid cells using custom GPU kernels
# =============================================================================
def extract_cf_for_grid(cutout, cells: pd.DataFrame, xp=np):
    """
    Read ERA5 variables from the atlite cutout, then compute solar and wind
    CFs with the custom GPU kernels above — no atlite.pv() / atlite.wind().
    """
    import xarray as xr

    print("\n  Reading ERA5 arrays from cutout …")

    ds         = xr.open_dataset(str(ATLITE_NC))
    timestamps = ds["time"].values                           # (T,)
    grid_lats  = ds["y"].values.astype(np.float32)          # (lat_grid,)
    grid_lons  = ds["x"].values.astype(np.float32)          # (lon_grid,)

    T = len(timestamps)
    N = len(cells)

    # ── Load required variables (host RAM — ERA5 arrays are large, CPU load) ─
    def _load(name):
        if name not in ds:
            raise KeyError(f"Variable '{name}' not found in cutout. "
                           f"Available: {list(ds.data_vars)}")
        return ds[name].values.astype(np.float32)   # (T, lat, lon)

    print("  Loading influx_direct …")
    influx_direct  = _load("influx_direct")
    print("  Loading influx_diffuse …")
    influx_diffuse = _load("influx_diffuse")
    print("  Loading temperature …")
    temperature    = _load("temperature")
    print("  Loading wnd100m …")
    wnd100m        = _load("wnd100m")
    print("  Loading roughness …")
    roughness      = _load("roughness")

    lats_cell = cells["lat"].values.astype(np.float32)
    lons_cell = cells["lon"].values.astype(np.float32)

    print(f"\n  → Running GPU solar kernel  ({T} × {N}) …")
    solar_np = gpu_solar_cf(
        timestamps, lats_cell, lons_cell,
        influx_direct, influx_diffuse, temperature,
        grid_lats, grid_lons, xp=xp,
    )
    print(f"  ✓ Solar CF done  mean={solar_np.mean():.3f}")

    print(f"  → Running GPU wind kernel   ({T} × {N}) …")
    wind_np = gpu_wind_cf(
        wnd100m, roughness,
        lats_cell, lons_cell,
        grid_lats, grid_lons, xp=xp,
    )
    print(f"  ✓ Wind  CF done  mean={wind_np.mean():.3f}")

    ds.close()

    cell_ids = cells["cell_id"].values
    solar_df = pd.DataFrame(solar_np, index=timestamps, columns=cell_ids)
    wind_df  = pd.DataFrame(wind_np,  index=timestamps, columns=cell_ids)
    solar_df.index.name = "timestamp"
    wind_df.index.name  = "timestamp"

    return solar_df, wind_df


# =============================================================================
# 6. Statistics (GPU vectorised)
# =============================================================================
def compute_stats(cells, solar_df, wind_df, xp=np):
    ids = cells["cell_id"].values
    S   = _to_gpu(solar_df[ids].values, xp, xp.float32)
    W   = _to_gpu(wind_df[ids].values,  xp, xp.float32)

    sm  = _to_np(xp.mean(S, axis=0), xp)
    ss  = _to_np(xp.sum(S,  axis=0), xp)
    wm  = _to_np(xp.mean(W, axis=0), xp)
    ws  = _to_np(xp.sum(W,  axis=0), xp)

    rows = [{"cell_id": row.cell_id, "lat": row.lat, "lon": row.lon,
             "solar_cf_mean":         round(float(sm[i]), 4),
             "solar_full_load_hours": round(float(ss[i]), 1),
             "wind_cf_mean":          round(float(wm[i]), 4),
             "wind_full_load_hours":  round(float(ws[i]), 1)}
            for i, row in enumerate(cells.itertuples(index=False))]
    return pd.DataFrame(rows).set_index("cell_id")


# =============================================================================
# 7. Save
# =============================================================================
def save_outputs(cells, solar_df, wind_df, stats_df):
    cells.to_csv(GRID_CELLS_PATH, index=False)
    solar_df.to_csv(DATA_DIR / "solar_cf_grid.csv")
    wind_df.to_csv( DATA_DIR / "wind_cf_grid.csv")
    stats_df.to_csv(STATS_PATH)
    print(f"\n+ Saved to {DATA_DIR}/")
    print("\nTop 10 cells by solar full-load hours:")
    print(stats_df.sort_values("solar_full_load_hours", ascending=False)
          [["lat","lon","solar_cf_mean","solar_full_load_hours","wind_cf_mean"]]
          .head(10).to_string())


# =============================================================================
# Main
# =============================================================================
def run(year=2024, resolution=0.2, force=False, no_gpu=False):
    print("=" * 60)
    print("  Algeria LCOH — ERA5 → GPU kernels → Capacity Factors")
    print("=" * 60)

    xp, gpu_ok = _init_gpu(force_cpu=no_gpu)

    cells = build_grid_cells(resolution)
    cells.to_csv(GRID_CELLS_PATH, index=False)

    pairs  = check_input_files()
    cutout = merge_era5_files(pairs, year=year, xp=xp, force=force)

    solar_df, wind_df = extract_cf_for_grid(cutout, cells, xp=xp)
    stats_df          = compute_stats(cells, solar_df, wind_df, xp=xp)

    save_outputs(cells, solar_df, wind_df, stats_df)

    if gpu_ok:
        try:
            import cupy as cp
            used  = cp.get_default_memory_pool().used_bytes()  / 2**20
            total = cp.get_default_memory_pool().total_bytes() / 2**20
            print(f"\n  [GPU] Peak memory pool: {used:.0f} / {total:.0f} MB")
        except Exception:
            pass

    print("\n  Done — run pypsa_grid.py next")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="ERA5 → custom GPU kernels → solar & wind CF for Algeria",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""
        Required files in data/:
          era5_p1_accum.nc  era5_p1_instant.nc  (Jan-Apr)
          era5_p2_accum.nc  era5_p2_instant.nc  (May-Aug)
          era5_p3_accum.nc  era5_p3_instant.nc  (Sep-Dec)

        Examples:
          python atlite_grid_gpu2.py
          python atlite_grid_gpu2.py --force
          python atlite_grid_gpu2.py --no-gpu
        """),
    )
    parser.add_argument("--year",       type=int,   default=2024)
    parser.add_argument("--resolution", type=float, default=2.0)
    parser.add_argument("--force",      action="store_true")
    parser.add_argument("--no-gpu",     action="store_true")
    args = parser.parse_args()
    run(year=args.year, resolution=args.resolution,
        force=args.force, no_gpu=args.no_gpu)