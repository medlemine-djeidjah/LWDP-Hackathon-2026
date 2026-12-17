"""Feature engineering, hourly cleaning, physical canopy water-balance ODE,
sensor QC / regime alignment, and 48h sequence tensor construction for
INRAE Leaf Wetness Duration Prediction (Hackathon 2026).

All transformations are strictly leakage-free:
- Hourly cleaning uses fixed physical bounds and strictly local station-year interpolation.
- Physics features use deterministic meteorological equations (Magnus, Stull, FAO-56,
  actinothermic radiative cooling, Penman-Monteith drying, 1D canopy water-balance ODE).
- Sensor fault QC and regime weights operate ONLY on training data inside fit().
- No raw station_id, latitude, or longitude is exposed to ML models.
"""
import glob
import os
import warnings
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from scipy.special import erf

try:
    import external_loader as EXT
except ImportError:
    EXT = None

try:
    import synop_loader as SYN
except ImportError:
    SYN = None

SIM2_SEQ_BROADCAST_COLS = [
    "sim_net_lw_mean",
    "sim_sky_emissivity",
    "sim_swi",
    "sim_evap_frac",
    "sim_snow_precip_frac",
    "sim_hteurneige",
    "sim_q",
]

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

# Climate zone mapping for the 35 mainland training stations (Joly et al., 2010)
# Used for spatial-temporal CV evaluation and optional climate-density balancing.
MAINLAND_CLIMATE_MAP: Dict[str, str] = {
    # 1 Montagne / Massif Central
    "12232002": "1_Montagne",
    "63345002": "1_Montagne",
    "63113002": "1_Montagne",
    # 2 Semi-continental
    "68066002": "2_SemiCont",
    "54113002": "2_SemiCont",
    "21106002": "2_SemiCont",
    # 3 Oceanique degrade
    "51242002": "3_OceanDeg",
    "78615002": "3_OceanDeg",
    "78646005": "3_OceanDeg",
    "91272001": "3_OceanDeg",
    "45234009": "3_OceanDeg",
    # 4 Oceanique altere
    "44026001": "4_OceanAlt",
    "49249001": "4_OceanAlt",
    "86139002": "4_OceanAlt",
    # 5 Oceanique franc
    "29170002": "5_OceanFranc",
    "56144001": "5_OceanFranc",
    "40272002": "5_OceanFranc",
    # 7 Bassin du Sud-Ouest
    "33080002": "7_SudOuest",
    "33122004": "7_SudOuest",
    "33533002": "7_SudOuest",
    "33550003": "7_SudOuest",
    "46084002": "7_SudOuest",
    "47038002": "7_SudOuest",
    # 8 Mediterraneen
    "13103002": "8_Medit",
    "20303002": "8_Medit",
    "26313003": "8_Medit",
    "30034004": "8_Medit",
    "30117002": "8_Medit",
    "30258005": "8_Medit",
    "34150002": "8_Medit",
    "34154004": "8_Medit",
    "34172005": "8_Medit",
    "34237001": "8_Medit",
    "34337004": "8_Medit",
    "66002002": "8_Medit",
}

# 5 spatially-grouped folds keeping tightly co-located stations together (zero spatial leakage)
SPATIAL_FOLD_MAP: Dict[str, int] = {
    "63345002": 0, "63113002": 0, "68066002": 0, "44026001": 0,
    "29170002": 0, "47038002": 0, "66002002": 0, "34150002": 0,
    "12232002": 1, "54113002": 1, "78615002": 1, "78646005": 1,
    "91272001": 1, "49249001": 1, "56144001": 1,
    "21106002": 2, "51242002": 2, "86139002": 2, "40272002": 2,
    "33080002": 2, "33122004": 2, "33533002": 2, "33550003": 2,
    "45234009": 3, "46084002": 3, "34154004": 3, "34172005": 3,
    "34237001": 3, "34337004": 3,
    "30034004": 4, "30117002": 4, "30258005": 4, "13103002": 4,
    "26313003": 4, "20303002": 4,
}

# Core hourly sequence channels fed to DL models and hourly GBDTs
HOURLY_BASE_CHANNELS = ["t", "u", "rg", "par_h", "rr", "ws", "vx", "i5", "u8", "u9", "u_ge80"]
HOURLY_PHYSICS_CHANNELS = [
    "td", "dpd_air", "dpd_grass", "rad_cool", "vpd", "wbd",
    "vpd_wind", "pm_dry", "kt_clear", "par_rg_ratio",
    "wb_std", "wb_sens", "wb_cons",
    "u_cal", "dpd_grass_cal",
    "hyst_grs", "hyst_air", "hyst_rh",
    "le_pm", "pm_film", "cart_z1", "rain_decay", "rad_dew_rate", "frost_wet", "hrs_since_sunrise",
    "vpd_grass", "dew_flux", "wb_dew", "wb_rain",
    "dt_1h", "du_1h", "di5_1h", "ddpd_1h",
    "rr_3h", "rr_6h", "rr_12h", "u_mean_3h", "dpd_g_min_3h", "pm_sum_3h",
    "hr_sin", "hr_cos", "doy_sin", "doy_cos", "is_night", "daylength", "altitude",
]

DAILY_RAW_NUMERIC = [
    "gvx", "i1n", "i1x", "i5m", "i5n", "i5x", "irrx", "itn", "itx",
    "iun", "iux", "ivx", "par", "rg", "rr", "rrx", "s1n", "s1x", "s5m",
    "tm", "tn", "tx", "u4", "u8", "u9", "um", "un", "ux", "v",
    "vet", "vnet", "vnt", "vnwt", "vset", "vst", "vswt", "vwt", "vx", "etpp",
]


def _read_stations(folder: str) -> pd.DataFrame:
    st = pd.read_csv(os.path.join(folder, "stations.csv"), dtype={"station_id": str})
    st["station_id"] = st["station_id"].astype(str)
    return st


def _compute_solar_geometry(doy: np.ndarray, lat_deg: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """FAO-56 daily extraterrestrial radiation Ra (J/cm2/day) and astronomical daylength (hours)."""
    lat_rad = np.deg2rad(np.clip(lat_deg, -65.0, 65.0))
    dr = 1.0 + 0.033 * np.cos(2.0 * np.pi * doy / 365.0)
    delta = 0.409 * np.sin(2.0 * np.pi * doy / 365.0 - 1.39)
    tan_prod = np.clip(-np.tan(lat_rad) * np.tan(delta), -0.9999, 0.9999)
    ws = np.arccos(tan_prod)
    daylength = (24.0 / np.pi) * ws
    # Ra in MJ/m2/day -> multiply by 100 to match INRAE J/cm2/day
    gsc = 0.0820
    ra_mj = (24.0 * 60.0 / np.pi) * gsc * dr * (
        ws * np.sin(lat_rad) * np.sin(delta) + np.cos(lat_rad) * np.cos(delta) * np.sin(ws)
    )
    ra_jcm2 = np.maximum(ra_mj * 100.0, 1.0)
    return ra_jcm2.astype(np.float32), daylength.astype(np.float32)


def _compute_hourly_ra(doy: np.ndarray, heure: np.ndarray, lat_deg: float) -> np.ndarray:
    """Approximate hourly extraterrestrial radiation (J/cm2/h) for clearness index."""
    lat_rad = np.deg2rad(np.clip(lat_deg, -65.0, 65.0))
    dr = 1.0 + 0.033 * np.cos(2.0 * np.pi * doy / 365.0)
    delta = 0.409 * np.sin(2.0 * np.pi * doy / 365.0 - 1.39)
    # Solar hour angle at midpoint of hour (heure in 1..24 -> solar midpoint ~ heure - 12.5)
    omega = (np.pi / 12.0) * (heure - 12.5)
    sin_elev = np.sin(lat_rad) * np.sin(delta) + np.cos(lat_rad) * np.cos(delta) * np.cos(omega)
    # Solar constant ~ 4.92 MJ/m2/h = 492 J/cm2/h
    ra_h = 492.0 * dr * np.maximum(sin_elev, 0.0)
    return ra_h.astype(np.float32)


def _run_canopy_water_balance(
    rr: np.ndarray,
    dpd_grass: np.ndarray,
    dpd_air: np.ndarray,
    ws: np.ndarray,
    pm_dry: np.ndarray,
    u: np.ndarray,
    day_gap: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized-in-C-speed 1D physical canopy water-balance ODE (3 parameterizations).

    Tracks leaf water film W_t in [0, W_max] hour-by-hour:
      W_t = clip(W_{t-1} + rain_interception + dew_condensation - evap_drying, 0, W_max)
    Resets state cleanly across non-contiguous gaps (day_gap == True).
    Uses strictly fixed physical parameters (zero target fitting).
    """
    n = len(rr)
    # Replace NaNs defensively
    rr_c = np.nan_to_num(rr, nan=0.0)
    dpd_g = np.nan_to_num(dpd_grass, nan=2.0)
    dpd_a = np.nan_to_num(dpd_air, nan=2.0)
    ws_c = np.nan_to_num(ws, nan=1.5)
    pm_c = np.nan_to_num(pm_dry, nan=0.1)
    u_c = np.nan_to_num(u, nan=75.0)

    # Precompute hourly inputs for 3 regimes: standard, sensitive (heavy dew), conservative
    rain_in = np.minimum(rr_c, 3.0)
    # Dew forms best when grass/air approaches dewpoint and wind is mild-moderate (not zero stagnant nor gale)
    wind_dew_eff = np.where(ws_c < 0.3, 0.65, np.exp(-0.22 * np.maximum(ws_c - 1.0, 0.0)))
    dew_std = np.maximum(0.0, 0.9 - dpd_g) * 0.14 * wind_dew_eff + np.maximum(0.0, (u_c - 90.0) / 10.0) * 0.08
    dew_sens = np.maximum(0.0, 1.8 - dpd_g) * 0.16 * wind_dew_eff + np.maximum(0.0, (u_c - 84.0) / 16.0) * 0.10
    dew_cons = np.maximum(0.0, 0.3 - np.minimum(dpd_g, dpd_a)) * 0.12 * wind_dew_eff + np.maximum(0.0, (u_c - 94.0) / 6.0) * 0.06

    evap_std = np.maximum(pm_c, 0.0) * 0.42 + np.maximum(dpd_a - 1.5, 0.0) * 0.035
    evap_sens = np.maximum(pm_c, 0.0) * 0.30 + np.maximum(dpd_a - 2.0, 0.0) * 0.025
    evap_cons = np.maximum(pm_c, 0.0) * 0.58 + np.maximum(dpd_a - 1.0, 0.0) * 0.045

    in_std = 0.55 * rain_in + dew_std - evap_std
    in_sens = 0.65 * rain_in + dew_sens - evap_sens
    in_cons = 0.45 * rain_in + dew_cons - evap_cons

    wb_std = np.empty(n, dtype=np.float32)
    wb_sens = np.empty(n, dtype=np.float32)
    wb_cons = np.empty(n, dtype=np.float32)

    w1 = w2 = w3 = 0.0
    for i in range(n):
        if day_gap[i]:
            w1 = w2 = w3 = 0.0
        w1 = w1 + in_std[i]
        if w1 < 0.0:
            w1 = 0.0
        elif w1 > 1.0:
            w1 = 1.0
        wb_std[i] = w1

        w2 = w2 + in_sens[i]
        if w2 < 0.0:
            w2 = 0.0
        elif w2 > 1.0:
            w2 = 1.0
        wb_sens[i] = w2

        w3 = w3 + in_cons[i]
        if w3 < 0.0:
            w3 = 0.0
        elif w3 > 1.0:
            w3 = 1.0
        wb_cons[i] = w3

    return wb_std, wb_sens, wb_cons


def clean_and_enrich_station_hourly(
    hr: pd.DataFrame,
    altitude: float,
    latitude: float,
    use_physics: bool = True,
) -> pd.DataFrame:
    """Clean a single station's unfiltered hourly CSV and compute hourly physics features."""
    df = hr.copy()
    df["date_dt"] = pd.to_datetime(df["date_j"])
    df = df.sort_values(["date_dt", "heure"]).reset_index(drop=True)

    # Physical clipping for unfiltered hourly sensors
    df["u"] = df["u"].clip(1.0, 100.0)
    df["rg"] = df["rg"].clip(0.0, 450.0)
    df["par_h"] = df["par_h"].clip(0.0, 350.0)
    df["rr"] = df["rr"].clip(0.0, 150.0)
    df["vt"] = df["vt"].clip(0.0, 150.0)
    df["vx"] = df["vx"].clip(0.0, 45.0)
    df["t"] = df["t"].clip(-35.0, 50.0)
    df["i5"] = df["i5"].clip(-40.0, 60.0)
    # Remove impossible i5 sensor spikes (>20C away from air temp)
    bad_i5 = (df["i5"] - df["t"]).abs() > 20.0
    if bad_i5.any():
        df.loc[bad_i5, "i5"] = np.nan
    # Remove genuine mid-RH / i5 sensor freezes (NEVER mask saturated fog plateaus u >= 90%!)
    du_z = (df["u"].diff().abs() == 0).astype(np.int8)
    u_rid = (du_z != du_z.shift()).cumsum()
    u_rlen = du_z.groupby(u_rid).transform("sum") * du_z
    t_swing = df["t"].groupby(u_rid).transform(lambda s: s.max() - s.min())
    bad_u_flat = (u_rlen >= 18) & (df["u"] < 90.0) & (t_swing > 5.0)
    if bad_u_flat.any():
        df.loc[bad_u_flat, "u"] = np.nan
    di5_z = (df["i5"].diff().abs() == 0).astype(np.int8)
    i5_rid = (di5_z != di5_z.shift()).cumsum()
    i5_rlen = di5_z.groupby(i5_rid).transform("sum") * di5_z
    t_swing5 = df["t"].groupby(i5_rid).transform(lambda s: s.max() - s.min())
    bad_i5_flat = (i5_rlen >= 12) & (t_swing5 > 4.0)
    if bad_i5_flat.any():
        df.loc[bad_i5_flat, "i5"] = np.nan
    df["u8"] = df["u8"].clip(0.0, 1.0)
    df["u9"] = df["u9"].clip(0.0, 1.0)
    if "h" in df.columns:
        df["h"] = df["h"].clip(0.0, 1.0)

    # Identify contiguous hourly segments (do not interpolate across multi-day gaps)
    # Unit-independent timestamp in hours since epoch (safe on both pandas 2.x [ns] and pandas 3.x [us])
    ts_h = ((df["date_dt"] - pd.Timestamp("1970-01-01")) // pd.Timedelta(hours=1)).astype("int64") + df["heure"].astype("int64")
    gap = ts_h.diff().fillna(1) > 2
    seg_id = gap.cumsum()

    # Short-gap linear interpolation (max 3 hours) strictly within contiguous segments
    interp_cols = ["t", "u", "rg", "par_h", "vt", "vx", "i5", "u8", "u9"]
    for col in interp_cols:
        if df[col].isna().any():
            df[col] = df.groupby(seg_id)[col].transform(
                lambda s: s.interpolate(method="linear", limit=3, limit_direction="both")
            )
    # Fallback i5 to t if still missing, rr missing -> 0
    df["i5"] = df["i5"].fillna(df["t"])
    df["rr"] = df["rr"].fillna(0.0)
    df["ws"] = (df["vt"] / 3.6).astype(np.float32)  # m/s
    df["u_ge80"] = np.clip(df["u8"].fillna(0.0) + df["u9"].fillna(0.0), 0.0, 1.0).astype(np.float32)

    doy = df["date_dt"].dt.dayofyear.values.astype(np.float32)
    heure = df["heure"].values.astype(np.float32)
    df["hr_sin"] = np.sin(2.0 * np.pi * heure / 24.0).astype(np.float32)
    df["hr_cos"] = np.cos(2.0 * np.pi * heure / 24.0).astype(np.float32)
    df["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25).astype(np.float32)
    df["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25).astype(np.float32)
    df["altitude"] = np.float32(altitude)
    df["is_night"] = (df["rg"].fillna(0.0) <= 2.0).astype(np.float32)

    if not use_physics:
        return df

    # --- Thermodynamic & Actinothermic Physics ---
    t = df["t"].values.astype(np.float64)
    rh = np.clip(df["u"].values.astype(np.float64), 1.0, 100.0)
    i5 = df["i5"].values.astype(np.float64)
    ws = np.nan_to_num(df["ws"].values.astype(np.float64), nan=1.0)
    rg = np.nan_to_num(df["rg"].values.astype(np.float64), nan=0.0)
    par_h = np.nan_to_num(df["par_h"].values.astype(np.float64), nan=0.0)
    rr = df["rr"].values.astype(np.float64)

    # Atmospheric pressure & psychrometric constant from station altitude
    p_kpa = 101.325 * ((1.0 - 2.25577e-5 * altitude) ** 5.25588)
    gamma_psy = 0.000665 * p_kpa

    # Magnus saturation vapor pressure (kPa) and Dew Point (C)
    es = 0.6108 * np.exp((17.27 * t) / (t + 237.3))
    ea = es * (rh / 100.0)
    vpd = np.maximum(es - ea, 0.0)
    a_m, b_m = 17.625, 243.04
    gam_td = np.log(rh / 100.0) + (a_m * t) / (b_m + t)
    td = (b_m * gam_td) / (a_m - gam_td)

    dpd_air = t - td
    dpd_grass = i5 - td
    rad_cool = i5 - t  # Negative on clear radiative nights

    # Wet-bulb temperature (Stull 2011) & depression
    tw = (
        t * np.arctan(0.151977 * np.sqrt(rh + 8.313659))
        + np.arctan(t + rh)
        - np.arctan(rh - 1.676331)
        + 0.00391838 * (rh ** 1.5) * np.arctan(0.023101 * rh)
        - 4.686035
    )
    wbd = np.maximum(t - tw, 0.0)

    # Hourly solar clearness, astronomical sunrise/sunset timing & Penman-Monteith physics
    _, daylength = _compute_solar_geometry(doy, np.full_like(doy, latitude))
    ra_h = _compute_hourly_ra(doy, heure, latitude)
    # Zero out impossible nighttime radiation glitches when astronomical Ra == 0
    rg = np.where((ra_h <= 0.1) & (rg > 15.0), 0.0, rg)
    df["rg"] = rg.astype(np.float32)
    rso_h = (0.75 + 2e-5 * altitude) * ra_h
    kt_clear = np.where(rso_h > 15.0, np.clip(rg / (rso_h + 1e-5), 0.0, 1.3), 0.0)
    par_rg_ratio = np.where(rg > 10.0, np.clip(par_h / (rg + 1e-5), 0.0, 1.5), 0.0)
    sunrise_hr = 12.5 - 0.5 * daylength
    sunset_hr = 12.5 + 0.5 * daylength
    hrs_since_sunrise = (heure - sunrise_hr).astype(np.float32)

    # Unsupervised station-intrinsic rainy-night hygrometer ceiling self-calibration (ZERO target leakage!)
    rn_mask = (rr >= 0.5) & (rg <= 2.0) & np.isfinite(rh)
    if rn_mask.sum() >= 20:
        u_rain_sat = float(np.clip(np.quantile(rh[rn_mask], 0.99), 92.0, 100.0))
    else:
        u_rain_sat = 99.5
    u_cal = np.clip(rh * (99.5 / u_rain_sat), 1.0, 100.0)
    gam_td_c = np.log(u_cal / 100.0) + (a_m * t) / (b_m + t)
    td_cal = (b_m * gam_td_c) / (a_m - gam_td_c)
    dpd_air_cal = t - td_cal
    dpd_grass_cal = i5 - td_cal

    delta_svp = 4098.0 * es / ((t + 237.3) ** 2)
    rn_sw_mj = 0.77 * (rg * 0.01)  # MJ/m2/h (1 J/cm2 = 0.01 MJ/m2)
    # Approximate daytime drying proxy (kept for backwards compatibility)
    rn_proxy = rn_sw_mj + 0.03 * np.minimum(rad_cool, 0.0)
    vpd_wind = vpd * np.sqrt(ws + 0.1)
    pm_dry = (delta_svp * np.maximum(rn_proxy, 0.0) + gamma_psy * 0.37 * (ws + 0.5) * vpd) / (
        delta_svp + gamma_psy
    )

    # True Signed Penman-Monteith Latent Heat Flux (Sentelhas 2006/2008: allows negative Rn -> nocturnal dew!)
    cloud_f = np.where(rg <= 2.0, np.clip(-rad_cool / 2.8, 0.15, 1.0), np.clip(1.35 * kt_clear - 0.35, 0.15, 1.0))
    rnl_mj = 2.043e-10 * np.power(t + 273.15, 4) * (0.34 - 0.14 * np.sqrt(np.maximum(ea, 0.05))) * cloud_f
    rn_signed = rn_sw_mj - rnl_mj
    le_pm = (delta_svp * rn_signed / 2.45 + gamma_psy * 0.15 * (ws + 0.3) * vpd) / (delta_svp + gamma_psy)

    # Kim (2002) / Gleason (1994) published physical CART discriminant margins
    t_pos = np.maximum(t, 0.0)
    cart_z1 = np.clip(
        1.6064 * np.sqrt(t_pos) + 0.0036 * (t ** 2) + 0.1531 * rh - 0.4599 * ws * dpd_air - 0.0035 * t * rh - 14.4674,
        -15.0, 15.0,
    )
    cart_z2 = np.clip(
        0.7921 * np.sqrt(t_pos) + 0.0046 * (rh ** 2) - 2.3889 * ws - 0.0390 * t * ws + 1.0613 * ws * dpd_air - 37.0,
        -15.0, 15.0,
    )
    cart_wet = (
        (rr > 0.0)
        | ((dpd_air < 3.7) & (ws < 2.5) & (cart_z1 > 0.0))
        | ((dpd_air >= 3.7) & (rh >= 87.8) & (cart_z2 > 0.0))
    ).astype(np.float32)

    # Dew-regime & frost physical rates
    rad_dew_rate = np.maximum(0.0, -rad_cool) * np.maximum(0.0, 1.5 - dpd_grass) * np.exp(-0.30 * ws)
    frost_wet = ((i5 <= 0.5) & ((rh >= 85.0) | (dpd_grass <= 1.0))).astype(np.float32)

    # Exact leaf-level saturation vapor pressure & SMLW separated dew/rain films
    es_grass = 0.6108 * np.exp((17.27 * i5) / (i5 + 237.3))
    vpd_grass = es_grass - ea
    dew_flux = np.maximum(0.0, -vpd_grass) * (0.25 + 0.6 * np.sqrt(ws + 0.05)) * np.exp(-0.20 * np.maximum(ws - 0.8, 0.0))

    # Stateful hourly hysteresis (Climatologie 2024 & Meteo-France Toulouse), NaN-safe signed-LE film & SMLW films
    n_h = len(df)
    gap_v = gap.values
    hyst_grs = np.empty(n_h, dtype=np.float32)
    hyst_air = np.empty(n_h, dtype=np.float32)
    hyst_rh = np.empty(n_h, dtype=np.float32)
    hyst_grs_cal = np.empty(n_h, dtype=np.float32)
    pm_film = np.empty(n_h, dtype=np.float32)
    wb_dew = np.empty(n_h, dtype=np.float32)
    wb_rain = np.empty(n_h, dtype=np.float32)
    rain_decay = np.empty(n_h, dtype=np.float32)
    hrs_since_rain = np.empty(n_h, dtype=np.float32)

    sg = sa = sr = sgc = wf = wd = wr = rd = 0.0
    hsr = 72.0
    for i in range(n_h):
        if gap_v[i]:
            sg = sa = sr = sgc = wf = wd = wr = rd = 0.0
            hsr = 72.0
        rri = rr[i] if np.isfinite(rr[i]) else 0.0
        lei = le_pm[i] if np.isfinite(le_pm[i]) else 0.0
        pmi = pm_dry[i] if np.isfinite(pm_dry[i]) else 0.1
        vg = vpd_grass[i] if np.isfinite(vpd_grass[i]) else 0.2
        dfx = dew_flux[i] if np.isfinite(dew_flux[i]) else 0.0
        dg = dpd_grass[i] if np.isfinite(dpd_grass[i]) else 2.0
        # 1. Grass DPD hysteresis (1.0C onset / 3.5C cessation)
        if rri > 0.0 or dg <= 1.0:
            sg = 1.0
        elif dg >= 3.5:
            sg = 0.0
        hyst_grs[i] = sg
        # 2. Air DPD hysteresis (1.5C onset / 4.0C cessation; Climatologie 2024)
        if rri > 0.0 or dpd_air[i] <= 1.5:
            sa = 1.0
        elif dpd_air[i] >= 4.0:
            sa = 0.0
        hyst_air[i] = sa
        # 3. RH hysteresis (88% onset / 76% cessation)
        if rri > 0.0 or rh[i] >= 88.0:
            sr = 1.0
        elif rh[i] <= 76.0:
            sr = 0.0
        hyst_rh[i] = sr
        # 4. Calibrated Grass DPD hysteresis
        if rri > 0.0 or dpd_grass_cal[i] <= 1.0:
            sgc = 1.0
        elif dpd_grass_cal[i] >= 3.5:
            sgc = 0.0
        hyst_grs_cal[i] = sgc
        # 5. NaN-safe signed Penman-Monteith water film [0, 0.6 mm] normalized to [0, 1]
        wf = wf + 0.35 * (rri if rri < 2.0 else 2.0) - lei
        if wf < 0.0:
            wf = 0.0
        elif wf > 0.6:
            wf = 0.6
        pm_film[i] = wf / 0.6
        # 6. SMLW separated dew-only & rain-only water films
        ev_d = (pmi if pmi > 0.0 else 0.0) * 0.45 + (vg if vg > 0.0 else 0.0) * 0.12
        wd = wd + dfx * 0.85 + (0.8 - dg if dg < 0.8 else 0.0) * 0.08 - ev_d
        if wd < 0.0:
            wd = 0.0
        elif wd > 1.0:
            wd = 1.0
        wb_dew[i] = wd
        ev_r = (pmi if pmi > 0.0 else 0.0) * 0.38 + (vg if vg > 0.0 else 0.0) * 0.08
        wr = wr + 0.55 * (rri if rri < 3.0 else 3.0) - ev_r
        if wr < 0.0:
            wr = 0.0
        elif wr > 1.0:
            wr = 1.0
        wb_rain[i] = wr
        # 7. Continuous rain-memory decay & hours since rain
        ev_k = lei if lei > 0.0 else 0.0
        rd = rd * np.exp(-0.10 * (1.0 + 3.0 * ev_k))
        if rri > 0.0:
            add_r = rri if rri < 3.0 else 3.0
            if add_r > rd:
                rd = add_r
            hsr = 0.0
        else:
            hsr = hsr + 1.0 if hsr < 72.0 else 72.0
        rain_decay[i] = rd
        hrs_since_rain[i] = hsr / 24.0

    df["td"] = td.astype(np.float32)
    df["dpd_air"] = dpd_air.astype(np.float32)
    df["dpd_grass"] = dpd_grass.astype(np.float32)
    df["u_cal"] = u_cal.astype(np.float32)
    df["dpd_air_cal"] = dpd_air_cal.astype(np.float32)
    df["dpd_grass_cal"] = dpd_grass_cal.astype(np.float32)
    df["rad_cool"] = rad_cool.astype(np.float32)
    df["vpd"] = vpd.astype(np.float32)
    df["wbd"] = wbd.astype(np.float32)
    df["vpd_wind"] = vpd_wind.astype(np.float32)
    df["pm_dry"] = pm_dry.astype(np.float32)
    df["le_pm"] = le_pm.astype(np.float32)
    df["pm_film"] = pm_film
    df["vpd_grass"] = vpd_grass.astype(np.float32)
    df["dew_flux"] = dew_flux.astype(np.float32)
    df["wb_dew"] = wb_dew
    df["wb_rain"] = wb_rain
    df["cart_z1"] = cart_z1.astype(np.float32)
    df["cart_wet"] = cart_wet
    df["hyst_grs"] = hyst_grs
    df["hyst_air"] = hyst_air
    df["hyst_rh"] = hyst_rh
    df["hyst_grs_cal"] = hyst_grs_cal
    df["rain_decay"] = rain_decay
    df["hrs_since_rain"] = hrs_since_rain
    df["rad_dew_rate"] = rad_dew_rate.astype(np.float32)
    df["frost_wet"] = frost_wet
    df["kt_clear"] = kt_clear.astype(np.float32)
    df["par_rg_ratio"] = par_rg_ratio.astype(np.float32)
    df["daylength"] = daylength.astype(np.float32)
    df["sunrise_hr"] = sunrise_hr.astype(np.float32)
    df["sunset_hr"] = sunset_hr.astype(np.float32)
    df["hrs_since_sunrise"] = hrs_since_sunrise

    # 1D Physical Canopy Water-Balance ODE (3 parameterizations)
    wb_std, wb_sens, wb_cons = _run_canopy_water_balance(
        rr, dpd_grass, dpd_air, ws, pm_dry, rh, gap.values
    )
    df["wb_std"] = wb_std
    df["wb_sens"] = wb_sens
    df["wb_cons"] = wb_cons

    # Local hourly dynamics (strictly causal: rolling past & 1h differences within contiguous segments)
    grp = df.groupby(seg_id, sort=False)
    df["dt_1h"] = grp["t"].diff(1).fillna(0.0).astype(np.float32)
    df["du_1h"] = grp["u"].diff(1).fillna(0.0).astype(np.float32)
    df["di5_1h"] = grp["i5"].diff(1).fillna(0.0).astype(np.float32)
    df["ddpd_1h"] = grp["dpd_grass"].diff(1).fillna(0.0).astype(np.float32)
    df["rr_3h"] = grp["rr"].transform(lambda s: s.rolling(3, min_periods=1).sum()).astype(np.float32)
    df["rr_6h"] = grp["rr"].transform(lambda s: s.rolling(6, min_periods=1).sum()).astype(np.float32)
    df["rr_12h"] = grp["rr"].transform(lambda s: s.rolling(12, min_periods=1).sum()).astype(np.float32)
    df["u_mean_3h"] = grp["u"].transform(lambda s: s.rolling(3, min_periods=1).mean()).astype(np.float32)
    df["dpd_g_min_3h"] = grp["dpd_grass"].transform(lambda s: s.rolling(3, min_periods=1).min()).astype(np.float32)
    df["pm_sum_3h"] = grp["pm_dry"].transform(lambda s: s.rolling(3, min_periods=1).sum()).astype(np.float32)

    return df


def _longest_streak_per_day(dates: np.ndarray, mask: np.ndarray) -> pd.Series:
    """Fast longest consecutive True streak per date."""
    df_tmp = pd.DataFrame({"date_j": dates, "m": mask.astype(np.int8)})
    # Group by date and compute max consecutive ones
    res = {}
    for dt, vals in df_tmp.groupby("date_j", sort=False)["m"]:
        arr = vals.values
        best = cur = 0
        for v in arr:
            if v:
                cur += 1
                if cur > best:
                    best = cur
            else:
                cur = 0
        res[dt] = best
    return pd.Series(res, dtype=np.float32)


def aggregate_station_hourly_to_daily(hr: pd.DataFrame, use_physics: bool = True) -> pd.DataFrame:
    """Aggregate cleaned/physics hourly data of one station into rich daily features."""
    g = hr.groupby("date_j", sort=False)

    agg_dict = {
        # Basic hourly summaries (always available)
        "t": ["mean", "min", "max", "std"],
        "u": ["mean", "min", "max", "std"],
        "rg": ["sum", "max", "mean"],
        "par_h": ["sum", "max"],
        "rr": ["sum", "max"],
        "ws": ["mean", "max", "min", "std"],
        "vx": ["max", "mean"],
        "i5": ["mean", "min", "max", "std"],
        "u8": ["sum"],
        "u9": ["sum"],
        "u_ge80": ["sum"],
    }
    if use_physics:
        agg_dict.update({
            "td": ["mean", "min", "max"],
            "dpd_air": ["mean", "min", "max", "std"],
            "dpd_grass": ["mean", "min", "max", "std"],
            "rad_cool": ["mean", "min", "max", "std"],
            "vpd": ["mean", "max", "min", "sum"],
            "wbd": ["mean", "min", "max"],
            "vpd_wind": ["mean", "max", "sum"],
            "pm_dry": ["sum", "mean", "max"],
            "kt_clear": ["mean", "max"],
            "par_rg_ratio": ["mean"],
            "wb_std": ["sum", "mean", "max", "last"],
            "wb_sens": ["sum", "mean", "max", "last"],
            "wb_cons": ["sum", "mean", "max", "last"],
            "u_cal": ["mean", "min", "max"],
            "dpd_grass_cal": ["mean", "min"],
            "hyst_grs": ["sum", "last"],
            "hyst_air": ["sum", "last"],
            "hyst_rh": ["sum", "last"],
            "hyst_grs_cal": ["sum", "last"],
            "le_pm": ["sum", "mean", "min", "max"],
            "pm_film": ["sum", "mean", "max", "last"],
            "cart_z1": ["mean", "max", "min"],
            "cart_wet": ["sum"],
            "rain_decay": ["mean", "max", "last"],
            "hrs_since_rain": ["min", "mean"],
            "rad_dew_rate": ["sum", "max"],
            "frost_wet": ["sum"],
            "vpd_grass": ["mean", "min"],
            "dew_flux": ["sum", "max"],
            "wb_dew": ["sum"],
            "wb_rain": ["sum"],
        })

    out = g.agg(agg_dict)
    out.columns = [f"h_{c}_{fn}" for c, fn in out.columns]
    out["h_cnt"] = g["heure"].count().astype(np.float32)

    # Basic threshold hour counts (even without physics)
    hr_u = hr["u"].values
    hr_rr = hr["rr"].values
    hr_ws = hr["ws"].values
    hr_rg = hr["rg"].values
    hr_hr = hr["heure"].values
    dates = hr["date_j"].values

    thresh_df = pd.DataFrame({"date_j": dates})
    thresh_df["h_hrs_u80"] = (hr_u >= 80).astype(np.float32)
    thresh_df["h_hrs_u85"] = (hr_u >= 85).astype(np.float32)
    thresh_df["h_hrs_u90"] = (hr_u >= 90).astype(np.float32)
    thresh_df["h_hrs_u95"] = (hr_u >= 95).astype(np.float32)
    thresh_df["h_hrs_u98"] = (hr_u >= 98).astype(np.float32)
    thresh_df["h_hrs_rr0"] = (hr_rr > 0.0).astype(np.float32)
    thresh_df["h_hrs_rr02"] = (hr_rr >= 0.2).astype(np.float32)
    thresh_df["h_hrs_rr1"] = (hr_rr >= 1.0).astype(np.float32)
    thresh_df["h_hrs_calm_hum"] = ((hr_u >= 85) & (hr_ws < 2.0)).astype(np.float32)
    thresh_df["h_hrs_wind_hum"] = ((hr_u >= 85) & (hr_ws >= 3.0)).astype(np.float32)
    thresh_df["h_hrs_night"] = (hr_rg <= 2.0).astype(np.float32)
    thresh_df["h_hrs_night_u90"] = ((hr_rg <= 2.0) & (hr_u >= 90)).astype(np.float32)
    thresh_df["h_hrs_day_u90"] = ((hr_rg > 2.0) & (hr_u >= 90)).astype(np.float32)
    thresh_df["h_hrs_day_rr"] = ((hr_rg > 2.0) & (hr_rr > 0.0)).astype(np.float32)
    thresh_df["h_hrs_night_rr"] = ((hr_rg <= 2.0) & (hr_rr > 0.0)).astype(np.float32)

    if use_physics:
        dpd_a = hr["dpd_air"].values
        dpd_g = hr["dpd_grass"].values
        vpd_v = hr["vpd"].values
        rc_v = hr["rad_cool"].values
        wb1 = hr["wb_std"].values
        wb2 = hr["wb_sens"].values
        wb3 = hr["wb_cons"].values

        thresh_df["h_hrs_dpda_05"] = (dpd_a <= 0.5).astype(np.float32)
        thresh_df["h_hrs_dpda_10"] = (dpd_a <= 1.0).astype(np.float32)
        thresh_df["h_hrs_dpda_15"] = (dpd_a <= 1.5).astype(np.float32)
        thresh_df["h_hrs_dpda_20"] = (dpd_a <= 2.0).astype(np.float32)
        thresh_df["h_hrs_dpda_30"] = (dpd_a <= 3.0).astype(np.float32)
        thresh_df["h_hrs_dpdg_00"] = (dpd_g <= 0.0).astype(np.float32)
        thresh_df["h_hrs_dpdg_05"] = (dpd_g <= 0.5).astype(np.float32)
        thresh_df["h_hrs_dpdg_10"] = (dpd_g <= 1.0).astype(np.float32)
        thresh_df["h_hrs_dpdg_20"] = (dpd_g <= 2.0).astype(np.float32)
        thresh_df["h_hrs_vpd_005"] = (vpd_v <= 0.05).astype(np.float32)
        thresh_df["h_hrs_vpd_010"] = (vpd_v <= 0.10).astype(np.float32)
        thresh_df["h_hrs_vpd_020"] = (vpd_v <= 0.20).astype(np.float32)
        thresh_df["h_hrs_vpd_030"] = (vpd_v <= 0.30).astype(np.float32)
        thresh_df["h_hrs_dew_or_rain"] = ((hr_rr > 0.0) | (dpd_g <= 1.0) | (hr_u >= 90)).astype(np.float32)
        thresh_df["h_hrs_rad_dew"] = ((hr_rg <= 2.0) & (rc_v <= -1.0) & (dpd_g <= 1.5)).astype(np.float32)
        thresh_df["h_hrs_wb_std_005"] = (wb1 >= 0.05).astype(np.float32)
        thresh_df["h_hrs_vpd_grass_neg"] = (hr["vpd_grass"].values <= 0.0).astype(np.float32)
        thresh_df["h_hrs_vpd_grass_005"] = (hr["vpd_grass"].values <= 0.05).astype(np.float32)
        thresh_df["h_wb_dew_wet"] = (hr["wb_dew"].values >= 0.05).astype(np.float32)
        thresh_df["h_wb_rain_wet"] = (hr["wb_rain"].values >= 0.05).astype(np.float32)
        thresh_df["h_hrs_wb_std_015"] = (wb1 >= 0.15).astype(np.float32)
        thresh_df["h_hrs_wb_sens_005"] = (wb2 >= 0.05).astype(np.float32)
        thresh_df["h_hrs_wb_cons_005"] = (wb3 >= 0.05).astype(np.float32)
        # v4 literature physics threshold counts (hygrometer-calibrated, signed PM condensation, solar-relative wetness)
        u_cal_v = hr["u_cal"].values
        dpd_gc = hr["dpd_grass_cal"].values
        le_v = hr["le_pm"].values
        pmf_v = hr["pm_film"].values
        hgrs_v = hr["hyst_grs"].values
        sr_v = hr["sunrise_hr"].values
        ss_v = hr["sunset_hr"].values
        thresh_df["h_hrs_ucal_90"] = (u_cal_v >= 90.0).astype(np.float32)
        thresh_df["h_hrs_ucal_86"] = (u_cal_v >= 86.0).astype(np.float32)
        thresh_df["h_hrs_dpdgc_10"] = (dpd_gc <= 1.0).astype(np.float32)
        thresh_df["h_hrs_le_cond"] = (le_v < 0.0).astype(np.float32)
        thresh_df["h_hrs_pm_film_wet"] = (pmf_v >= 0.04).astype(np.float32)
        thresh_df["h_hrs_wet_after_sunrise"] = ((hr_hr >= sr_v) & (hr_hr <= 16) & ((wb1 >= 0.05) | (hgrs_v >= 0.5))).astype(np.float32)
        thresh_df["h_hrs_wet_before_sunset"] = ((hr_hr >= 14) & (hr_hr <= ss_v) & ((wb1 >= 0.05) | (hgrs_v >= 0.5))).astype(np.float32)
        thresh_df["h_hrs_pure_dew_hyst"] = ((hr_rr == 0.0) & (hgrs_v >= 0.5)).astype(np.float32)

    out = out.join(thresh_df.groupby("date_j", sort=False).sum())

    # Longest consecutive wet-condition streaks
    out["h_streak_u90"] = _longest_streak_per_day(dates, (hr_u >= 90) | (hr_rr > 0))
    out["h_streak_u85"] = _longest_streak_per_day(dates, (hr_u >= 85) | (hr_rr > 0))
    if use_physics:
        out["h_streak_dpdg1"] = _longest_streak_per_day(dates, (hr["dpd_grass"].values <= 1.0) | (hr_rr > 0))
        out["h_streak_wb_std"] = _longest_streak_per_day(dates, hr["wb_std"].values >= 0.05)
        out["h_streak_hyst_grs"] = _longest_streak_per_day(dates, hr["hyst_grs"].values >= 0.5)
        out["h_streak_pm_film"] = _longest_streak_per_day(dates, hr["pm_film"].values >= 0.04)

    # 4 Diurnal Sub-Period Aggregations: Pre-dawn (1-6), Morning drying (7-11), Afternoon (12-17), Evening (18-24)
    periods = [
        ("p1_night", (hr_hr >= 1) & (hr_hr <= 6)),
        ("p2_morn", (hr_hr >= 7) & (hr_hr <= 11)),
        ("p3_aft", (hr_hr >= 12) & (hr_hr <= 17)),
        ("p4_eve", (hr_hr >= 18) & (hr_hr <= 24)),
    ]
    p_cols_base = ["u", "u9", "u_ge80", "t", "ws", "rg", "rr", "i5"]
    p_cols_phys = ["dpd_air", "dpd_grass", "rad_cool", "vpd", "pm_dry", "wb_std", "wb_sens"]
    p_cols = p_cols_base + (p_cols_phys if use_physics else [])

    for pname, mask in periods:
        sub = hr.loc[mask]
        pg = sub.groupby("date_j", sort=False)
        pmean = pg[p_cols].mean()
        pmean.columns = [f"{pname}_{c}_mean" for c in p_cols]
        out = out.join(pmean, how="left")
        # Sum of rain & u9 & wb_std per period
        sum_cols = ["rr", "u9"] + (["pm_dry", "wb_std"] if use_physics else [])
        psum = pg[sum_cols].sum()
        psum.columns = [f"{pname}_{c}_sum" for c in sum_cols]
        out = out.join(psum, how="left")

    # Diurnal transition & timing physics (morning burn-off hour, evening onset hour, slopes)
    if use_physics:
        # Morning burn-off: first hour in 6..15 where dpd_air > 2.5 and rr == 0
        morn_dry = (hr_hr >= 6) & (hr_hr <= 15) & (hr["dpd_air"].values > 2.5) & (hr_rr == 0)
        burn_hr = pd.Series(np.where(morn_dry, hr_hr, 25.0), index=hr.index).groupby(hr["date_j"], sort=False).min()
        out["h_morn_burnoff_hr"] = burn_hr.replace(25.0, 16.0).astype(np.float32)

        # Morning water-balance dry-out hour: first hour in 5..17 where wb_std < 0.05
        wb_dry = (hr_hr >= 5) & (hr_hr <= 17) & (hr["wb_std"].values < 0.05)
        wb_burn_hr = pd.Series(np.where(wb_dry, hr_hr, 25.0), index=hr.index).groupby(hr["date_j"], sort=False).min()
        out["h_wb_dryout_hr"] = wb_burn_hr.replace(25.0, 18.0).astype(np.float32)

        # Evening water-balance onset hour: first hour in 16..24 where wb_std >= 0.05
        wb_onset = (hr_hr >= 16) & (hr["wb_std"].values >= 0.05)
        wb_on_hr = pd.Series(np.where(wb_onset, hr_hr, 25.0), index=hr.index).groupby(hr["date_j"], sort=False).min()
        out["h_wb_onset_hr"] = wb_on_hr.astype(np.float32)

        # Evening dew onset: first hour in 16..24 where dpd_grass <= 1.2 or u >= 88
        eve_wet = (hr_hr >= 16) & ((hr["dpd_grass"].values <= 1.2) | (hr_u >= 88))
        onset_hr = pd.Series(np.where(eve_wet, hr_hr, 25.0), index=hr.index).groupby(hr["date_j"], sort=False).min()
        out["h_eve_onset_hr"] = onset_hr.astype(np.float32)

        # Morning warming / drying rate (p2_morn minus p1_night) & evening cooling (p4_eve minus p3_aft)
        out["h_morn_dpd_rise"] = (out["p2_morn_dpd_air_mean"] - out["p1_night_dpd_air_mean"]).astype(np.float32)
        out["h_eve_dpd_drop"] = (out["p3_aft_dpd_air_mean"] - out["p4_eve_dpd_air_mean"]).astype(np.float32)
        out["h_night_rad_cool_min"] = hr.loc[hr_hr <= 7].groupby("date_j", sort=False)["rad_cool"].min()
        out["h_eve_rad_cool_min"] = hr.loc[hr_hr >= 19].groupby("date_j", sort=False)["rad_cool"].min()
        # End-of-day (hour 23-24) moisture state for next-day carryover
        eod = hr.loc[hr_hr >= 23].groupby("date_j", sort=False)[
            ["u", "dpd_grass", "wb_std", "rr", "hyst_grs", "pm_film", "rain_decay"]
        ].mean()
        eod.columns = ["eod_u", "eod_dpdg", "eod_wb", "eod_rr", "eod_hyst_grs", "eod_pm_film", "eod_rain_decay"]
        out = out.join(eod, how="left")

        # Hysteresis burn-off & onset hours (relative to sunrise/sunset!)
        hyst_dry = (hr_hr >= 5) & (hr_hr <= 17) & (hr["hyst_grs"].values < 0.5)
        hyst_burn_hr = pd.Series(np.where(hyst_dry, hr_hr, 25.0), index=hr.index).groupby(hr["date_j"], sort=False).min()
        out["h_hyst_burnoff_hr"] = hyst_burn_hr.replace(25.0, 18.0).astype(np.float32)

        hyst_on = (hr_hr >= 15) & (hr["hyst_grs"].values >= 0.5)
        hyst_on_hr = pd.Series(np.where(hyst_on, hr_hr, 25.0), index=hr.index).groupby(hr["date_j"], sort=False).min()
        out["h_hyst_onset_hr"] = hyst_on_hr.astype(np.float32)

        # Solar-elevation phase buckets (season-invariant physical diurnal windows!)
        sr_h = hr["sunrise_hr"].values
        ss_h = hr["sunset_hr"].values
        solar_phases = [
            ("sp_predawn",    hr_hr < sr_h,                                    ["u", "dpd_grass", "rad_cool", "wb_std", "hyst_grs", "le_pm"]),
            ("sp_burnoff",    (hr_hr >= sr_h) & (hr_hr < sr_h + 3.5),          ["dpd_grass", "vpd", "le_pm", "ws", "wb_std", "hyst_grs", "pm_film"]),
            ("sp_midday",     (hr_hr >= sr_h + 3.5) & (hr_hr < ss_h - 2.0),    ["vpd", "pm_dry", "rg", "wb_std", "hyst_grs"]),
            ("sp_presunset",  (hr_hr >= ss_h - 2.0) & (hr_hr < ss_h),          ["dpd_grass", "u", "ws", "wb_std"]),
            ("sp_postsunset", hr_hr >= ss_h,                                   ["u", "dpd_grass", "rad_cool", "wb_std", "hyst_grs", "le_pm"]),
        ]
        for sp_name, sp_mask, sp_cols in solar_phases:
            sub_sp = hr.loc[sp_mask]
            spg = sub_sp.groupby("date_j", sort=False)
            spm = spg[sp_cols].mean()
            spm.columns = [f"{sp_name}_{c}_mean" for c in sp_cols]
            out = out.join(spm, how="left")
            if sp_name in ("sp_predawn", "sp_burnoff", "sp_postsunset"):
                spr = spg[["rr"]].sum()
                spr.columns = [f"{sp_name}_rr_sum"]
                out = out.join(spr, how="left")

    return out.reset_index()


def build_station_daily_features(
    dy_st: pd.DataFrame,
    hr_st: Optional[pd.DataFrame],
    altitude: float,
    latitude: float,
    use_physics: bool = True,
) -> pd.DataFrame:
    """Merge daily CSV + aggregated hourly features + daily physics + causal multi-day lags."""
    df = dy_st.copy()
    df["date_dt"] = pd.to_datetime(df["date_j"])
    df = df.sort_values("date_dt").reset_index(drop=True)
    df["altitude"] = np.float32(altitude)
    df["year"] = df["date_dt"].dt.year.astype(np.int16)
    doy = df["date_dt"].dt.dayofyear.values.astype(np.float32)
    df["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25).astype(np.float32)
    df["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25).astype(np.float32)
    df["doy_sin2"] = np.sin(4.0 * np.pi * doy / 365.25).astype(np.float32)
    df["doy_cos2"] = np.cos(4.0 * np.pi * doy / 365.25).astype(np.float32)

    # Merge hourly aggregations
    if hr_st is not None and len(hr_st) > 0:
        h_agg = aggregate_station_hourly_to_daily(hr_st, use_physics=use_physics)
        df = df.merge(h_agg, on="date_j", how="left")

    # Daily-level physical features (actinothermic +10cm, soil temp, Penman ET, clearness, wind rose)
    if use_physics:
        ra_day, daylength = _compute_solar_geometry(doy, np.full_like(doy, latitude))
        rso_day = (0.75 + 2e-5 * altitude) * ra_day
        df["daylength"] = daylength
        df["nightlength"] = (24.0 - daylength).astype(np.float32)
        df["d_kt_clear"] = np.clip(df["rg"].fillna(0.0) / (rso_day + 1e-5), 0.0, 1.3).astype(np.float32)
        df["d_par_rg_ratio"] = np.where(df["rg"] > 50, np.clip(df["par"] / (df["rg"] + 1e-5), 0.0, 1.5), np.nan).astype(np.float32)

        # Daily air & grass temperature ranges and radiative cooling at +10cm & +50cm
        df["d_trange"] = (df["tx"] - df["tn"]).astype(np.float32)
        df["d_urange"] = (df["ux"] - df["un"]).astype(np.float32)
        df["d_i1n_minus_tn"] = (df["i1n"] - df["tn"]).astype(np.float32)  # Nighttime +10cm radiative cooling!
        df["d_i5n_minus_tn"] = (df["i5n"] - df["tn"]).astype(np.float32)
        df["d_i1n_minus_i5n"] = (df["i1n"] - df["i5n"]).astype(np.float32)  # Vertical +10cm vs +50cm micro-inversion!
        df["d_i1x_minus_i5x"] = (df["i1x"] - df["i5x"]).astype(np.float32)
        df["d_i1x_minus_tx"] = (df["i1x"] - df["tx"]).astype(np.float32)
        df["d_i1_range"] = (df["i1x"] - df["i1n"]).astype(np.float32)
        df["d_dew_dominant"] = ((df["rr"].fillna(0.0) == 0.0) & (df["u9"].fillna(0.0) >= 3.0)).astype(np.float32)
        if "h_hrs_night_rr" in df.columns and "h_hrs_rr0" in df.columns:
            df["d_rain_share_night"] = (df["h_hrs_night_rr"].fillna(0.0) / (df["h_hrs_rr0"].fillna(0.0) + 0.5)).astype(np.float32)

        # Daily dewpoint estimates from (tm, um) and (tn, ux) -> grass +10cm dew point depression!
        um_c = df["um"].clip(1.0, 100.0)
        ux_c = df["ux"].clip(1.0, 100.0)
        gam_m = np.log(um_c / 100.0) + (17.625 * df["tm"]) / (243.04 + df["tm"])
        td_m = (243.04 * gam_m) / (17.625 - gam_m)
        gam_n = np.log(ux_c / 100.0) + (17.625 * df["tn"]) / (243.04 + df["tn"])
        td_n = (243.04 * gam_n) / (17.625 - gam_n)
        df["d_dpd_mean"] = (df["tm"] - td_m).astype(np.float32)
        df["d_dpd_i1n"] = (df["i1n"] - td_n).astype(np.float32)  # Direct +10cm dew point depression!
        df["d_dpd_i5n"] = (df["i5n"] - td_n).astype(np.float32)

        # Soil-air thermal gradients (ground warmth / inversion)
        s1m = 0.5 * (df["s1n"] + df["s1x"])
        df["d_s1_mean"] = s1m.astype(np.float32)
        df["d_tm_minus_s1"] = (df["tm"] - s1m).astype(np.float32)
        df["d_tn_minus_s1n"] = (df["tn"] - df["s1n"]).astype(np.float32)
        df["d_s1_minus_s5"] = (s1m - df["s5m"]).astype(np.float32)

        # Penman ET & rain ratios
        df["d_rr_etpp_diff"] = (df["rr"] - df["etpp"]).astype(np.float32)
        df["d_rr_etpp_ratio"] = (df["rr"] / (df["etpp"].clip(lower=0.0) + 0.5)).astype(np.float32)
        df["d_u9_frac_night"] = (df["u9"] / (df["nightlength"] + 0.5)).astype(np.float32)
        df["d_u8_minus_u9"] = (df["u8"] - df["u9"]).astype(np.float32)
        df["d_rr_log1p"] = np.log1p(df["rr"].clip(lower=0.0)).astype(np.float32)

        # Wind-rose directional fractions (dry northerly vs humid westerly/southwesterly)
        v_dirs = ["vet", "vnet", "vnt", "vnwt", "vset", "vst", "vswt", "vwt"]
        v_tot = df[v_dirs].fillna(0.0).sum(axis=1) + 1.0
        df["d_v_north_frac"] = ((df["vnt"].fillna(0) + df["vnet"].fillna(0) + df["vnwt"].fillna(0)) / v_tot).astype(np.float32)
        df["d_v_sw_frac"] = ((df["vswt"].fillna(0) + df["vwt"].fillna(0) + df["vst"].fillna(0)) / v_tot).astype(np.float32)
        df["d_gust_ratio"] = (df["vx"] / (df["v"].clip(lower=0.1) + 0.5)).astype(np.float32)

        # Timing differences of daily extremes
        df["d_iun_minus_itn"] = (df["iun"] - df["itn"]).astype(np.float32)
        df["d_itx_minus_itn"] = (df["itx"] - df["itn"]).astype(np.float32)
        df["d_irrx_is_morn"] = ((df["irrx"] > 0) & (df["irrx"] <= 12)).astype(np.float32)
        df["d_irrx_is_eve"] = (df["irrx"] >= 18).astype(np.float32)

        # Wang et al. (2019) Eq. 2 CART z2 (corrected rh**2), daytime i5 drift calibration & SMLW/ETPP ratios
        tm_p = np.maximum(df["tm"].fillna(10.0).values, 0.0)
        tn_p = np.maximum(df["tn"].fillna(5.0).values, 0.0)
        um_v = df["um"].fillna(75.0).clip(1.0, 100.0).values
        ux_v = df["ux"].fillna(90.0).clip(1.0, 100.0).values
        v_v = df["v"].fillna(1.5).values
        ws_n = np.where(df["p1_night_ws_mean"].notna(), df["p1_night_ws_mean"].values, v_v) if "p1_night_ws_mean" in df.columns else v_v
        dpd_m = df["d_dpd_mean"].fillna(3.0).values
        dpd_n = np.where(df["p1_night_dpd_air_mean"].notna(), df["p1_night_dpd_air_mean"].values, dpd_m) if "p1_night_dpd_air_mean" in df.columns else dpd_m
        df["new_cart_z2_day"] = np.clip(
            0.7921 * np.sqrt(tm_p) + 0.0046 * (um_v ** 2) - 2.3889 * v_v - 0.0390 * tm_p * v_v + 1.0613 * v_v * dpd_m - 37.0,
            -20.0, 20.0,
        ).astype(np.float32)
        df["new_cart_z2_night"] = np.clip(
            0.7921 * np.sqrt(tn_p) + 0.0046 * (ux_v ** 2) - 2.3889 * ws_n - 0.0390 * tn_p * ws_n + 1.0613 * ws_n * dpd_n - 37.0,
            -20.0, 20.0,
        ).astype(np.float32)

        i5_day_diff = df["i5m"] - df["tm"]
        i5_max_diff = df["i5x"] - df["tx"]
        sy_med_i5m = i5_day_diff.groupby(df["year"]).transform("median")
        sy_med_i5x = i5_max_diff.groupby(df["year"]).transform("median")
        df["new_i5m_cal"] = (df["i5m"] + 0.65 * (0.95 - sy_med_i5m).clip(-1.5, 2.0)).astype(np.float32)
        df["new_i5x_cal"] = (df["i5x"] + 0.65 * (4.00 - sy_med_i5x).clip(-3.0, 4.0)).astype(np.float32)
        df["new_i5m_minus_tm_anom"] = (i5_day_diff - sy_med_i5m).astype(np.float32)
        df["new_i5x_minus_tx_anom"] = (i5_max_diff - sy_med_i5x).astype(np.float32)
        if "h_wb_dew_sum" in df.columns and "h_wb_rain_sum" in df.columns:
            df["new_dew_to_etpp"] = (df["h_wb_dew_sum"].fillna(0.0) / (df["etpp"].clip(lower=0.0).fillna(1.0) + 0.3)).astype(np.float32)
            df["new_rain_to_etpp"] = (df["h_wb_rain_sum"].fillna(0.0) / (df["etpp"].clip(lower=0.0).fillna(1.0) + 0.3)).astype(np.float32)
            df["new_dew_share"] = (df["h_wb_dew_sum"].fillna(0.0) / (df["h_wb_dew_sum"].fillna(0.0) + df["h_wb_rain_sum"].fillna(0.0) + 0.2)).astype(np.float32)

    # --- Strictly Causal Multi-Day Carryover & Antecedent Soil/Boundary-Layer Memory ---
    # Respect gaps (>2 days between consecutive rows, e.g., 2023->2025 or 2024->2026)
    day_gap = df["date_dt"].diff().dt.days.fillna(1) > 2
    seg_id = day_gap.cumsum()
    sgrp = df.groupby(seg_id, sort=False)

    lag1_cols = ["u9", "u8", "um", "rr", "rg", "tm", "tn", "etpp", "v"]
    if use_physics:
        lag1_cols += [
            "h_wb_std_sum", "h_wb_std_last", "h_wb_sens_sum",
            "h_hyst_grs_sum", "h_pm_film_sum", "h_rain_decay_last",
            "p4_eve_u_mean", "p4_eve_dpd_grass_mean", "p4_eve_rr_sum", "p4_eve_wb_std_sum",
            "eod_u", "eod_dpdg", "eod_wb", "eod_hyst_grs", "eod_pm_film", "eod_rain_decay",
            "h_hrs_dew_or_rain", "d_kt_clear",
        ]
    for col in lag1_cols:
        if col in df.columns:
            df[f"lag1_{col}"] = sgrp[col].shift(1).astype(np.float32)

    for col in ["rr", "u9", "um", "etpp"]:
        if col in df.columns:
            df[f"lag2_{col}"] = sgrp[col].shift(2).astype(np.float32)

    # Antecedent rolling windows (3d, 7d, 14d) -> soil wetness & synoptic anomaly proxies
    for col in ["rr", "etpp", "u9", "um", "tm", "rg"]:
        if col in df.columns:
            if col in ["rr", "etpp"]:
                df[f"roll3_{col}_sum"] = sgrp[col].transform(lambda s: s.rolling(3, min_periods=1).sum()).astype(np.float32)
                df[f"roll7_{col}_sum"] = sgrp[col].transform(lambda s: s.rolling(7, min_periods=1).sum()).astype(np.float32)
                df[f"roll14_{col}_sum"] = sgrp[col].transform(lambda s: s.rolling(14, min_periods=1).sum()).astype(np.float32)
            else:
                df[f"roll3_{col}_mean"] = sgrp[col].transform(lambda s: s.rolling(3, min_periods=1).mean()).astype(np.float32)
                df[f"roll7_{col}_mean"] = sgrp[col].transform(lambda s: s.rolling(7, min_periods=1).mean()).astype(np.float32)

    if use_physics and "roll7_rr_sum" in df.columns and "roll7_etpp_sum" in df.columns:
        df["roll7_water_bal"] = (df["roll7_rr_sum"] - df["roll7_etpp_sum"]).astype(np.float32)
        df["roll14_water_bal"] = (df["roll14_rr_sum"] - df["roll14_etpp_sum"]).astype(np.float32)
        df["tm_anom_7d"] = (df["tm"] - df["roll7_tm_mean"]).astype(np.float32)
        df["um_anom_7d"] = (df["um"] - df["roll7_um_mean"]).astype(np.float32)
        df["u9_anom_7d"] = (df["u9"] - df["roll7_u9_mean"]).astype(np.float32)
        if "lag1_eod_wb" in df.columns and "p1_night_wb_std_mean" in df.columns:
            df["carryover_wet"] = (df["lag1_eod_wb"].fillna(0) + df["p1_night_wb_std_mean"].fillna(0)).astype(np.float32)

    # Midnight continuity (next day pre-dawn 1-6h weather, gracefully NaN on final day of year)
    lead1_cols = ["p1_night_u_mean", "p1_night_dpd_grass_mean", "p1_night_rr_sum", "p1_night_wb_std_mean", "u9", "rr"]
    for col in lead1_cols:
        if col in df.columns:
            df[f"lead1_{col}"] = sgrp[col].shift(-1).astype(np.float32)

    return df


def build_sequences_for_station(
    hr: pd.DataFrame,
    daily_dates: np.ndarray,
    channels: List[str],
    seq_window: int = 72,
    daily_broadcast_df: Optional[pd.DataFrame] = None,
    broadcast_cols: Optional[List[str]] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Build (N_days, T, C_total) hourly sequence tensors:
      - seq_window=48: [day t-1 (24h), day t (24h)]
      - seq_window=72: [day t-1 (24h), day t (24h), day t+1 (24h)] (centered on day t = [24:48])
    Optionally appends daily broadcast channels (e.g. SIM2 radiative/soil/microclimate features)
    for each day slot (t-1, t, t+1).
    """
    assert seq_window in (48, 72), f"Unsupported seq_window={seq_window}"
    n_days = len(daily_dates)
    c_hr = len(channels)
    b_cols = [c for c in (broadcast_cols or []) if daily_broadcast_df is not None and c in daily_broadcast_df.columns]
    c_tot = c_hr + len(b_cols)
    seq_x = np.zeros((n_days, seq_window, c_tot), dtype=np.float32)
    has_h = hr is not None and "h" in hr.columns and hr["h"].notna().any()
    seq_y_h = np.full((n_days, 24), np.nan, dtype=np.float32) if has_h else None

    if hr is None or len(hr) == 0:
        return seq_x, seq_y_h

    hr_valid = hr[hr["heure"].between(1, 24)].copy()
    dates_arr = hr_valid["date_j"].values
    heure_idx = hr_valid["heure"].values.astype(np.int32) - 1
    feat_mat = hr_valid[channels].values.astype(np.float32)
    h_vals = hr_valid["h"].values.astype(np.float32) if has_h else None

    day_x_map: Dict[str, np.ndarray] = {}
    day_h_map: Dict[str, np.ndarray] = {}

    order = np.argsort(dates_arr, kind="mergesort")
    d_sorted = dates_arr[order]
    h_sorted = heure_idx[order]
    f_sorted = feat_mat[order]
    y_sorted = h_vals[order] if has_h else None

    breaks = np.flatnonzero(d_sorted[1:] != d_sorted[:-1]) + 1
    starts = np.concatenate(([0], breaks))
    ends = np.concatenate((breaks, [len(d_sorted)]))

    for s, e in zip(starts, ends):
        dstr = d_sorted[s]
        arr = np.full((24, c_hr), np.nan, dtype=np.float32)
        slots = h_sorted[s:e]
        arr[slots] = f_sorted[s:e]
        if np.isnan(arr).any():
            for h_i in range(1, 24):
                m = np.isnan(arr[h_i])
                if m.any():
                    arr[h_i, m] = arr[h_i - 1, m]
            for h_i in range(22, -1, -1):
                m = np.isnan(arr[h_i])
                if m.any():
                    arr[h_i, m] = arr[h_i + 1, m]
            np.nan_to_num(arr, copy=False, nan=0.0)
        day_x_map[dstr] = arr

        if has_h:
            yarr = np.full(24, np.nan, dtype=np.float32)
            yarr[slots] = y_sorted[s:e]
            day_h_map[dstr] = yarr

    # Optional daily broadcast lookup (date_j -> (len(b_cols),))
    day_b_map: Dict[str, np.ndarray] = {}
    if b_cols and daily_broadcast_df is not None:
        b_mat = np.nan_to_num(daily_broadcast_df[b_cols].values.astype(np.float32), nan=0.0)
        for dstr, brow in zip(daily_broadcast_df["date_j"].values, b_mat):
            day_b_map[dstr] = brow

    dt_index = pd.to_datetime(daily_dates)
    prev_dates = (dt_index - pd.Timedelta(days=1)).strftime("%Y-%m-%d").values
    next_dates = (dt_index + pd.Timedelta(days=1)).strftime("%Y-%m-%d").values

    for i, (dstr, pstr, nstr) in enumerate(zip(daily_dates, prev_dates, next_dates)):
        cur = day_x_map.get(dstr)
        prv = day_x_map.get(pstr)
        nxt = day_x_map.get(nstr) if seq_window == 72 else None

        if cur is not None:
            seq_x[i, 24:48, :c_hr] = cur
            seq_x[i, 0:24, :c_hr] = prv if prv is not None else cur[0:1, :]
            if seq_window == 72:
                seq_x[i, 48:72, :c_hr] = nxt if nxt is not None else cur[-1:, :]
        elif prv is not None:
            seq_x[i, 0:24, :c_hr] = prv
            seq_x[i, 24:48, :c_hr] = prv[-1:, :]
            if seq_window == 72:
                seq_x[i, 48:72, :c_hr] = nxt if nxt is not None else prv[-1:, :]

        if b_cols:
            b_cur = day_b_map.get(dstr)
            b_prv = day_b_map.get(pstr)
            b_nxt = day_b_map.get(nstr) if seq_window == 72 else None
            if b_cur is not None:
                seq_x[i, 24:48, c_hr:] = b_cur
                seq_x[i, 0:24, c_hr:] = b_prv if b_prv is not None else b_cur
                if seq_window == 72:
                    seq_x[i, 48:72, c_hr:] = b_nxt if b_nxt is not None else b_cur

        if has_h and dstr in day_h_map:
            seq_y_h[i] = day_h_map[dstr]

    return seq_x, seq_y_h


def _norm_cdf(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + erf(x / np.sqrt(2.0)))


def apply_per_year_rh_calibration(
    hr_raw: pd.DataFrame,
    dy_raw: pd.DataFrame,
    alpha: float = 0.75,
    max_sc: float = 1.06,
    sigma_u: float = 1.6,
    recal_counters: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Strictly unsupervised hybrid per-(station, year) multiplicative RH drift calibration + u9/u8 recalibration.

    Combines rainy-night hourly RH (q95 -> 99.4%) and rainy-day daily max RH (rr>=2mm, q95 -> 99.75%)
    with empirical-Bayes shrinkage per (station_id, year), then analytically recalibrates sub-hourly
    u9/u8/u4 threshold counters via Gaussian CDF shift. Uses ZERO target labels and ZERO external data.
    """
    if alpha <= 0.0 or hr_raw is None or len(hr_raw) == 0 or "u" not in hr_raw.columns:
        return hr_raw, dy_raw
    hr = hr_raw.copy()
    dy = dy_raw.copy()
    yr_h = hr["date_j"].astype(str).str[:4].astype(int).values
    yr_d = dy["date_j"].astype(str).str[:4].astype(int).values

    rr_h = hr["rr"].fillna(0.0).values if "rr" in hr.columns else np.zeros(len(hr))
    rg_h = hr["rg"].fillna(0.0).values if "rg" in hr.columns else np.zeros(len(hr))
    u_raw = hr["u"].clip(1.0, 100.0).values.astype(np.float64)
    rr_d = dy["rr"].fillna(0.0).values if "rr" in dy.columns else np.zeros(len(dy))
    ux_d = dy["ux"].clip(1.0, 100.0).values.astype(np.float64) if "ux" in dy.columns else np.full(len(dy), np.nan)

    scale_by_yr: Dict[int, float] = {}
    for y in np.unique(yr_h):
        m1 = (rr_h >= 0.5) & (rg_h <= 2.0) & np.isfinite(u_raw) & (yr_h == y)
        m2 = (rr_d >= 2.0) & np.isfinite(ux_d) & (yr_d == y)
        n1, n2 = int(m1.sum()), int(m2.sum())
        q1 = float(np.clip(np.quantile(u_raw[m1], 0.95), 90.0, 100.0)) if n1 >= 10 else 99.4
        q2 = float(np.clip(np.quantile(ux_d[m2], 0.95), 90.0, 100.0)) if n2 >= 8 else 99.75
        s1 = (n1 * (99.4 / q1) + 25.0 * 1.0) / (n1 + 25.0)
        s2 = (n2 * (99.75 / q2) + 12.0 * 1.0) / (n2 + 12.0)
        raw_sc = 0.50 * s1 + 0.50 * s2
        scale_by_yr[int(y)] = float(np.clip(1.0 + alpha * (raw_sc - 1.0), 0.995, max_sc))

    sc_h = np.array([scale_by_yr.get(int(y), 1.0) for y in yr_h], dtype=np.float64)
    u_new = np.where(np.isfinite(u_raw), np.clip(u_raw * sc_h, 1.0, 100.0), np.nan)
    hr["u"] = u_new.astype(np.float32)

    sc_d = np.array([scale_by_yr.get(int(y), 1.0) for y in yr_d], dtype=np.float64)
    for col in ["um", "ux", "un"]:
        if col in dy.columns:
            dy[col] = np.clip(dy[col].values * sc_d, 1.0, 100.0).astype(np.float32)

    if recal_counters and "u9" in hr.columns and "u8" in hr.columns:
        u_r_safe = np.nan_to_num(u_raw, nan=75.0)
        u_n_safe = np.nan_to_num(u_new, nan=75.0)
        d_p90 = _norm_cdf((u_n_safe - 90.0) / sigma_u) - _norm_cdf((u_r_safe - 90.0) / sigma_u)
        d_p80 = _norm_cdf((u_n_safe - 80.0) / sigma_u) - _norm_cdf((u_r_safe - 80.0) / sigma_u)
        d_p40 = _norm_cdf((40.0 - u_n_safe) / sigma_u) - _norm_cdf((40.0 - u_r_safe) / sigma_u)

        old_u9 = hr["u9"].fillna(0.0).values.astype(np.float64)
        old_u8 = hr["u8"].fillna(0.0).values.astype(np.float64)
        old_ge80 = np.clip(old_u8 + old_u9, 0.0, 1.0)
        new_u9 = np.clip(old_u9 + d_p90, 0.0, 1.0)
        new_ge80 = np.clip(old_ge80 + d_p80, new_u9, 1.0)
        new_u8 = np.clip(new_ge80 - new_u9, 0.0, 1.0)
        hr["u9"] = np.where(hr["u9"].notna(), new_u9, np.nan).astype(np.float32)
        hr["u8"] = np.where(hr["u8"].notna(), new_u8, np.nan).astype(np.float32)

        tmp_d = pd.DataFrame({
            "date_j": hr["date_j"].values,
            "du9": new_u9 - old_u9,
            "dge80": new_ge80 - old_ge80,
            "du4": d_p40,
        }).groupby("date_j", sort=False).sum()
        dy = dy.merge(tmp_d, on="date_j", how="left")
        if "u9" in dy.columns:
            dy["u9"] = np.clip(dy["u9"] + dy["du9"].fillna(0.0), 0.0, 24.0).astype(np.float32)
        if "u8" in dy.columns and "u9" in dy.columns:
            dy["u8"] = np.clip(dy["u8"] + dy["dge80"].fillna(0.0), dy["u9"], 24.0).astype(np.float32)
        if "u4" in dy.columns:
            dy["u4"] = np.clip(dy["u4"] + dy["du4"].fillna(0.0), 0.0, 24.0).astype(np.float32)
        dy = dy.drop(columns=["du9", "dge80", "du4"])
    return hr, dy


def load_dataset(
    folder: str,
    use_physics: bool = True,
    return_hourly: bool = False,
    return_sequences: bool = False,
    station_filter: Optional[List[str]] = None,
    external_dir: Optional[str] = None,
    use_external_data: bool = False,
    use_synop_obs: bool = False,
    synop_core_wmos: Optional[Set[int]] = None,
    seq_window: int = 48,
    rh_cal_alpha: float = 0.0,
) -> Dict[str, object]:
    """Load daily + hourly files from `folder` (train_dir or test_dir) with strict per-(station, year)
    isolation (zero cross-year leakage!), optionally enrich with Météo-France SYNOP CORE40 and/or SIM2,
    and engineer all tabular + sequence features.
    """
    st_df = _read_stations(folder)
    st_meta = st_df.set_index("station_id")[["altitude", "longitude", "latitude"]].to_dict("index")

    daily_files = sorted(glob.glob(os.path.join(folder, "daily", "*.csv")))
    seq_channels = HOURLY_BASE_CHANNELS + (
        HOURLY_PHYSICS_CHANNELS if use_physics else ["hr_sin", "hr_cos", "doy_sin", "doy_cos", "is_night", "altitude"]
    )

    daily_parts = []
    hourly_parts = []
    hr_by_sy: Dict[Tuple[str, int], Optional[pd.DataFrame]] = {}
    sy_order: List[Tuple[str, int]] = []
    station_set: Set[str] = set()

    for fpath in daily_files:
        sid = os.path.splitext(os.path.basename(fpath))[0]
        if station_filter is not None and sid not in station_filter:
            continue
        meta = st_meta.get(sid, {"altitude": 100.0, "longitude": 2.0, "latitude": 46.5})
        alt = float(meta["altitude"])
        lat = float(meta["latitude"])

        dy_full = pd.read_csv(fpath, dtype={"station_id": str})
        dy_full["station_id"] = dy_full["station_id"].astype(str)
        dy_full["_yr"] = dy_full["date_j"].astype(str).str[:4].astype(int)

        hpath = os.path.join(folder, "hourly", f"{sid}.csv")
        if os.path.exists(hpath):
            hr_full = pd.read_csv(hpath, dtype={"station_id": str})
            hr_full["station_id"] = hr_full["station_id"].astype(str)
            hr_full["_yr"] = hr_full["date_j"].astype(str).str[:4].astype(int)
        else:
            hr_full = None

        station_set.add(sid)
        for yr in sorted(dy_full["_yr"].unique()):
            dy_y = dy_full[dy_full["_yr"] == yr].drop(columns=["_yr"]).reset_index(drop=True)
            if hr_full is not None:
                hr_y = hr_full[hr_full["_yr"] == yr].drop(columns=["_yr"]).reset_index(drop=True)
                if len(hr_y) > 0:
                    if use_physics and rh_cal_alpha > 0.0:
                        hr_y, dy_y = apply_per_year_rh_calibration(hr_y, dy_y, alpha=rh_cal_alpha)
                    hr_st = clean_and_enrich_station_hourly(hr_y, altitude=alt, latitude=lat, use_physics=use_physics)
                else:
                    hr_st = None
            else:
                hr_st = None

            dy_feat = build_station_daily_features(dy_y, hr_st, altitude=alt, latitude=lat, use_physics=use_physics)
            daily_parts.append(dy_feat)
            sy_order.append((sid, int(yr)))

            if return_hourly and hr_st is not None:
                keep_h = ["station_id", "date_j", "heure"] + (["h"] if "h" in hr_st.columns else []) + seq_channels
                keep_h = [c for c in dict.fromkeys(keep_h) if c in hr_st.columns]
                hourly_parts.append(hr_st[keep_h])

            if return_sequences:
                hr_by_sy[(sid, int(yr))] = hr_st

    daily_all = pd.concat(daily_parts, ignore_index=True).copy()
    meta_extra = pd.DataFrame({
        "is_overseas": daily_all["station_id"].str.startswith("97"),
        "climate": daily_all["station_id"].map(MAINLAND_CLIMATE_MAP).fillna("Other"),
        "fold": daily_all["station_id"].map(SPATIAL_FOLD_MAP).fillna(-1).astype(np.int8),
    }, index=daily_all.index)
    daily_all = pd.concat([daily_all, meta_extra], axis=1)

    st_sub = st_df[st_df["station_id"].isin(station_set)]
    req_years = sorted(daily_all["year"].unique().tolist())

    # Optional Météo-France SIM2 / SAFRAN external data merge
    has_sim2 = False
    if use_external_data and external_dir is not None and EXT is not None:
        sim_df = EXT.load_sim2_for_stations(external_dir, st_sub, req_years)
        if sim_df is not None and len(sim_df) > 0:
            daily_all = daily_all.merge(sim_df, on=["station_id", "date_j"], how="left")
            daily_all = EXT.add_sim2_derived_features(daily_all)
            has_sim2 = True

    # Optional Météo-France 3-hourly WMO SYNOP CORE40 merge (daily + 6ch hourly-interpolated)
    has_synop = False
    syn_hr_map: Dict[Tuple[str, int], Tuple[np.ndarray, np.ndarray]] = {}
    if use_synop_obs and external_dir is not None and SYN is not None:
        syn_df, syn_hr_map = SYN.load_synop_daily_and_hourly(
            external_dir, st_sub, req_years, core_wmos=synop_core_wmos, k_nearest=6
        )
        if syn_df is not None and len(syn_df) > 0:
            daily_all = daily_all.merge(syn_df, on=["station_id", "date_j"], how="left")
            daily_all = SYN.add_synop_derived_features(daily_all)
            has_synop = True

    b_cols = [c for c in SIM2_SEQ_BROADCAST_COLS if has_sim2 and c in daily_all.columns]
    syn_hr_cols = list(SYN.SYNOP_HOURLY_CHANNELS) if (has_synop and SYN is not None) else []
    full_seq_channels = seq_channels + b_cols + syn_hr_cols

    seq_x_parts = []
    seq_yh_parts = []
    if return_sequences:
        # Preserve exact (station_id, year) row alignment with daily_all!
        for sid, yr in sy_order:
            dy_s = daily_all[(daily_all["station_id"] == sid) & (daily_all["year"] == yr)]
            hr_s = hr_by_sy.get((sid, yr))
            sx, syh = build_sequences_for_station(
                hr_s,
                dy_s["date_j"].values,
                seq_channels,
                seq_window=seq_window,
                daily_broadcast_df=dy_s if b_cols else None,
                broadcast_cols=b_cols,
            )
            if syn_hr_cols:
                n_d = len(dy_s)
                syn_seq = np.zeros((n_d, seq_window, len(syn_hr_cols)), dtype=np.float32)
                if (sid, yr) in syn_hr_map:
                    dates_yr, arr24 = syn_hr_map[(sid, yr)]
                    dmap = {dstr: arr24[i] for i, dstr in enumerate(dates_yr)}
                    dt_idx = pd.to_datetime(dy_s["date_j"].values)
                    prev_d = (dt_idx - pd.Timedelta(days=1)).strftime("%Y-%m-%d").values
                    next_d = (dt_idx + pd.Timedelta(days=1)).strftime("%Y-%m-%d").values
                    for i, (dc, dp, dn) in enumerate(zip(dy_s["date_j"].values, prev_d, next_d)):
                        cur = dmap.get(dc)
                        prv = dmap.get(dp)
                        if cur is not None:
                            syn_seq[i, 24:48, :] = cur
                            syn_seq[i, 0:24, :] = prv if prv is not None else cur
                            if seq_window == 72:
                                nxt = dmap.get(dn)
                                syn_seq[i, 48:72, :] = nxt if nxt is not None else cur
                sx = np.concatenate([sx, syn_seq], axis=2)
            seq_x_parts.append(sx)
            if syh is not None:
                seq_yh_parts.append(syh)

    result: Dict[str, object] = {
        "daily": daily_all,
        "seq_channels": full_seq_channels,
        "has_sim2": has_sim2,
        "has_synop": has_synop,
    }
    if return_hourly:
        result["hourly"] = pd.concat(hourly_parts, ignore_index=True) if hourly_parts else pd.DataFrame()
    if return_sequences:
        result["seq_x"] = np.concatenate(seq_x_parts, axis=0) if seq_x_parts else np.zeros((0, seq_window, len(full_seq_channels)), dtype=np.float32)
        result["seq_y_h"] = np.concatenate(seq_yh_parts, axis=0) if len(seq_yh_parts) == len(sy_order) and seq_yh_parts else None
    return result


def detect_stuck_sensor_mask(df: pd.DataFrame) -> pd.Series:
    """Detect corrupted/flatlined/stuck sensor periods strictly from training target + weather.
    Must ONLY be called on training folds!
    """
    bad = pd.Series(False, index=df.index)
    if "dh" not in df.columns:
        return bad
    for _, g in df.sort_values("date_dt").groupby("station_id", sort=False):
        idx = g.index
        dh = g["dh"]
        u9 = g["u9"].fillna(0.0)
        u8 = g["u8"].fillna(0.0)
        um = g["um"].fillna(80.0)
        rr = g["rr"].fillna(0.0)

        # 1. Sustained zero-stuck runs (>=10 consecutive days dh==0 despite humid/rainy weather)
        is_zero = (dh == 0.0).astype(int)
        run_id = (is_zero != is_zero.shift()).cumsum()
        run_len = is_zero.groupby(run_id).transform("sum") * is_zero
        run_u9 = u9.groupby(run_id).transform("sum")
        run_rr = rr.groupby(run_id).transform("sum")
        zero_stuck = (run_len >= 10) & ((run_u9 >= 20.0) | (run_rr >= 10.0))

        # 2. Intermittent dead-sensor months (30-day window >=85% zeros despite humid/rainy conditions)
        r_z = is_zero.rolling(30, min_periods=20, center=True).mean()
        r_u9 = u9.rolling(30, min_periods=20, center=True).mean()
        r_rr = rr.rolling(30, min_periods=20, center=True).sum()
        zero_dead = (r_z >= 0.85) & ((r_u9 >= 4.0) | (r_rr >= 30.0)) & (dh == 0.0)

        # 3. High-stuck months (30-day median dh >= 17h while mean RH < 88%)
        r_med = dh.rolling(30, min_periods=20, center=True).median()
        r_um = um.rolling(30, min_periods=20, center=True).mean()
        high_stuck = (r_med >= 17.0) & (r_um < 88.0) & (dh >= 15.0)

        # 4. Single-day physically impossible wet spike on bone-dry day
        dry_spike = (dh >= 15.0) & (rr == 0.0) & (u8 == 0.0) & (um < 60.0)

        bad.loc[idx] = (zero_stuck | zero_dead | high_stuck | dry_spike).values
    return bad


def compute_regime_weights_and_mask(
    df: pd.DataFrame,
    use_regime_cleaning: bool = True,
    clim_power: float = 1.0,
    extra_attenuated_qc: bool = False,
) -> Tuple[pd.Series, np.ndarray]:
    """Return (keep_mask, sample_weights) for training rows.

    Uses exact equal climate-zone weighting (`clim_power=1.0`, matching the 1-station-per-climate
    Public & Private Kaggle splits across the 7 mainland climate zones).
    Handles gracefully both the full 39-station multi-year dataset AND small datasets
    like code_kit/sample (4 stations, 1 year).
    """
    keep = df["dh"].notna().copy()
    if not use_regime_cleaning:
        w = np.ones(int(keep.sum()), dtype=np.float32)
        return keep, w

    # Drop overseas tropical stations if mainland stations exist
    has_mainland = (~df["is_overseas"]).any()
    if has_mainland:
        keep &= ~df["is_overseas"]

    # Drop stuck/corrupted sensor periods (only when enough history exists)
    if len(df) >= 2000:
        stuck = detect_stuck_sensor_mask(df.loc[keep])
        keep.loc[stuck.index] &= ~stuck

        if extra_attenuated_qc:
            # Drop severely attenuated/malfunctioning station-months (30d rolling corr < 0.25 with large deficit)
            sub_q = df.loc[keep]
            ref_col = "h_wb_std_sum" if "h_wb_std_sum" in sub_q.columns else "u9"
            bad_att = pd.Series(False, index=sub_q.index)
            for _, g in sub_q.sort_values("date_dt").groupby("station_id", sort=False):
                dh = g["dh"]
                ref = g[ref_col].fillna(g["u9"].fillna(0.0))
                r_dh = dh.rolling(30, min_periods=20, center=True).mean()
                r_ref = ref.rolling(30, min_periods=20, center=True).mean()
                r_corr = dh.rolling(30, min_periods=20, center=True).corr(ref)
                att = (r_ref >= 5.5) & (r_dh <= 2.2) & ((r_dh - r_ref) <= -4.5) & (r_corr.fillna(0.0) < 0.30)
                bad_att.loc[g.index] = att.values
            keep.loc[bad_att.index] &= ~bad_att

    sub = df.loc[keep]
    w = np.ones(len(sub), dtype=np.float64)

    # Sensor hardware regime recency weights (2015-2017 old resistive -> 2018 transition -> 2019+ modern)
    if sub["year"].nunique() >= 3 and (sub["year"] >= 2019).any():
        yr = sub["year"].values
        yr_w = np.where(yr >= 2019, 1.0, np.where(yr == 2018, 0.55, 0.25))
        w *= yr_w

    # Equal climate-zone spatial density balancing (Public & Private LB have 1 station per climate zone!)
    if clim_power > 0.0 and sub["climate"].nunique() >= 4 and (sub["climate"] != "Other").all():
        n_st_per_clim = sub.groupby("climate")["station_id"].transform("nunique").values.astype(np.float64)
        w *= (1.0 / np.maximum(n_st_per_clim, 1.0)) ** clim_power

    if w.sum() > 0:
        w *= len(w) / w.sum()
    return keep, w.astype(np.float32)


def compute_soft_health_weights_and_mask(
    df: pd.DataFrame,
    use_regime_cleaning: bool = True,
    clim_power: float = 1.0,
    soft_health_power: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (row_indices, sample_weights) with strictly training-only per-(station, year) sensor
    health weighting (`SoftHealthV1`) + hardware era recency + equal climate-zone balancing (c=1.0).
    """
    keep, _ = compute_regime_weights_and_mask(
        df, use_regime_cleaning=use_regime_cleaning, clim_power=clim_power, extra_attenuated_qc=False
    )
    sub = df.loc[keep].copy()
    w = np.ones(len(sub), dtype=np.float64)
    if not use_regime_cleaning:
        return np.flatnonzero(keep.values), w.astype(np.float32)

    if sub["year"].nunique() >= 3 and (sub["year"] >= 2019).any():
        yr = sub["year"].values
        w *= np.where(yr >= 2019, 1.0, np.where(yr == 2018, 0.55, 0.25))

    if soft_health_power > 0.0 and len(sub) >= 2000:
        ref_col = "h_wb_std_sum" if "h_wb_std_sum" in sub.columns else "u9"
        hw_arr = np.ones(len(sub), dtype=np.float64)
        for (_, _), g in sub.groupby(["station_id", "year"], sort=False):
            if len(g) < 60:
                continue
            c = g["dh"].corr(g[ref_col])
            c = 0.0 if pd.isna(c) else float(c)
            rm = g["rr"].fillna(0.0) >= 3.0
            rz = float((g.loc[rm, "dh"] < 0.5).mean()) if rm.sum() >= 10 else 0.0
            hw = np.clip((c - 0.25) / 0.35, 0.0, 1.0) * np.clip(1.0 - max(0.0, rz - 0.15) * 2.5, 0.1, 1.0)
            hw_arr[sub.index.get_indexer(g.index)] = hw ** soft_health_power
        w *= hw_arr

    if clim_power > 0.0 and sub["climate"].nunique() >= 4 and (sub["climate"] != "Other").all():
        n_st = sub.groupby("climate")["station_id"].transform("nunique").values.astype(np.float64)
        w *= (1.0 / np.maximum(n_st, 1.0)) ** clim_power

    keep_nz = w > 1e-6
    pos_all = np.flatnonzero(keep.values)[keep_nz]
    w = w[keep_nz]
    w *= len(w) / (w.sum() + 1e-12)
    return pos_all, w.astype(np.float32)


def get_daily_feature_columns(df: pd.DataFrame, include_era: bool = False) -> List[str]:
    """Return clean numeric feature columns (strictly excluding IDs, target, dates, lat/lon)."""
    exclude = {
        "station_id", "date_j", "date_dt", "dh", "year",
        "is_overseas", "climate", "fold", "latitude", "longitude",
        "is_modern_era", "is_trans_era",
    }
    cols = [c for c in df.columns if c not in exclude and df[c].dtype.kind in "fi"]
    if include_era:
        cols = cols + ["is_modern_era", "is_trans_era"]
    return cols


def add_era_columns(df: pd.DataFrame, is_predict: bool = False) -> pd.DataFrame:
    """Add sensor-regime era indicators (always set to modern regime at predict time for 2024/2026)."""
    df = df.copy()
    if is_predict:
        df["is_modern_era"] = np.float32(1.0)
        df["is_trans_era"] = np.float32(0.0)
    else:
        yr = df["year"].values
        df["is_modern_era"] = (yr >= 2019).astype(np.float32)
        df["is_trans_era"] = (yr == 2018).astype(np.float32)
    return df


# ---------------------------------------------------------------------------
# V7 Additions: PHYTOS-31 Dielectric Freeze/Thaw, Coastal Deliquescence,
# and SoftHealthV2 Training-Only Sensor-Hygiene Weighting
# ---------------------------------------------------------------------------

V7_FREEZE_HR_CHANNELS = ["frz_i5", "frz_t", "liq_u9", "i5_neg", "dpd_frost"]
V7_FREEZE_STATIC_COLS = ["d_frz_i5_hrs", "d_liq_u9_sum", "d_i5n_neg", "d_rr_00_24"]
V7_COAST_HR_CHANNELS = ["salt_rh", "salt_rh_dry"]
V7_COAST_STATIC_COLS = ["d_log_dc20", "d_maritime_exp", "d_onshore_maritime", "d_salt_rh_sum"]


def add_v7_freeze_and_coast_features(
    dy: pd.DataFrame,
    seq_x: Optional[np.ndarray],
    seq_channels: List[str],
    folder: str,
    add_freeze: bool = True,
    add_coast: bool = True,
) -> Tuple[pd.DataFrame, Optional[np.ndarray], List[str]]:
    """Append V7 physics-grounded hourly & daily features (bit-exact with CV harness).

    - PHYTOS-31 dielectric freeze/thaw (epsilon_r: 80 liquid -> 3.2 ice around 0 C; METER Group):
      smooth sigmoid transition frz_i5, frz_t, liquid-only RH90 counter liq_u9, sub-zero depth
      i5_neg, and frost-point depression over ice dpd_frost (Buck / Alduchov-Eskridge).
      Also adds exact 00:00-24:00 rainfall `d_rr_00_24` (matching `dh`, vs WMO 06-06 daily `rr`).
    - Coastal sea-salt aerosol deliquescence (Burkhardt 2010; Gustafsson & Franzen 2000;
      NaCl DRH = 75% RH; ~100 km marine deposition e-folding scale):
      computed directly from (latitude, longitude) in `stations.csv` via `coast.py`
      (zero external files).
    """
    dy = dy.copy()
    ch_out = list(seq_channels)
    extra_hr: List[np.ndarray] = []
    has_seq = seq_x is not None and len(seq_x) == len(dy) and len(seq_channels) > 0
    # Target day t occupies the final 24h in 48h window ([t-1, t]) and [24:48] in 72h window
    day_sl = slice(24, 48) if (has_seq and seq_x.shape[1] >= 48) else slice(0, 24)
    cmap = {c: i for i, c in enumerate(seq_channels)}

    if add_freeze and has_seq and all(k in cmap for k in ("i5", "t", "u", "u9", "td")):
        i5 = seq_x[:, :, cmap["i5"]].astype(np.float32)
        tt = seq_x[:, :, cmap["t"]].astype(np.float32)
        uu = np.clip(seq_x[:, :, cmap["u"]].astype(np.float32), 1.0, 100.0)
        u9 = seq_x[:, :, cmap["u9"]].astype(np.float32)
        td = seq_x[:, :, cmap["td"]].astype(np.float32)

        frz_i5 = (1.0 / (1.0 + np.exp(np.clip(i5 / 0.8, -20.0, 20.0)))).astype(np.float32)
        frz_t = (1.0 / (1.0 + np.exp(np.clip(tt / 0.8, -20.0, 20.0)))).astype(np.float32)
        liq_u9 = (u9 * (1.0 - frz_i5)).astype(np.float32)
        i5_neg = (np.clip(-i5, 0.0, 10.0) / 10.0).astype(np.float32)

        es = 0.6108 * np.exp((17.27 * tt) / (tt + 237.3))
        ea = np.maximum(es * (uu / 100.0), 1e-4)
        gam_i = np.log(ea / 0.61121)
        tf_ice = np.where(tt < 0.0, (273.86 * gam_i) / np.maximum(22.587 - gam_i, 1.0), td)
        dpd_frost = np.clip(i5 - tf_ice, -10.0, 30.0).astype(np.float32)

        extra_hr.append(np.stack([frz_i5, frz_t, liq_u9, i5_neg, dpd_frost], axis=-1))
        ch_out.extend(V7_FREEZE_HR_CHANNELS)

        dy["d_frz_i5_hrs"] = frz_i5[:, day_sl].sum(axis=1).astype(np.float32)
        dy["d_liq_u9_sum"] = liq_u9[:, day_sl].sum(axis=1).astype(np.float32)
        dy["d_i5n_neg"] = np.clip(-dy["i5n"].fillna(0.0).values, 0.0, 15.0).astype(np.float32)
        dy["d_rr_00_24"] = (
            dy["h_rr_sum"].fillna(0.0).astype(np.float32)
            if "h_rr_sum" in dy.columns
            else dy["rr"].fillna(0.0).astype(np.float32)
        )
    elif add_freeze:
        dy["d_frz_i5_hrs"] = np.float32(0.0)
        dy["d_liq_u9_sum"] = dy["u9"].fillna(0.0).astype(np.float32) if "u9" in dy.columns else np.float32(0.0)
        dy["d_i5n_neg"] = np.clip(-dy["i5n"].fillna(0.0).values, 0.0, 15.0).astype(np.float32) if "i5n" in dy.columns else np.float32(0.0)
        dy["d_rr_00_24"] = dy["h_rr_sum"].fillna(0.0).astype(np.float32) if "h_rr_sum" in dy.columns else np.float32(0.0)

    if add_coast:
        import coast as CST

        st = _read_stations(folder)
        sids = st["station_id"].astype(str).values
        dc_map = {s: CST.dist_to_coast_km(float(la), float(lo)) for s, la, lo in zip(sids, st["latitude"], st["longitude"])}
        az_map = {s: CST.nearest_coast_bearing_deg(float(la), float(lo)) for s, la, lo in zip(sids, st["latitude"], st["longitude"])}
        dc = dy["station_id"].astype(str).map(dc_map).fillna(100.0).values.astype(np.float32)
        az = dy["station_id"].astype(str).map(az_map).fillna(0.0).values.astype(np.float32)

        m_exp = np.exp(-dc / 100.0).astype(np.float32)
        dy["d_log_dc20"] = np.log(dc + 20.0).astype(np.float32)
        dy["d_maritime_exp"] = m_exp

        sectors = [
            ("vnt", 0), ("vnet", 45), ("vet", 90), ("vset", 135),
            ("vst", 180), ("vswt", 225), ("vwt", 270), ("vnwt", 315),
        ]
        if all(c in dy.columns for c, _ in sectors):
            tot = np.zeros(len(dy), dtype=np.float32)
            onsh = np.zeros(len(dy), dtype=np.float32)
            for col, deg in sectors:
                v = dy[col].fillna(0.0).values.astype(np.float32)
                tot += v
                onsh += v * np.maximum(0.0, np.cos(np.radians(deg - az)))
            dy["d_onshore_maritime"] = ((onsh / np.maximum(tot, 1.0)) * m_exp).astype(np.float32)
        else:
            dy["d_onshore_maritime"] = (0.3 * m_exp).astype(np.float32)

        if has_seq and "u" in cmap and "rr" in cmap:
            uu = np.clip(seq_x[:, :, cmap["u"]].astype(np.float32), 1.0, 100.0)
            rr = seq_x[:, :, cmap["rr"]].astype(np.float32)
            salt_rh = (np.maximum(uu - 75.0, 0.0) / 25.0 * m_exp[:, None]).astype(np.float32)
            salt_rh_dry = np.where(rr <= 0.0, salt_rh, 0.0).astype(np.float32)
            extra_hr.append(np.stack([salt_rh, salt_rh_dry], axis=-1))
            ch_out.extend(V7_COAST_HR_CHANNELS)
            dy["d_salt_rh_sum"] = salt_rh_dry[:, day_sl].sum(axis=1).astype(np.float32)
        else:
            u_m = np.clip(dy["um"].fillna(75.0).values.astype(np.float32), 1.0, 100.0) if "um" in dy.columns else np.full(len(dy), 75.0, dtype=np.float32)
            dy["d_salt_rh_sum"] = (24.0 * np.maximum(u_m - 75.0, 0.0) / 25.0 * m_exp).astype(np.float32)

    if has_seq and extra_hr:
        seq_x = np.concatenate([seq_x] + extra_hr, axis=-1).astype(np.float32, copy=False)
    return dy, seq_x, ch_out


def compute_soft_health_v2_weights(
    df: pd.DataFrame,
    use_hygiene: bool = True,
    era_weights: Tuple[float, float, float] = (1.0, 0.75, 0.50),
    clim_power: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Strictly training-only SoftHealthV2 sensor-hygiene filtering & weighting.

    - Excludes overseas tropical stations (97*) when mainland stations dominate.
    - Removes stuck/flatlined sensor runs (`detect_stuck_sensor_mask`).
    - Drops exact dead/attenuated 30-day rolling windows (preserving healthy months of the same year)
      and 45-day rolling rainy-zero episodes using exact 00:00-24:00 rainfall (`h_rr_sum >= 2.5 mm`).
    - Applies smooth annual correlation x rainy-zero x low-gain (`dh / wb`) health weights for modern
      years (2019+), penalizing attenuated/degraded sensors without clipping genuine radiative hollows.
    - Applies hardware-era recency weights `(w_mod_2019+, w_trans_2018, w_old_2015_2017)`.
    - Default `clim_power=0.0` (verified on 6-year CV: avoids high-variance upweighting of 1-station climates).
    """
    n = len(df)
    keep = np.isfinite(df["dh"].values) if "dh" in df.columns else np.ones(n, dtype=bool)
    if "is_overseas" in df.columns and (~df["is_overseas"].values.astype(bool)).sum() >= 500:
        keep &= ~df["is_overseas"].values.astype(bool)

    if not use_hygiene or n < 500:
        pos = np.flatnonzero(keep)
        return pos, np.ones(len(pos), dtype=np.float32)

    keep &= ~detect_stuck_sensor_mask(df).values

    ref = (
        df["h_wb_std_sum"].fillna(df["u9"].fillna(0.0)).astype(np.float32)
        if "h_wb_std_sum" in df.columns
        else df["u9"].fillna(0.0).astype(np.float32)
    )
    rr00 = (
        df["h_rr_sum"].fillna(0.0).values.astype(np.float32)
        if "h_rr_sum" in df.columns
        else df["rr"].fillna(0.0).values.astype(np.float32)
    )
    dh_vals = df["dh"].fillna(-1.0).values.astype(np.float32)
    tmp = pd.DataFrame({
        "station_id": df["station_id"].astype(str).values,
        "date_dt": pd.to_datetime(df["date_j"].values),
        "year": df["year"].values.astype(np.int32),
        "dh": df["dh"].values.astype(np.float32),
        "ref": ref.values,
        "is_rain": (rr00 >= 2.5).astype(np.float32),
        "is_rz": ((rr00 >= 2.5) & (dh_vals < 0.5)).astype(np.float32),
    })

    r_dh = np.full(n, 5.0, dtype=np.float32)
    r_ref = np.full(n, 5.0, dtype=np.float32)
    r_corr = np.full(n, 0.5, dtype=np.float32)
    r_rz = np.zeros(n, dtype=np.float32)
    r_rc = np.zeros(n, dtype=np.float32)

    for _, g in tmp.sort_values("date_dt").groupby("station_id", sort=False):
        idx = g.index.values
        r_dh[idx] = g["dh"].rolling(30, min_periods=18, center=True).mean().fillna(5.0).values
        r_ref[idx] = g["ref"].rolling(30, min_periods=18, center=True).mean().fillna(5.0).values
        r_corr[idx] = g["dh"].rolling(30, min_periods=18, center=True).corr(g["ref"]).fillna(0.5).values
        rc = g["is_rain"].rolling(45, min_periods=15, center=True).sum().fillna(0.0).values
        rzs = g["is_rz"].rolling(45, min_periods=15, center=True).sum().fillna(0.0).values
        r_rc[idx] = rc
        r_rz[idx] = rzs / np.maximum(rc, 1.0)

    r_rat = r_dh / np.maximum(r_ref, 0.5)
    dead_r = (
        ((r_rc >= 5.0) & (r_rz >= 0.45))
        | ((r_ref >= 4.0) & (r_rat < 0.38) & (r_corr < 0.45))
        | ((r_ref >= 5.0) & (r_dh <= 1.5))
    )
    keep &= ~dead_r

    hw = np.ones(n, dtype=np.float64)
    for (_, y), g in tmp.groupby(["station_id", "year"], sort=False):
        pos = g.index.values
        mk = keep[pos]
        if mk.sum() < 50:
            continue
        gv = g.iloc[np.flatnonzero(mk)]
        c = gv["dh"].corr(gv["ref"])
        c = 0.0 if pd.isna(c) else float(c)
        rm = gv["is_rain"].values > 0.5
        rz = float((gv["dh"].values[rm] < 0.5).mean()) if rm.sum() >= 10 else 0.0
        rat = float(gv["dh"].sum() / max(gv["ref"].sum(), 1e-6))
        h_c = np.clip((c - 0.30) / 0.30, 0.0, 1.0)
        h_rz = np.clip(1.0 - max(0.0, rz - 0.12) * 3.0, 0.05, 1.0)
        h_g = np.clip((rat - 0.38) / 0.24, 0.05, 1.0) if int(y) >= 2019 else 1.0
        hw[pos] = h_c * h_rz * h_g

    yr = tmp["year"].values
    w_mod, w_tr, w_old = era_weights
    if len(np.unique(yr[keep])) >= 3 and (yr[keep] >= 2019).any():
        era_w = np.where(yr >= 2019, w_mod, np.where(yr == 2018, w_tr, w_old))
    else:
        era_w = np.ones(n, dtype=np.float64)

    w = np.where(keep, era_w * hw, 0.0)

    if clim_power > 0.0 and "climate" in df.columns:
        clim = df["climate"].values
        for cl in np.unique(clim[w > 0]):
            mc = (clim == cl) & (w > 0)
            sw = w[mc].sum()
            if sw > 0:
                w[mc] *= (1.0 / sw) ** clim_power

    sel = w > 1e-6
    if sel.sum() < 100:
        # Graceful fallback on tiny synthetic/sample datasets
        sel = np.isfinite(df["dh"].values) if "dh" in df.columns else np.ones(n, dtype=bool)
        w = np.where(sel, 1.0, 0.0)
    out_pos = np.flatnonzero(sel)
    out_w = w[sel]
    out_w *= len(out_w) / (out_w.sum() + 1e-12)
    return out_pos, out_w.astype(np.float32)
