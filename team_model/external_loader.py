"""Fast, strictly leakage-free loader for raw Météo-France SIM2 / SAFRAN daily files.

Reads verbatim raw files placed in `external_dir/sim2/`:
  - coordonnees_grille_safran_lambert-2-etendu.csv
  - QUOT_SIM2_YYYY.csv.gz (only opens the exact years requested!)
  - QUOT_SIM2_latest.csv.gz (used only when dates extend beyond yearly archive, e.g. Dec 2026)

Zero leakage guarantees:
  - In fit(), only training stations and training years present in `train_dir` are read.
  - Never opens 2024/2026 files during fit().
  - Gracefully handles missing external_dir, missing files, overseas stations (>50km from grid),
    or partial date coverage in test years (leaving missing days as NaN).
"""
import gzip
import os
from typing import Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

SIM2_RAW_COLS = [
    "PRENEI", "PRELIQ", "T", "FF", "Q", "DLI", "SSI", "HU",
    "EVAP", "ETP", "PE", "SWI", "SSWI_10J", "DRAINC", "RUNC",
    "RESR_NEIGE", "HTEURNEIGE", "HTEURNEIGEX", "SNOW_FRAC",
    "ECOULEMENT", "WG_RACINE", "WGI_RACINE", "TINF_H", "TSUP_H",
]


def _resolve_sim2_dir(external_dir: Optional[str]) -> Optional[str]:
    if not external_dir or not os.path.isdir(external_dir):
        return None
    sub = os.path.join(external_dir, "sim2")
    if os.path.isdir(sub):
        return sub
    # Also support passing the sim2 directory directly
    if os.path.exists(os.path.join(external_dir, "coordonnees_grille_safran_lambert-2-etendu.csv")):
        return external_dir
    return None


def _match_stations_to_safran_grid(
    stations_df: pd.DataFrame,
    grid_path: str,
    max_dist_km: float = 50.0,
) -> Dict[str, Tuple[int, int]]:
    """Map each mainland station_id -> nearest (LAMBX, LAMBY) SAFRAN 8x8km grid cell."""
    grid = pd.read_csv(grid_path, sep=";", decimal=",")
    grid.columns = [c.strip() for c in grid.columns]
    glx = grid.iloc[:, 0].astype(int).values
    gly = grid.iloc[:, 1].astype(int).values
    glat = grid.iloc[:, 2].astype(float).values
    glon = grid.iloc[:, 3].astype(float).values

    mapping: Dict[str, Tuple[int, int]] = {}
    for _, row in stations_df.iterrows():
        lat = float(row["latitude"])
        lon = float(row["longitude"])
        dlat = (glat - lat) * 111.0
        dlon = (glon - lon) * 111.0 * np.cos(np.deg2rad(lat))
        dist = np.sqrt(dlat * dlat + dlon * dlon)
        j = int(np.argmin(dist))
        if dist[j] <= max_dist_km:
            mapping[str(row["station_id"])] = (int(glx[j]), int(gly[j]))
    return mapping


def _stream_sim2_file(
    fpath: str,
    target_prefixes: Set[bytes],
    needed_cols: List[str],
) -> pd.DataFrame:
    """Fast byte-prefix streaming extractor: reads only ~0.5% matching station cells from .csv.gz."""
    rows = []
    with gzip.open(fpath, "rb") as fp:
        header = fp.readline().decode("utf-8", errors="ignore").strip().split(";")
        col_idx = [header.index(c) for c in ["LAMBX", "LAMBY", "DATE"] + [c for c in needed_cols if c in header]]
        out_names = [header[i] for i in col_idx]
        for line in fp:
            p1 = line.find(b";")
            if p1 < 0:
                continue
            p2 = line.find(b";", p1 + 1)
            if p2 < 0:
                continue
            if line[: p2 + 1] in target_prefixes:
                parts = line.decode("utf-8", errors="ignore").strip().split(";")
                if len(parts) > max(col_idx):
                    rows.append([parts[i] for i in col_idx])
    if not rows:
        return pd.DataFrame(columns=out_names)
    df = pd.DataFrame(rows, columns=out_names)
    df["LAMBX"] = df["LAMBX"].astype(np.int32)
    df["LAMBY"] = df["LAMBY"].astype(np.int32)
    for c in out_names[3:]:
        df[c] = pd.to_numeric(df[c].str.replace(",", ".", regex=False), errors="coerce").astype(np.float32)
    return df


def load_sim2_for_stations(
    external_dir: Optional[str],
    stations_df: pd.DataFrame,
    years: Iterable[int],
) -> Optional[pd.DataFrame]:
    """Load raw Météo-France SIM2 daily variables for the requested stations and years.

    Returns DataFrame keyed on ['station_id', 'date_j'] with prefixed columns `sim_*`,
    or None if external_dir/sim2 is absent.
    """
    sim2_dir = _resolve_sim2_dir(external_dir)
    if sim2_dir is None:
        return None

    grid_path = os.path.join(sim2_dir, "coordonnees_grille_safran_lambert-2-etendu.csv")
    if not os.path.exists(grid_path):
        return None

    st_to_cell = _match_stations_to_safran_grid(stations_df, grid_path)
    if not st_to_cell:
        return None

    unique_cells = set(st_to_cell.values())
    target_prefixes = {f"{x};{y};".encode("ascii") for x, y in unique_cells}

    req_years = sorted({int(y) for y in years})
    parts = []
    for yr in req_years:
        fpath = os.path.join(sim2_dir, f"QUOT_SIM2_{yr}.csv.gz")
        if os.path.exists(fpath):
            parts.append(_stream_sim2_file(fpath, target_prefixes, SIM2_RAW_COLS))

    # Only read QUOT_SIM2_latest.csv.gz if the latest year (>=2026) is requested
    if any(yr >= 2026 for yr in req_years):
        latest_path = os.path.join(sim2_dir, "QUOT_SIM2_latest.csv.gz")
        if os.path.exists(latest_path):
            df_lat = _stream_sim2_file(latest_path, target_prefixes, SIM2_RAW_COLS)
            if len(df_lat) > 0:
                # Filter strictly to requested years so we never pull unexpected dates
                yr_set = {str(y) for y in req_years}
                df_lat = df_lat[df_lat["DATE"].str[:4].isin(yr_set)]
                parts.append(df_lat)

    if not parts:
        return None

    sim_all = pd.concat(parts, ignore_index=True)
    if len(sim_all) == 0:
        return None

    # Deduplicate (LAMBX, LAMBY, DATE), keeping latest entry (QUOT_SIM2_latest overwrites partial Dec)
    sim_all = sim_all.drop_duplicates(subset=["LAMBX", "LAMBY", "DATE"], keep="last")
    # Convert YYYYMMDD -> YYYY-MM-DD
    sim_all["date_j"] = (
        sim_all["DATE"].str.slice(0, 4) + "-" + sim_all["DATE"].str.slice(4, 6) + "-" + sim_all["DATE"].str.slice(6, 8)
    )
    sim_all = sim_all.drop(columns=["DATE"])

    # Rename SIM2 value columns with clean `sim_` prefix
    val_cols = [c for c in SIM2_RAW_COLS if c in sim_all.columns]
    rename_map = {c: f"sim_{c.lower()}" for c in val_cols}
    sim_all = sim_all.rename(columns=rename_map)

    # Map cells back to station_ids (multiple stations can share a cell cleanly)
    cell_df = pd.DataFrame(
        [(sid, xy[0], xy[1]) for sid, xy in st_to_cell.items()],
        columns=["station_id", "LAMBX", "LAMBY"],
    )
    cell_df["LAMBX"] = cell_df["LAMBX"].astype(np.int32)
    cell_df["LAMBY"] = cell_df["LAMBY"].astype(np.int32)

    out = cell_df.merge(sim_all, on=["LAMBX", "LAMBY"], how="inner").drop(columns=["LAMBX", "LAMBY"])
    return out


def add_sim2_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute physical radiative-cooling, hydrology, snow, and 8x8km microclimate features from SIM2.

    Operates safely even if some SIM2 days are NaN (graceful partial-coverage handling).
    """
    if "sim_dli" not in df.columns:
        return df

    new_cols: Dict[str, np.ndarray] = {}
    tm = df["tm"].values.astype(np.float64)
    tn = df["tn"].values.astype(np.float64)
    tx = df["tx"].values.astype(np.float64)
    um = df["um"].values.astype(np.float64)
    v = df["v"].values.astype(np.float64)
    rg = df["rg"].values.astype(np.float64)
    rr = df["rr"].values.astype(np.float64)
    etpp = df["etpp"].values.astype(np.float64)

    dli = df["sim_dli"].values.astype(np.float64)       # Downward longwave infrared (J/cm2/day)
    ssi = df["sim_ssi"].values.astype(np.float64)       # Visible solar (J/cm2/day)
    swi = df["sim_swi"].values.astype(np.float64)
    evap = df["sim_evap"].values.astype(np.float64)
    etp = df["sim_etp"].values.astype(np.float64)
    prenei = df["sim_prenei"].values.astype(np.float64)
    preliq = df["sim_preliq"].values.astype(np.float64)
    sim_t = df["sim_t"].values.astype(np.float64)
    sim_tn = df["sim_tinf_h"].values.astype(np.float64)
    sim_tx = df["sim_tsup_h"].values.astype(np.float64)
    sim_hu = df["sim_hu"].values.astype(np.float64)
    sim_ff = df["sim_ff"].values.astype(np.float64)

    # 1. Stefan-Boltzmann upward surface longwave (J/cm2/day) & Net Longwave Radiative Cooling!
    # 1 W/m2 * 86400 s/day / 10000 cm2/m2 = 8.64 J/cm2/day
    sigma_day = 8.64 * 5.670374419e-8
    rlu_mean = sigma_day * np.power(np.clip(tm + 273.15, 220.0, 330.0), 4)
    rlu_min = sigma_day * np.power(np.clip(tn + 273.15, 220.0, 330.0), 4)
    new_cols["sim_net_lw_mean"] = (dli - rlu_mean).astype(np.float32)          # Negative = clear sky cooling -> DEW!
    new_cols["sim_net_lw_min"] = (dli - rlu_min).astype(np.float32)
    new_cols["sim_sky_emissivity"] = np.clip(dli / (rlu_mean + 1e-3), 0.4, 1.3).astype(np.float32)  # Direct cloudiness proxy!
    new_cols["sim_dli_ssi_ratio"] = np.clip(dli / (ssi + 50.0), 0.0, 80.0).astype(np.float32)
    # Net total radiation proxy (absorbed shortwave + net longwave)
    new_cols["sim_rn_total"] = (0.77 * rg + (dli - rlu_mean)).astype(np.float32)

    # 2. Hydrology & Soil-Canopy Moisture Coupling
    new_cols["sim_evap_frac"] = np.clip(evap / (np.maximum(etp, 0.0) + 0.1), 0.0, 3.0).astype(np.float32)
    new_cols["sim_evap_deficit"] = (etp - evap).astype(np.float32)
    new_cols["sim_pr_tot"] = (preliq + prenei).astype(np.float32)
    new_cols["sim_snow_precip_frac"] = (prenei / (preliq + prenei + 0.01)).astype(np.float32)
    new_cols["sim_has_snow"] = ((prenei > 0.1) | (df["sim_hteurneige"].fillna(0).values > 0.005)).astype(np.float32)
    new_cols["sim_swi_x_u9"] = (swi * df["u9"].fillna(0).values).astype(np.float32)
    new_cols["sim_clear_dew_idx"] = ((1.0 - np.clip(dli / (rlu_mean + 1e-3), 0.5, 1.0)) * df["u9"].fillna(0).values).astype(np.float32)

    # 3. 8x8 km SAFRAN-to-Station Microclimate Anomalies (cold-air valley pooling, wind sheltering, shading)
    new_cols["sim_t_anom"] = (tm - sim_t).astype(np.float32)
    new_cols["sim_tn_anom"] = (tn - sim_tn).astype(np.float32)
    new_cols["sim_tx_anom"] = (tx - sim_tx).astype(np.float32)
    new_cols["sim_trange_anom"] = ((tx - tn) - (sim_tx - sim_tn)).astype(np.float32)
    new_cols["sim_u_anom"] = (um - sim_hu).astype(np.float32)
    new_cols["sim_v_ratio"] = np.clip(v / (np.maximum(sim_ff, 0.0) + 0.3), 0.0, 5.0).astype(np.float32)
    new_cols["sim_v_diff"] = (v - sim_ff).astype(np.float32)
    new_cols["sim_rg_ratio"] = np.clip(rg / (np.maximum(ssi, 0.0) + 25.0), 0.0, 3.0).astype(np.float32)
    new_cols["sim_rr_diff"] = (rr - (preliq + prenei)).astype(np.float32)
    new_cols["sim_etp_diff"] = (etpp - etp).astype(np.float32)

    df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)

    # 4. Causal lag-1 & rolling SIM2 dynamics strictly per contiguous station segment
    lag_cols = {}
    for _, g in df.sort_values("date_dt").groupby("station_id", sort=False):
        idx = g.index
        gap = g["date_dt"].diff().dt.days.fillna(1) > 2
        seg = gap.cumsum()
        sgrp = g.groupby(seg, sort=False)
        for col in ["sim_dli", "sim_net_lw_mean", "sim_sky_emissivity", "sim_swi", "sim_evap", "sim_evap_frac"]:
            key = f"lag1_{col}"
            if key not in lag_cols:
                lag_cols[key] = np.full(len(df), np.nan, dtype=np.float32)
            lag_cols[key][idx] = sgrp[col].shift(1).values.astype(np.float32)
        for k in [3, 7]:
            nm = f"sim_swi_diff_{k}d"
            if nm not in lag_cols:
                lag_cols[nm] = np.full(len(df), np.nan, dtype=np.float32)
            lag_cols[nm][idx] = (g["sim_swi"] - sgrp["sim_swi"].shift(k)).values.astype(np.float32)
        for nm, src in [("roll7_sim_evap_sum", "sim_evap"), ("roll7_sim_net_lw_mean", "sim_net_lw_mean")]:
            if nm not in lag_cols:
                lag_cols[nm] = np.full(len(df), np.nan, dtype=np.float32)
            if "sum" in nm:
                lag_cols[nm][idx] = sgrp[src].transform(lambda s: s.rolling(7, min_periods=1).sum()).values.astype(np.float32)
            else:
                lag_cols[nm][idx] = sgrp[src].transform(lambda s: s.rolling(7, min_periods=1).mean()).values.astype(np.float32)

    df = pd.concat([df, pd.DataFrame(lag_cols, index=df.index)], axis=1)

    # Drop blurred 8x8 km raw copies of variables already measured directly at the station
    # (keep all orthogonal SIM2 physics: DLI/net_lw/emissivity, SWI/soil/EVAP, snow, Q, and station-vs-SIM2 anomalies!)
    redundant_raw = ["sim_t", "sim_ff", "sim_hu", "sim_ssi", "sim_tinf_h", "sim_tsup_h", "sim_preliq", "sim_etp"]
    df = df.drop(columns=[c for c in redundant_raw if c in df.columns])
    return df
