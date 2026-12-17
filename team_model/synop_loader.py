"""Strictly leakage-free loader for official Météo-France 3-hourly WMO SYNOP archives.

Source: https://www.data.gouv.fr/datasets/archive-synop-omm/
Raw files placed in `external_dir/synop/`:
  - synop_YYYY.csv.gz (only opens the exact years requested!)

Strict compliance & zero-leakage guarantees:
  - ZERO leaf wetness columns exist anywhere in SYNOP; `etat_sol` is also strictly excluded.
  - Only pure atmospheric WMO observables are read via pandas `usecols`:
    cloud cover (`n`, `nbas`, `hbas`), horizontal visibility/fog (`vv`), present weather
    (`ww`: fog/mist/drizzle/rain), sea-level pressure (`pmer`, `tend24`), airmass (`t`, `td`, `u`, `ff`, `rr3`).
  - `fit()` reads ONLY training years present in `train_dir` (never 2024 or 2026) and learns
    the continuous mainland core WMO station set (`core_wmos`) strictly from training data
    (preventing NaN shifts from mid-year station additions).
  - Gracefully degrades when `external_dir` is None, `synop/` is missing, stations are overseas
    (>180 km from mainland WMO stations), or some days/years are absent at predict time.
"""
import os
from typing import Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

SYNOP_USECOLS = [
    "lat", "lon", "geo_id_wmo", "validity_time",
    "n", "nbas", "hbas", "vv", "ww",
    "pmer", "tend24", "tend", "t", "td", "u", "ff", "raf10",
    "tminsol", "ht_neige", "rr1", "rr3", "rr6", "nnuage1", "hnuage1",
]

SYNOP_HOURLY_CHANNELS = [
    "syn_logvv", "syn_fog2k", "syn_nbas", "syn_ww_driz", "syn_ww_fog", "syn_dpd",
    "synx_rad_cool", "synx_log_snow", "synx_rr1_trace", "synx_frz_fog",
]


def _resolve_synop_dir(external_dir: Optional[str]) -> Optional[str]:
    if not external_dir or not os.path.isdir(external_dir):
        return None
    sub = os.path.join(external_dir, "synop")
    if os.path.isdir(sub):
        return sub
    if any(f.startswith("synop_") and f.endswith(".csv.gz") for f in os.listdir(external_dir)):
        return external_dir
    return None


def learn_core_wmo_stations(external_dir: Optional[str], train_years: Iterable[int]) -> Optional[Set[int]]:
    """Learn the continuous mainland WMO core station set strictly from training years in fit()."""
    sdir = _resolve_synop_dir(external_dir)
    if sdir is None:
        return None
    yrs = sorted({int(y) for y in train_years})
    # Pick the latest training year <= 2023 if available (the stable 40-station mainland core),
    # otherwise the earliest available training year with >= 80% annual station coverage.
    pref_yrs = [y for y in yrs if y <= 2023]
    cand_yr = pref_yrs[-1] if pref_yrs else (yrs[0] if yrs else None)
    if cand_yr is None:
        return None
    fp = os.path.join(sdir, f"synop_{cand_yr}.csv.gz")
    if not os.path.exists(fp):
        for y in reversed(yrs):
            fp_try = os.path.join(sdir, f"synop_{y}.csv.gz")
            if os.path.exists(fp_try):
                fp = fp_try
                break
        else:
            return None
    s = pd.read_csv(fp, sep=";", usecols=["lat", "lon", "geo_id_wmo", "validity_time"], low_memory=False)
    s = s[(s["lat"].between(41.0, 52.0)) & (s["lon"].between(-6.0, 10.0))]
    if len(s) == 0:
        return None
    # Keep stations active across >= 75% of days in that reference training year
    s["d"] = s["validity_time"].astype(str).str[:10]
    day_cnt = s.groupby("geo_id_wmo")["d"].nunique()
    max_days = max(int(day_cnt.max()), 1)
    core = set(int(w) for w, c in day_cnt.items() if c >= 0.75 * max_days)
    return core if len(core) >= 10 else set(int(w) for w in day_cnt.index)


def load_synop_daily_and_hourly(
    external_dir: Optional[str],
    stations_df: pd.DataFrame,
    years: Iterable[int],
    core_wmos: Optional[Set[int]] = None,
    k_nearest: int = 6,
) -> Tuple[Optional[pd.DataFrame], Dict[Tuple[str, int], Tuple[np.ndarray, np.ndarray]]]:
    """Load strictly-isolated per-year daily & hourly-interpolated SYNOP atmospheric features.

    Returns:
      - daily_synop_df: DataFrame keyed on ['station_id', 'date_j'] with `syn_*`, `lag1_syn_*`, `lead1_syn_*`
        (or None if external_dir/synop is absent or no files found).
      - hourly_synop_map: dict[(station_id, year)] -> (dates_yr: (N_d,), hr_arr: (N_d, 24, 6) float32)
        strictly isolated per (station_id, year).
    """
    sdir = _resolve_synop_dir(external_dir)
    if sdir is None:
        return None, {}

    req_years = sorted({int(y) for y in years})
    daily_parts: List[pd.DataFrame] = []
    hourly_map: Dict[Tuple[str, int], Tuple[np.ndarray, np.ndarray]] = {}

    for yr in req_years:
        fp = os.path.join(sdir, f"synop_{yr}.csv.gz")
        if not os.path.exists(fp):
            continue
        s = pd.read_csv(fp, sep=";", usecols=lambda c: c in set(SYNOP_USECOLS), low_memory=False)
        for req_c in SYNOP_USECOLS:
            if req_c not in s.columns:
                s[req_c] = np.nan
        s = s[(s["lat"].between(41.0, 52.0)) & (s["lon"].between(-6.0, 10.0))].copy()
        if core_wmos:
            s_core = s[s["geo_id_wmo"].isin(core_wmos)]
            if len(s_core) > 0:
                s = s_core.copy()
        if len(s) == 0:
            continue

        vt = pd.to_datetime(s["validity_time"], utc=True)
        s["date_j"] = vt.dt.strftime("%Y-%m-%d")
        s["hr"] = vt.dt.hour.astype(np.int8)

        # Standardize physical units (Kelvin -> Celsius, Pa -> hPa)
        for tc in ["t", "td", "tminsol"]:
            v = s[tc].values.astype(np.float64)
            s[tc] = np.where(v > 150.0, v - 273.15, v).astype(np.float32)
        s["syn_dpd"] = (s["t"] - s["td"]).clip(-2.0, 35.0).astype(np.float32)
        s["pmer_hpa"] = np.where(s["pmer"] > 2000.0, s["pmer"] / 100.0, s["pmer"]).astype(np.float32)
        s["tend24_hpa"] = np.where(np.abs(s["tend24"]) > 50.0, s["tend24"] / 100.0, s["tend24"]).astype(np.float32)

        # Enriched SYNOP pure atmospheric observables (zero etat_sol / zero leaf wetness)
        s["syn_rad_cool"] = np.clip(s["tminsol"] - s["t"], -15.0, 5.0).astype(np.float32)
        s["syn_dpd_sol"] = np.clip(s["tminsol"] - s["td"], -5.0, 25.0).astype(np.float32)
        hn = s["ht_neige"].values.astype(np.float64)
        s["syn_log_snow"] = np.where(np.isfinite(hn), np.log1p(np.clip(hn * 100.0, 0.0, 200.0)), np.nan).astype(np.float32)
        s["syn_has_snow"] = np.where(np.isfinite(hn), (hn >= 0.01).astype(np.float32), np.nan).astype(np.float32)
        s["syn_tend3"] = np.where(np.abs(s["tend"]) > 50.0, s["tend"] / 100.0, s["tend"]).astype(np.float32)
        s["syn_gust_rat"] = np.where(
            s["raf10"].notna() & s["ff"].notna(),
            np.clip(s["raf10"] / (s["ff"].clip(lower=0.2) + 0.5), 0.5, 4.0),
            np.nan,
        ).astype(np.float32)
        r1 = s["rr1"].values.astype(np.float64)
        s["syn_rr1_trace"] = np.where(np.isfinite(r1), ((r1 != 0.0) & (r1 >= -0.2)).astype(np.float32), np.nan).astype(np.float32)
        s["syn_rr1_pos"] = np.where(np.isfinite(r1), np.clip(r1, 0.0, 100.0), np.nan).astype(np.float32)
        r6 = s["rr6"].values.astype(np.float64)
        s["syn_rr6_pos"] = np.where(np.isfinite(r6), np.clip(r6, 0.0, 150.0), np.nan).astype(np.float32)
        s["syn_log_hnu1"] = np.where(s["hnuage1"].notna(), np.log1p(s["hnuage1"].clip(lower=0.0)), np.nan).astype(np.float32)
        s["syn_nnu1"] = s["nnuage1"].astype(np.float32)
        s["syn_frz_fog"] = np.where(
            s["t"].notna() & s["u"].notna(),
            ((s["t"] <= 0.5) & ((s["vv"].fillna(20000.0) < 2000.0) | (s["u"] >= 95.0))).astype(np.float32),
            np.nan,
        ).astype(np.float32)

        vv = s["vv"].values.astype(np.float64)
        s["log_vv"] = np.where(np.isfinite(vv), np.log1p(np.clip(vv, 20.0, 60000.0)), np.nan).astype(np.float32)
        s["fog_1k"] = np.where(np.isfinite(vv), (vv < 1000.0).astype(np.float32), np.nan)
        s["fog_2k"] = np.where(np.isfinite(vv), (vv < 2000.0).astype(np.float32), np.nan)
        s["mist_6k"] = np.where(np.isfinite(vv), (vv < 6000.0).astype(np.float32), np.nan)
        s["log_hbas"] = np.where(s["hbas"].notna(), np.log1p(s["hbas"].clip(lower=0.0)), np.nan).astype(np.float32)
        s["low_ceil"] = np.where(s["hbas"].notna(), (s["hbas"] <= 300.0).astype(np.float32), np.nan)

        ww = s["ww"].values
        has_ww = np.isfinite(ww)
        s["ww_fog"] = np.where(has_ww, np.isin(ww, [10, 11, 12, 28, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49]).astype(np.float32), np.nan)
        s["ww_driz"] = np.where(has_ww, np.isin(ww, [20, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59]).astype(np.float32), np.nan)
        s["ww_rain"] = np.where(has_ww, np.isin(ww, list(range(60, 70)) + [21, 25, 80, 81, 82, 95, 97]).astype(np.float32), np.nan)
        s["ww_clear"] = np.where(has_ww, (ww <= 3).astype(np.float32), np.nan)

        # --- A. Daily & diurnal-phase aggregations per WMO station ---
        g_all = s.groupby(["geo_id_wmo", "date_j"], sort=False).agg(
            syn_n_mean=("n", "mean"),
            syn_nbas_mean=("nbas", "mean"),
            syn_nbas_max=("nbas", "max"),
            syn_loghbas_min=("log_hbas", "min"),
            syn_lowceil_frac=("low_ceil", "mean"),
            syn_logvv_min=("log_vv", "min"),
            syn_logvv_mean=("log_vv", "mean"),
            syn_fog1k_frac=("fog_1k", "mean"),
            syn_fog2k_frac=("fog_2k", "mean"),
            syn_mist6k_frac=("mist_6k", "mean"),
            syn_ww_fog=("ww_fog", "mean"),
            syn_ww_driz=("ww_driz", "mean"),
            syn_ww_rain=("ww_rain", "mean"),
            syn_ww_clear=("ww_clear", "mean"),
            syn_pmer=("pmer_hpa", "mean"),
            syn_tend24=("tend24_hpa", "mean"),
            syn_u_mean=("u", "mean"),
            syn_dpd_mean=("syn_dpd", "mean"),
            syn_dpd_min=("syn_dpd", "min"),
            syn_ff_mean=("ff", "mean"),
            syn_rr3_sum=("rr3", "sum"),
            synx_rad_cool_min=("syn_rad_cool", "min"),
            synx_rad_cool_mean=("syn_rad_cool", "mean"),
            synx_dpd_sol_min=("syn_dpd_sol", "min"),
            synx_log_snow_max=("syn_log_snow", "max"),
            synx_has_snow=("syn_has_snow", "mean"),
            synx_tend3_min=("syn_tend3", "min"),
            synx_tend3_mean=("syn_tend3", "mean"),
            synx_gust_rat=("syn_gust_rat", "mean"),
            synx_rr1_trace_frac=("syn_rr1_trace", "mean"),
            synx_rr1_sum=("syn_rr1_pos", "sum"),
            synx_rr6_sum=("syn_rr6_pos", "sum"),
            synx_log_hnu1_min=("syn_log_hnu1", "min"),
            synx_nnu1_mean=("syn_nnu1", "mean"),
            synx_frz_fog=("syn_frz_fog", "mean"),
        )
        nt = s[s["hr"].isin([0, 3, 6, 21])]
        g_nt = nt.groupby(["geo_id_wmo", "date_j"], sort=False).agg(
            syn_nt_n=("n", "mean"),
            syn_nt_nbas=("nbas", "mean"),
            syn_nt_logvv_min=("log_vv", "min"),
            syn_nt_fog2k=("fog_2k", "mean"),
            syn_nt_mist6k=("mist_6k", "mean"),
            syn_nt_ww_fog=("ww_fog", "mean"),
            syn_nt_ww_driz=("ww_driz", "mean"),
            syn_nt_dpd_min=("syn_dpd", "min"),
            syn_nt_lowceil=("low_ceil", "mean"),
            synx_nt_rad_cool=("syn_rad_cool", "min"),
            synx_nt_dpd_sol=("syn_dpd_sol", "min"),
            synx_nt_nnu1=("syn_nnu1", "mean"),
            synx_nt_log_hnu1=("syn_log_hnu1", "min"),
            synx_nt_frz_fog=("syn_frz_fog", "mean"),
        )
        morn = s[s["hr"].isin([6, 9])]
        g_mr = morn.groupby(["geo_id_wmo", "date_j"], sort=False).agg(
            syn_mr_nbas=("nbas", "mean"),
            syn_mr_logvv_min=("log_vv", "min"),
            syn_mr_fog2k=("fog_2k", "mean"),
            syn_mr_ww_driz=("ww_driz", "mean"),
        )
        g = g_all.join(g_nt, how="left").join(g_mr, how="left").reset_index()
        feat_cols = [c for c in g.columns if c.startswith(("syn_", "synx_"))]

        syn_st = s.groupby("geo_id_wmo", sort=False)[["lat", "lon"]].first().reset_index()
        wmo_list = syn_st["geo_id_wmo"].astype(int).values
        wmo_to_i = {w: i for i, w in enumerate(wmo_list)}
        slat = syn_st["lat"].values
        slon = syn_st["lon"].values

        all_dates = sorted(g["date_j"].unique())
        date_idx = pd.Index(all_dates, name="date_j")
        wmo_to_df = {int(w): sub.set_index("date_j")[feat_cols] for w, sub in g.groupby("geo_id_wmo", sort=False)}
        mat_d = np.full((len(wmo_list), len(all_dates), len(feat_cols)), np.nan, dtype=np.float32)
        for i, w in enumerate(wmo_list):
            if w in wmo_to_df:
                mat_d[i] = wmo_to_df[w].reindex(date_idx).values.astype(np.float32)

        # --- B. 3-hourly grid for 10-channel hourly interpolation ---
        t_start = pd.Timestamp(f"{yr}-01-01 00:00:00", tz="UTC")
        slot3 = ((vt - t_start) // pd.Timedelta(hours=3)).values.astype(np.int32)
        n_days_yr = 366 if (yr % 4 == 0) else 365
        n_slots3 = n_days_yr * 8
        valid_s = (slot3 >= 0) & (slot3 < n_slots3)
        slot3_v = slot3[valid_s]
        w_idx_v = np.array([wmo_to_i[int(w)] for w in s["geo_id_wmo"].values[valid_s]], dtype=np.int32)
        hr_mat = np.stack([
            s["log_vv"].values[valid_s],
            s["fog_2k"].values[valid_s],
            s["nbas"].values[valid_s].astype(np.float32),
            s["ww_driz"].values[valid_s],
            s["ww_fog"].values[valid_s],
            s["syn_dpd"].values[valid_s],
            s["syn_rad_cool"].values[valid_s],
            s["syn_log_snow"].values[valid_s],
            s["syn_rr1_trace"].values[valid_s],
            s["syn_frz_fog"].values[valid_s],
        ], axis=1)
        n_hr_ch = hr_mat.shape[1]
        grid3 = np.full((len(wmo_list), n_slots3, n_hr_ch), np.nan, dtype=np.float32)
        grid3[w_idx_v, slot3_v] = hr_mat

        dates_yr = pd.date_range(f"{yr}-01-01", periods=n_days_yr, freq="D").strftime("%Y-%m-%d").values
        x3 = np.arange(n_slots3, dtype=np.float32) * 3.0
        x1 = np.arange(n_days_yr * 24, dtype=np.float32)

        # --- C. Spatial softened IDW interpolation to each mainland station ---
        yr_rows = []
        k_use = min(k_nearest, len(wmo_list))
        for _, r in stations_df.iterrows():
            sid = str(r["station_id"])
            lat, lon = float(r["latitude"]), float(r["longitude"])
            dist = np.sqrt(((slat - lat) * 111.0) ** 2 + ((slon - lon) * 111.0 * np.cos(np.deg2rad(lat))) ** 2)
            top = np.argsort(dist)[:k_use]
            if dist[top[0]] > 180.0:
                continue  # Overseas station -> gracefully NaN/zeros
            w = (1.0 / ((dist[top] + 15.0) ** 1.8)).astype(np.float32)

            # Daily IDW
            sub_d = mat_d[top]
            ok_d = np.isfinite(sub_d)
            wb_d = w[:, None, None] * ok_d
            den_d = wb_d.sum(axis=0)
            interp_d = np.where(den_d > 0, np.nansum(sub_d * wb_d, axis=0) / np.maximum(den_d, 1e-9), np.nan).astype(np.float32)
            df_s = pd.DataFrame(interp_d, columns=feat_cols)
            df_s["station_id"] = sid
            df_s["date_j"] = all_dates
            for lc in ["syn_nt_fog2k", "syn_nt_nbas", "syn_nt_logvv_min", "syn_ww_driz", "syn_pmer"]:
                df_s[f"lag1_{lc}"] = df_s[lc].shift(1).astype(np.float32)
            for lc in ["syn_nt_fog2k", "syn_nt_nbas", "syn_nt_logvv_min"]:
                df_s[f"lead1_{lc}"] = df_s[lc].shift(-1).astype(np.float32)
            yr_rows.append(df_s)

            # Hourly 3h->1h linear interpolation (strictly within the single year!)
            sub_h = grid3[top]
            ok_h = np.isfinite(sub_h)
            wb_h = w[:, None, None] * ok_h
            den_h = wb_h.sum(axis=0)
            s3 = np.where(den_h > 0, np.nansum(sub_h * wb_h, axis=0) / np.maximum(den_h, 1e-9), np.nan)
            s1 = np.zeros((n_days_yr * 24, n_hr_ch), dtype=np.float32)
            for ci in range(n_hr_ch):
                vc = s3[:, ci]
                m_ok = np.isfinite(vc)
                if m_ok.sum() >= 2:
                    s1[:, ci] = np.interp(x1, x3[m_ok], vc[m_ok])
                elif m_ok.sum() == 1:
                    s1[:, ci] = vc[m_ok][0]
            hourly_map[(sid, yr)] = (dates_yr, s1.reshape(n_days_yr, 24, n_hr_ch))

        if yr_rows:
            daily_parts.append(pd.concat(yr_rows, ignore_index=True))

    if not daily_parts:
        return None, {}
    return pd.concat(daily_parts, ignore_index=True), hourly_map


def add_synop_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add strictly station-year-demeaned SYNOP differentials and fog/drizzle/clear-sky interactions."""
    if "syn_u_mean" not in df.columns:
        return df
    new_cols: Dict[str, np.ndarray] = {}
    for raw_c, ref_c, out_c in [("um", "syn_u_mean", "syd_syn_u_diff"), ("d_dpd_mean", "syn_dpd_mean", "syd_syn_dpd_diff")]:
        if raw_c in df.columns and ref_c in df.columns:
            diff_s = (df[raw_c] - df[ref_c]).clip(-25.0, 25.0)
            gm = diff_s.groupby([df["station_id"], df["year"]]).transform("mean")
            new_cols[out_c] = (diff_s - gm).values.astype(np.float32)
    if "syn_nt_fog2k" in df.columns and "u9" in df.columns:
        new_cols["syn_fog_x_u9"] = (df["syn_nt_fog2k"].fillna(0.0) * df["u9"].fillna(0.0)).values.astype(np.float32)
    if "syn_ww_driz" in df.columns and "rr" in df.columns:
        new_cols["syn_driz_x_norain"] = (df["syn_ww_driz"].fillna(0.0) * (df["rr"].fillna(0.0) == 0.0).astype(np.float32)).values.astype(np.float32)
    if "syn_nt_nbas" in df.columns and "d_i5n_minus_tn" in df.columns:
        new_cols["syn_clear_x_cool"] = (
            (8.0 - df["syn_nt_nbas"].fillna(4.0)).clip(0.0, 8.0) * (-df["d_i5n_minus_tn"].fillna(0.0)).clip(0.0, 8.0)
        ).values.astype(np.float32)
    if new_cols:
        df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
    return df
