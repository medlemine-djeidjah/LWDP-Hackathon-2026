"""Download raw public external meteorological reanalysis files for INRAE LWD Hackathon 2026.

Downloads VERBATIM raw files (no preprocessing) into `external_data/` and writes
`team_model/external_data.md` with exact URLs, versions/timestamps, and relative paths
per `code_kit/README.md`:
  1. Météo-France SIM2 / SAFRAN Daily (8x8 km mainland France, 2015-2026 + latest)
     -> external_data/sim2/
  2. Open-Meteo Historical Weather API (ERA5-Land / IFS Hourly, 2015-2026)
     -> external_data/openmeteo/<station_id>.csv

ZERO LEAKAGE NOTE:
  Raw external files contain meteorological reanalysis variables ONLY (zero leaf wetness).
  Inside Model.fit(train_dir, external_dir), only training stations and training years are read.
"""
import datetime
import os
import time
import urllib.error
import urllib.request

import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
EXT_DIR = os.path.join(ROOT, "external_data")
SIM2_DIR = os.path.join(EXT_DIR, "sim2")
OM_DIR = os.path.join(EXT_DIR, "openmeteo")
STATIONS_CSV = os.path.join(ROOT, "data", "test", "stations.csv")  # contains all 53 stations (39 train + 14 test)
EXT_DOC = os.path.join(ROOT, "team_model", "external_data.md")

SIM2_BASE = "https://meteofrance.s3.sbg.io.cloud.ovh.net/data/REF_CC/SIM"
SIM2_FILES = (
    ["coordonnees_grille_safran_lambert-2-etendu.csv"]
    + [f"QUOT_SIM2_{yr}.csv.gz" for yr in range(2015, 2027)]
    + ["QUOT_SIM2_latest.csv.gz"]
)

# Concise, high-signal hourly variables missing from INRAE station logs (+ regional background for microclimate anomalies)
OM_HOURLY_VARS = ",".join([
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "wet_bulb_temperature_2m",
    "precipitation",
    "rain",
    "snowfall",
    "snow_depth",
    "weather_code",
    "surface_pressure",
    "pressure_msl",
    "cloud_cover",
    "cloud_cover_low",
    "cloud_cover_mid",
    "cloud_cover_high",
    "et0_fao_evapotranspiration",
    "vapour_pressure_deficit",
    "wind_speed_10m",
    "wind_gusts_10m",
    "soil_temperature_0_to_7cm",
    "soil_temperature_7_to_28cm",
    "soil_moisture_0_to_7cm",
    "soil_moisture_7_to_28cm",
    "shortwave_radiation",
    "direct_radiation",
    "diffuse_radiation",
    "sunshine_duration",
    "boundary_layer_height",
])
OM_START = "2015-01-01"
OM_END = "2026-12-07"


def download_file(url: str, dest: str, max_retries: int = 6, base_sleep: float = 4.0) -> int:
    if os.path.exists(dest) and os.path.getsize(dest) > 1024:
        return os.path.getsize(dest)
    tmp = dest + ".part"
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "INRAE-Hackathon-2026/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
                while True:
                    chunk = resp.read(1 << 18)
                    if not chunk:
                        break
                    out.write(chunk)
            os.replace(tmp, dest)
            return os.path.getsize(dest)
        except urllib.error.HTTPError as e:
            if os.path.exists(tmp):
                os.remove(tmp)
            if e.code == 429:
                wait = base_sleep * (2 ** attempt)
                print(f"    [429 rate-limit] waiting {wait:.0f}s before retry {attempt+1}/{max_retries}...", flush=True)
                time.sleep(wait)
            else:
                print(f"    [HTTP {e.code}] attempt {attempt+1}/{max_retries}: {e}", flush=True)
                time.sleep(base_sleep * (attempt + 1))
        except Exception as e:
            if os.path.exists(tmp):
                os.remove(tmp)
            print(f"    [ERR] attempt {attempt+1}/{max_retries}: {e}", flush=True)
            time.sleep(base_sleep * (attempt + 1))
    raise RuntimeError(f"Failed to download {url} after {max_retries} retries")


def main():
    os.makedirs(SIM2_DIR, exist_ok=True)
    os.makedirs(OM_DIR, exist_ok=True)
    dl_date = datetime.datetime.utcnow().strftime("%Y-%m-%d")

    print("=== [1/2] Downloading Météo-France SIM2 / SAFRAN Daily (2015-2026 + latest) ===", flush=True)
    sim2_records = []
    for fname in SIM2_FILES:
        url = f"{SIM2_BASE}/{fname}"
        dest = os.path.join(SIM2_DIR, fname)
        t0 = time.time()
        sz = download_file(url, dest)
        print(f"  SIM2 {fname:45s} | {sz/1e6:6.2f} MB | {time.time()-t0:4.1f}s", flush=True)
        sim2_records.append((fname, url, f"sim2/{fname}"))

    print("\n=== [2/2] Downloading Open-Meteo Historical API (ERA5-Land Hourly, 2015-2026) ===", flush=True)
    st = pd.read_csv(STATIONS_CSV, dtype={"station_id": str}).sort_values("station_id")
    om_records = []
    # Download mainland stations first (49), then overseas (4)
    st["is_os"] = st["station_id"].str.startswith("97")
    st = st.sort_values(["is_os", "station_id"]).reset_index(drop=True)

    for idx, row in st.iterrows():
        sid = row["station_id"]
        lat = row["latitude"]
        lon = row["longitude"]
        url = (
            f"https://archive-api.open-meteo.com/v1/archive"
            f"?latitude={lat:.5f}&longitude={lon:.5f}"
            f"&start_date={OM_START}&end_date={OM_END}"
            f"&hourly={OM_HOURLY_VARS}&timezone=UTC&format=csv"
        )
        dest = os.path.join(OM_DIR, f"{sid}.csv")
        already = os.path.exists(dest) and os.path.getsize(dest) > 1024
        t0 = time.time()
        try:
            sz = download_file(url, dest, max_retries=6, base_sleep=10.0)
            print(f"  [{idx+1:2d}/{len(st)}] OM {sid} ({row['name'][:22]:22s}) | {sz/1e6:5.2f} MB | {time.time()-t0:4.1f}s", flush=True)
            om_records.append((sid, url, f"openmeteo/{sid}.csv"))
            if not already:
                time.sleep(1.2)  # polite pacing for Open-Meteo free tier
        except Exception as e:
            print(f"  [{idx+1:2d}/{len(st)}] OM {sid} FAILED: {e}", flush=True)

    # Write official team_model/external_data.md
    lines = [
        "# External Data Sources — INRAE Leaf Wetness Duration Hackathon 2026",
        "",
        "All external sources below are public meteorological reanalyses containing **zero leaf wetness measurements**.",
        "Files are placed verbatim (as downloaded) under `external_dir` using the relative paths declared below.",
        "Each source is gated by an independent boolean constructor parameter in `team_model/model.py`.",
        "",
        "---",
        "",
        "## Source 1: Météo-France SIM2 / SAFRAN Daily Reanalysis (`use_sim2_data=True`)",
        "",
        "- **Dataset page**: https://www.data.gouv.fr/datasets/donnees-changement-climatique-sim-quotidienne",
        f"- **Version / Download date**: Météo-France REF_CC SIM2 archive (downloaded {dl_date})",
        "- **Key variables used**: Downward longwave infrared radiation (`DLI`), Soil Wetness Index (`SWI`, `SSWI_10J`), root-zone soil moisture (`WG_RACINE`, `WGI_RACINE`), real vs. potential evapotranspiration (`EVAP`, `ETP`), liquid vs. solid precipitation (`PRELIQ`, `PRENEI`), snow cover (`HTEURNEIGE`, `SNOW_FRAC`), specific humidity (`Q`), and 8x8 km background (`T`, `TINF_H`, `TSUP_H`, `FF`, `HU`).",
        "",
        "| Relative path in `external_dir` | Exact URL |",
        "|---|---|",
    ]
    for _, url, rel in sim2_records:
        lines.append(f"| `{rel}` | {url} |")

    lines += [
        "",
        "---",
        "",
        "## Source 2: Open-Meteo Historical Weather API — ERA5-Land / IFS Hourly (`use_openmeteo_data=True`)",
        "",
        "- **Documentation**: https://open-meteo.com/en/docs/historical-weather-api",
        f"- **Version / Download date**: Open-Meteo Archive API v1 (`era5_seamless`, UTC, downloaded {dl_date})",
        "- **Key variables used**: Hourly 3-layer cloud cover (`cloud_cover`, `cloud_cover_low`, `cloud_cover_mid`, `cloud_cover_high`), planetary boundary layer height (`boundary_layer_height`), topsoil temperature & moisture (`soil_temperature_0_to_7cm`, `soil_moisture_0_to_7cm`, `7_to_28cm`), direct/diffuse radiation, sunshine duration, barometric pressure (`surface_pressure`, `pressure_msl`), snow depth, WMO weather code, and regional background (`temperature_2m`, `relative_humidity_2m`, `dew_point_2m`, `wind_speed_10m`) for station microclimate anomaly computation.",
        "",
        "| Relative path in `external_dir` | Exact URL |",
        "|---|---|",
    ]
    for _, url, rel in om_records:
        lines.append(f"| `{rel}` | {url} |")

    with open(EXT_DOC, "w") as fp:
        fp.write("\n".join(lines) + "\n")
    print(f"\nWrote {EXT_DOC} ({len(sim2_records)} SIM2 files, {len(om_records)} Open-Meteo files).")


if __name__ == "__main__":
    main()
