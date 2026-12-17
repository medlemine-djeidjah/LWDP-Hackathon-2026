# External Data Sources — INRAE Leaf Wetness Duration Hackathon 2026

Our lean **V7 Dual-Era Physics-Informed** `team_model/model.py` uses **one** lightweight, official, public, no-API-key Météo-France atmospheric observation archive (**WMO 3-Hourly SYNOP**, 12 files, ~110 MB total), controlled by its dedicated boolean constructor parameter `use_synop_obs=True`. It degrades gracefully when `external_dir` is `None`, when `synop/` is absent, or when some dates/years are missing at predict time.

---

## Source 1 (Active in `team_model/model.py`): Météo-France Archive Synop OMM (3-Hourly WMO Surface Observations)

- **Boolean constructor flag**: `use_synop_obs=True` (`--params '{"use_synop_obs": false}'`)
- **Dataset page**: https://www.data.gouv.fr/datasets/archive-synop-omm/
- **Version / Download date**: Météo-France `OBS/SYNOP` operational yearly archive (downloaded `2026-12-16`)
- **Leaf wetness columns**: **None** (zero leaf wetness measurements exist anywhere in the WMO FM-12 SYNOP schema; `etat_sol` is also strictly excluded via pandas `usecols`).
- **Strictly parsed atmospheric whitelist (`usecols`)**: `['lat', 'lon', 'geo_id_wmo', 'validity_time', 'n', 'nbas', 'hbas', 'vv', 'ww', 'pmer', 'tend24', 't', 'td', 'u', 'ff', 'rr3']` (cloud cover, low cloud cover & base height, horizontal visibility/fog, WMO present weather/drizzle, sea-level pressure, airmass temperature/dewpoint/wind).
- **Zero-leakage & partial-coverage safety**:
  - Inside `fit()`, ONLY training years present in `train_dir` are read (never `2024` or `2026`), and the continuous mainland core WMO station set (`CORE40`, stations active across `>=75%` of days in the reference training year) is learned strictly inside `fit()`.
  - Inside `predict()`, ONLY the requested test years are read and interpolated via softened inverse-distance weighting (`k=6`, `1/(d+15)^1.8`) with NaN-masked weights; missing days, missing files, or overseas stations (`>180 km` from mainland WMO stations) degrade seamlessly without failing.

| Relative path in `external_dir` | Exact URL |
|---|---|
| `synop/synop_2015.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/OBS/SYNOP/synop_2015.csv.gz |
| `synop/synop_2016.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/OBS/SYNOP/synop_2016.csv.gz |
| `synop/synop_2017.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/OBS/SYNOP/synop_2017.csv.gz |
| `synop/synop_2018.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/OBS/SYNOP/synop_2018.csv.gz |
| `synop/synop_2019.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/OBS/SYNOP/synop_2019.csv.gz |
| `synop/synop_2020.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/OBS/SYNOP/synop_2020.csv.gz |
| `synop/synop_2021.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/OBS/SYNOP/synop_2021.csv.gz |
| `synop/synop_2022.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/OBS/SYNOP/synop_2022.csv.gz |
| `synop/synop_2023.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/OBS/SYNOP/synop_2023.csv.gz |
| `synop/synop_2024.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/OBS/SYNOP/synop_2024.csv.gz |
| `synop/synop_2025.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/OBS/SYNOP/synop_2025.csv.gz |
| `synop/synop_2026.csv.gz` | https://meteofrance.s3.sbg.io.cloud.ovh.net/data/OBS/SYNOP/synop_2026.csv.gz |

---

## Note on Embedded Geographic Geometry (`coast.py`)

No additional external file is required. `team_model/coast.py` embeds a compact, static list of ~185 public-domain WGS84 coastline vertices covering metropolitan France, Corsica, and French overseas territories (Guadeloupe, Martinique, French Guiana, La Réunion) to compute the minimum point-to-segment distance `dist_to_coast_km(latitude, longitude)` and nearest-coast azimuth directly from the station coordinates provided in `stations.csv` (used as a physical proxy for marine sea-salt aerosol deposition, Burkhardt 2010, controlled by `use_sensor_physics_and_coast`).
