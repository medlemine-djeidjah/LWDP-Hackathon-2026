# External Data Sources — INRAE Leaf Wetness Duration Hackathon 2026 (Groupe 10)

Our **Dual-Era Physics-Informed 3-Paradigm** model (`model.py`) uses **one** lightweight, official, public, no-API-key Météo-France atmospheric surface observation archive (**WMO 3-Hourly SYNOP**, 12 raw `.csv.gz` files, ~110 MB total), controlled by its dedicated boolean constructor parameter `use_synop_obs=True`.

The model degrades gracefully without error when `external_dir` is `None`, when `synop/` is absent, when `use_synop_obs=False`, or when some days/files of the test years are missing.

---

## Source 1: Météo-France Archive Synop OMM (3-Hourly WMO Surface Observations)

- **Controlling boolean constructor parameter**: `use_synop_obs=True` (disable for ablation via `--params '{"use_synop_obs": false}'`)
- **Official dataset page**: https://www.data.gouv.fr/datasets/archive-synop-omm/
- **Licence**: Licence Ouverte / Open Licence Etalab 2.0 (Météo-France public open data)
- **Exact version / Download date**: Météo-France operational yearly `OBS/SYNOP` archive, downloaded on **`2026-12-16`**
- **Leaf wetness measurements**: **None** — zero leaf wetness sensors or columns exist anywhere in the WMO FM-12 SYNOP schema (`etat_sol` is also strictly excluded via an explicit `pandas.read_csv(..., usecols=...)` whitelist).
- **Strictly parsed atmospheric column whitelist (`SYNOP_USECOLS`)**:
  `['lat', 'lon', 'geo_id_wmo', 'validity_time', 'n', 'nbas', 'hbas', 'vv', 'ww', 'pmer', 'tend24', 'tend', 't', 'td', 'u', 'ff', 'raf10', 'tminsol', 'ht_neige', 'rr1', 'rr3', 'rr6', 'nnuage1', 'hnuage1']`
  *(total cloud cover, low-cloud oktas and base height, lowest cloud layer, horizontal visibility / fog, WMO present-weather code for fog/mist/drizzle/rain, sea-level pressure and 3h/24h tendency, airmass temperature, dewpoint, grass minimum temperature, snow depth, humidity, 10 m wind speed & 10-min gust, and 1h/3h/6h precipitation).*

### Raw Files Layout in `external_dir`

| Relative path in `external_dir` | Exact Download URL |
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

Quick download command to populate `external_data/synop/` (~15 seconds):

```bash
mkdir -p external_data/synop
for y in $(seq 2015 2026); do
  curl -fLsS "https://meteofrance.s3.sbg.io.cloud.ovh.net/data/OBS/SYNOP/synop_${y}.csv.gz" \
       -o "external_data/synop/synop_${y}.csv.gz"
done
```

### Zero-Leakage and Partial-Coverage Guarantees

1. **Strict temporal & spatial isolation in `fit()`**: `fit(train_dir, external_dir)` inspects ONLY the calendar years present in `train_dir/daily/*.csv` (never reading `2024` or `2026`) and learns the continuous mainland WMO reference station set (`CORE40`: stations active on $\ge 75\%$ of days in the reference training year) strictly from training data.
2. **Spatial interpolation without AgroClim test stations**: WMO SYNOP airports/synoptic stations are interpolated onto target coordinates via softened inverse-distance weighting ($k=6$ nearest WMO stations, weights $w_j \propto (d_j + 15\text{ km})^{-1.8}$) with NaN-masked denominator normalization.
3. **Graceful fallback on missing dates or overseas stations**: If `external_dir` is `None`, if a year file is absent, if some days of `2024` or `2026` are missing from SYNOP, or if a station is overseas ($>180\text{ km}$ from mainland WMO stations), all missing channels and columns are safely imputed without raising errors.

---

## Note on Embedded Coastline Geometry (`coast.py`)

No external file is required for coastal distance features. `coast.py` embeds a compact, self-contained table of ~185 public-domain WGS84 coastline vertices covering metropolitan France, Corsica, and French overseas territories (Guadeloupe, Martinique, French Guiana, La Réunion) to compute point-to-segment distance `dist_to_coast_km(latitude, longitude)` and nearest-coast azimuth directly from `stations.csv` (used as a physical proxy for marine sea-salt aerosol deliquescence, Burkhardt 2010, controlled by `use_sensor_physics_and_coast`).
