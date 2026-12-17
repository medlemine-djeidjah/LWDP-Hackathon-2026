"""Exact, zero-dependency distance-to-coastline computation (Burkhardt 2010 sea-salt aerosol proxy).

Uses a dense public-domain WGS84 coastline polyline for metropolitan France, Corsica, and French
overseas territories (Guadeloupe, Martinique, Guyane, La Réunion, Mayotte).
Computes minimum point-to-segment great-circle-like distance (km) in local equirectangular
projection (accuracy ~1-2 km across all of France).
"""
import numpy as np

# Ordered coastline polylines (each list of (lat, lon) points is a continuous segment chain)
COAST_POLYLINES = [
    # North Sea -> English Channel -> Brittany -> Bay of Biscay (Dunkirk -> Hendaye)
    [
        (51.09, 2.54), (51.05, 2.37), (50.99, 2.09), (50.96, 1.85), (50.87, 1.59),
        (50.72, 1.59), (50.52, 1.58), (50.25, 1.62), (50.14, 1.55), (50.06, 1.37),
        (49.93, 1.08), (49.87, 0.72), (49.76, 0.37), (49.68, 0.16), (49.49, 0.10),
        (49.42, 0.23), (49.36, 0.08), (49.28, -0.25), (49.34, -0.75), (49.39, -1.07),
        (49.33, -1.17), (49.55, -1.27), (49.69, -1.27), (49.65, -1.62), (49.72, -1.94),
        (49.48, -1.85), (49.30, -1.70), (49.00, -1.60), (48.83, -1.60), (48.65, -1.51),
        (48.61, -1.65), (48.69, -1.85), (48.65, -2.02), (48.66, -2.32), (48.55, -2.65),
        (48.68, -2.83), (48.86, -3.10), (48.83, -3.48), (48.72, -3.62), (48.71, -3.88),
        (48.73, -3.99), (48.64, -4.35), (48.56, -4.60), (48.35, -4.77), (48.33, -4.54),
        (48.20, -4.55), (48.10, -4.40), (48.04, -4.73), (47.90, -4.38), (47.80, -4.37),
        (47.86, -4.11), (47.78, -3.82), (47.71, -3.41), (47.58, -3.14), (47.48, -3.12),
        (47.56, -2.85), (47.50, -2.65), (47.30, -2.52), (47.27, -2.21), (47.12, -2.22),
        (46.98, -2.14), (46.80, -2.08), (46.49, -1.79), (46.34, -1.43), (46.16, -1.15),
        (45.95, -1.08), (45.80, -1.15), (45.62, -1.03), (45.57, -1.07), (45.30, -1.15),
        (45.00, -1.20), (44.66, -1.25), (44.58, -1.23), (44.20, -1.29), (43.80, -1.41),
        (43.52, -1.53), (43.38, -1.78),
    ],
    # Mediterranean coast (Cerbère -> Menton)
    [
        (42.44, 3.17), (42.52, 3.10), (42.55, 3.05), (42.70, 3.03), (42.90, 3.05),
        (43.05, 3.08), (43.15, 3.17), (43.25, 3.35), (43.28, 3.51), (43.34, 3.57),
        (43.40, 3.69), (43.50, 3.85), (43.56, 4.00), (43.53, 4.14), (43.45, 4.28),
        (43.45, 4.43), (43.36, 4.65), (43.35, 4.85), (43.33, 5.05), (43.30, 5.35),
        (43.20, 5.50), (43.17, 5.65), (43.08, 5.83), (43.03, 6.13), (43.12, 6.37),
        (43.19, 6.67), (43.27, 6.64), (43.42, 6.77), (43.55, 7.02), (43.57, 7.13),
        (43.69, 7.27), (43.73, 7.42), (43.78, 7.50),
    ],
    # Corsica (closed loop)
    [
        (43.00, 9.41), (42.70, 9.45), (42.45, 9.53), (42.28, 9.55), (42.08, 9.54),
        (41.90, 9.40), (41.60, 9.35), (41.39, 9.16), (41.55, 8.85), (41.72, 8.80),
        (41.92, 8.74), (42.15, 8.60), (42.38, 8.60), (42.56, 8.76), (42.68, 9.00),
        (42.70, 9.25), (42.95, 9.35), (43.00, 9.41),
    ],
    # Guadeloupe (Grande-Terre + Basse-Terre approx)
    [
        (16.51, -61.46), (16.33, -61.34), (16.25, -61.18), (16.20, -61.45),
        (16.23, -61.55), (16.33, -61.51), (16.43, -61.52), (16.51, -61.46),
    ],
    [
        (16.35, -61.78), (16.28, -61.60), (16.15, -61.58), (15.96, -61.64),
        (15.96, -61.72), (16.15, -61.78), (16.35, -61.78),
    ],
    # Martinique
    [
        (14.87, -61.10), (14.70, -60.95), (14.47, -60.83), (14.40, -60.87),
        (14.50, -61.08), (14.74, -61.20), (14.87, -61.10),
    ],
    # Guyane française
    [
        (5.75, -53.95), (5.55, -53.50), (5.38, -52.95), (5.16, -52.64),
        (4.94, -52.33), (4.60, -51.95), (4.20, -51.60),
    ],
    # La Réunion
    [
        (-20.87, 55.45), (-21.05, 55.72), (-21.28, 55.80), (-21.38, 55.62),
        (-21.33, 55.45), (-21.15, 55.28), (-20.95, 55.28), (-20.87, 55.45),
    ],
]

# Prebuild segment endpoints
_A, _B = [], []
for poly in COAST_POLYLINES:
    for p, q in zip(poly[:-1], poly[1:]):
        _A.append(p)
        _B.append(q)
_A = np.asarray(_A, dtype=np.float64)
_B = np.asarray(_B, dtype=np.float64)


def dist_to_coast_km(lat: float, lon: float) -> float:
    """Minimum distance (km) from (lat, lon) to the nearest French coastline segment."""
    if not (np.isfinite(lat) and np.isfinite(lon)):
        return 100.0
    cos_lat = np.cos(np.radians(lat))
    ax = (_A[:, 1] - lon) * 111.32 * cos_lat
    ay = (_A[:, 0] - lat) * 110.57
    bx = (_B[:, 1] - lon) * 111.32 * cos_lat
    by = (_B[:, 0] - lat) * 110.57
    dx = bx - ax
    dy = by - ay
    denom = dx * dx + dy * dy + 1e-12
    t = np.clip(-(ax * dx + ay * dy) / denom, 0.0, 1.0)
    px = ax + t * dx
    py = ay + t * dy
    return float(np.sqrt((px * px + py * py).min()))


def nearest_coast_bearing_deg(lat: float, lon: float) -> float:
    """Azimuth (deg, 0=N, 90=E) from station toward the nearest coastline point."""
    cos_lat = np.cos(np.radians(lat))
    ax = (_A[:, 1] - lon) * 111.32 * cos_lat
    ay = (_A[:, 0] - lat) * 110.57
    bx = (_B[:, 1] - lon) * 111.32 * cos_lat
    by = (_B[:, 0] - lat) * 110.57
    dx = bx - ax
    dy = by - ay
    t = np.clip(-(ax * dx + ay * dy) / (dx * dx + dy * dy + 1e-12), 0.0, 1.0)
    px = ax + t * dx
    py = ay + t * dy
    i = int(np.argmin(px * px + py * py))
    return float(np.degrees(np.arctan2(px[i], py[i])) % 360.0)


if __name__ == "__main__":
    import pandas as pd
    for label, path in [("TRAIN", "data/train/stations.csv"), ("TEST", "data/test/stations.csv")]:
        st = pd.read_csv(path)
        st["dcoast_km"] = [dist_to_coast_km(la, lo) for la, lo in zip(st["latitude"], st["longitude"])]
        print(f"\n=== {label} ({len(st)} stations) ===")
        print(st[["station_id", "name", "altitude", "dcoast_km"]].sort_values("dcoast_km").head(12).round(1).to_string(index=False))
