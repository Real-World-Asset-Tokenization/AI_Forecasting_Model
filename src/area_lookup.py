"""
area_lookup.py
Map click -> nearest known Colombo area (one of the 154 areas in the training data).

Why: the training data has NO latitude/longitude. It only has Address / Address_ID.
So we make a small lookup table once (area -> centre point), then for any clicked
point we find the nearest area and use that area's features in the model.

Step 1 (run once, needs internet):   build_centroids(...)   -> data/area_centroids.csv
Step 2 (check by eye + fix wrong rows by hand in the csv)
Step 3 (use in the app):             nearest_area(lat, lon, centroids)
"""
import time
import numpy as np
import pandas as pd

# Rough box around Colombo District (approximate; points outside get flagged for a manual check)
COLOMBO_BOX = {"lon_min": 79.80, "lon_max": 80.25, "lat_min": 6.65, "lat_max": 7.05}


def inside_colombo(lat, lon, box=COLOMBO_BOX):
    return box["lat_min"] <= lat <= box["lat_max"] and box["lon_min"] <= lon <= box["lon_max"]


def build_centroids(data_csv, out_csv, user_agent="colombo-land-price-research (student project)"):
    """Look up a centre point for each area name with OpenStreetMap Nominatim (free).
    Policy: max 1 request per second and a real User-Agent. 154 areas takes about 3 minutes."""
    import requests  # imported here so the rest of the file works without it

    df = pd.read_csv(data_csv)
    areas = df[["Address_ID", "Address"]].drop_duplicates().sort_values("Address_ID")
    b = COLOMBO_BOX
    viewbox = f"{b['lon_min']},{b['lat_max']},{b['lon_max']},{b['lat_min']}"  # left,top,right,bottom

    rows = []
    for _, r in areas.iterrows():
        params = {"q": f"{r['Address']}, Colombo District, Sri Lanka", "format": "json", "limit": 1,
                  "countrycodes": "lk", "viewbox": viewbox, "bounded": 1}
        lat = lon = np.nan
        status = "not found"
        try:
            resp = requests.get("https://nominatim.openstreetmap.org/search", params=params,
                                headers={"User-Agent": user_agent}, timeout=20)
            hit = resp.json()
            if hit:
                lat, lon = float(hit[0]["lat"]), float(hit[0]["lon"])
                status = "ok" if inside_colombo(lat, lon) else "outside box - check"
        except Exception as e:
            status = f"error: {type(e).__name__}"
        rows.append({"Address_ID": r["Address_ID"], "Address": r["Address"],
                     "lat": lat, "lon": lon, "status": status})
        time.sleep(1.1)  # be polite to the free service

    out = pd.DataFrame(rows)
    out.to_csv(out_csv, index=False)
    print(out["status"].value_counts())
    print("Rows to fix by hand (look them up on a map and type lat/lon into the csv):")
    print(out[out["status"] != "ok"][["Address_ID", "Address", "status"]].to_string(index=False))
    return out


def haversine_km(lat1, lon1, lat2, lon2):
    """Straight-line distance in km between points (arrays allowed)."""
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dlmb = np.radians(lon2) - np.radians(lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def spacing_threshold_km(centroids, factor=2.0):
    """A data-driven 'too far' limit: factor x the median distance between neighbouring areas."""
    c = centroids.dropna(subset=["lat", "lon"]).reset_index(drop=True)
    nn = []
    for i in range(len(c)):
        d = haversine_km(c.loc[i, "lat"], c.loc[i, "lon"], c["lat"].values, c["lon"].values)
        d[i] = np.inf
        nn.append(d.min())
    return factor * float(np.median(nn))


def nearest_area(lat, lon, centroids, max_km=None):
    """Return the nearest known area for a clicked point.
    Result keys: ok (bool), Address_ID, Address, distance_km, message."""
    if not inside_colombo(lat, lon):
        return {"ok": False, "message": "This point is outside Colombo District (not supported yet)."}
    c = centroids.dropna(subset=["lat", "lon"]).reset_index(drop=True)
    d = haversine_km(lat, lon, c["lat"].values, c["lon"].values)
    i = int(np.argmin(d))
    res = {"ok": True, "Address_ID": int(c.loc[i, "Address_ID"]), "Address": c.loc[i, "Address"],
           "distance_km": round(float(d[i]), 2), "message": ""}
    if max_km is not None and d[i] > max_km:
        res["message"] = (f"Nearest known area is {d[i]:.1f} km away; the estimate is less reliable here.")
    return res
