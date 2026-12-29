"""Select the real NYC 2018 yellow-taxi trips used as the Manhattan demand (read-only on the downloads).

Area: TLC taxi zones of Manhattan whose centroid lies south of 60th Street ("lower and midtown Manhattan" =
the Manhattan central business district, "60 Street to the Battery, river to river"), without the
islands that have no street connection to Manhattan (zones 103, 104, 105: Governor's/Ellis/Liberty;
202: Roosevelt Island). Trips must start AND end in the area.
Date: the paper and the code give no date. Among the Tuesdays, Wednesdays and Thursdays of April 2018,
the day whose 17:00-21:00 trip count is closest to the median of those days is used.
Window: 17:00-21:00, from the released config.py (start-time, end-time) = the paper's 4 hours.
Cleaning (App. B removes implausible GPS points; here the trip-record analogue): keep trips with
1 min < duration <= 120 min, 0 < distance <= 50 km, 1 <= speed <= 80 km/h, fare > 0.
Outputs: data/manhattan/real/selected_zones.csv, real_trips_window.csv, real_stats.json
"""
import json
import os

import geopandas as gpd
import numpy as np
import pandas as pd

RAW = "data/raw/nyc"
OUT = "data/manhattan/real"
os.makedirs(OUT, exist_ok=True)

zones = gpd.read_file(os.path.join(RAW, "taxi_zones/taxi_zones/taxi_zones.shp"))
lookup = pd.read_csv(os.path.join(RAW, "taxi_zone_lookup.csv"))
zones = zones.merge(lookup[["LocationID", "Borough", "Zone"]], on="LocationID", how="left", suffixes=("", "_lk"))
man = zones[zones["Borough"] == "Manhattan"].copy()
cent = man.to_crs("EPSG:4326").geometry.centroid
man["clat"], man["clon"] = cent.y.values, cent.x.values
# 60th Street as a straight line from the Hudson River end to the East River end (lat, lon)
A = (40.7740, -73.9915)   # W 60th St at West End Ave / Riverside
B = (40.7595, -73.9585)   # E 60th St at York Ave
side = (B[1] - A[1]) * (man["clat"] - A[0]) - (B[0] - A[0]) * (man["clon"] - A[1])
south = side < 0           # negative = south-west of the line A->B
islands = man["LocationID"].isin([103, 104, 105, 202])
sel = man[south & ~islands].copy()
utm = sel.to_crs("EPSG:32618")
sel["area_km2"] = utm.geometry.area.values / 1e6
sel[["LocationID", "Zone", "clat", "clon", "area_km2"]].sort_values("LocationID").to_csv(
    os.path.join(OUT, "selected_zones.csv"), index=False)
ids = set(sel["LocationID"])

cols = ["tpep_pickup_datetime", "tpep_dropoff_datetime", "passenger_count", "trip_distance",
        "PULocationID", "DOLocationID", "fare_amount", "total_amount"]
df = pd.read_parquet(os.path.join(RAW, "yellow_tripdata_2018-04.parquet"), columns=cols)
df = df[(df["tpep_pickup_datetime"] >= "2018-04-01") & (df["tpep_pickup_datetime"] < "2018-05-01")]
inarea = df[df["PULocationID"].isin(ids) & df["DOLocationID"].isin(ids)].copy()
inarea["date"] = inarea["tpep_pickup_datetime"].dt.date
inarea["hour"] = inarea["tpep_pickup_datetime"].dt.hour
win_all = inarea[(inarea["hour"] >= 17) & (inarea["hour"] < 21)]
daily = win_all.groupby("date").size()
wd = daily[[pd.Timestamp(d).dayofweek in (1, 2, 3) for d in daily.index]]
median = float(wd.median())
chosen = min(wd.index, key=lambda d: (abs(wd[d] - median), str(d)))

w = win_all[win_all["date"] == chosen].copy()
n_raw = len(w)
w["duration_min"] = (w["tpep_dropoff_datetime"] - w["tpep_pickup_datetime"]).dt.total_seconds() / 60
w["distance_km"] = w["trip_distance"] * 1.609344
w["speed_kmh"] = w["distance_km"] / (w["duration_min"] / 60)
ok = ((w["duration_min"] > 1) & (w["duration_min"] <= 120) & (w["distance_km"] > 0) & (w["distance_km"] <= 50)
      & (w["speed_kmh"] >= 1) & (w["speed_kmh"] <= 80) & (w["fare_amount"] > 0))
w = w[ok].sort_values("tpep_pickup_datetime").reset_index(drop=True)
w["pickup_s"] = (w["tpep_pickup_datetime"] - pd.Timestamp(chosen)).dt.total_seconds()
w["dropoff_s"] = (w["tpep_dropoff_datetime"] - pd.Timestamp(chosen)).dt.total_seconds()
w.to_csv(os.path.join(OUT, "real_trips_window.csv"), index=False)


def q(x):
    x = np.asarray(x, float)
    return {"p10": round(float(np.percentile(x, 10)), 3), "p50": round(float(np.percentile(x, 50)), 3),
            "p90": round(float(np.percentile(x, 90)), 3), "mean": round(float(x.mean()), 3)}


per10 = w.groupby(((w["pickup_s"] - 17 * 3600) // 600).astype(int)).size()
stats = {
    "area_zone_ids": sorted(int(i) for i in ids), "n_zones": len(ids),
    "area_km2_land_in_zones": round(float(sel["area_km2"].sum()), 2),
    "date_rule": "Tue-Thu of April 2018 with the 17:00-21:00 count closest to their median",
    "weekday_counts": {str(k): int(v) for k, v in wd.items()}, "median_count": median, "chosen_date": str(chosen),
    "trips_in_window_raw": int(n_raw), "trips_after_cleaning": int(len(w)),
    "trip_distance_km": q(w["distance_km"]), "trip_duration_min": q(w["duration_min"]),
    "trip_speed_kmh": q(w["speed_kmh"]), "fare_usd": q(w["fare_amount"]),
    "trips_per_10min": [int(per10.get(i, 0)) for i in range(24)],
    "passenger_count_mean": round(float(w["passenger_count"].mean()), 3),
}
json.dump(stats, open(os.path.join(OUT, "real_stats.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in stats.items() if k not in ("area_zone_ids", "weekday_counts")}, indent=1))
print("zones:", ", ".join(sel.sort_values("LocationID")["Zone"].astype(str).tolist()))
