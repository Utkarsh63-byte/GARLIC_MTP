"""Print the preprocessing arguments of a dataset (one place for all settings).
Usage: python dataset_args.py manhattan|hangzhou"""
import json
import sqlite3
import sys

from pyproj import Transformer

R = "/Users/utkarshpandey/Desktop/garlic_RL/repro_v2"
city = sys.argv[1]
PAD = 0.012   # degrees around the area: preprocess/03 drops a 0.008-degree strip inside each box edge
if city == "manhattan":
    db = sqlite3.connect(R + "/data/manhattan/raw/manhattan.sqlite")
    lon0, lon1, lat0, lat1 = db.execute("select min(LONGI), max(LONGI), min(LATI), max(LATI) from taxi_run_20180424").fetchone()
    a = dict(db_backend="sqlite", sqlite_file=R + "/data/manhattan/raw/manhattan.sqlite", plate_prefix="NYT",
             min_gps_rows=30, select_min_rows=100, metric_crs="EPSG:32618", rebalance_time=60, DS_window=60,
             time_start=17 * 3600, time_end=21 * 3600, fare_source="column", combine_start="20180424", combine_days=1,
             car_list=R + "/data/manhattan/car_list.txt")
else:
    inv = Transformer.from_crs("EPSG:32651", "EPSG:4326", always_xy=True)
    fwd = Transformer.from_crs("EPSG:4326", "EPSG:32651", always_xy=True)
    cx, cy = fwd.transform(120.186, 30.2615)
    (lon0, lon1), (lat0, lat1) = zip(*[inv.transform(cx - 15000, cy - 15000), inv.transform(cx + 15000, cy + 15000)])
    a = dict(db_backend="sqlite", sqlite_file=R + "/data/hangzhou/raw/hangzhou.sqlite", metric_crs="EPSG:32651",
             fare_source="column", combine_start="20170901", combine_days=30, car_list=R + "/data/hangzhou/car_list.txt")
a.update(west_lon=round(lon0 - PAD, 5), east_lon=round(lon1 + PAD, 5), south_lat=round(lat0 - PAD, 5), north_lat=round(lat1 + PAD, 5))
flags = {"DS_window": "DS-window", "hg2_radius": "hg2_radius"}
print(" ".join("--%s %s" % (flags.get(k, k.replace("_", "-")), v) for k, v in a.items()))
