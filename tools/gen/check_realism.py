"""Measure a generated dataset against targets/realism_targets.json (read-only on the data).
Usage: python check_realism.py manhattan|hangzhou RUN_DIR [MAX_DAYS]
Writes RUN_DIR/realism_check.json and prints a short table."""
import json
import math
import os
import sqlite3
import sys

import numpy as np
import pandas as pd
from pyproj import Transformer

city, run = sys.argv[1], sys.argv[2]
max_days = int(sys.argv[3]) if len(sys.argv) > 3 else 99
MAN = city == "manhattan"
T = json.load(open("targets/realism_targets.json"))[city]
db = sqlite3.connect(os.path.join(run, city + ".sqlite"))
tabs = sorted(r[0] for r in db.execute("select name from sqlite_master where type='table' and name like 'taxi_run_%'"))[:max_days]
fwd = Transformer.from_crs("EPSG:4326", "EPSG:32618" if MAN else "EPSG:32651", always_xy=True)
g = pd.concat([pd.read_sql("select PLA_NO, LONGI, LATI, GPS_TIME, RUN_STATUS, ORDER_ID from %s" % t, db) for t in tabs])
g["ts"] = pd.to_datetime(g["GPS_TIME"])
g = g.sort_values(["PLA_NO", "ts"]).reset_index(drop=True)
g["x"], g["y"] = fwd.transform(g["LONGI"].to_numpy(), g["LATI"].to_numpy())
o = pd.read_sql("select * from orders", db)
day0, day1 = g["ts"].min().normalize(), g["ts"].max().normalize() + pd.Timedelta(days=1)
o["pick"] = pd.to_datetime(o["PICKUP_TIME"])
o["drop"] = pd.to_datetime(o["DROPOFF_TIME"])
o["req"] = pd.to_datetime(o["REQUEST_TIME"])
o = o[(o["req"] >= day0) & (o["req"] < day1)]
srv = o[o["SERVED"] == 1].copy()


def q(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return {"p10": round(float(np.percentile(x, 10)), 3), "p50": round(float(np.percentile(x, 50)), 3),
            "p90": round(float(np.percentile(x, 90)), 3), "mean": round(float(x.mean()), 3)} if len(x) else {}


same = (g["PLA_NO"].shift() == g["PLA_NO"]) & ((g["ts"] - g["ts"].shift()).dt.total_seconds() <= 120)
dt_s = (g["ts"] - g["ts"].shift()).dt.total_seconds()
step_m = np.hypot(g["x"] - g["x"].shift(), g["y"] - g["y"].shift())
g["step_m"] = np.where(same, step_m, np.nan)
g["step_s"] = np.where(same, dt_s, np.nan)
res = {"gps_rows": int(len(g)), "vehicles_seen": int(g["PLA_NO"].nunique()), "days": len(tabs),
       "gps_interval_s_median": float(np.nanmedian(g["step_s"])),
       "orders_in_period": int(len(o)), "served_orders": int(len(srv)),
       "occupied_share": round(float((g["RUN_STATUS"] == 2).mean()), 4)}
# loaded trips measured on the GPS points
lo = g[(g["RUN_STATUS"] == 2) & same & (g["ORDER_ID"] == g["ORDER_ID"].shift())]
per = lo.groupby("ORDER_ID").agg(m=("step_m", "sum"), s=("step_s", "sum"))
per = per[per["s"] > 0]
res["loaded_trip_gps_km"] = q(per["m"] / 1000)
res["loaded_trip_gps_speed_kmh"] = q(per["m"] / per["s"] * 3.6)
res["loaded_trip_route_km"] = q(srv["ROUTE_KM"])
dur = (srv["drop"] - srv["pick"]).dt.total_seconds()
res["loaded_trip_route_speed_kmh"] = q(srv["ROUTE_KM"] / (dur / 3600))
mv = g[(g["step_m"] / g["step_s"] * 3.6) > 3]
res["mean_speed_all_on_duty_kmh"] = round(float(np.nansum(g["step_m"]) / np.nansum(g["step_s"]) * 3.6), 3)
res["mean_speed_moving_kmh"] = round(float(mv["step_m"].sum() / mv["step_s"].sum() * 3.6), 3)
# empty trips: drop-off to the next pick-up of the same vehicle
srv = srv.sort_values(["PLA_NO", "pick"])
srv["px"], srv["py"] = fwd.transform(srv["PU_LONGI"].to_numpy(), srv["PU_LATI"].to_numpy())
srv["dx"], srv["dy"] = fwd.transform(srv["DO_LONGI"].to_numpy(), srv["DO_LATI"].to_numpy())
nxt = srv.groupby("PLA_NO").shift(-1)
gap = (nxt["pick"] - srv["drop"]).dt.total_seconds() / 60
res["empty_gap_min_drop_to_next_pick"] = q(gap[gap < 180])
# familiar-area share: a vehicle's pick-ups in its own 3 most-used cells, vs a label-shuffled baseline
if MAN:
    srv["cell"] = srv["PU_ZONE"]
else:
    srv["cell"] = (np.floor(srv["px"] / 2000)).astype(int) * 100000 + (np.floor(srv["py"] / 2000)).astype(int)


def top3(df):
    c = df.groupby(["PLA_NO", "cell"]).size().rename("n").reset_index()
    c = c.sort_values(["PLA_NO", "n"], ascending=[True, False])
    tot = c.groupby("PLA_NO")["n"].sum()
    t3 = c.groupby("PLA_NO").head(3).groupby("PLA_NO")["n"].sum()
    keep = tot[tot >= 5].index
    return float((t3[keep] / tot[keep]).mean())


rng = np.random.default_rng(0)
shuf = srv.copy()
shuf["PLA_NO"] = rng.permutation(shuf["PLA_NO"].to_numpy())
a, b = top3(srv), top3(shuf)
res["H1_top3_pickup_share"] = round(a, 4)
res["H1_top3_share_shuffled_labels"] = round(b, 4)
res["H1_ratio"] = round(a / b, 3)
if MAN:
    res["served_per_10min"] = srv.groupby(((srv["pick"] - day0).dt.total_seconds() - 61200) // 600).size().reindex(range(24), fill_value=0).tolist()
    real = json.load(open("data/manhattan/real/real_stats.json"))["trips_per_10min"]
    res["M3_corr_with_real"] = round(float(np.corrcoef(res["served_per_10min"], real)[0, 1]), 3)
    rs = json.load(open("data/manhattan/real/real_stats.json"))
    res["served_real_distance_km"] = q(srv["TRIP_DISTANCE_KM_REAL"])
else:
    st = np.hypot(srv["dx"] - srv["px"], srv["dy"] - srv["py"]) / 1000
    res["Z4_trip_straight_km"] = q(st)
    days = (g["ts"].dt.normalize()).nunique()
    vd = srv.groupby([srv["PLA_NO"], srv["pick"].dt.normalize()]).size()
    res["Z2_served_trips_per_vehicle_day"] = q(vd)
    hr = mv["ts"].dt.hour
    peak = hr.isin([7, 8, 17, 18])
    res["Z3_moving_speed_peak_kmh"] = round(float(mv[peak]["step_m"].sum() / mv[peak]["step_s"].sum() * 3.6), 2)
    res["Z3_moving_speed_offpeak_kmh"] = round(float(mv[~peak]["step_m"].sum() / mv[~peak]["step_s"].sum() * 3.6), 2)
    hourly = o.groupby(o["req"].dt.hour).size()
    res["Z5_requests_by_hour_share_of_max"] = (hourly / hourly.max()).round(3).reindex(range(24), fill_value=0).tolist()
    # H2: Jaccard overlap of visited 2 km cells, same vehicle on consecutive days vs random pairs
    g["cell"] = (np.floor(g["x"] / 2000)).astype(int) * 100000 + (np.floor(g["y"] / 2000)).astype(int)
    g["day"] = g["ts"].dt.normalize()
    cells = g.groupby(["PLA_NO", "day"])["cell"].apply(set)
    same_j, rand_j = [], []
    keys = list(cells.index)
    byv = {}
    for (p, d), s in cells.items():
        byv.setdefault(p, {})[d] = s
    for p, dd in byv.items():
        ds = sorted(dd)
        for d1, d2 in zip(ds, ds[1:]):
            if (d2 - d1).days == 1:
                same_j.append(len(dd[d1] & dd[d2]) / max(1, len(dd[d1] | dd[d2])))
    for _ in range(3000):
        (p1, d1), (p2, d2) = keys[rng.integers(len(keys))], keys[rng.integers(len(keys))]
        if p1 != p2:
            s1, s2 = cells[(p1, d1)], cells[(p2, d2)]
            rand_j.append(len(s1 & s2) / max(1, len(s1 | s2)))
    res["H2_jaccard_same_vehicle_next_day"] = round(float(np.mean(same_j)), 4) if same_j else None
    res["H2_jaccard_random_pairs"] = round(float(np.mean(rand_j)), 4)
    res["H2_ratio"] = round(res["H2_jaccard_same_vehicle_next_day"] / res["H2_jaccard_random_pairs"], 3) if same_j else None
    # duty starts: first GPS point of a vehicle after a gap of more than 3 hours (or its first point)
    gapv = (g["ts"] - g["ts"].shift()).dt.total_seconds()
    startm = (g["PLA_NO"] != g["PLA_NO"].shift()) | (gapv > 3 * 3600)
    st_ = g.loc[startm, ["PLA_NO", "ts"]]
    hod = st_["ts"].dt.hour + st_["ts"].dt.minute / 60
    res["H3_start_time_std_h_mean"] = round(float(hod.groupby(st_["PLA_NO"]).std().mean()), 3)
    first = g.groupby(["PLA_NO", "day"])["ts"].min()
    res["H3_duty_hours_per_vehicle_day_mean"] = round(float(len(g) * 30 / 3600 / len(first)), 3)
    ok = (gap.notna() & (gap < 180)).to_numpy()
    c5 = lambda x, y: np.floor(np.asarray(x, float)[ok] / 5000) * 100000 + np.floor(np.asarray(y, float)[ok] / 5000)
    res["H4_empty_trips_same_5km_cell"] = round(float((c5(srv["dx"], srv["dy"]) == c5(nxt["px"], nxt["py"])).mean()), 4)
json.dump(res, open(os.path.join(run, "realism_check.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
