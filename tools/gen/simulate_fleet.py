"""Fleet simulator that writes the raw GARLIC tables for both datasets (new code for this reproduction).

Manhattan (semi-synthetic): demand, trip times, fares and zones are the real NYC 2018 trips selected by
tools/nyc_select.py. Synthesized: exact pick-up / drop-off points inside the zones, driver IDs (by chaining
real trips into shifts), driver habits, and all GPS points (loaded and empty).
Hangzhou (fully synthetic): everything is generated; settings from the paper where it gives them,
assumptions otherwise (listed in docs of the run: data/<city>/raw/run_config.json and the work log).

Output (same layout for both cities), in --out:
  <city>.sqlite  tables taxi_run_YYYYMMDD(PLA_NO, LONGI, LATI, GPS_TIME, RUN_STATUS, ORDER_ID, FARE)
                 and orders(...); RUN_STATUS 1 = empty, 2 = carrying a passenger (as preprocess/04 reads it)
  vehicles.json  each vehicle's hidden habits and shifts (ground truth, only for the realism checks)
  run_config.json the exact settings of this run
"""
import argparse
import json
import math
import os
import sqlite3
import time

import numpy as np
import pandas as pd
from pyproj import Transformer

ap = argparse.ArgumentParser()
ap.add_argument("--city", choices=["manhattan", "hangzhou"], required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=2018)
ap.add_argument("--n-vehicles", type=int, default=None)
ap.add_argument("--days", type=int, default=None, help="hangzhou: number of days from 2017-09-01")
# behaviour settings (tuned only on the realism targets, never on model scores)
ap.add_argument("--habit-a", type=float, default=4.0, help="habit strength ~ Beta(a, b)")
ap.add_argument("--habit-b", type=float, default=3.0)
ap.add_argument("--n-favourites", type=int, default=3)
ap.add_argument("--fav-radius-km", type=float, default=None, help="favourite points within this distance of home")
ap.add_argument("--fav-bonus", type=float, default=3.0, help="matching weight bonus for pick-ups near a favourite point")
ap.add_argument("--decline-far", type=float, default=0.0, help="prob. (x habit) of passing on a request far from all favourite points")
ap.add_argument("--fav-near-m", type=float, default=500.0, help="a pick-up within this distance of a favourite point counts as familiar")
ap.add_argument("--dest-decline", type=float, default=0.0, help="prob. (x habit) of passing on a request whose drop-off is not familiar")
ap.add_argument("--dwell-fav-min", type=float, default=None)
ap.add_argument("--dwell-seek-min", type=float, default=None)
ap.add_argument("--cruise-factor", type=float, default=None, help="empty cruising speed / typical loaded speed")
ap.add_argument("--offer-prob", type=float, default=0.10, help="manhattan: share of real trips open to our drivers")
ap.add_argument("--match-radius-km", type=float, default=None)
ap.add_argument("--lead-min", type=float, default=4.0, help="manhattan: minutes between seeing a hail and the pick-up")
ap.add_argument("--on-at-start", type=float, default=0.7, help="manhattan: share of drivers already on duty at 17:00")
ap.add_argument("--late-start-max-min", type=float, default=120.0, help="manhattan: latest start of the others")
ap.add_argument("--request-rate", type=float, default=55.8, help="hangzhou: requests per vehicle-day (paper Table 2)")
ap.add_argument("--speed-scale", type=float, default=1.0, help="hangzhou: scales the speed profile")
ap.add_argument("--trip-median-km", type=float, default=4.2, help="hangzhou: median straight-line trip length")
args = ap.parse_args()
rng = np.random.default_rng(args.seed)
os.makedirs(args.out, exist_ok=True)
MAN = args.city == "manhattan"

if MAN:
    EPSG, DT = "EPSG:32618", 60                      # GPS every 60 s (paper Table 2: 84,000 / 350 / 240 min)
    N = args.n_vehicles or 350                       # paper Table 2
    BASE = pd.Timestamp("2018-04-24")
    T0, T1 = 17 * 3600, 21 * 3600                    # released config.py start-time / end-time
    FAV_R = (args.fav_radius_km or 1.2) * 1000
    DWELL_FAV, DWELL_SEEK = (args.dwell_fav_min or 6.0) * 60, (args.dwell_seek_min or 2.0) * 60
    CRUISE = args.cruise_factor or 0.85
    GRID = math.radians(29.0)                        # Manhattan street grid: avenues run 29 deg east of north
    PREFIX = "NYT"
else:
    EPSG, DT = "EPSG:32651", 30                      # GPS every 30 s (paper Table 2)
    N = args.n_vehicles or 1000                      # paper: 9,041; cut for this Mac (recorded)
    DAYS = args.days or 30
    BASE = pd.Timestamp("2017-09-01")
    T0, T1 = 0, DAYS * 86400
    FAV_R = (args.fav_radius_km or 3.5) * 1000
    DWELL_FAV, DWELL_SEEK = (args.dwell_fav_min or 25.0) * 60, (args.dwell_seek_min or 6.0) * 60
    CRUISE = args.cruise_factor or 0.8
    PREFIX = "浙AT"
MATCH_R = (args.match_radius_km or (1.5 if MAN else 2.5)) * 1000
fwd = Transformer.from_crs("EPSG:4326", EPSG, always_xy=True)
inv = Transformer.from_crs(EPSG, "EPSG:4326", always_xy=True)


def to_xy(lon, lat):
    x, y = fwd.transform(np.asarray(lon, float), np.asarray(lat, float))
    return np.asarray(x), np.asarray(y)


def dist(ax, ay, bx, by):
    """Travel distance: rotated-grid L1 in Manhattan, straight line in Hangzhou (circuity added on top)."""
    dx, dy = bx - ax, by - ay
    if MAN:
        u = dx * math.cos(GRID) - dy * math.sin(GRID)
        v = dx * math.sin(GRID) + dy * math.cos(GRID)
        return np.abs(u) + np.abs(v)
    return np.hypot(dx, dy)


def waypoint(ax, ay, bx, by, length=None):
    """Middle point of a 2-segment route a -> w -> b. Manhattan: along the avenue then the street (or the
    reverse), with a detour if `length` is longer than the grid distance. Hangzhou: a side point that makes
    the route `length` long."""
    dx, dy = bx - ax, by - ay
    if MAN:
        u = dx * math.cos(GRID) - dy * math.sin(GRID)
        v = dx * math.sin(GRID) + dy * math.cos(GRID)
        a_dir, s_dir = (math.sin(GRID), math.cos(GRID)), (math.cos(GRID), -math.sin(GRID))
        if rng.random() < 0.5:
            wx, wy = ax + v * a_dir[0], ay + v * a_dir[1]
        else:
            wx, wy = ax + u * s_dir[0], ay + u * s_dir[1]
        base = abs(u) + abs(v)
        if length is not None and length > base + 1:
            extra = (length - base) / 2
            side = s_dir if rng.random() < 0.5 else a_dir
            sgn = 1 if rng.random() < 0.5 else -1
            wx, wy = wx + sgn * extra * side[0], wy + sgn * extra * side[1]
        return wx, wy
    d = math.hypot(dx, dy)
    c = (length / d) if (length and d > 1) else 1.0
    h = 0.5 * d * math.sqrt(max(c * c - 1, 0.0))
    nx, ny = (-dy / d, dx / d) if d > 1 else (0.0, 0.0)
    sgn = 1 if rng.random() < 0.5 else -1
    return ax + dx / 2 + sgn * h * nx, ay + dy / 2 + sgn * h * ny


# ------------------------------------------------------------------ demand (orders as arrays)
if MAN:
    import geopandas as gpd
    from shapely.geometry import Point
    trips = pd.read_csv("data/manhattan/real/real_trips_window.csv")
    zones = gpd.read_file("data/raw/nyc/taxi_zones/taxi_zones/taxi_zones.shp").to_crs(EPSG)
    pools = {}
    for zid in sorted(set(trips["PULocationID"]) | set(trips["DOLocationID"])):
        g = zones[zones["LocationID"] == zid].geometry.unary_union
        minx, miny, maxx, maxy = g.bounds
        pts = []
        while len(pts) < 3000:                       # uniform points inside the zone polygon
            xs, ys = rng.uniform(minx, maxx, 6000), rng.uniform(miny, maxy, 6000)
            pts += [(x, y) for x, y in zip(xs, ys) if g.contains(Point(x, y))]
        pools[zid] = np.array(pts[:3000])
    M = len(trips)
    OPX, OPY, ODX, ODY, ROUTE = (np.zeros(M) for _ in range(5))
    for i, r in enumerate(trips.itertuples(index=False)):
        real_m = r.distance_km * 1000
        a = pools[r.PULocationID][rng.integers(0, 3000, 40)]
        b = pools[r.DOLocationID][rng.integers(0, 3000, 40)]
        g = dist(a[:, 0], a[:, 1], b[:, 0], b[:, 1])
        score = np.where(g <= real_m, real_m - g, 3 * (g - real_m))   # prefer grid distance <= real distance
        k = int(np.argmin(score))
        OPX[i], OPY[i], ODX[i], ODY[i] = a[k, 0], a[k, 1], b[k, 0], b[k, 1]
        ROUTE[i] = max(real_m, float(g[k]))
    REQ = trips["pickup_s"].to_numpy(float) - args.lead_min * 60
    PICK = trips["pickup_s"].to_numpy(float)
    DROP = trips["dropoff_s"].to_numpy(float)
    DUR = DROP - PICK
    FARE = trips["fare_amount"].to_numpy(float)
    TOTAL = trips["total_amount"].to_numpy(float)
    PAX = trips["passenger_count"].to_numpy(int)
    PUZ = trips["PULocationID"].to_numpy(int)
    DOZ = trips["DOLocationID"].to_numpy(int)
    REALKM = trips["distance_km"].to_numpy(float)
    OFFERED = rng.random(M) < args.offer_prob
    SOURCE = "real2018"
else:
    LAT0, LON0 = 30.2615, 120.186                    # centre of the released config.py city box
    CX, CY = (float(a) for a in to_xy(LON0, LAT0))
    HALF = 15000.0                                   # 30 x 30 km = 900 km2 (paper Table 2)
    centres = np.array([  # lon, lat, weight, sigma_km, kind (0 business, 1 residential): assumption
        [120.165, 30.272, 1.00, 2.5, 0], [120.212, 30.247, 0.70, 2.0, 0], [120.213, 30.291, 0.50, 1.8, 0],
        [120.211, 30.208, 0.45, 2.5, 1], [120.090, 30.276, 0.35, 3.0, 1], [120.140, 30.330, 0.40, 3.0, 1],
        [120.270, 30.300, 0.30, 3.5, 1], [120.150, 30.190, 0.25, 3.0, 1]])
    cxy = np.stack(to_xy(centres[:, 0], centres[:, 1]), 1)
    HOURLY = np.array([.30, .20, .14, .12, .12, .20, .45, .85, 1.0, .85, .75, .75,
                       .72, .70, .72, .78, .88, 1.0, .95, .85, .78, .72, .60, .42])
    HOURLY_WE = np.array([.45, .32, .22, .16, .13, .15, .25, .45, .65, .80, .85, .90,
                          .90, .88, .88, .90, .92, .95, .92, .85, .80, .75, .65, .52])
    SPEED = np.array([38, 40, 40, 40, 38, 34, 28, 23, 22, 25, 27, 27,
                      27, 27, 27, 26, 24, 22, 23, 26, 29, 32, 34, 36], float) * args.speed_scale  # km/h

    def sample_points(n, kind_w):
        w = centres[:, 2] * kind_w
        p = np.r_[w, 0.25 * w.sum()]
        k = rng.choice(len(centres) + 1, n, p=p / p.sum())
        x, y = np.empty(n), np.empty(n)
        for j in range(len(centres) + 1):
            m = k == j
            if j < len(centres):
                s = centres[j, 3] * 1000
                x[m], y[m] = rng.normal(cxy[j, 0], s, m.sum()), rng.normal(cxy[j, 1], s, m.sum())
            else:
                x[m], y[m] = rng.uniform(CX - HALF, CX + HALF, m.sum()), rng.uniform(CY - HALF, CY + HALF, m.sum())
        return np.clip(x, CX - HALF + 50, CX + HALF - 50), np.clip(y, CY - HALF + 50, CY + HALF - 50)

    def fare_rule(km):                               # released preprocess/04 and utils/taxi_utils.py
        return np.where(km <= 3, 13.0, np.where(km <= 10, 13.0 + (km - 3) * 2.5, 30.5 + (km - 10) * 3.75))

    parts = []
    for d in range(DAYS):
        we = (BASE + pd.Timedelta(days=d)).dayofweek >= 5
        prof = HOURLY_WE if we else HOURLY
        n = rng.poisson(args.request_rate * N * (0.92 if we else 1.0))
        hours = rng.choice(24, n, p=prof / prof.sum())
        secs = d * 86400 + hours * 3600 + rng.uniform(0, 3600, n)
        morning, evening = (hours >= 6) & (hours < 11), (hours >= 16) & (hours < 21)
        ox, oy = sample_points(n, np.ones(len(centres)))
        rx, ry = sample_points(n, np.where(centres[:, 4] == 1, 2.0, 0.6))   # morning: from homes
        bx, by = sample_points(n, np.where(centres[:, 4] == 0, 2.0, 0.6))   # evening: from offices
        ox, oy = np.where(morning, rx, np.where(evening, bx, ox)), np.where(morning, ry, np.where(evening, by, oy))
        tx, ty = sample_points(n, np.ones(len(centres)))
        ang = np.arctan2(ty - oy, tx - ox) + rng.normal(0, 0.35, n)
        L = np.clip(rng.lognormal(math.log(args.trip_median_km * 1000), 0.62, n), 400, 28000)
        dx_ = np.clip(ox + L * np.cos(ang), CX - HALF + 50, CX + HALF - 50)
        dy_ = np.clip(oy + L * np.sin(ang), CY - HALF + 50, CY + HALF - 50)
        route = np.maximum(np.hypot(dx_ - ox, dy_ - oy), 300) * 1.35   # loaded circuity 1.35 (target Z10)
        v = SPEED[((secs % 86400) // 3600).astype(int)] / 3.6 * rng.lognormal(0, 0.18, n)
        parts.append(np.stack([secs, ox, oy, dx_, dy_, route, np.maximum(route / v, 90)], 1))
    A = np.concatenate(parts)
    A = A[np.argsort(A[:, 0], kind="stable")]
    M = len(A)
    REQ, OPX, OPY, ODX, ODY, ROUTE, DUR = (A[:, i].copy() for i in range(7))
    PICK, DROP = np.full(M, np.nan), np.full(M, np.nan)
    FARE = fare_rule(ROUTE / 1000)
    TOTAL = np.full(M, np.nan)
    PAX = rng.choice([1, 1, 1, 2, 2, 3], M)
    PUZ = DOZ = np.full(M, -1)
    REALKM = np.full(M, np.nan)
    OFFERED = np.ones(M, bool)
    SOURCE = "synthetic"

# ------------------------------------------------------------------ vehicles: habits and shifts
req_xy = np.stack([OPX, OPY], 1)
home = req_xy[rng.integers(0, M, N)] + rng.normal(0, 150, (N, 2))
habit = rng.beta(args.habit_a, args.habit_b, N)
F = args.n_favourites
favs = np.zeros((N, F, 2))
sub = req_xy[rng.integers(0, M, min(M, 200000))]
for v in range(N):                                   # favourite places: pick-up places near home
    near = np.where(np.hypot(sub[:, 0] - home[v, 0], sub[:, 1] - home[v, 1]) < FAV_R)[0]
    pick = near[rng.integers(0, len(near), F)] if len(near) else rng.integers(0, len(sub), F)
    favs[v] = sub[pick] + rng.normal(0, 80, (F, 2))
ALPH = "ABCDEFGHJKLMNPQRSTUVWXYZ0123456789"
codes = rng.choice(len(ALPH) ** 4, N, replace=False)          # distinct 4-character plate endings
plates = np.array([PREFIX + ("%04d" % (v + 1) if MAN else "".join(ALPH[(c // len(ALPH) ** k) % len(ALPH)] for k in range(4)))
                   for v, c in enumerate(codes)], dtype=object)
assert len(set(plates)) == N, "duplicate plates"
duty = []
if MAN:   # assumption: drivers come on duty around the 17:00 shift change; some start later, a few stop early
    for v in range(N):
        s = T0 if rng.random() < args.on_at_start else T0 + rng.uniform(0, args.late_start_max_min * 60)
        e = T1 if rng.random() < 0.85 else rng.uniform(19 * 3600, T1)
        duty.append([(s, max(e, s + 1800))])
else:     # assumption: personal day or afternoon shift, 10-13.5 h, +-30 min a day, a 40-60 min meal break
    mean_start = np.where(rng.random(N) < 0.6, rng.uniform(5.5, 8.0, N), rng.uniform(13.0, 16.5, N)) * 3600
    mean_len = rng.uniform(10.0, 13.5, N) * 3600
    for v in range(N):
        iv = []
        for d in range(DAYS):
            if rng.random() < 0.08:                  # about one day off in 12 (assumption)
                continue
            s = d * 86400 + mean_start[v] + rng.normal(0, 1800)
            e = s + mean_len[v] + rng.normal(0, 1800)
            b0 = s + (e - s) * rng.uniform(0.4, 0.6)
            iv += [(max(s, 0), b0), (b0 + rng.uniform(2400, 3600), min(e, T1))]
        duty.append([x for x in iv if x[1] - x[0] > 600])
duty_i = np.zeros(N, int)
next_s = np.array([duty[v][0][0] if duty[v] else np.inf for v in range(N)])
next_e = np.array([duty[v][0][1] if duty[v] else np.inf for v in range(N)])
last_off = np.full(N, -np.inf)

OFF, SEEK, DWELL, TOPICK, WAIT, LOADED = 0, 1, 2, 3, 4, 5
state = np.zeros(N, int)
P = np.repeat(home[:, None, :], 3, axis=1).astype(float)
L1, L2, t0, t1 = np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N)
cur = -np.ones(N, int)
ending = np.zeros(N, bool)
served = np.zeros(M, bool)
who = -np.ones(M, int)


def speed_ref(t):
    return (13.6 if MAN else SPEED[int((t % 86400) // 3600)]) / 3.6


def pos_now(t, idx):
    p = P[idx]
    tot = L1[idx] + L2[idx]
    s = np.clip((t - t0[idx]) / np.maximum(t1[idx] - t0[idx], 1e-6), 0, 1) * tot
    f1 = np.where(L1[idx] > 0, s / np.maximum(L1[idx], 1e-9), 0.0)
    f2 = np.where(L2[idx] > 0, (s - L1[idx]) / np.maximum(L2[idx], 1e-9), 0.0)
    a = p[:, 0] + (p[:, 1] - p[:, 0]) * f1[:, None]
    b = p[:, 1] + (p[:, 2] - p[:, 1]) * f2[:, None]
    return np.where((s <= L1[idx])[:, None], a, b)


def set_route(v, t, ax, ay, bx, by, t_end, length=None):
    wx, wy = waypoint(ax, ay, bx, by, length)
    P[v] = [(ax, ay), (wx, wy), (bx, by)]
    L1[v], L2[v] = math.hypot(wx - ax, wy - ay), math.hypot(bx - wx, by - wy)
    t0[v], t1[v] = t, max(t_end, t + 1)


def stay(v, t, x, y, t_end):
    P[v] = [(x, y)] * 3
    L1[v] = L2[v] = 0.0
    t0[v], t1[v] = t, max(t_end, t + 1)


recent = np.zeros((400, 2))
n_recent = 0


def seek(v, t):
    x, y = pos_now(t, np.array([v]))[0]
    if rng.random() < habit[v]:                      # familiar place: drive there and wait
        f = favs[v, rng.integers(0, F)] + rng.normal(0, 120, 2)
        dwell = rng.exponential(DWELL_FAV)
    else:                                            # nearby demand: drive towards a recent request place
        R = recent[:min(n_recent, 400)]
        near = np.where(np.abs(R[:, 0] - x) + np.abs(R[:, 1] - y) < MATCH_R * 1.5)[0] if len(R) else []
        f = R[near[rng.integers(0, len(near))]] if len(near) else np.array([x, y]) + rng.normal(0, 600, 2)
        dwell = rng.exponential(DWELL_SEEK)
    if not MAN:
        f = np.clip(f, [CX - HALF + 50, CY - HALF + 50], [CX + HALF - 50, CY + HALF - 50])
    d = float(dist(x, y, f[0], f[1]))
    if d < 100:
        state[v] = DWELL
        stay(v, t, x, y, t + dwell)
        return
    length = d * (1.0 if MAN else 1.77)              # empty circuity 1.77 (target Z10)
    state[v] = SEEK
    set_route(v, t, x, y, f[0], f[1], t + length / (speed_ref(t) * CRUISE * rng.lognormal(0, 0.15)),
              None if MAN else length)


def go_off(v, t):
    state[v] = OFF
    ending[v] = False
    last_off[v] = t
    duty_i[v] += 1
    k = duty_i[v]
    next_s[v], next_e[v] = (duty[v][k] if k < len(duty[v]) else (np.inf, np.inf))


db = sqlite3.connect(os.path.join(args.out, args.city + ".sqlite"))
db.execute("PRAGMA journal_mode=OFF")
db.execute("PRAGMA synchronous=OFF")
buf = []
cur_day = None


def flush(day):
    if not buf:
        return
    tab = "taxi_run_" + day.replace("-", "")
    db.execute("CREATE TABLE IF NOT EXISTS %s (PLA_NO TEXT, LONGI REAL, LATI REAL, GPS_TIME TEXT, RUN_STATUS INTEGER, "
               "ORDER_ID INTEGER, FARE REAL)" % tab)
    for stamp, vv, lon, lat, st, oid, fare in buf:
        db.executemany("INSERT INTO %s VALUES (?,?,?,?,?,?,?)" % tab,
                       zip(plates[vv].tolist(), lon.tolist(), lat.tolist(), [stamp] * len(vv), st.tolist(),
                           [None if o < 0 else int(o) for o in oid], [None if o < 0 else float(f) for o, f in zip(oid, fare)]))
    db.commit()
    buf.clear()


tic = time.time()
order = np.argsort(REQ, kind="stable")
ptr = 0
queue = []
for t in np.arange(T0, T1, DT, dtype=float):
    # 1. duty start / end (skip duty periods that were missed while a long trip was still running)
    for v in np.where((state == OFF) & (next_e <= t))[0]:
        while duty_i[v] < len(duty[v]) and duty[v][duty_i[v]][1] <= t:
            duty_i[v] += 1
        k = duty_i[v]
        next_s[v], next_e[v] = (duty[v][k] if k < len(duty[v]) else (np.inf, np.inf))
    for v in np.where((state == OFF) & (next_s <= t) & (t < next_e))[0]:
        if t - last_off[v] < 7200:                   # back from a break: continue where it stopped
            x, y = P[v, 2]
        else:                                        # new shift: start near home or a favourite place
            x, y = favs[v, rng.integers(0, F)] if rng.random() < habit[v] else home[v]
        stay(v, t, x, y, t)
        seek(v, t)
    for v in np.where((state != OFF) & (t >= next_e))[0]:
        if state[v] in (SEEK, DWELL):
            P[v, 2] = pos_now(t, np.array([v]))[0]
            go_off(v, t)
        else:
            ending[v] = True
    # 2. finished route parts
    for v in np.where((state != OFF) & (t >= t1))[0]:
        s_ = state[v]
        if s_ == LOADED:
            j = cur[v]
            cur[v] = -1
            stay(v, t, ODX[j], ODY[j], t)
            if ending[v]:
                go_off(v, t)
            else:
                seek(v, t)
        elif s_ in (TOPICK, WAIT):
            j = cur[v]
            if s_ == TOPICK and MAN and t < PICK[j]:
                state[v] = WAIT
                stay(v, t, OPX[j], OPY[j], PICK[j])
                continue
            if not MAN:
                PICK[j], DROP[j] = t, t + DUR[j]
            state[v] = LOADED
            served[j] = True                         # counted at pick-up (trips still running at the end count)
            set_route(v, t, OPX[j], OPY[j], ODX[j], ODY[j], max(DROP[j], t + 60), ROUTE[j])
        elif s_ == SEEK:
            state[v] = DWELL
            stay(v, t, P[v, 2, 0], P[v, 2, 1], t + rng.exponential(DWELL_SEEK))
        elif s_ == DWELL:
            seek(v, t)
    # 3. requests of this step (+ hangzhou requests still waiting, for up to 10 minutes)
    new = []
    while ptr < M and REQ[order[ptr]] < t + DT:
        j = order[ptr]
        ptr += 1
        recent[n_recent % 400] = (OPX[j], OPY[j])
        n_recent += 1
        if OFFERED[j]:
            new.append((j, PICK[j] if MAN else REQ[j] + 600))
    pending = queue + new
    queue = []
    free = np.where(((state == SEEK) | (state == DWELL)) & ~ending)[0]
    if pending and len(free):
        fp = pos_now(t, free)
        avail = np.ones(len(free), bool)
        for j, expiry in pending:
            d = dist(fp[:, 0], fp[:, 1], OPX[j], OPY[j])
            ok = avail & (d <= MATCH_R)
            if MAN:                                  # must reach the hail point by its real pick-up time
                ok &= d <= max(PICK[j] - t, 60) * 25 / 3.6
            if not ok.any():
                if not MAN and t + DT < expiry:
                    queue.append((j, expiry))
                continue
            near_fav = (np.hypot(favs[free, :, 0] - OPX[j], favs[free, :, 1] - OPY[j]) < args.fav_near_m).any(1)
            # habit: a driver passes on a request away from its familiar places with prob. decline_far x habit
            ok &= near_fav | (rng.random(len(free)) >= args.decline_far * habit[free])
            if args.dest_decline > 0:                # drivers also prefer trips that end in their familiar area
                dest_fav = (np.hypot(favs[free, :, 0] - ODX[j], favs[free, :, 1] - ODY[j]) < 1.5 * args.fav_near_m).any(1)
                ok &= dest_fav | (rng.random(len(free)) >= args.dest_decline * habit[free])
            if not ok.any():
                if not MAN and t + DT < expiry:
                    queue.append((j, expiry))
                continue
            w = np.exp(-d / 500.0) * (1 + args.fav_bonus * habit[free] * near_fav) * ok
            k = int(rng.choice(len(free), p=w / w.sum())) if MAN else int(np.argmax(np.where(ok, w + 1e-12, -1)))
            v = int(free[k])
            avail[k] = False
            cur[v], who[j] = j, v
            dk = float(d[k])
            arrive = max(PICK[j], t + 30) if MAN else t + max(dk * 1.35 / speed_ref(t), 30)
            state[v] = TOPICK
            set_route(v, t, fp[k, 0], fp[k, 1], OPX[j], OPY[j], arrive, None if MAN else dk * 1.35)
    elif pending and not MAN:
        queue = [(j, e) for j, e in pending if t + DT < e]
    # 4. GPS of every vehicle on duty
    on = np.where(state != OFF)[0]
    if len(on):
        p = pos_now(t, on) + rng.normal(0, 5, (len(on), 2))   # GPS noise 5 m (assumption)
        lon, lat = inv.transform(p[:, 0], p[:, 1])
        stamp = (BASE + pd.Timedelta(seconds=int(t))).strftime("%Y-%m-%d %H:%M:%S")
        if cur_day is not None and stamp[:10] != cur_day:
            flush(cur_day)
            print(cur_day, "written, %.0f s" % (time.time() - tic), flush=True)
        cur_day = stamp[:10]
        loaded = state[on] == LOADED
        oid = np.where(loaded, cur[on], -1)
        buf.append((stamp, on, np.round(lon, 6), np.round(lat, 6), np.where(loaded, 2, 1),
                    np.where(oid >= 0, oid + 1, -1), np.where(oid >= 0, FARE[np.maximum(oid, 0)], 0.0)))
flush(cur_day)

# ------------------------------------------------------------------ orders table and side files
olon, olat = inv.transform(OPX, OPY)
dlon, dlat = inv.transform(ODX, ODY)


def ts(s):
    return None if (s is None or not np.isfinite(s)) else (BASE + pd.Timedelta(seconds=int(s))).strftime("%Y-%m-%d %H:%M:%S")


db.execute("""CREATE TABLE orders (ORDER_ID INTEGER, REQUEST_TIME TEXT, PICKUP_TIME TEXT, DROPOFF_TIME TEXT,
              PU_ZONE INTEGER, DO_ZONE INTEGER, PU_LONGI REAL, PU_LATI REAL, DO_LONGI REAL, DO_LATI REAL,
              ROUTE_KM REAL, TRIP_DISTANCE_KM_REAL REAL, FARE REAL, TOTAL_AMOUNT REAL, PASSENGER_COUNT INTEGER,
              PLA_NO TEXT, OFFERED INTEGER, SERVED INTEGER, SOURCE TEXT)""")
db.executemany("INSERT INTO orders VALUES (%s)" % ",".join("?" * 19), (
    (j + 1, ts(REQ[j]), ts(PICK[j]) if served[j] else None, ts(DROP[j]) if served[j] else None,
     int(PUZ[j]) if PUZ[j] >= 0 else None, int(DOZ[j]) if DOZ[j] >= 0 else None,
     round(float(olon[j]), 6), round(float(olat[j]), 6), round(float(dlon[j]), 6), round(float(dlat[j]), 6),
     round(float(ROUTE[j]) / 1000, 4), None if not np.isfinite(REALKM[j]) else float(REALKM[j]), float(FARE[j]),
     None if not np.isfinite(TOTAL[j]) else float(TOTAL[j]), int(PAX[j]), plates[who[j]] if served[j] else None,
     int(OFFERED[j]), int(served[j]), SOURCE) for j in range(M)))
for tab in [r[0] for r in db.execute("select name from sqlite_master where type='table' and name like 'taxi_run_%'")]:
    db.execute("CREATE INDEX IF NOT EXISTS idx_%s ON %s (PLA_NO, GPS_TIME)" % (tab, tab))
db.commit()
db.close()
hl = np.stack(inv.transform(home[:, 0], home[:, 1]), 1)
fl = np.stack(inv.transform(favs[:, :, 0].ravel(), favs[:, :, 1].ravel()), 1).reshape(N, F, 2)
json.dump([dict(plate=plates[v], habit=round(float(habit[v]), 4), home=np.round(hl[v], 6).tolist(),
                favourites=np.round(fl[v], 6).tolist(), duty=[[round(a), round(b)] for a, b in duty[v]])
           for v in range(N)], open(os.path.join(args.out, "vehicles.json"), "w"))
json.dump(dict(vars(args), DT=DT, N=N, T0=T0, T1=T1, match_radius_m=MATCH_R, dwell_fav_s=DWELL_FAV,
               dwell_seek_s=DWELL_SEEK, cruise=CRUISE, fav_radius_m=FAV_R, epsg=EPSG,
               orders=int(M), served=int(served.sum()), seconds=round(time.time() - tic)),
          open(os.path.join(args.out, "run_config.json"), "w"), indent=1)
print("orders", M, "served", int(served.sum()), "time %.0f s" % (time.time() - tic))
