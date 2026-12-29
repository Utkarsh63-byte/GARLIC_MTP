"""Checks on the small preprocessed Hangzhou sample that the authors released (code/GARLIC_original/data.zip).
Read-only: the zip is read in memory, nothing in code/GARLIC_original is changed.
Run with the garlic environment (needs numpy and pyproj):
    envs/garlic/bin/python tools/check_released_sample.py
Writes checks/released_sample_check.json.
Checks:
  1. size: cars, days per car, steps per day, state values per step, zones per view;
  2. are the days copies of each other (car states, labels, rewards, zone features)?
  3. which distance scale the labels use (label = move length / scale), in Web-Mercator units as the released code;
  4. leak test A (as tools/leakage_test.py): can the label of step t be computed from the GeoHash codes of steps t-1 and t?
  5. positions: steps whose GeoHash is (0 deg, 0 deg) (the code's value for 'no GPS'), and positions outside Hangzhou.
"""
import io
import json
import math
import pickle
import zipfile

import numpy as np
from pyproj import Transformer

R = "/Users/utkarshpandey/Desktop/garlic_RL/repro_v2"
z = zipfile.ZipFile(R + "/code/GARLIC_original/data.zip")
cars = sorted(int(n.split("/")[-1][:-4]) for n in z.namelist()
              if n.startswith("data/hangzhou/one_traj/") and n.endswith(".pkl"))
D = {c: pickle.load(io.BytesIO(z.read("data/hangzhou/one_traj/%d.pkl" % c))) for c in cars}
adj = pickle.load(io.BytesIO(z.read("data/hangzhou/adjlist.pkl")))
fea = pickle.load(io.BytesIO(z.read("data/hangzhou/fealist.pkl")))


def decode(bits):
    lon_b, lat_b = bits[:, 0::2], bits[:, 1::2]
    w = 0.5 ** np.arange(1, lon_b.shape[1] + 1)
    return -180 + 360 * (lon_b @ w) + 180 * w[-1], -90 + 180 * (lat_b @ w) + 90 * w[-1]


out = {"source": "code/GARLIC_original/data.zip (data/hangzhou)"}
days = {len(D[c]) for c in cars}
steps = {np.asarray(r["data"]).shape[0] for c in cars for r in D[c]}
width = {np.asarray(r["data"]).shape[1] for c in cars for r in D[c]}
out["size"] = dict(cars=len(cars), days_per_car=sorted(days), steps_per_day=sorted(steps),
                   state_values_per_step=sorted(width), zones_per_view=[int(np.asarray(a).shape[0]) for a in adj],
                   zone_feature_steps=[int(np.asarray(x).shape[0]) for x in fea])

# 2. copies?
pairs = same = 0
for c in cars:
    for r in D[c][1:]:
        pairs += 1
        same += all(np.array_equal(np.asarray(D[c][0][k]), np.asarray(r[k])) for k in ("data", "label", "reward"))
n_days = len(D[cars[0]])
fea_same = all(np.array_equal(np.asarray(x)[:144], np.asarray(x)[144 * k:144 * (k + 1)]) for x in fea for k in range(n_days))
out["days_are_copies"] = dict(day_pairs_compared=pairs, identical_day_pairs=same, zone_features_identical_every_day=bool(fea_same))

# 3-5 on the first day only (the other days are copies)
fwd = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
ratio, rec, tgt = [], [], []
n_steps = zero_pos = outside = with_pos = 0
for c in cars:
    r = D[c][0]
    data, label = np.asarray(r["data"], float), np.asarray(r["label"], float)
    has = data[:, -60:].sum(1) > 0
    lon, lat = decode(data[:, -60:])
    x, y = fwd.transform(lon, lat)
    n_steps += len(data)
    zp = (np.abs(lon) < 1e-6) & (np.abs(lat) < 1e-6)
    zero_pos += int(zp.sum())
    for a, b, h, q in zip(lon, lat, has, zp):
        if h and not q:
            with_pos += 1
            outside += not (119.0 < a < 121.5 and 29.5 < b < 31.0)
    moves = []
    for t in range(1, len(data)):
        if not (has[t] and has[t - 1] and label[t, 2] >= 0):
            continue
        dis = math.hypot(x[t] - x[t - 1], y[t] - y[t - 1])
        moves.append((t, dis, (math.atan2(y[t] - y[t - 1], x[t] - x[t - 1]) % (2 * math.pi)) if dis > 0 else 0.0))
        if dis > 0 and 0 < label[t, 0] < 1:
            ratio.append(dis / label[t, 0])
    out.setdefault("_moves", []).append((c, moves))
scale = float(np.median(ratio))
for c, moves in out.pop("_moves"):
    label = np.asarray(D[c][0]["label"], float)
    for t, dis, ang in moves:
        rec.append([min(dis / scale, 1.0), ang / (2 * math.pi)])
        tgt.append(label[t, :2])
rec, tgt = np.array(rec), np.array(tgt)
out["label_distance_scale"] = dict(
    median_move_over_label_m=round(scale, 1), p10_p90=[round(float(v), 1) for v in np.percentile(ratio, [10, 90])],
    released_config_scale_m=2 * 5000, note="label = Web-Mercator move length / scale, capped at 1; config.py gives hg2_radius 5000, i.e. scale 10000")
out["leak_test_A_first_day"] = dict(
    steps=int(len(tgt)), share_label_computed_from_input_within_0_001=round(float((np.abs(rec - tgt).max(1) < 1e-3).mean()), 4),
    error_code_computed=round(float(np.mean((rec - tgt) ** 2)), 6))
out["positions_first_day"] = dict(steps=n_steps, geohash_at_0_0=zero_pos, share_at_0_0=round(zero_pos / n_steps, 4),
                                  steps_with_a_position=with_pos, outside_hangzhou_region=outside,
                                  region="lon 119.0-121.5, lat 29.5-31.0")
json.dump(out, open(R + "/checks/released_sample_check.json", "w"), indent=1)
print(json.dumps(out, indent=1))
