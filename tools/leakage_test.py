"""Leakage tests on the processed training files (read-only).

Test A (can the target be computed from the model's own input?): the state of step t contains the
GeoHash (60 bits) of the car's position in window t. Decoding the states of steps t-1 and t gives the
move t-1 -> t, computed exactly as preprocess/15 does. If that move matches the target of step t, the
target leaks. Run on the original labels (--label-target current) and on the fixed labels (next).

Test B (counterfactual future): the data were preprocessed twice, the second time with one car's GPS
points in window t+1 moved by 500 m. If no input up to step t changes while the target of step t
does change, then no function of the inputs can give the target.

Usage: python leakage_test.py A DATA_DIR METRIC_CRS HG2_RADIUS
       python leakage_test.py B DATA_DIR_ORIGINAL DATA_DIR_CHANGED CAR STEP
"""
import json
import math
import pickle
import sys

import numpy as np
from pyproj import Transformer


def load(d, car):
    if d.endswith('.pkl'):            # one day's trajectory_pos/neg files (Hangzhou check), car = index in the day
        recs = [(pickle.load(open(d.replace('*', 'pos'), 'rb')) + pickle.load(open(d.replace('*', 'neg'), 'rb')))[car]]
    else:
        recs = sorted(pickle.load(open('%s/one_traj/%d.pkl' % (d, car), 'rb')), key=lambda r: r.get('date', ''))
    return (np.concatenate([r['data'] for r in recs]).astype(float), np.concatenate([r['label'] for r in recs]).astype(float))


def decode(bits):
    lon_b, lat_b = bits[:, 0::2], bits[:, 1::2]
    w = 0.5 ** np.arange(1, lon_b.shape[1] + 1)
    return -180 + 360 * (lon_b @ w) + 180 * w[-1], -90 + 180 * (lat_b @ w) + 90 * w[-1]


def code_error(p, t):
    return float(np.mean((p - t) ** 2))


if sys.argv[1] == 'A':
    d, crs, r2 = sys.argv[2], sys.argv[3], float(sys.argv[4])
    fwd = Transformer.from_crs('EPSG:4326', crs, always_xy=True)
    rec, tgt, rep = [], [], []
    for car in range(50):
        data, label = load(d, car)
        has = data[:, -60:].sum(1) > 0
        lon, lat = decode(data[:, -60:])
        x, y = fwd.transform(lon, lat)
        for t in range(1, len(data)):
            if not (has[t] and has[t - 1] and label[t, 2] >= 0):
                continue
            dx, dy = x[t] - x[t - 1], y[t] - y[t - 1]
            dis = math.hypot(dx, dy)
            deg = (math.atan2(dy, dx) % (2 * math.pi)) if dis > 0 else 0.0
            rec.append([min(dis / (2 * r2), 1.0), deg / (2 * math.pi)])
            tgt.append(label[t, :2])
            rep.append(label[t - 1, :2] if label[t - 1, 2] >= 0 else [0.0, 0.0])
    rec, tgt, rep = np.array(rec), np.array(tgt), np.array(rep)
    err = np.abs(rec - tgt)
    out = dict(data=d, steps=int(len(tgt)), error_code_reconstruction=round(code_error(rec, tgt), 6),
               share_reconstructed_within_0_001=round(float((err.max(1) < 1e-3).mean()), 4),
               error_code_repeat_previous_label=round(code_error(rep, tgt), 6))
    print(json.dumps(out))
else:
    d0, d1, car, t = sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    a0, l0 = load(d0, car)
    a1, l1 = load(d1, car)
    f0 = pickle.load(open(d0 + '/fealist.pkl', 'rb'))
    f1 = pickle.load(open(d1 + '/fealist.pkl', 'rb'))
    fea_same = all(np.array_equal(np.asarray(f0[k])[:t + 1], np.asarray(f1[k])[:t + 1]) for k in range(3))
    others_same = all(np.array_equal(load(d0, c)[0][:t + 1], load(d1, c)[0][:t + 1]) for c in range(50) if c != car)
    out = dict(car=car, step=t, car_states_up_to_t_identical=bool(np.array_equal(a0[:t + 1], a1[:t + 1])),
               graph_features_up_to_t_identical=bool(fea_same), other_cars_states_up_to_t_identical=bool(others_same),
               car_state_t_plus_1_changed=bool(not np.array_equal(a0[t + 1], a1[t + 1])),
               target_t_original=l0[t].round(5).tolist(), target_t_changed=l1[t].round(5).tolist(),
               target_t_changed_flag=bool(not np.allclose(l0[t], l1[t])))
    print(json.dumps(out))
