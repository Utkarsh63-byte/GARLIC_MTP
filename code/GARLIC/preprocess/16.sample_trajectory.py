# -*- coding: utf-8 -*-
# @Time : 2024/3/30 9:28
# @Author : Anonymous
# @E-mail : anonymous@gmail.com
# @Site : 
# @project: vehicle_dispatch
# @File : 16.sample_trajectory.py
# @Software: PyCharm
import json
import math
import os
import pickle
import pandas as pd
import numpy as np

from config import parser
from utils.BDHconversion import dec_to_bin
from utils.Geohash import Geohash

########## 人工选车ID！！！ ##########

def pos_neg_ids(carIDs, default_val):
    pos_carID = []
    neg_carIDs = []
    if default_val == None:
        pos_carID.append(carIDs[0])
        neg_carIDs = carIDs[1:]
    elif type(default_val) == int:
        pos_carID.append(carIDs[default_val])
        for id in carIDs:
            if id != pos_carID:
                neg_carIDs.append(id)
    else:
        flag = True
        for id in carIDs:
            if id == default_val:
                pos_carID.append(id)
                flag = False
            elif id != carIDs[0]:
                neg_carIDs.append(id)
        if flag:
            pos_carID.append(carIDs[0])
        else:
            neg_carIDs.append(carIDs[0])
    return pos_carID, neg_carIDs

def _bits(value, width):
    return [int(c) for c in dec_to_bin(str(int(value))).zfill(width)]


def _zone_count(view):
    import geopandas as gpd
    return len(gpd.read_file('../data/taxi_zones/' + view))


def _move_class(degree):
    # same direction classes as the original: 1..6 for the six 60-degree sectors
    for k, edge in enumerate([1/6, 1/3, 1/2, 2/3, 5/6]):
        if degree < edge:
            return k + 1
    return 6


def sample_generate(args, carIDs, df, outfile, fillnan=0):
    """Rewritten (same record layout: data = zone bits + 60 GeoHash bits, label = [dis, degree, class],
    reward = order fee). Fixes:
    Fix 10: bit widths from the zone shapefiles; the original counted the keys of centralEdges.json
            (script 10, which needs a SUMO road network) and left out zones without a central road.
    Fix 11: a window without GPS gets state zeros and label class -1 (invalid); the original gave it
            the GeoHash of (lon 0, lat 0) and a label (0, 0, class 1 or 0) that looked like a real move.
    Fix 12: the label of step t is the move from window t to window t+1 (the paper's a_t, "from time
            t to t+1"). The original used the move from t-1 to t, which can be computed from the
            model's own inputs (the GeoHash positions of steps t-1 and t). --label-target current
            gives the original target back (used only to show the leak)."""
    hg2_width = len(dec_to_bin(str(_zone_count('hg2'))))
    hg5_width = len(dec_to_bin(str(_zone_count('hg5'))))
    hg10_width = len(dec_to_bin(str(_zone_count('hg10'))))
    n_win = int((args.time_end - args.time_start) // args.rebalance_time)
    geohash = Geohash()
    data_list = []
    for id in carIDs:
        tmp_df = df[df['vID'] == id].set_index('timestep')
        rows = {}
        for ts, r in tmp_df.iterrows():
            # a window whose mean point lies outside one of the zone grids (outside the study area) has
            # no zone ID there; it is treated like a window without GPS (Fix 11)
            if pd.notna(r['hg2']) and pd.notna(r['hg5']) and pd.notna(r['hg10']) and pd.notna(r['lon']):
                rows[int(ts)] = r
        car_emb, label_emb, reward = [], [], []
        for ts in range(n_win):
            r = rows.get(ts)
            if r is None:
                car_emb.append([0] * (hg2_width + hg5_width + hg10_width + 60))
                label_emb.append([0.0, 0.0, -1])
                reward.append(0.0)
                continue
            _, geo = geohash.encode(lon=float(r['lon']), lat=float(r['lat']), precision=12)
            car_emb.append(_bits(r['hg2'], hg2_width) + _bits(r['hg5'], hg5_width) + _bits(r['hg10'], hg10_width) + list(geo))
            reward.append(float(r['orderfee']) if pd.notna(r['orderfee']) else 0.0)
            if args.label_target == 'next':
                nxt, src, z0 = rows.get(ts + 1), rows.get(ts + 1), r['hg2']
            else:   # original: the move that ended at window ts
                nxt, src, z0 = (r if rows.get(ts - 1) is not None else None), r, (rows[ts - 1]['hg2'] if rows.get(ts - 1) is not None else None)
            if nxt is None or pd.isna(src['dis']) or pd.isna(src['degree']):
                label_emb.append([0.0, 0.0, -1])
                continue
            dis = min(float(src['dis']) / (args.hg2_radius * 2), 1.0)
            degree = float(src['degree']) / (2 * math.pi)
            z1 = nxt['hg2'] if args.label_target == 'next' else r['hg2']
            label_emb.append([dis, degree, 0 if int(z0) == int(z1) else _move_class(degree)])
        data_list.append({'id': id[3:], 'data': np.array(car_emb), 'label': np.array(label_emb, dtype=float),
                          'reward': np.array(reward, dtype=float)})
    f = open(outfile, 'wb')
    pickle.dump(data_list, f)
    f.close()
    return


if __name__ == "__main__":
    args = parser.parse_args()

    f = open('../data/preprocess/tmp_carIDs.pkl', 'rb')
    carIDs = pickle.load(f)
    print(carIDs)

    default_val = '浙ATD753'
    pos_carIDs, neg_carIDs = pos_neg_ids(carIDs, default_val)
    print(pos_carIDs)
    print(neg_carIDs)

    df = pd.read_csv('../data/preprocess/taxi_region_data.csv')
    print(df.head())

    if not os.path.exists('../data/preprocess/' + args.table[-4:]):
        os.mkdir('../data/preprocess/' + args.table[-4:])

    pos_outfile = '../data/preprocess/' + args.table[-4:] + '/trajectory_pos.pkl'
    neg_outfile = '../data/preprocess/' + args.table[-4:] + '/trajectory_neg.pkl'

    sample_generate(args, pos_carIDs, df, pos_outfile)
    sample_generate(args, neg_carIDs, df, neg_outfile)


