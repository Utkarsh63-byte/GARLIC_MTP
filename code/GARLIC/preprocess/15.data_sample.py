# -*- coding: utf-8 -*-
# @Time : 2024/3/29 17:21
# @Author : Anonymous
# @E-mail : anonymous@gmail.com
# @Site : 
# @project: vehicle_dispatch
# @File : 15.data_sample.py
# @Software: PyCharm

import math
import os
import pickle

import pymysql
from utils.db import connect as db_connect  # added: optional SQLite source
import pandas as pd
import geopandas as gpd
import pyproj
from shapely.ops import transform

from config import parser
from shapely.geometry import Point

from utils.taxi_utils import Taxis

if __name__ == '__main__':
    args = parser.parse_args()

    taxiid = pd.read_csv('../data/preprocess/taxi_id.csv')

    conn = db_connect(args, dict_cursor=True)
    cursor = conn.cursor()

    # Fix 9 (option): a fixed car list. The original picks the 50 cars with most GPS rows again on
    # every day, so different days get different cars, while the reward model has 50 classes and the
    # combined data (script 20) numbers cars 0-49. With --car-list F the first day writes its 50 cars
    # to F and later days read them back.
    fixed_cars = None
    if args.car_list and os.path.exists(args.car_list):
        fixed_cars = [l.strip() for l in open(args.car_list, encoding='utf8') if l.strip()]
    data_count = {}
    for i in range(len(taxiid) if fixed_cars is None else 0):
        carID = taxiid.iloc[i, 0]
        # print('taxi:', carID)

        sql_str = 'select LONGI, LATI, GPS_TIME, RUN_STATUS from ' + args.table + ' where PLA_NO = \"' + carID + '\" and LONGI >= ' + str(args.west_lon) + ' and LONGI <= ' + str(
            args.east_lon) + ' and LATI >= ' + str(args.south_lat) + ' and LATI <= ' + str(args.north_lat) + ' order by GPS_TIME'
        # print('\t' + sql_str)

        flag = True
        count_down = 5
        while (flag and count_down):
            flag = False
            try:
                cursor.execute(sql_str)
                result = cursor.fetchall()

                res = pd.DataFrame(result)
                row_sum = len(res)

                df = res.iloc[:, :2]
                duplicated_sum = df.duplicated().sum()
                if duplicated_sum < 400 and row_sum > args.select_min_rows:  # added option (original 300)
                    data_count[taxiid.iloc[i, 0]] = len(res)

            except Exception as e:
                print(e)
                # reconnect to the database
                conn = db_connect(args, dict_cursor=True)
                cursor = conn.cursor()
                flag = True
                count_down -= 1

    sorted_data = sorted(data_count.items(), key=lambda kv: (kv[1], kv[0]), reverse=True)
    print(sorted_data[:500])

    carIDs = []
    cnt = 0
    for k, v in sorted_data:
        print(k, '\t', v)
        carIDs.append(k)
        cnt += 1
        if cnt == args.max_car_num:
            break
    if fixed_cars is not None:
        carIDs = fixed_cars
    elif args.car_list:
        with open(args.car_list, 'w', encoding='utf8') as fl:
            fl.write('\n'.join(carIDs) + '\n')
    f = open('../data/preprocess/tmp_carIDs.pkl', 'wb')
    pickle.dump(carIDs, f)
    f.close()

    print('\n\nStep 1: finished\n')

    TOTOAL_DATETIME = 24 * 3600  # not used any more (Fix 7/8: windows of [time-start, time-end))

    # 设置经纬度起点坐标系
    in_proj = pyproj.CRS('EPSG:4326')
    # 设置投影坐标系
    out_proj = pyproj.CRS(args.metric_crs)  # Fix 4: was EPSG:3857
    project = pyproj.Transformer.from_crs(in_proj, out_proj, always_xy=True).transform
    project_inv = pyproj.Transformer.from_crs(out_proj, in_proj, always_xy=True).transform

    g2 = gpd.read_file('../data/taxi_zones/hg2')
    g5 = gpd.read_file('../data/taxi_zones/hg5')
    g10 = gpd.read_file('../data/taxi_zones/hg10')

    f = open('../data/preprocess/taxi_region_data.csv', 'w', encoding='utf8')
    f.write('timestep,vID,hg2,hg5,hg10,lon,lat,dis,degree,orderdis,orderfee\n')

    taxis = Taxis(args.metric_crs)  # Fix 4

    for id in carIDs:
        print('carID:', id)
        sql_str = 'select LONGI, LATI, GPS_TIME, RUN_STATUS' + (', FARE' if args.fare_source == 'column' else '') + ' from ' + args.table + ' where PLA_NO = \"' + id + '\" order by GPS_TIME'
        flag = True
        count_down = 5
        while (flag and count_down):
            flag = False
            try:
                cursor.execute(sql_str)
                result = cursor.fetchall()
            except Exception as e:
                print(e)
                conn = db_connect(args, dict_cursor=True)
                cursor = conn.cursor()
                flag = True
                count_down -= 1

        # Fix 7 (rewritten loop, same outputs otherwise): one pass over the car's rows.
        # The original re-read all rows from the start for every window (and replayed the taxi status
        # each time), took the fare from the first GPS row AFTER the window, and wrote nothing for the
        # window that holds the car's last GPS row or for any later window (script 20 then filled these
        # rows with zeros). Fix 8 (option): only the windows of [--time-start, --time-end) are used.
        n_win = int((args.time_end - args.time_start) // args.rebalance_time)
        win_pts = [[] for _ in range(n_win)]
        win_order = [(0.0, 0.0)] * n_win
        for row in result:
            status = row['RUN_STATUS']
            if taxis.get_status(id) <= 1 and status == 2:
                taxis.set_pos(id, row['LONGI'], row['LATI'], pickup=True)
            elif status == 2:
                taxis.set_pos(id, row['LONGI'], row['LATI'])
            else:
                taxis.set_status(id, status)
            dt = row['GPS_TIME'].strftime("%Y-%m-%d %H:%M:%S")
            ts = 3600 * int(dt[11:13]) + 60 * int(dt[14:16]) + int(dt[17:19])
            k = int((ts - args.time_start) // args.rebalance_time)
            if not (0 <= k < n_win):
                continue
            projected_point = transform(project, Point(row['LONGI'], row['LATI']))
            win_pts[k].append((projected_point.x, projected_point.y))
            if args.fare_source == 'column':   # Fix 8 (option): the order's fare from the FARE column
                fee = float(row['FARE']) if (status == 2 and row.get('FARE') is not None) else 0.0
            else:
                fee = taxis.get_fee(id)
            win_order[k] = (taxis.get_dis(id), fee)   # state after the window's last row
        last_point = None
        for cnt in range(n_win):
            pts = win_pts[cnt]
            if not pts:
                last_point = None
                f.write(str(cnt) + ',' + str(id) + ',' + ',' + ',' + ',' + ',' + ',' + ',' + ',' + ',' + '\n')
                continue
            point_xy = Point(sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))
            point_lonlat = transform(project_inv, point_xy)
            # Fix 6: the zones are those of the window's mean point (the original used the window's
            # last raw GPS point, while the position written next to them is the mean point)
            hg2_id = ''
            hg5_id = ''
            hg10_id = ''
            for j in range(len(g2)):
                if point_xy.within(g2.loc[j].geometry):
                    hg2_id = int(g2.loc[j].id) - 2000
                    break
            for j in range(len(g5)):
                if point_xy.within(g5.loc[j].geometry):
                    hg5_id = int(g5.loc[j].id) - 5000
                    break
            for j in range(len(g10)):
                if point_xy.within(g10.loc[j].geometry):
                    hg10_id = int(g10.loc[j].id) - 10000
                    break
            dis = ''
            degree = ''
            if last_point != None:
                dis = point_xy.distance(last_point)
                if dis == 0:
                    degree = 0
                else:
                    x0 = last_point.x
                    y0 = last_point.y
                    x1 = point_xy.x
                    y1 = point_xy.y
                    val = (x1 - x0) / dis
                    if y1 >= y0:
                        degree = math.acos(val)
                    elif y1 < y0:
                        degree = math.pi + math.acos(-val)
            order_dis, order_fee = win_order[cnt]
            f.write(str(cnt)+','+str(id)+','+str(hg2_id)+','+str(hg5_id)+','+str(hg10_id)+','+str(point_lonlat.x)+','+str(point_lonlat.y)+','+str(dis)+','+str(degree)+','+str(order_dis)+','+str(order_fee)+'\n')
            last_point = point_xy

    conn.close()
    f.close()


    print('\n\nStep 2: finished\n')