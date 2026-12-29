# -*- coding: utf-8 -*-
# @Time : 2024/4/4 10:45
# @Author : Anonymous
# @E-mail : anonymous@gmail.com
# @Site : 
# @project: vehicle_dispatch
# @File : 20.multi_days_data_combine.py
# @Software: PyCharm

import os
import numpy as np
import pickle as pkl
from config import parser

if __name__ == "__main__":
    args = parser.parse_args()

    # TODO: CHANGE DATE
    # Fix 14: the folder name was built from d (always 18) instead of day, so every "day" was
    # 18 Sep, and the month change was only right for 30-day months. Real dates now:
    # --combine-start YYYYMMDD, --combine-days N (defaults 20170918 and 13 = the original range).
    # Each record keeps its date. Steps per day follow --time-start/--time-end (Fix 8).
    # Rows padded to a full day get label class -1 (invalid) instead of zeros that look like
    # a real move (class 0).
    import datetime
    STEPS = int((args.time_end - args.time_start) / args.rebalance_time)
    first_day = datetime.datetime.strptime(str(args.combine_start), '%Y%m%d')
    adj_G2 = adj_G5 = adj_G10 = None
    fea_G2 = fea_G5 = fea_G10 = None
    pos_data_list, neg_data_list, total_data_list = [], [], []
    car_cnt = 0
    car_dict = {}

    def pad(data, date):
        n = data['data'].shape[0]
        assert n <= STEPS, 'more steps than the day has'
        tmp_data = np.r_[data['data'], np.zeros((STEPS - n, data['data'].shape[1]))]
        pad_label = np.zeros((STEPS - n, data['label'].shape[1]))
        pad_label[:, 2] = -1
        tmp_label = np.r_[data['label'], pad_label]
        tmp_reward = np.r_[data['reward'], np.zeros(STEPS - n)]
        return tmp_data, tmp_label, tmp_reward

    for cnt in range(args.combine_days):
        md_str = (first_day + datetime.timedelta(days=cnt)).strftime('%m%d')
        dir = '../' + 'data/preprocess/' + md_str + '/'
        f = open(dir + 'adjlist.pkl', 'rb')
        if cnt == 0:
            adj_G2, adj_G5, adj_G10 = pkl.load(f)
        else:
            tmp_adj_G2, tmp_adj_G5, tmp_adj_G10 = pkl.load(f)
            assert (tmp_adj_G2 == adj_G2).all()
            assert (tmp_adj_G5 == adj_G5).all()
            assert (tmp_adj_G10 == adj_G10).all()
        f.close()
        f = open(dir + 'fealist.pkl', 'rb')
        tmp = pkl.load(f)
        f.close()
        for k in range(3):
            assert len(tmp[k]) == STEPS
        if cnt == 0:
            fea_G2, fea_G5, fea_G10 = (np.asarray(x) for x in tmp)
        else:
            fea_G2 = np.r_[fea_G2, tmp[0]]
            fea_G5 = np.r_[fea_G5, tmp[1]]
            fea_G10 = np.r_[fea_G10, tmp[2]]
        for name, out in (('trajectory_pos.pkl', pos_data_list), ('trajectory_neg.pkl', neg_data_list)):
            f = open(dir + name, 'rb')
            tmp_list = pkl.load(f)
            f.close()
            for data in tmp_list:
                tmp_data, tmp_label, tmp_reward = pad(data, md_str)
                out.append({'id': data['id'], 'data': tmp_data, 'label': tmp_label, 'reward': tmp_reward, 'date': md_str})
                if data['id'] not in car_dict.keys():
                    car_dict[data['id']] = car_cnt
                    car_cnt += 1
                total_data_list.append({'id': car_dict[data['id']], 'data': tmp_data, 'label': tmp_label,
                                        'reward': tmp_reward, 'date': md_str})
    assert car_cnt <= args.max_car_num, 'more cars than max-car-num: use the same car list on all days (--car-list)'

    f = open('../' + args.multigraph_adj, 'wb')
    adj_list = adj_G2, adj_G5, adj_G10
    pkl.dump(adj_list, f)
    f.close()

    print('G2 fea shape:', len(fea_G2), 'x', fea_G2[0].shape)
    print('G5 fea shape:', len(fea_G5), 'x', fea_G5[0].shape)
    print('G10 fea shape:', len(fea_G10), 'x', fea_G10[0].shape)

    f = open('../' + args.multigraph_fea, 'wb')
    fea_list = fea_G2, fea_G5, fea_G10
    pkl.dump(fea_list, f)
    f.close()

    print('Positive data count:', len(pos_data_list))
    print('\tid:', pos_data_list[0]['id'], 'data shape:', pos_data_list[0]['data'].shape, 'label shape:',
          pos_data_list[0]['label'].shape, 'reward shape:', pos_data_list[0]['reward'].shape)
    print('Negative data count:', len(neg_data_list))
    print('\tid[0]:', neg_data_list[0]['id'], 'data shape:', neg_data_list[0]['data'].shape, 'label shape:',
          neg_data_list[0]['label'].shape, 'reward shape:', neg_data_list[0]['reward'].shape)
    print('Total data count:', len(total_data_list))
    print('\tid[0]:', total_data_list[0]['id'], 'data shape:', total_data_list[0]['data'].shape, 'label shape:',
          total_data_list[0]['label'].shape, 'reward shape:', total_data_list[0]['reward'].shape)

    print('car cnt max:', car_cnt)

    f = open('../' + args.trajectory_pos, 'wb')
    pkl.dump(pos_data_list, f)
    f.close()

    f = open('../' + args.trajectory_neg, 'wb')
    pkl.dump(neg_data_list, f)
    f.close()

    f = open('../' + args.trajectory_all, 'wb')
    pkl.dump(total_data_list, f)
    f.close()

    if not os.path.exists('../data/hangzhou/one_traj/'):
        os.mkdir('../data/hangzhou/one_traj/')
    for i in range(args.max_car_num):
        data_list = []
        for data in total_data_list:
            if data['id'] == i:
                data_list.append({'id': data['id'], 'data': data['data'], 'label': data['label'], 'reward': data['reward'], 'date': data['date']})
        f = open('../data/hangzhou/one_traj/' + str(i) + '.pkl', 'wb')
        pkl.dump(data_list, f)
        f.close()
