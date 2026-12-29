# -*- coding: utf-8 -*-
# @Time : 2023/5/8 16:35
# @Author : Xiao Han
# @E-mail : hahahenha@gmail.com
# @Site : 
# @project: vehicle_dispatch
# @File : pre_training_test.py
# @Software: PyCharm
#
# Reproduction: this file keeps the released structure (graph part, dynamic reward part, GPT part in
# every epoch) and fixes the problems listed below. Every change is marked "Fix T<n>".
#   T1  the GPT warm-up schedule was created but never stepped (learning rate stayed at 1e-6)
#   T2  graph and reward learning-rate schedules were stepped every batch instead of every epoch
#   T3  every batch held 64 copies of one window; T4 windows started only in the first day
#   T5  the reward used the raw output score as the probability, with the weights fixed in the
#       code (0.05 fare / 0.95 behaviour); now the softmax probability and --reward-alpha
#   T6  invalid targets (windows without GPS, padding, last step) were trained on
#   T7  reward batches smaller than --batch-size were skipped (the last batch of every epoch; all of
#       them when there are fewer records than 64, e.g. Manhattan's 50)
#   T8  the time-step embedding table had 150 rows, fewer than the 240 steps of a 4-hour, 1-minute day
#   T9  (additions) --split (6:3:1 in time order, arXiv App. A), --save-dir, --seed, --views (ablation),
#       --reward-idle-only (App. B: behaviour model trained on idle steps only), --resume-epoch
#   T10 (speed-up, same values) graph embeddings once per epoch instead of once per step of every window
import json
import logging
import os
import time

import numpy as np
import pickle as pkl
import torch
from tensorboardX import SummaryWriter
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset
from config import parser
from model.DSEmb.graphbase import NCModel
from model.RL.DDT_v2 import DDT
from model.RL.layers import Reward
from utils.clear_model_logs import clear
from utils.data_utils import DS_data
from utils.eval_utils import acc_f1
from utils.repro_train import (VIEWS, set_seed, parse_views, load_cars, split_rows, graph_embeddings,
                               reward_probability, returns_to_go, sample_windows, save_checkpoint)

if __name__ == "__main__":
    tmp_path = './'

    logging.getLogger().setLevel(logging.ERROR)

    args = parser.parse_args()
    if not args.resume_epoch:
        clear(tmp_path)

    args.log_dir = tmp_path + args.log_dir
    args.trajectory_pos = tmp_path + args.trajectory_pos
    args.trajectory_neg = tmp_path + args.trajectory_neg
    args.trajectory_all = tmp_path + args.trajectory_all
    args.multigraph_adj = tmp_path + args.multigraph_adj
    args.multigraph_fea = tmp_path + args.multigraph_fea

    args.device = torch.device("cpu")
    if args.cuda >= 0:
        args.device = torch.device("cuda:" + str(args.cuda))
    set_seed(args.seed)                                   # Fix T9
    views = parse_views(args.views)                       # Fix T9 (default 2,5,10 = original)
    use = [v in views for v in VIEWS]

    ID = 0
    # tensorboardX logbook
    Writer = SummaryWriter(args.log_dir + '/tensorboard/' + str(ID) + '/')

    # read data
    ## graph data ##
    DSDATA = DS_data(args)
    args.n_nodes = DSDATA.fea_G2.shape[1]
    args.feat_dim = DSDATA.fea_G2.shape[2]
    adjs = DSDATA.get_adj()
    feas = DSDATA.get_all_fea()
    ## trajectories of the 50 cars (one_traj/<car>.pkl, days in date order)
    cars = load_cars(tmp_path + 'data/hangzhou/one_traj/%d.pkl', args.max_car_num)
    steps = cars[0]['steps_per_record']
    n_rows = cars[0]['data'].shape[0]
    assert all(c['data'].shape[0] == n_rows for c in cars) and DSDATA.fea_G2.shape[0] == n_rows, \
        'cars and graph features must cover the same time steps'
    # Fix T9: split in time order (default: all rows are training rows = original)
    if args.split:
        fr = [float(x) for x in args.split.split(',')]
        n_tr, n_va, n_te = split_rows(n_rows, steps, fr)
    else:
        n_tr, n_va, n_te = n_rows, 0, 0
    print('rows: train %d, validation %d, test %d (steps per day %d)' % (n_tr, n_va, n_te, steps))
    DS_dataloader = DataLoader(Subset(DSDATA, range(n_tr)), batch_size=4, shuffle=True, num_workers=0)

    ## dynamic reward data: one record per car and day of the training period (a single 4-hour day:
    ## the training steps of that day). Fix T9: --reward-idle-only keeps only the car's idle (empty,
    ## no fare) steps with a position, front-padded with zeros (the GRU's last output is used).
    rec_x, rec_y = [], []
    for c, car in enumerate(cars):
        for r0 in range(0, n_tr, steps):
            r1 = min(r0 + steps, n_tr)
            x = np.concatenate([car['data'][r0:r1], car['label'][r0:r1]], 1)
            if args.reward_idle_only:
                keep = (car['reward'][r0:r1] == 0) & (car['data'][r0:r1].sum(1) > 0)
                x = np.concatenate([np.zeros((r1 - r0 - int(keep.sum()), x.shape[1]), np.float32), x[keep]])
            rec_x.append(x)
            rec_y.append(c)
    Traj_dataloader = DataLoader(TensorDataset(torch.tensor(np.stack(rec_x)), torch.tensor(rec_y)),
                                 batch_size=args.batch_size, shuffle=True)
    args.in_dim = rec_x[0].shape[1]
    args.out_dim = args.max_car_num
    args.avg = 'micro'

    args.num_state = int(cars[0]['data'].shape[1] + args.graph_dim * sum(a.shape[0] for a, u in zip(adjs, use) if u))
    args.num_ation = 2
    print('num state:', args.num_state)
    print('num ation:', args.num_ation)

    # define graph embedding model
    model_G = [NCModel(args) for _ in VIEWS]
    model_r = Reward(args.in_dim, args.dim, args.out_dim, batch_size=args.batch_size)
    model_ddt = DDT(state_dim=args.num_state,
                    act_dim=args.num_ation,
                    max_length=args.max_len,
                    max_ep_len=max(150, steps),  # Fix T8: was 150 (time-of-day index up to steps-1)
                    hidden_size=args.dim,
                    n_layer=args.num_layers,
                    n_head=args.n_heads,
                    n_inner=4 * args.dim,
                    activation_function=args.act_gpt,
                    n_positions=256,
                    resid_pdrop=args.dropout,
                    attn_pdrop=args.dropout,
                    )

    # define learning rate reduce frequency
    if not args.lr_reduce_freq:
        args.lr_reduce_freq = args.epochs

    # define optimizer
    opt_G = [torch.optim.Adam(params=m.parameters(), lr=args.lr, weight_decay=args.weight_decay) for m in model_G]
    opt_r = torch.optim.Adam(params=model_r.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    opt_ddt = torch.optim.Adam(params=model_ddt.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sch_G = [torch.optim.lr_scheduler.StepLR(o, step_size=int(args.lr_reduce_freq), gamma=float(args.gamma)) for o in opt_G]
    sch_r = torch.optim.lr_scheduler.StepLR(opt_r, step_size=int(args.lr_reduce_freq), gamma=float(args.gamma))
    sch_ddt = torch.optim.lr_scheduler.LambdaLR(opt_ddt, lambda steps_: min((steps_ + 1) / args.warm_steps, 1))

    # define loss function (GeoLoss, as released)
    CEloss = nn.CrossEntropyLoss()
    action_loss = lambda s_hat, a_hat, r_hat, s, a, r: torch.mean(
        torch.minimum(torch.minimum((a_hat[:, 1] - a[:, 1]) ** 2, ((a_hat[:, 1] + 1) - a[:, 1]) ** 2), (a_hat[:, 1] - (a[:, 1] + 1)) ** 2) + (a_hat[:, 0] - a[:, 0]) ** 2)

    names = ['G2', 'G5', 'G10']
    info = dict(vars(args), views=list(views), n_train=n_tr, n_val=n_va, n_test=n_te, steps_per_day=steps,
                n_rows=n_rows, n_cars=len(cars))
    first_ep, global_training_step = 0, 0
    if args.resume_epoch:                                  # Fix T9: continue a saved run exactly
        ck = torch.load(os.path.join(args.save_dir, 'checkpoint.pt'), map_location='cpu')
        assert ck['epoch'] == args.resume_epoch, 'checkpoint.pt is from another epoch'
        for k, m in zip(names, model_G):
            m.load_state_dict(ck[k])
        model_r.load_state_dict(ck['reward'])
        model_ddt.load_state_dict(ck['ddt'])
        for o, s, k in zip(opt_G, sch_G, names):
            o.load_state_dict(ck['_opt'][k])
            s.load_state_dict(ck['_sch'][k])
        opt_r.load_state_dict(ck['_opt']['reward'])
        sch_r.load_state_dict(ck['_sch']['reward'])
        opt_ddt.load_state_dict(ck['_opt']['ddt'])
        sch_ddt.load_state_dict(ck['_sch']['ddt'])
        first_ep, global_training_step = args.resume_epoch, ck['_step']
        if ck.get('_rng') is not None:
            torch.set_rng_state(ck['_rng'])
    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)
    epoch_log = open(os.path.join(args.save_dir, 'train_log.csv'), 'a') if args.save_dir else None
    for ep in range(first_ep, args.epochs):
        print('Epoch:', str(ep + 1).zfill(4))
        t_ep = time.time()

        # graph embedding part (only the views in use are trained)
        print('Graph embedding...')
        g_loss = []
        for i, batch in enumerate(DS_dataloader):
            for k in range(3):
                if not use[k]:
                    continue
                model_G[k].train()
                opt_G[k].zero_grad()
                emb_k = model_G[k].encode(batch[k], adjs[k])
                met = model_G[k].compute_metrics(emb_k, adjs[k], batch[3 + k])
                met['loss'].backward()
                if args.grad_clip is not None:
                    for param in model_G[k].parameters():
                        torch.nn.utils.clip_grad_norm_(param, float(args.grad_clip))
                opt_G[k].step()
                g_loss.append(float(met['loss']))
        for k in range(3):
            model_G[k].eval()
            sch_G[k].step()                                # Fix T2: once per epoch
        # Fix T10: embeddings of every training step at once (the graph models are fixed from here on)
        emb_all = graph_embeddings([m for m, u in zip(model_G, use) if u], [f[:n_tr] for f, u in zip(feas, use) if u],
                                   [a for a, u in zip(adjs, use) if u], n_tr)
        print('Graph embedding finished!')

        # dynamic reward part
        print('Dynamic reward function updating...')
        model_r.train()
        r_loss, r_acc = [], []
        for x, vid in Traj_dataloader:
            hidden = model_r.init_hidden(x.shape[0])          # Fix T7
            opt_r.zero_grad()
            pred, _ = model_r.forward(x.float(), hidden)
            loss = CEloss(pred, vid.long())
            loss.backward()
            if args.grad_clip is not None:
                for param in model_r.parameters():
                    torch.nn.utils.clip_grad_norm_(param, float(args.grad_clip))
            opt_r.step()
            acc, f1 = acc_f1(pred, vid.long(), average=args.avg)
            r_loss.append(float(loss))
            r_acc.append(acc)
            Writer.add_scalar('Dynamic Reward loss', float(loss), global_step=global_training_step)
        sch_r.step()                                       # Fix T2: once per epoch
        model_r.eval()
        print('Dynamic reward function updated!')

        # GPT-augmented policy part
        d_loss = []
        for carid in range(len(cars)):
            data = torch.tensor(cars[carid]['data'][:n_tr])
            label = torch.tensor(cars[carid]['label'][:n_tr])
            fare = torch.tensor(cars[carid]['reward'][:n_tr])
            max_fee = max(1.0, float(fare.max()))
            p = reward_probability(model_r, data, label, carid)                              # Fix T5
            Gt = returns_to_go(p, fare, args.reward_alpha, args.reward_gamma, max_fee)        # Fix T5
            for tt in range(args.update_freq):
                S, A, C, R, T, M, V = sample_windows(data, label, Gt, emb_all, 0, n_tr, args.batch_size,
                                                     args.max_len, steps)                     # Fix T3, T4
                state_preds, action_preds, reward_preds = model_ddt.forward(S, A, R, T, attention_mask=M)
                keep = V.reshape(-1)                                                          # Fix T6
                loss = action_loss(None, action_preds.reshape(-1, args.num_ation)[keep], None,
                                   None, A.reshape(-1, args.num_ation)[keep], None)
                opt_ddt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model_ddt.parameters(), .25)
                opt_ddt.step()
                sch_ddt.step()                                                                # Fix T1
                d_loss.append(float(loss))
                Writer.add_scalar('DDT loss:', float(loss), global_step=global_training_step)
                global_training_step += 1
        print('epoch %d: graph loss %.4f, reward loss %.4f (acc %.3f), DDT loss %.5f, lr %.2e, %.0f s'
              % (ep + 1, np.mean(g_loss) if g_loss else float('nan'), np.mean(r_loss), np.mean(r_acc), np.mean(d_loss),
                 sch_ddt.get_last_lr()[0], time.time() - t_ep), flush=True)
        if epoch_log:
            epoch_log.write('%d,%.6f,%.6f,%.6f,%.6f,%.0f\n' % (ep + 1, np.mean(g_loss) if g_loss else -1, np.mean(r_loss),
                                                               np.mean(r_acc), np.mean(d_loss), time.time() - t_ep))
            epoch_log.flush()
        if args.save_dir:                                  # Fix T9: save every epoch
            st = {'G2': model_G[0].state_dict(), 'G5': model_G[1].state_dict(), 'G10': model_G[2].state_dict(),
                  'reward': model_r.state_dict(), 'ddt': model_ddt.state_dict(),
                  '_opt': dict({k: o.state_dict() for k, o in zip(names, opt_G)}, reward=opt_r.state_dict(), ddt=opt_ddt.state_dict()),
                  '_sch': dict({k: s.state_dict() for k, s in zip(names, sch_G)}, reward=sch_r.state_dict(), ddt=sch_ddt.state_dict()),
                  '_step': global_training_step, '_rng': torch.get_rng_state()}
            save_checkpoint(args.save_dir, ep + 1, st, info)
