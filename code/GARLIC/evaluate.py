# -*- coding: utf-8 -*-
# Added for the reproduction (the released code has no evaluation of a trained model).
# Scores a run saved by training_multicar.py --save-dir on the validation or test part.
#
# Error (primary) = the released code's "DDT Error Rate" (model_training.py):
#     torch.mean((action_preds - action_target) ** 2)
#   over the valid steps and both action values, i.e. mean of [(d' - d)^2 + (a' - a)^2] / 2 with
#   d = straight-line move / (2 * hg2_radius) capped at 1 and a = direction / 360 degrees. No unit
#   (squared label units). The paper reports "Error (km)"; the released code has no km metric.
# Error_km (secondary, ours): straight-line km between the predicted and the true end point of the
#   move (vector of length d * 2 * hg2_radius / 1000 km in direction a * 360 degrees).
# References without a model, on exactly the same steps: "stay" (no move: d = 0, a = the mean training
#   direction value, which the code's formula still scores) and "repeat" (the previous step's move).
# No information from the scored part enters the inputs: the states up to step t, and as
# return-to-go the car's mean training return-to-go (the true future rewards are not used).
import argparse
import contextlib
import io
import json
import math
import os
import sys

import numpy as np
import torch

from config import parser
from model.DSEmb.graphbase import NCModel
from model.RL.DDT_v2 import DDT
from model.RL.layers import Reward
from utils.data_utils import DS_data
from utils.repro_train import VIEWS, load_cars, graph_embeddings, reward_probability, returns_to_go

ap = argparse.ArgumentParser()
ap.add_argument('--run-dir', required=True)
ap.add_argument('--epoch', type=int, required=True)
ap.add_argument('--part', choices=['val', 'test'], required=True)
ap.add_argument('--save-predictions', action='store_true')
ap.add_argument('--slow', action='store_true', help='full state vectors in every window (to check the speed-up)')
ap.add_argument('--diag-rtg', choices=['mean', 'true', 'zero'], default='mean',
                help='diagnosis only: return-to-go input in the scored part (mean = the normal, leak-free setting; '
                     'true = computed from the true future rewards, which uses information from the future; zero)')
ap.add_argument('--diag-actions', choices=['zero', 'true', 'true_keep_last'], default='zero',
                help='diagnosis only: action tokens of the window. zero = all zeros (used for the reported results); '
                     'true = the true earlier moves of the window (as in training and as the DT baseline gets them), '
                     'the token of the predicted step set to zero; true_keep_last = also keep the predicted step\'s own '
                     'token, to check that the causal mask hides it (predictions must equal "true")')
ea = ap.parse_args()
info = json.load(open(os.path.join(ea.run_dir, 'run_info.json')))
args = parser.parse_args([])
for k, v in info.items():
    if hasattr(args, k) and k not in ('device',):
        setattr(args, k, v)
args.cuda, args.device = -1, torch.device('cpu')
args.multigraph_adj, args.multigraph_fea = './' + 'data/hangzhou/adjlist.pkl', './' + 'data/hangzhou/fealist.pkl'
torch.manual_seed(0)
views = info['views']
use = [v in views for v in VIEWS]
steps, n_tr, n_va, n_te = info['steps_per_day'], info['n_train'], info['n_val'], info['n_test']
lo = n_tr if ea.part == 'val' else n_tr + n_va
hi = lo + (n_va if ea.part == 'val' else n_te)
L = args.max_len
h0 = max(0, lo - (L - 1))

DSDATA = DS_data(args)
args.n_nodes, args.feat_dim = DSDATA.fea_G2.shape[1], DSDATA.fea_G2.shape[2]
adjs, feas = DSDATA.get_adj(), DSDATA.get_all_fea()
cars = load_cars('./data/hangzhou/one_traj/%d.pkl', info['max_car_num'])
ck = torch.load(os.path.join(ea.run_dir, 'checkpoint_epoch%03d.pt' % ea.epoch), map_location='cpu')
model_G = [NCModel(args) for _ in VIEWS]
for m, k in zip(model_G, ['G2', 'G5', 'G10']):
    m.load_state_dict(ck[k])
    m.eval()
model_r = Reward(info['in_dim'], args.dim, info['out_dim'], batch_size=args.batch_size)
model_r.load_state_dict(ck['reward'])
model_r.eval()
model = DDT(state_dim=info['num_state'], act_dim=2, max_length=L, max_ep_len=max(150, steps), hidden_size=args.dim,
            n_layer=args.num_layers, n_head=args.n_heads, n_inner=4 * args.dim, activation_function=args.act_gpt,
            n_positions=256, resid_pdrop=args.dropout, attn_pdrop=args.dropout)
model.load_state_dict(ck['ddt'])
model.eval()
# graph embeddings only for the rows needed (each step's embedding depends only on its own features)
emb = graph_embeddings([m for m, u in zip(model_G, use) if u], [f[h0:hi] for f, u in zip(feas, use) if u],
                       [a for a, u in zip(adjs, use) if u], hi - h0)
SCALE_KM = 2 * args.hg2_radius / 1000.0


class RowLookup(torch.nn.Module):
    """Speed-up with the same numbers: embed_state is a Linear layer applied to every token on its own,
    so it is applied once per row and the windows carry row numbers (checked against --slow)."""
    def __init__(self, table):
        super().__init__()
        self.table = table

    def forward(self, rows):
        return self.table[rows[..., 0].long()]


embed_state = model.embed_state
model.predict_state = torch.nn.Identity()       # unused head (its output is not used)
train_deg = []
rows_out = []
with torch.no_grad():
    for c, car in enumerate(cars):
        data, label, fare = (torch.tensor(car[k]) for k in ('data', 'label', 'reward'))
        max_fee = max(1.0, float(fare[:n_tr].max()))
        p = reward_probability(model_r, data[:n_tr], label[:n_tr], c)
        Gtr = returns_to_go(p, fare[:n_tr], args.reward_alpha, args.reward_gamma, max_fee)
        G = torch.full((hi,), float(Gtr.mean()))
        G[:n_tr] = Gtr                               # context rows inside the training period
        if ea.diag_rtg == 'true':                    # diagnosis only (uses future rewards)
            G = returns_to_go(reward_probability(model_r, data[:hi], label[:hi], c), fare[:hi], args.reward_alpha,
                              args.reward_gamma, max_fee)
        elif ea.diag_rtg == 'zero':
            G[n_tr:] = 0.0
        valid_tr = label[:n_tr, 2] >= 0
        train_deg.append(label[:n_tr][valid_tr, 1])
        X = torch.cat([data[h0:hi], emb], 1)
        if not ea.slow:
            table = torch.cat([embed_state(X[a:a + 512]) for a in range(0, len(X), 512)] + [embed_state(torch.zeros(1, X.shape[1]))])
            model.embed_state = RowLookup(table)
        pad_row = float(hi - h0)
        preds = []
        for a in range(lo, hi, 128):
            S, A, R, T, M = [], [], [], [], []
            for u in range(a, min(hi, a + 128)):
                idx = torch.arange(max(h0, u - L + 1), u + 1)
                pad = L - len(idx)
                if ea.slow:
                    S.append(torch.cat([torch.zeros(pad, X.shape[1]), X[idx - h0]]))
                else:
                    S.append(torch.cat([torch.full((pad,), pad_row), (idx - h0).float()]).view(-1, 1))
                if ea.diag_actions == 'zero':
                    A.append(torch.zeros(L, 2))
                else:   # earlier moves of the window are past information at step u (label k = move k -> k+1, k < u)
                    acts = label[idx, :2].clone()
                    if ea.diag_actions == 'true':
                        acts[-1] = 0.0
                    A.append(torch.cat([torch.zeros(pad, 2), acts]))
                R.append(torch.cat([torch.zeros(pad), G[idx]]).view(-1, 1))
                T.append(torch.cat([torch.zeros(pad, dtype=torch.long), idx % steps]))
                M.append(torch.cat([torch.zeros(pad), torch.ones(len(idx))]))
            with contextlib.redirect_stdout(io.StringIO()):   # DDT_v2.forward prints tensor shapes
                _, ap_, _ = model(torch.stack(S), torch.stack(A), torch.stack(R), torch.stack(T), attention_mask=torch.stack(M))
            preds.append(ap_[:, -1])
        model.embed_state = embed_state
        pred = torch.cat(preds)
        true = label[lo:hi, :2]
        valid = label[lo:hi, 2] >= 0
        prev = label[lo - 1:hi - 1]
        prev_ok = prev[:, 2] >= 0
        rows_out.append(dict(pred=pred[valid], true=true[valid], prev=prev[valid, :2], prev_ok=prev_ok[valid], car=c))
deg_mean = float(torch.cat(train_deg).mean())
pred = torch.cat([r['pred'] for r in rows_out])
true = torch.cat([r['true'] for r in rows_out])
prev = torch.cat([r['prev'] for r in rows_out])
prev_ok = torch.cat([r['prev_ok'] for r in rows_out])
stay = torch.stack([torch.zeros(len(true)), torch.full((len(true),), deg_mean)], 1)
repeat = torch.where(prev_ok[:, None], prev, stay)


def code_error(p, t):
    return float(torch.mean((p - t) ** 2))


def km_error(p, t):
    def vec(x):
        d = x[:, 0].clamp(min=0) * SCALE_KM
        th = x[:, 1] * 2 * math.pi
        return torch.stack([d * torch.cos(th), d * torch.sin(th)], 1)
    return float((vec(p) - vec(t)).norm(dim=1).mean())


def geo(p, t):
    return float(torch.mean(torch.minimum(torch.minimum((p[:, 1] - t[:, 1]) ** 2, ((p[:, 1] + 1) - t[:, 1]) ** 2),
                                          (p[:, 1] - (t[:, 1] + 1)) ** 2) + (p[:, 0] - t[:, 0]) ** 2))


per_car = [code_error(r['pred'], r['true']) for r in rows_out if len(r['true'])]
res = dict(run_dir=ea.run_dir, epoch=ea.epoch, part=ea.part, rows=[lo, hi], steps=int(len(true)),
           error_code=code_error(pred, true), error_km=km_error(pred, true), geoloss=geo(pred, true),
           stay_error_code=code_error(stay, true), stay_error_km=km_error(stay, true),
           repeat_error_code=code_error(repeat, true), repeat_error_km=km_error(repeat, true),
           repeat_defined_share=float(prev_ok.float().mean()), per_car_error_code_p10_p50_p90=np.percentile(per_car, [10, 50, 90]).round(5).tolist(),
           true_move_km_mean=km_error(torch.stack([torch.zeros(len(true)), true[:, 1]], 1), true))
tag = ('' if ea.diag_rtg == 'mean' else '_rtg' + ea.diag_rtg) + ('' if ea.diag_actions == 'zero' else '_act' + ea.diag_actions)
json.dump(res, open(os.path.join(ea.run_dir, 'eval_%s_epoch%03d%s.json' % (ea.part, ea.epoch, tag)), 'w'), indent=1)
if ea.save_predictions:
    torch.save(dict(pred=pred, true=true, prev=prev, prev_ok=prev_ok, deg_mean=deg_mean),
               os.path.join(ea.run_dir, 'pred_%s_epoch%03d.pt' % (ea.part, ea.epoch)))
print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in res.items()}))
