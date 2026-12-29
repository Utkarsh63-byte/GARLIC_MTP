# -*- coding: utf-8 -*-
# Added for the reproduction (not part of the authors' code): helpers used by the fixed
# training_multicar.py, by evaluate.py and by the baselines. Each function names the fix it belongs to.
import json
import os
import pickle as pkl
import random

import numpy as np
import torch

VIEWS = ('2', '5', '10')          # the three graph views of the released code: hg2, hg5, hg10


def set_seed(seed):
    """Addition: the released code sets no random seed."""
    if seed is None or seed < 0:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def parse_views(text):
    """Addition (for the multiview ablation): which of the views 2, 5, 10 (km) are used."""
    views = tuple(v.strip() for v in str(text).split(',') if v.strip())
    assert views and all(v in VIEWS for v in views), '--views must be a subset of 2,5,10'
    return views


def load_cars(path_fmt, n_cars):
    """Per car: all its records (days) in date order, concatenated. Returns lists of numpy arrays."""
    out = []
    for c in range(n_cars):
        recs = pkl.load(open(path_fmt % c, 'rb'))
        recs = sorted(recs, key=lambda r: r.get('date', ''))
        out.append(dict(data=np.concatenate([r['data'] for r in recs]).astype(np.float32),
                        label=np.concatenate([r['label'] for r in recs]).astype(np.float32),
                        reward=np.concatenate([r['reward'] for r in recs]).astype(np.float32),
                        steps_per_record=recs[0]['data'].shape[0], n_records=len(recs)))
    return out


def split_rows(n_rows, steps_per_day, split):
    """Addition (arXiv App. A: train/val/test 6:3:1 in time order). With several days the split is in
    whole days; with one day (Manhattan, 4 hours) it is in time steps."""
    n_days = n_rows // steps_per_day
    unit, n = (steps_per_day, n_days) if n_days > 1 else (1, n_rows)
    n_tr = int(round(n * split[0]))
    n_va = int(round(n * split[1]))
    return n_tr * unit, n_va * unit, n_rows - (n_tr + n_va) * unit


@torch.no_grad()
def graph_embeddings(models, feas, adjs, rows, chunk=16):
    """Speed-up, same values: the graph embedding of every time step, once per epoch. The released
    code called encode() for each step of each window (64 x 50 x 3 calls per update); the graph models
    are in eval mode there and the output is detached, so each step's embedding is the same all epoch."""
    out = []
    for a in range(0, rows, chunk):
        b = min(rows, a + chunk)
        out.append(torch.cat([m.encode(f[a:b], adj).reshape(b - a, -1) for m, f, adj in zip(models, feas, adjs)], 1))
    return torch.cat(out, 0)


@torch.no_grad()
def reward_probability(model_r, data, label, car_class):
    """Fix (reward): p_t = softmax probability that the step belongs to this car (paper Eq. 4-6). The
    released code used the raw output score pred[carid]. As in the released code, the GRU is applied
    to each step on its own (sequence length 1)."""
    x = torch.cat([data, label], 1).float().unsqueeze(1)
    logits, _ = model_r(x, model_r.init_hidden(x.shape[0]))
    return torch.softmax(logits, 1)[:, car_class]


def returns_to_go(p, fare, alpha, gamma, max_fee):
    """Fix (reward): r_t = alpha * p_t + (1 - alpha) * fare_t / MAX_FEE, R_t = r_t + gamma * R_{t+1}.
    The released code fixed the weights in the code (0.05 on the fare, so alpha = 0.95); the paper
    uses alpha = 0.67. The fare term stays as in the code (fare / MAX_FEE), not the paper's
    sigmoid(W_fare * sum of future fares), because the paper does not say how W_fare is trained."""
    max_fee = float(max_fee) if float(max_fee) > 0 else 1.0
    r = (alpha * p + (1 - alpha) * (fare.float() / max_fee)).tolist()
    out, R = [0.0] * len(r), 0.0
    for i in range(len(r) - 1, -1, -1):
        R = r[i] + gamma * R
        out[i] = R
    return torch.tensor(out, dtype=torch.float32)


def sample_windows(data, label, G, emb, lo, hi, batch_size, max_len, steps_per_day):
    """Fix (windows): one random window of up to max_len steps per batch item, starting anywhere in
    [lo, hi). The released code drew one start per car per epoch (so the 64 items were copies of one
    window) and, in training_multicar.py, only from the first day (T_MAX = 144).
    Returns states, action vectors, target classes, returns-to-go, time-of-day index, attention mask
    and target mask (attention mask and a valid target: Fix, invalid targets are not trained on)."""
    S, A, C, R, T, M, V = [], [], [], [], [], [], []
    for _ in range(batch_size):
        t0 = random.randint(lo, hi - 1)
        idx = torch.arange(t0, min(t0 + max_len, hi))
        n, pad = len(idx), max_len - len(idx)
        st = torch.cat([data[idx], emb[idx]], 1)
        S.append(torch.cat([st, st.new_zeros(pad, st.shape[1])]))
        A.append(torch.cat([label[idx, :2], torch.zeros(pad, 2)]))
        C.append(torch.cat([label[idx, 2], torch.full((pad,), -1.0)]))
        R.append(torch.cat([G[idx].view(-1, 1), torch.zeros(pad, 1)]))
        T.append(torch.cat([idx % steps_per_day, torch.zeros(pad, dtype=torch.long)]))
        M.append(torch.cat([torch.ones(n), torch.zeros(pad)]))
    S, A, C, R, T, M = (torch.stack(x) for x in (S, A, C, R, T, M))
    return S, A, C, R, T, M, (M > 0) & (C >= 0)


def save_checkpoint(save_dir, epoch, state, info):
    """Addition: the released scripts never saved the trained models. checkpoint_epochNNN.pt holds the
    models; checkpoint.pt (latest) also holds optimizer and schedule states."""
    os.makedirs(save_dir, exist_ok=True)
    models = {k: v for k, v in state.items() if not k.startswith('_')}
    torch.save(dict(models, epoch=epoch), os.path.join(save_dir, 'checkpoint_epoch%03d.pt' % epoch) + '.tmp')
    os.replace(os.path.join(save_dir, 'checkpoint_epoch%03d.pt' % epoch) + '.tmp',
               os.path.join(save_dir, 'checkpoint_epoch%03d.pt' % epoch))
    torch.save(dict(state, epoch=epoch), os.path.join(save_dir, 'checkpoint.pt.tmp'))
    os.replace(os.path.join(save_dir, 'checkpoint.pt.tmp'), os.path.join(save_dir, 'checkpoint.pt'))
    json.dump(dict(info, epoch=epoch), open(os.path.join(save_dir, 'run_info.json'), 'w'), indent=1, default=str)
