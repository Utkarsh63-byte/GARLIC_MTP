"""Paper baselines with public code, adapted to the GARLIC task (offline prediction of each vehicle's next move).

Public code used unchanged for the algorithms (only imported):
  TD3+BC : github.com/sfujim/TD3_BC (authors' code, TD3_BC.py), default hyperparameters of its main.py
  CQL    : github.com/corl-team/CORL algorithms/offline/cql.py (single-file PyTorch CQL), defaults of its TrainConfig
  DT     : github.com/kzl/decision-transformer gym/decision_transformer/models (authors' code), defaults of its experiment.py
Adaptation (the same for all three, recorded in the report):
  - data: the processed GARLIC files of the dataset (the same 50 cars, steps, split and targets as GARLIC)
  - state: the car's own features (zone bits + 60 GeoHash bits) + the raw multiview graph features
    (demand and supply of every zone of the 2, 5 and 10 km views); no graph network
  - action: GARLIC's target [distance / (2 x hg2_radius), direction / 360 deg] mapped to [-1, 1]
  - reward: the car's fare at the step / its maximum training fare (the fare part of GARLIC's reward)
  - episodes: one per car and day (a 4-hour Manhattan day is one episode); invalid steps skipped
  - no environment: training is offline only; scores are on the validation / test steps, with the same
    Error formula and reference guesses as evaluate.py; DT is given the car's mean training return-to-go
Usage: python run_baseline.py METHOD WORK_DIR OUT_DIR SEED STEPS [EVALS]
"""
import importlib.util
import json
import math
import os
import pickle
import random
import sys
import time
import types

import numpy as np
import torch
import torch.nn.functional as F

method, work, out, seed, n_steps = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
n_evals = int(sys.argv[6]) if len(sys.argv) > 6 else 10
HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(out, exist_ok=True)
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
info = json.load(open(os.path.join(work, 'split.json')))           # rows of the split, steps per day, hg2_radius
steps, n_tr, n_va, n_te = info['steps_per_day'], info['n_train'], info['n_val'], info['n_test']
SCALE_KM = 2 * info['hg2_radius'] / 1000.0

# ------------------------------------------------------------------ data
fea = pickle.load(open(os.path.join(work, 'data/hangzhou/fealist.pkl'), 'rb'))
G = np.concatenate([np.asarray(f, np.float32).reshape(len(f), -1) for f in fea], 1)   # rows x (2 * zones)
cars = []
for c in range(50):
    recs = sorted(pickle.load(open(os.path.join(work, 'data/hangzhou/one_traj/%d.pkl' % c), 'rb')), key=lambda r: r.get('date', ''))
    d = np.concatenate([r['data'] for r in recs]).astype(np.float32)
    lab = np.concatenate([r['label'] for r in recs]).astype(np.float32)
    rew = np.concatenate([r['reward'] for r in recs]).astype(np.float32)
    cars.append(dict(state=np.concatenate([d, G], 1), label=lab, fare=rew / max(1.0, rew[:n_tr].max())))
S_DIM = cars[0]['state'].shape[1]
train_states = np.concatenate([c['state'][:n_tr][c['label'][:n_tr, 2] >= 0] for c in cars])
mean, std = train_states.mean(0), train_states.std(0) + 1e-3           # state normalisation (TD3+BC and CQL defaults)
for c in cars:
    c['nstate'] = (c['state'] - mean) / std
    c['act'] = np.clip(c['label'][:, :2] * 2 - 1, -1, 1)


def transitions():
    S, A, R, S2, D = [], [], [], [], []
    for c in cars:
        for t in range(n_tr):
            if c['label'][t, 2] < 0:
                continue
            last = (t + 1) % steps == 0 or t + 1 >= n_tr
            S.append(c['nstate'][t])
            A.append(c['act'][t])
            R.append(c['fare'][t])
            S2.append(c['nstate'][t if last else t + 1])
            D.append(1.0 if last else 0.0)
    return [np.array(x, np.float32) for x in (S, A, R, S2, D)]


def scored_steps(part):
    lo = n_tr if part == 'val' else n_tr + n_va
    hi = lo + (n_va if part == 'val' else n_te)
    return lo, hi


deg_mean = float(np.concatenate([c['label'][:n_tr][c['label'][:n_tr, 2] >= 0, 1] for c in cars]).mean())


def metrics(pred_fn, part):
    lo, hi = scored_steps(part)
    P, T, Pr, Ok = [], [], [], []
    for ci, c in enumerate(cars):
        valid = np.where(c['label'][lo:hi, 2] >= 0)[0] + lo
        if not len(valid):
            continue
        P.append(pred_fn(ci, valid))
        T.append(c['label'][valid, :2])
        Pr.append(c['label'][valid - 1, :2])
        Ok.append(c['label'][valid - 1, 2] >= 0)
    p, t, pr, ok = (np.concatenate(x) for x in (P, T, Pr, Ok))
    stay = np.stack([np.zeros(len(t)), np.full(len(t), deg_mean)], 1)
    rep = np.where(ok[:, None], pr, stay)

    def code(a):
        return float(np.mean((a - t) ** 2))

    def km(a):
        v = lambda x: np.stack([np.clip(x[:, 0], 0, None) * SCALE_KM * np.cos(x[:, 1] * 2 * math.pi),
                                np.clip(x[:, 0], 0, None) * SCALE_KM * np.sin(x[:, 1] * 2 * math.pi)], 1)
        return float(np.linalg.norm(v(a) - v(t), axis=1).mean())
    return dict(steps=int(len(t)), error_code=code(p), error_km=km(p), stay_error_code=code(stay), stay_error_km=km(stay),
                repeat_error_code=code(rep), repeat_error_km=km(rep))


def to_label(a):
    return np.clip((np.asarray(a) + 1) / 2, 0, 1)


# ------------------------------------------------------------------ methods
class _Stub(types.ModuleType):
    # stand-in for packages the public files import at the top but this task never uses (d4rl, gym, wandb, pyrallis)
    def __getattr__(self, name):
        return object


def load_module(name, path, stubs=()):
    for s in stubs:
        sys.modules.setdefault(s, _Stub(s))
    if 'pyrallis' in stubs:
        sys.modules['pyrallis'].wrap = lambda *a, **k: (lambda f: f)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


if method in ('td3bc', 'cql'):
    S, A, R, S2, D = transitions()
    tens = [torch.tensor(x) for x in (S, A, R[:, None], S2, D[:, None])]
    if method == 'td3bc':
        mod = load_module('TD3_BC', os.path.join(HERE, 'src/TD3_BC/TD3_BC.py'))
        agent = mod.TD3_BC(state_dim=S_DIM, action_dim=2, max_action=1.0)    # defaults of main.py

        class Buffer:                                                         # same sampling as TD3_BC/utils.py
            def sample(self, batch_size):
                i = np.random.randint(0, len(S), size=batch_size)
                return tens[0][i], tens[1][i], tens[3][i], tens[2][i], 1 - tens[4][i]
        buf = Buffer()
        step_fn = lambda: agent.train(buf, 256)
        act = lambda x: agent.actor(torch.tensor(x, dtype=torch.float32)).detach().numpy()
    else:
        mod = load_module('cql_corl', os.path.join(HERE, 'src/CORL/algorithms/offline/cql.py'), stubs=('d4rl', 'gym', 'pyrallis', 'wandb'))
        cfg = mod.TrainConfig(device='cpu')
        c1 = mod.FullyConnectedQFunction(S_DIM, 2, cfg.orthogonal_init, cfg.q_n_hidden_layers)
        c2 = mod.FullyConnectedQFunction(S_DIM, 2, cfg.orthogonal_init)
        actor = mod.TanhGaussianPolicy(S_DIM, 2, 1.0, log_std_multiplier=cfg.policy_log_std_multiplier, orthogonal_init=cfg.orthogonal_init)
        agent = mod.ContinuousCQL(critic_1=c1, critic_2=c2, critic_1_optimizer=torch.optim.Adam(c1.parameters(), cfg.qf_lr),
                                  critic_2_optimizer=torch.optim.Adam(c2.parameters(), cfg.qf_lr), actor=actor,
                                  actor_optimizer=torch.optim.Adam(actor.parameters(), cfg.policy_lr), discount=cfg.discount,
                                  soft_target_update_rate=cfg.soft_target_update_rate, device='cpu', target_entropy=-2.0,
                                  alpha_multiplier=cfg.alpha_multiplier, use_automatic_entropy_tuning=cfg.use_automatic_entropy_tuning,
                                  backup_entropy=cfg.backup_entropy, policy_lr=cfg.policy_lr, qf_lr=cfg.qf_lr, bc_steps=cfg.bc_steps,
                                  target_update_period=cfg.target_update_period, cql_n_actions=cfg.cql_n_actions,
                                  cql_importance_sample=cfg.cql_importance_sample, cql_lagrange=cfg.cql_lagrange,
                                  cql_target_action_gap=cfg.cql_target_action_gap, cql_temp=cfg.cql_temp, cql_alpha=cfg.cql_alpha,
                                  cql_max_target_backup=cfg.cql_max_target_backup, cql_clip_diff_min=cfg.cql_clip_diff_min,
                                  cql_clip_diff_max=cfg.cql_clip_diff_max)

        def step_fn():
            i = np.random.randint(0, len(S), size=cfg.batch_size)
            agent.train([tens[0][i], tens[1][i], tens[2][i], tens[3][i], tens[4][i]])

        def act(x):
            with torch.no_grad():
                return actor(torch.tensor(x, dtype=torch.float32), deterministic=True)[0].numpy()
    pred_fn = lambda ci, idx: to_label(act(cars[ci]['nstate'][idx]))
elif method == 'dt':
    sys.path.insert(0, os.path.join(HERE, 'src/decision-transformer/gym'))
    # compatibility only: trajectory_gpt2.py passes tokenizer_class= to a transformers decorator that is
    # called processor_class= in transformers 4.24 (the GARLIC environment); nothing else is changed
    import decision_transformer.models  # noqa: F401
    _src = open(os.path.join(HERE, 'src/decision-transformer/gym/decision_transformer/models/trajectory_gpt2.py')).read()
    _m = types.ModuleType('decision_transformer.models.trajectory_gpt2')
    exec(compile(_src.replace('tokenizer_class=', 'processor_class='), 'trajectory_gpt2.py', 'exec'), _m.__dict__)
    sys.modules['decision_transformer.models.trajectory_gpt2'] = _m
    from decision_transformer.models.decision_transformer import DecisionTransformer
    K, RTG_SCALE = 20, 100.0                                    # experiment.py defaults: K = 20; scale as for its tasks
    model = DecisionTransformer(state_dim=S_DIM, act_dim=2, max_length=K, max_ep_len=max(1000, steps), hidden_size=128,
                                n_layer=3, n_head=1, n_inner=4 * 128, activation_function='relu', n_positions=1024,
                                resid_pdrop=0.1, attn_pdrop=0.1, n_ctx=1024)   # n_ctx: compatibility (older GPT2Config name)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / 10000, 1))
    for c in cars:                                              # undiscounted return-to-go within each day (episode)
        rtg = np.zeros(len(c['fare']), np.float32)
        for d0 in range(0, n_tr, steps):
            d1 = min(d0 + steps, n_tr)
            rtg[d0:d1] = np.cumsum(c['fare'][d0:d1][::-1])[::-1]
        c['rtg'] = rtg
        c['rtg_mean'] = float(rtg[:n_tr].mean())
    starts = [(ci, t) for ci, c in enumerate(cars) for t in range(n_tr) if c['label'][t, 2] >= 0]

    def window(ci, t_end, rtg_fn, lo_limit):
        c = cars[ci]
        idx = np.arange(max(lo_limit, t_end - K + 1), t_end + 1)
        pad = K - len(idx)
        s = np.concatenate([np.zeros((pad, S_DIM)), c['nstate'][idx]])
        a = np.concatenate([np.full((pad, 2), -10.0), c['act'][idx]])
        a[-1] = 0.0                                              # the action of the last step is the target (not attended)
        r = np.concatenate([np.zeros(pad), rtg_fn(c, idx)]) / RTG_SCALE
        tt = np.concatenate([np.zeros(pad), idx % steps])
        m = np.concatenate([np.zeros(pad), np.ones(len(idx))])
        y = np.concatenate([np.zeros((pad, 2)), c['act'][idx]])
        ok = np.concatenate([np.zeros(pad), (c['label'][idx, 2] >= 0)])
        return s, a, r, tt, m, y, ok

    def step_fn():
        model.train()
        B = [window(ci, t, lambda c, idx: c['rtg'][idx], (t // steps) * steps)
             for ci, t in (starts[i] for i in np.random.randint(0, len(starts), 64))]
        s, a, r, tt, m, y, ok = (torch.tensor(np.stack(x), dtype=torch.float32) for x in zip(*B))
        a_in = torch.where(a < -5, torch.zeros_like(a), a)
        _, ap, _ = model(s, a_in, None, r[..., None], tt.long(), attention_mask=m)
        keep = (m > 0) & (ok > 0)
        loss = F.mse_loss(ap[keep], y[keep])                     # SequenceTrainer: MSE on the actions
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), .25)
        opt.step()
        sched.step()

    def pred_fn(ci, idx):
        model.eval()
        out_ = []
        with torch.no_grad():
            for a0 in range(0, len(idx), 256):
                # return-to-go input: the car's mean training return-to-go (no information from the scored part)
                B = [window(ci, t, lambda c, ii: np.full(len(ii), c['rtg_mean']), (t // steps) * steps) for t in idx[a0:a0 + 256]]
                s, a, r, tt, m, y, ok = (torch.tensor(np.stack(x), dtype=torch.float32) for x in zip(*B))
                a_in = torch.where(a < -5, torch.zeros_like(a), a)
                _, ap, _ = model(s, a_in, None, r[..., None], tt.long(), attention_mask=m)
                out_.append(ap[:, -1].numpy())
        return to_label(np.concatenate(out_))
else:
    raise SystemExit('unknown method')

# ------------------------------------------------------------------ train, select on validation, test
log = []
best = None
t0 = time.time()
every = max(1, n_steps // n_evals)
for it in range(1, n_steps + 1):
    step_fn()
    if it % every == 0 or it == n_steps:
        v = metrics(pred_fn, 'val')
        log.append(dict(step=it, val_error_code=v['error_code'], val_error_km=v['error_km'], seconds=round(time.time() - t0)))
        print(json.dumps(log[-1]), flush=True)
        if best is None or v['error_code'] < best[0]:
            best = (v['error_code'], it, metrics(pred_fn, 'test'))
last_test = metrics(pred_fn, 'test')
res = dict(method=method, seed=seed, steps=n_steps, state_dim=S_DIM, val_curve=log, best_val_step=best[1],
           best_val_error_code=best[0], test_at_best_val=best[2], test_at_last=last_test, seconds=round(time.time() - t0))
json.dump(res, open(os.path.join(out, 'result.json'), 'w'), indent=1)
print('done', json.dumps(dict(best_step=best[1], test=best[2])))
