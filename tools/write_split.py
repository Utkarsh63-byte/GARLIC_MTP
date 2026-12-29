"""Write WORK/split.json (rows of the 6:3:1 time split) with the same rule as training_multicar.py."""
import json, pickle, sys
sys.path.insert(0, sys.argv[1])
from utils.repro_train import split_rows
w = sys.argv[1]
r = pickle.load(open(w + '/data/hangzhou/one_traj/0.pkl', 'rb'))
steps, rows = r[0]['data'].shape[0], sum(x['data'].shape[0] for x in r)
n_tr, n_va, n_te = split_rows(rows, steps, [0.6, 0.3, 0.1])
json.dump(dict(steps_per_day=steps, n_rows=rows, n_train=n_tr, n_val=n_va, n_test=n_te, hg2_radius=float(sys.argv[2])), open(w + '/split.json', 'w'), indent=1)
print(open(w + '/split.json').read())
