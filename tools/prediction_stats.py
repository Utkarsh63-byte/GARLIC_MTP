"""Describe the predicted moves saved by evaluate.py --save-predictions (read-only).
Usage: python prediction_stats.py PRED_FILE [PRED_FILE ...]  -> one JSON line per file"""
import json
import math
import sys

import numpy as np
import torch

for path in sys.argv[1:]:
    d = torch.load(path)
    p, t = d['pred'].numpy().astype(float), d['true'].numpy().astype(float)
    ang = lambda x: x[:, 1] * 2 * math.pi
    diff = np.abs(np.angle(np.exp(1j * (ang(p) - ang(t)))))             # circular difference, 0..pi
    moving = t[:, 0] > 0.025                                               # true move longer than 100 m (0.025 x 4 km)
    R = np.abs(np.mean(np.exp(1j * ang(p))))                               # 1 = every prediction points the same way
    q = lambda x: [round(float(v), 4) for v in np.percentile(x, [10, 50, 90])]
    print(json.dumps(dict(file=path, steps=int(len(t)),
                          pred_distance_label_p10_p50_p90=q(p[:, 0]), true_distance_label_p10_p50_p90=q(t[:, 0]),
                          pred_direction_label_p10_p50_p90=q(p[:, 1]), true_direction_label_p10_p50_p90=q(t[:, 1]),
                          pred_direction_concentration_0to1=round(float(R), 4),
                          share_within_45deg_of_true_direction_moving_steps=round(float((diff[moving] < math.pi / 4).mean()), 4),
                          chance_level_45deg=0.25)))
