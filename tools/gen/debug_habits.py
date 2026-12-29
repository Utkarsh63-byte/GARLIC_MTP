"""Debug check: share of served pick-ups within 500 m of the serving driver's favourite places,
against the same share with shuffled drivers. Usage: python debug_habits.py manhattan|hangzhou RUN_DIR"""
import json
import sqlite3
import sys

import numpy as np
import pandas as pd
from pyproj import Transformer

city, run = sys.argv[1], sys.argv[2]
RAD = float(sys.argv[3]) if len(sys.argv) > 3 else 500.0
fwd = Transformer.from_crs("EPSG:4326", "EPSG:32618" if city == "manhattan" else "EPSG:32651", always_xy=True)
veh = {v["plate"]: v for v in json.load(open(run + "/vehicles.json"))}
o = pd.read_sql("select PLA_NO, PU_LONGI, PU_LATI from orders where SERVED = 1", sqlite3.connect(run + "/%s.sqlite" % city))
px, py = fwd.transform(o["PU_LONGI"].to_numpy(), o["PU_LATI"].to_numpy())


def share(plates):
    hit = []
    for p, x, y in zip(plates, px, py):
        f = np.array(veh[p]["favourites"])
        fx, fy = fwd.transform(f[:, 0], f[:, 1])
        hit.append((np.hypot(fx - x, fy - y) < RAD).any())
    return float(np.mean(hit))


rng = np.random.default_rng(0)
print("near own favourites:", round(share(o["PLA_NO"]), 3), "| shuffled drivers:", round(share(rng.permutation(o["PLA_NO"].to_numpy())), 3),
      "| pickups per driver:", round(len(o) / o["PLA_NO"].nunique(), 1))
