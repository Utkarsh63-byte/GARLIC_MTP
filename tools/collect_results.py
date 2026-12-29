"""Collect all run results into results/summary.json (read-only on the runs).
Error = the released code's formula (primary, 'error_code'); Error_km = our km version (secondary, 'error_km').
Claims are tested with both metrics."""
import glob
import json
import os
import re

import numpy as np

R = "/Users/utkarshpandey/Desktop/garlic_RL/repro_v2"
OUT = R + "/results"
os.makedirs(OUT, exist_ok=True)
PAPER_T1 = {"MT": (0.3517, 0.3929), "FTPEDEL": (0.3307, 0.3451), "TD3+BC": (0.3371, 0.3243), "CQL": (0.3125, 0.2368),
            "DT": (0.3051, 0.2573), "RLPD": (0.3213, 0.3004), "Latent offline RL": (0.3117, 0.2086), "SS-DT": (0.3048, 0.1843),
            "DGS": (0.4125, 0.1982), "A-RTRS": (0.3567, 0.1957), "GARLIC": (0.3044, 0.1582)}
PAPER_VIEWS = {"2": 0.53, "5": 0.45, "10": 0.44, "2,5,10": 0.16}        # read from Fig. 4(a), +-0.01 km
PAPER_ALPHA = {0.0: 0.46, 0.1: 0.46, 0.2: 0.45, 0.3: 0.45, 0.4: 0.41, 0.5: 0.33, 0.6: 0.23, 0.7: 0.20,
               0.8: 0.20, 0.9: 0.20, 1.0: 0.195}                       # read from the alpha figure, +-0.01 km
METRICS = ("error_code", "error_km")


def garlic_run(path):
    jt = open(path + "/job.txt").read() if os.path.exists(path + "/job.txt") else ""
    m = re.findall(r"best validation epoch (\d+)", jt)
    if not m:
        return None
    best = int(m[-1])
    vals = sorted(glob.glob(path + "/eval_val_epoch*.json"))
    curve = {int(re.search(r"epoch(\d+)", v).group(1)): json.load(open(v))["error_code"] for v in vals}
    last = max(curve)
    return dict(best=best, test=json.load(open(path + "/eval_test_epoch%03d.json" % best)),
                test_last=json.load(open(path + "/eval_test_epoch%03d.json" % last)), val_curve=curve)


def baseline_run(path):
    if not os.path.exists(path + "/result.json"):
        return None
    d = json.load(open(path + "/result.json"))
    return dict(best=d["best_val_step"], test=d["test_at_best_val"], test_last=d["test_at_last"], seconds=d["seconds"])


def agg(runs, key, which="test"):
    x = np.array([r[which][key] for r in runs])
    return dict(mean=float(x.mean()), std=float(x.std(ddof=1)) if len(x) > 1 else 0.0, n=int(len(x)), values=x.round(6).tolist())


def welch_p(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return None
    from scipy import stats
    return float(stats.ttest_ind(a, b, equal_var=False).pvalue)


summary = {}
for city in ("manhattan", "hangzhou"):
    groups = {}
    for d in sorted(glob.glob(R + "/runs/%s/*_s[0-9]" % city)):
        g = os.path.basename(d).rsplit("_s", 1)[0]
        if g.startswith("diag"):
            continue
        r = garlic_run(d) if g.startswith("garlic") else baseline_run(d)
        if r:
            groups.setdefault(g, []).append(r)
    S = {}
    for g, runs in groups.items():
        t0 = runs[0]["test"]
        S[g] = dict({m: agg(runs, m) for m in METRICS}, last={m: agg(runs, m, "test_last") for m in METRICS},
                    stay_error_code=t0["stay_error_code"], stay_error_km=t0["stay_error_km"],
                    repeat_error_code=t0["repeat_error_code"], repeat_error_km=t0["repeat_error_km"],
                    steps=t0["steps"], best=[r["best"] for r in runs], n=len(runs))
    summary[city] = S

claims = {}
for m in METRICS:
    C = {}
    for city in ("manhattan", "hangzhou"):
        S = summary.get(city, {})
        bl = {k: S[k] for k in ("td3bc", "cql", "dt") if k in S}
        if "garlic_main" in S and bl:
            g = S["garlic_main"][m]
            best = min(bl, key=lambda k: bl[k][m]["mean"])
            b = bl[best][m]
            C.setdefault("C1", {})[city] = dict(
                garlic=g["mean"], garlic_std=g["std"], n=g["n"], best_baseline=best, best_baseline_mean=b["mean"],
                best_baseline_std=b["std"], relative_gap=(b["mean"] - g["mean"]) / b["mean"], welch_p=welch_p(g["values"], b["values"]),
                garlic_beats_all=all(g["mean"] < bl[k][m]["mean"] for k in bl),
                stay=S["garlic_main"]["stay_" + m], repeat=S["garlic_main"]["repeat_" + m],
                garlic_beats_stay=g["mean"] < S["garlic_main"]["stay_" + m], garlic_beats_repeat=g["mean"] < S["garlic_main"]["repeat_" + m])
    if len(C.get("C1", {})) == 2:
        c1 = C["C1"]
        C["C1_holds"] = bool(c1["manhattan"]["garlic_beats_all"] and c1["hangzhou"]["garlic_beats_all"]
                             and c1["hangzhou"]["relative_gap"] > c1["manhattan"]["relative_gap"])
    S = summary.get("manhattan", {})
    multi = S.get("garlic_main_6ep") or S.get("garlic_main")
    views = {v: S.get("garlic_view%s" % v) for v in ("2", "5", "10")}
    if multi and all(views.values()):
        single = {v: dict(mean=views[v][m]["mean"], std=views[v][m]["std"], welch_p=welch_p(multi[m]["values"], views[v][m]["values"]),
                          relative_gap=(views[v][m]["mean"] - multi[m]["mean"]) / views[v][m]["mean"]) for v in views}
        # rule set before the runs: lower mean than every single view; significance (Welch p < 0.05) added afterwards
        C["C2"] = dict(multiview=multi[m]["mean"], multiview_std=multi[m]["std"], single=single,
                       holds=bool(all(multi[m]["mean"] < views[v][m]["mean"] for v in views)),
                       significant=bool(all(single[v]["welch_p"] is not None and single[v]["welch_p"] < 0.05 for v in views)))
    al = {round(0.1 * i, 1): S.get("garlic_alpha%.1f" % (0.1 * i)) for i in range(11)}
    if all(al.values()):
        mean = {a: al[a][m]["mean"] for a in al}
        std = {a: al[a][m]["std"] for a in al}
        total = mean[0.0] - mean[1.0]
        mid = mean[0.4] - mean[0.7]
        C["C3"] = dict(mean={str(a): v for a, v in mean.items()}, std={str(a): v for a, v in std.items()},
                       drop_0_4_to_0_7=mid, drop_0_to_1=total, max_seed_std=max(std.values()),
                       share_of_drop_in_0_4_0_7=(mid / total) if total else None,
                       holds=bool(total > 0 and mid > 0 and mid / total >= 0.5 and mid > 2 * max(std.values())))
    claims[m] = C
summary["claims"] = claims
summary["paper"] = dict(table1_error_km=PAPER_T1, fig4a_views=PAPER_VIEWS, alpha_curve={str(k): v for k, v in PAPER_ALPHA.items()})
json.dump(summary, open(OUT + "/summary.json", "w"), indent=1)
for city in ("manhattan", "hangzhou"):
    for g, v in sorted(summary.get(city, {}).items()):
        print(city, g, "n=%d" % v["n"], "code %.5f +- %.5f" % (v["error_code"]["mean"], v["error_code"]["std"]),
              "km %.4f +- %.4f" % (v["error_km"]["mean"], v["error_km"]["std"]), "| stay %.5f/%.4f repeat %.5f/%.4f" % (
                  v["stay_error_code"], v["stay_error_km"], v["repeat_error_code"], v["repeat_error_km"]), "best", v["best"])
