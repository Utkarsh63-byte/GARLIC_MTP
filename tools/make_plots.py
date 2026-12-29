"""Plots for the report from results/summary.json (black and grey only)."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

R = "/Users/utkarshpandey/Desktop/garlic_RL/repro_v2"
S = json.load(open(R + "/results/summary.json"))
OUT = R + "/results"
plt.rcParams.update({"font.size": 8.5})
NAMES = [("td3bc", "TD3+BC"), ("cql", "CQL"), ("dt", "DT"), ("garlic_main", "GARLIC")]
LABEL = {"error_code": "Error (code formula), test", "error_km": "Error (km), test"}


def bars(ax, labels, means, stds, refs=(), ylabel="", title=""):
    x = np.arange(len(labels))
    ax.bar(x, means, yerr=stds, color="0.65", edgecolor="black", capsize=3, width=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    for name, val, ls in refs:
        ax.axhline(val, color="black", ls=ls, lw=1, label=name)
    if refs:
        ax.legend(fontsize=7, loc="upper left")
    ax.set_ylabel(ylabel)
    ax.set_title(title)


# Figure 1: the four methods on both datasets, both metrics, and the paper's Table 1
fig, axes = plt.subplots(2, 3, figsize=(11, 6.2))
for row, m in enumerate(("error_code", "error_km")):
    for col, city in enumerate(("manhattan", "hangzhou")):
        ax = axes[row, col]
        C = S.get(city, {})
        keys = [(k, n) for k, n in NAMES if k in C]
        if not keys:
            ax.axis("off")
            continue
        g = C[keys[0][0]]
        bars(ax, [n for _, n in keys], [C[k][m]["mean"] for k, _ in keys], [C[k][m]["std"] for k, _ in keys],
             refs=[("'stay' guess", g["stay_" + m], ":"), ("'repeat' guess", g["repeat_" + m], "--")],
             ylabel=LABEL[m], title="This study: %s" % city.capitalize())
p = S["paper"]["table1_error_km"]
keys = ["TD3+BC", "CQL", "DT", "GARLIC"]
x = np.arange(len(keys))
ax = axes[1, 2]
ax.bar(x - 0.18, [p[k][0] for k in keys], 0.36, color="white", edgecolor="black", label="Manhattan")
ax.bar(x + 0.18, [p[k][1] for k in keys], 0.36, color="0.45", edgecolor="black", label="Hangzhou")
ax.set_xticks(x)
ax.set_xticklabels(keys)
ax.set_ylabel("Error (km)")
ax.set_title("Paper, Table 1")
ax.legend(fontsize=7)
axes[0, 2].axis("off")
fig.tight_layout()
fig.savefig(OUT + "/fig_methods.png", dpi=170)

# Figure 2: views (Manhattan)
M = S.get("manhattan", {})
multi = M.get("garlic_main_6ep") or M.get("garlic_main")
if multi and all(M.get("garlic_view%s" % v) for v in ("2", "5", "10")):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.1))
    lab = ["2 km", "5 km", "10 km", "2+5+10"]
    runs = [M["garlic_view2"], M["garlic_view5"], M["garlic_view10"], multi]
    for ax, m in zip(axes[:2], ("error_code", "error_km")):
        bars(ax, lab, [r[m]["mean"] for r in runs], [r[m]["std"] for r in runs], ylabel=LABEL[m], title="This study: Manhattan")
    pv = S["paper"]["fig4a_views"]
    bars(axes[2], lab, [pv["2"], pv["5"], pv["10"], pv["2,5,10"]], [0] * 4, ylabel="Average error (km)", title="Paper, Fig. 4(a) (read off)")
    fig.tight_layout()
    fig.savefig(OUT + "/fig_views.png", dpi=170)

# Figure 3: alpha (Manhattan)
al = [round(0.1 * i, 1) for i in range(11)]
if all(M.get("garlic_alpha%.1f" % a) for a in al):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.1))
    for ax, m in zip(axes[:2], ("error_code", "error_km")):
        ax.errorbar(al, [M["garlic_alpha%.1f" % a][m]["mean"] for a in al], yerr=[M["garlic_alpha%.1f" % a][m]["std"] for a in al],
                    color="black", marker="o", ms=3, capsize=3)
        ax.axvspan(0.4, 0.7, color="0.9")
        ax.set_xlabel("alpha")
        ax.set_ylabel(LABEL[m])
        ax.set_title("This study: Manhattan (3 seeds)")
    pa = S["paper"]["alpha_curve"]
    axes[2].plot(al, [pa[str(a)] for a in al], color="black", marker="s", ms=3, ls="--")
    axes[2].axvspan(0.4, 0.7, color="0.9")
    axes[2].set_xlabel("alpha")
    axes[2].set_ylabel("Error (km)")
    axes[2].set_title("Paper (read off)")
    fig.tight_layout()
    fig.savefig(OUT + "/fig_alpha.png", dpi=170)
print("plots written")
