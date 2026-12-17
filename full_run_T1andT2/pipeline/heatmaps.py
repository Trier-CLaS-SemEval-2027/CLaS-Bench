import csv, json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
sys.path.insert(0, "CLaS-SemEval-2027")
from clas import languages as Lg

D = "CLaS-Bench/full_run_T1andT2"
OUT = f"{D}/results/figures"
import os; os.makedirs(OUT, exist_ok=True)
RAMP = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
cmap = LinearSegmentedColormap.from_list("blue", RAMP)
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.edgecolor": "#b0b0b0",
                     "axes.labelcolor": "#333333", "xtick.color": "#555555", "ytick.color": "#333333"})
s = json.load(open("runs/full/summary.json"))
rows = list(csv.DictReader(open(f"{D}/results/per_pair_scores.csv")))
L = list(range(36))
TASK = {"t1": "T1 (high → high, 90 pairs)", "t2": "T2 (high → low, 100 pairs)"}

def outline(ax, x, y, w=1, h=1):
    ax.add_patch(Rectangle((x - .5, y - .5), w, h, fill=False, lw=1.6, ec="#d1495b"))

def heat(ax, M, ylabels, title, best_cols=None):
    im = ax.imshow(M, cmap=cmap, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
    ax.set_xticks(L); ax.set_xticklabels(L, fontsize=7)
    ax.set_yticks(range(len(ylabels))); ax.set_yticklabels(ylabels)
    ax.set_xlabel("steered layer"); ax.set_title(title, loc="left", fontsize=10, color="#222222")
    ax.set_xticks(np.arange(-.5, M.shape[1]), minor=True); ax.set_yticks(np.arange(-.5, M.shape[0]), minor=True)
    ax.grid(which="minor", color="white", lw=0.6); ax.tick_params(which="minor", length=0)
    return im

# 1. task x layer, all metrics
fig, axes = plt.subplots(2, 1, figsize=(13, 4.4), constrained_layout=True)
for ax, t in zip(axes, ("t1", "t2")):
    M = np.array([[s[f"tinyaya/{t}/L{l}"][k] for l in L] for k in ("lfs", "or", "lq", "lss")])
    im = heat(ax, M, ["LFS", "OR", "LQ", "LSS"], TASK[t])
    b = int(np.argmax(M[3])); outline(ax, b, 3)
    ax.text(b, 3, f"{M[3, b]:.3f}", ha="center", va="center", fontsize=6.5, color="white")
fig.colorbar(im, ax=axes, shrink=0.8, label="score (0–1)")
fig.suptitle("tiny-aya-global, DiffMean α=10: scores per steered layer (mean over all pairs; red box = best LSS)", x=0.01, ha="left", fontsize=11)
fig.savefig(f"{OUT}/task_layer_metrics.png", dpi=200); plt.close(fig)

# 2. pair x layer LSS, one figure per task
for t in ("t1", "t2"):
    pairs = Lg.pairs(t)
    M = np.zeros((len(pairs), 36))
    for r in rows:
        if r["task"] == t:
            M[pairs.index((r["src"], r["tgt"])), int(r["layer"])] = float(r["lss"])
    fig, ax = plt.subplots(figsize=(12, 0.14 * len(pairs) + 1.6), constrained_layout=True)
    im = heat(ax, M, [f"{a}→{b}" for a, b in pairs], f"LSS per language pair and layer, {TASK[t]} (red box = pair's best layer)")
    ax.tick_params(axis="y", labelsize=6)
    for i in range(len(pairs)):
        outline(ax, int(np.argmax(M[i])), i)
    # separators between source languages
    srcs = [a for a, _ in pairs]
    for i in range(1, len(srcs)):
        if srcs[i] != srcs[i - 1]:
            ax.axhline(i - .5, color="#555555", lw=0.8)
    ax.xaxis.tick_top(); ax.xaxis.set_label_position("top")
    fig.colorbar(im, ax=ax, shrink=0.5, label="LSS")
    fig.savefig(f"{OUT}/pair_layer_lss_{t}.png", dpi=200); plt.close(fig)

# 3. target language x layer LSS (mean over sources), both tasks side by side
fig, axes = plt.subplots(1, 2, figsize=(13, 4.0), constrained_layout=True)
for ax, t in zip(axes, ("t1", "t2")):
    tg = sorted({b for _, b in Lg.pairs(t)}, key=lambda x: (Lg.HIGH + Lg.LOW).index(x))
    M = np.zeros((len(tg), 36)); n = np.zeros((len(tg), 36))
    for r in rows:
        if r["task"] == t:
            i = tg.index(r["tgt"]); M[i, int(r["layer"])] += float(r["lss"]); n[i, int(r["layer"])] += 1
    M /= n
    im = heat(ax, M, [f"→ {Lg.get(x).name}" for x in tg], f"{TASK[t]}: mean pair LSS by target")
    ax.set_xticks(L[::2]); ax.set_xticklabels(L[::2], fontsize=7)
    for i in range(len(tg)): outline(ax, int(np.argmax(M[i])), i)
fig.colorbar(im, ax=axes, shrink=0.8, label="mean pair LSS")
fig.savefig(f"{OUT}/target_layer_lss.png", dpi=200); plt.close(fig)
print("ok")
