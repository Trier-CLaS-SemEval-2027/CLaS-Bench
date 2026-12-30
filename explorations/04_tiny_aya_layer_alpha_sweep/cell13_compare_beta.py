# 13. Compare β: Graphs (works for QUICK_TEST (forcing only) and full runs (+ judge))
import glob, json, os, re
import numpy as np, matplotlib.pyplot as plt

tag = os.environ.get('RUN_TAG', '')
EXP = os.environ.get('EXP_DIR', '/content/CLaS-Bench/explorations/04_tiny_aya_layer_alpha_sweep')  # local: EXP_DIR=results_local/04_quality_steering
G = f'{EXP}/generation' + (f'_{tag}' if tag else '')
runs = {}  # (beta, layer) -> {'forcing': analysis_results.json, 'judge': judge_analysis.json or None}
for p in glob.glob(f'{G}/beta_*/layers/*_layer_*_strength_*/strength_*/analysis_results.json'):
    beta, layer = float(re.search(r'beta_([\d.]+)', p)[1]), int(re.search(r'_layer_(\d+)_', p)[1])
    j = os.path.join(os.path.dirname(p), 'judge_analysis.json')
    runs[(beta, layer)] = {'forcing': json.load(open(p)), 'judge': json.load(open(j)) if os.path.exists(j) else None}
assert runs, f'no analysis_results.json under {G}: run cells 10-11 first'
keys = sorted(runs)
labels = [f'β={b} · L{l}' for b, l in keys]
out = f'{G}/compare_beta'; os.makedirs(out, exist_ok=True)

# 1) Overall scores per β
forcing = [runs[k]['forcing']['summary']['overall_success_rate'] for k in keys]
has_judge = all(runs[k]['judge'] for k in keys)
fig, ax = plt.subplots(figsize=(max(5, 1.6 * len(keys)), 4))
x, w = np.arange(len(keys)), 0.25 if has_judge else 0.5
ax.bar(x - (w if has_judge else 0), forcing, w, label='Forcing success (fastText)')
if has_judge:  # judge 0-2 -> 0-100; steering score ≈ harmonic mean of the two overall values
    judge = [runs[k]['judge']['summary']['overall_average_judge_score'] / 2 * 100 for k in keys]
    hm = [2 * f * j / (f + j) if f and j else 0 for f, j in zip(forcing, judge)]
    ax.bar(x, judge, w, label='Judge relevance (Qwen3-8B)')
    ax.bar(x + w, hm, w, label='Steering score (≈ harmonic mean)')
for xi, v in zip(x - (w if has_judge else 0), forcing):
    ax.text(xi, v + 1, f'{v:.0f}', ha='center', fontsize=9)
ax.set_xticks(x, labels); ax.set_ylim(0, 105); ax.set_ylabel('%'); ax.legend(fontsize=8)
ax.set_title('Overall scores per β' + ('' if has_judge else '  (no judge in QUICK_TEST)'))
plt.tight_layout(); plt.savefig(f'{out}/overall_per_beta.png', dpi=150); plt.show()

# 2) Source x target forcing heatmaps per β (+ difference to the lowest β)
def pair_matrix(res):
    pairs = {tuple(k.split('_to_')): v['success_rate'] for k, v in res['language_pairs'].items() if '_to_' in k}
    langs = sorted({l for p in pairs for l in p})
    return langs, np.array([[pairs.get((s, t), np.nan) for t in langs] for s in langs])
mats = {k: pair_matrix(runs[k]['forcing']) for k in keys}
def draw(ax, langs, m, title, cmap, vmin, vmax, fmt):
    ax.imshow(m, cmap=cmap, vmin=vmin, vmax=vmax)
    for i in range(len(langs)):
        for j in range(len(langs)):
            if not np.isnan(m[i, j]): ax.text(j, i, format(m[i, j], fmt), ha='center', va='center', fontsize=8)
    ax.set_xticks(range(len(langs)), langs); ax.set_yticks(range(len(langs)), langs)
    ax.set_xlabel('target'); ax.set_ylabel('source'); ax.set_title(title)
deltas = []  # per layer: highest beta minus lowest beta (same layer only)
for layer in sorted({l for _, l in keys}):
    bs = sorted(b for b, l in keys if l == layer)
    if len(bs) > 1 and mats[(bs[0], layer)][0] == mats[(bs[-1], layer)][0]:
        deltas.append((layer, bs[0], bs[-1], mats[(bs[-1], layer)][1] - mats[(bs[0], layer)][1]))
n = len(keys) + len(deltas)
fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4), squeeze=False)
for ax, k in zip(axes[0], keys):
    draw(ax, *mats[k], f'Forcing % · β={k[0]} · L{k[1]}', 'RdYlGn', 0, 100, '.0f')
for ax, (layer, b0, b1, d) in zip(axes[0][len(keys):], deltas):
    lim = max(10, np.nanmax(np.abs(d)) if np.isfinite(d).any() else 10)
    draw(ax, mats[(b1, layer)][0], d, f'Δ forcing L{layer}: β={b1} − β={b0}', 'coolwarm_r', -lim, lim, '+.0f')
plt.tight_layout(); plt.savefig(f'{out}/forcing_heatmaps.png', dpi=150); plt.show()

# 3) Which language did the model actually answer in?
dist = {k: runs[k]['forcing'].get('detected_language_distribution', {}) for k in keys}
langs_seen = sorted({l for d in dist.values() for l in d}, key=lambda l: -sum(d.get(l, 0) for d in dist.values()))
top = langs_seen[:8]
fig, ax = plt.subplots(figsize=(max(5, 1.6 * len(keys)), 4))
bottom = np.zeros(len(keys))
for l in top + (['other'] if len(langs_seen) > 8 else []):
    vals = np.array([sum(v for kk, v in dist[k].items() if kk not in top) if l == 'other' else dist[k].get(l, 0) for k in keys], float)
    tot = np.array([max(1, sum(dist[k].values())) for k in keys])
    ax.bar(labels, vals / tot * 100, bottom=bottom, label=l); bottom += vals / tot * 100
ax.set_ylabel('% of answers'); ax.set_title('Detected output language (fastText)'); ax.legend(fontsize=8, bbox_to_anchor=(1, 1))
plt.tight_layout(); plt.savefig(f'{out}/detected_languages.png', dpi=150); plt.show()
print('Saved graphs to', out)
