# 9. Compare directions: forcing, judge and steering score per layer, for all four direction groups
import csv, glob, json, os, re
import matplotlib.pyplot as plt

grp = lambda s, t: ('HR' if s in HR else 'LR') + '→' + ('HR' if t in HR else 'LR')
rows = []  # one row per (layer, pair)
for p in glob.glob(f'{OUT}/layers/*_layer_*/strength_*/analysis_results.json'):
    L, d = int(re.search(r'_layer_(\d+)_', p)[1]), os.path.dirname(p)
    jp = f'{d}/judge_analysis.json'
    judge = json.load(open(jp))['language_pairs'] if os.path.exists(jp) else {}
    for k, v in json.load(open(p))['language_pairs'].items():
        if '_to_' not in k: continue
        s, t = k.split('_to_')
        if s == t: continue  # same-language pairs are no steering task
        js = judge.get(f'{s}->{t}', {}).get('judge_scores', [])
        rows.append(dict(layer=L, src=s, tgt=t, group=grp(s, t), succ=v['successes'], n=v['total'],
                         judge_sum=sum(js), judge_n=len(js)))
assert rows, f'no analysis_results.json under {OUT}: run cells 7-8 first'

def summary(rs):
    f = 100 * sum(r['succ'] for r in rs) / max(1, sum(r['n'] for r in rs))
    jn = sum(r['judge_n'] for r in rs)
    j = 100 * sum(r['judge_sum'] for r in rs) / 2 / jn if jn else float('nan')  # judge 0-2 -> 0-100
    return f, j, (2 * f * j / (f + j) if jn and f + j else float('nan'))     # steering score ≈ harmonic mean

layers = sorted({r['layer'] for r in rows})
groups = ['HR→LR', 'LR→LR', 'LR→HR', 'HR→HR']
res = {(g, L): summary([r for r in rows if r['group'] == g and r['layer'] == L]) for g in groups for L in layers}
print(f"{'group':7s} {'layer':>5s} {'forcing':>8s} {'judge':>7s} {'score':>7s}")
for g in groups:
    for L in layers:
        print(f'{g:7s} {L:5d} {res[g, L][0]:8.1f} {res[g, L][1]:7.1f} {res[g, L][2]:7.1f}')
    best = max(layers, key=lambda L: res[g, L][2] if res[g, L][2] == res[g, L][2] else res[g, L][0])
    print(f'  -> best layer for {g}: {best}\n')

out = f'{OUT}/compare_layers'; os.makedirs(out, exist_ok=True)
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, i, name in zip(axes, range(3), ['Forcing success (fastText) %', 'Judge relevance (Qwen3-8B) %', 'Steering score (≈ harmonic mean)']):
    for g in groups:
        ax.plot(layers, [res[g, L][i] for L in layers], marker='o', lw=2, label=g)
    ax.set_xlabel('steered layer'); ax.set_title(name + ('' if SCALE_ALPHA else ' · fixed α=10')); ax.set_ylim(0, 105); ax.set_xticks(layers)
axes[0].legend()
plt.tight_layout(); plt.savefig(f'{out}/layers_by_direction.png', dpi=150); plt.show()
with open(f'{out}/per_pair.csv', 'w', newline='') as fh:  # per-pair numbers for a significance test later
    w = csv.DictWriter(fh, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(sorted(rows, key=lambda r: (r['layer'], r['src'], r['tgt'])))
print('Saved to', out)
