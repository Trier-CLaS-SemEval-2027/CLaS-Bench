import sys, json, csv, glob, os
sys.path.insert(0, "pipeline")
import common as C
cfg = C.load_config("full")
D = "CLaS-Bench/full_run_T1andT2"
s = json.load(open("runs/full/summary.json"))
L = list(range(36))
rows = []
for j in C.gen_jobs(cfg, "tinyaya"):
    p = list(json.load(open(C.score_file(j)))["by_pair"].values())[0]
    rows.append(dict(task=j["task"], layer=j["layer"], src=j["src"], tgt=j["tgt"], lfs=p["lfs"], OR=p["or"], lq=p["lq"],
                     lss=p["lss"], n_items=p["n_items"], unparsed_or=p["n_unparsed_judge"]["or"], unparsed_lq=p["n_unparsed_judge"]["lq"]))
assert len(rows) == 6840
with open(f"{D}/results/per_pair_scores.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    for r in sorted(rows, key=lambda r: (r["task"], r["layer"], r["src"], r["tgt"])):
        w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
idx = {(r["task"], r["layer"], r["src"], r["tgt"]): r for r in rows}
f3 = lambda x: f"{x:.3f}"
b = {t: max(L, key=lambda l: s[f"tinyaya/{t}/L{l}"]["lss"]) for t in ("t1", "t2")}
bold = lambda x, c: f"**{f3(x)}**" if c else f3(x)

out = []
A = out.append
A("# Full run T1 + T2: tiny-aya-global, DiffMean layer sweep\n")
A("DiffMean steering of `CohereLabs/tiny-aya-global` on the CLaS SemEval-2027 tracks T1 (90 pairs, high → high) and "
  "T2 (100 pairs, high → low), steering one layer at a time, for every layer 0–35. Run on ipe-monster, 2026-12-16 14:52 → 2026-12-17 10:19 (Berlin time).\n")
A("## Setup\n")
A("| | |\n|---|---|\n"
  "| Model | `CohereLabs/tiny-aya-global` (36 layers, hidden 2048) |\n"
  "| Method | DiffMean: `h_l += α · unit(c_tgt − c_src)` at one layer `l`, α = 10 |\n"
  "| Centroids | `CLaS-Bench/identification/data_tinyaya/vector.<lang>.tinyaya`, 10M CulturaX tokens per language, `max_model_len` 4096 |\n"
  "| Pairs | from the official `clas.languages.pairs('t1' / 't2')`, 190 in total |\n"
  "| Questions | all 70 CLaS-Bench validation questions per pair (official `download_data.py`) |\n"
  "| Generation | vLLM 0.10.1, chat template, greedy (`temperature 0`, `seed 0`), `max_tokens 1024`; bf16 on A100, fp16 on Quadro RTX 8000 |\n"
  "| Scoring | official `evaluate.py` functions: fastText LID (LFS), Qwen3-8B judge for OR and LQ (bf16, A100 only); LSS = harmonic mean of LFS, OR, LQ |\n"
  "| Aggregation | per task and layer: LFS, OR and LQ are averaged over all pairs, LSS is the harmonic mean of those three means (as in `evaluate.py`'s `report()`) |\n")
A("Unparsed judge ratings (counted as missing, as in `evaluate.py`): 2,411 of 957,600 ratings (0.25%), mostly on layers 0–2 (gibberish) and ≥ 23.\n")

A("## Heatmaps\n")
A("All scores on a 0–1 scale, white = 0, dark blue = 1. Red boxes mark the best LSS layer of each row.\n")
A("**Per task and layer, all metrics** (mean over all pairs)\n\n![task x layer](results/figures/task_layer_metrics.png)\n")
A("**Per target language and layer** (mean pair LSS over the source languages). Maltese is the hard target: its best layer is 2 (mean pair LSS 0.88), and it drops after that (0.67 at layer 5, 0.54 at layer 7).\n\n![target x layer](results/figures/target_layer_lss.png)\n")
A("**Per language pair and layer**: [T1, 90 pairs](results/figures/pair_layer_lss_t1.png) and [T2, 100 pairs](results/figures/pair_layer_lss_t2.png) (tall images, grouped by source language).\n\n![T1 pairs](results/figures/pair_layer_lss_t1.png)\n![T2 pairs](results/figures/pair_layer_lss_t2.png)\n")
A("## 1. LSS per task and layer (over all language pairs)\n")
A("| Layer | " + " | ".join(str(l) for l in L) + " |")
A("|---|" + "---|" * 36)
for t in ("t1", "t2"):
    A(f"| {t.upper()} | " + " | ".join(bold(s[f'tinyaya/{t}/L{l}']['lss'], l == b[t]) for l in L) + " |")
A(f"\nBest layer: T1 → layer {b['t1']} (LSS {s[f'tinyaya/t1/L{b[chr(116)+chr(49)]}']['lss']:.3f}), "
  f"T2 → layer {b['t2']} (LSS {s[f'tinyaya/t2/L{b[chr(116)+chr(50)]}']['lss']:.3f}). "
  "Layer 6 is the best single layer for both tasks (T1 0.978, T2 0.963).\n")

A("## 2. All three metrics per task and layer (over all language pairs)\n")
A("| Layer | T1 LFS | T1 OR | T1 LQ | T1 LSS | T2 LFS | T2 OR | T2 LQ | T2 LSS |")
A("|---|---|---|---|---|---|---|---|---|")
for l in L:
    a, c = s[f"tinyaya/t1/L{l}"], s[f"tinyaya/t2/L{l}"]
    A(f"| {l} | {f3(a['lfs'])} | {f3(a['or'])} | {f3(a['lq'])} | {bold(a['lss'], l == b['t1'])} | "
      f"{f3(c['lfs'])} | {f3(c['or'])} | {f3(c['lq'])} | {bold(c['lss'], l == b['t2'])} |")
A("\n- Layers 0–2: OR and LQ are low (gibberish).\n- Layers 3–21: all three are high; on T2 LFS is the first to drop.\n"
  "- Layers ≥ 22: answers stay relevant and fluent (OR ≈ 0.99, LQ ≈ 0.9), but the language no longer switches (LFS → 0).\n")

A("## 3. LSS per language pair and layer\n")
A("Rows are pairs (`src→tgt`), columns are layers. LFS, OR and LQ for every pair and layer are in "
  "[`results/per_pair_scores.csv`](results/per_pair_scores.csv). Last column: the pair's best layer.\n")
for t in ("t1", "t2"):
    A(f"### {t.upper()} ({len(C.official().pairs(t))} pairs)\n")
    A("| Pair | " + " | ".join(f"L{l}" for l in L) + " | best |")
    A("|---|" + "---|" * 37)
    for src, tgt in C.official().pairs(t):
        v = [idx[(t, l, src, tgt)]["lss"] for l in L]
        bl = max(L, key=lambda l: v[l])
        A(f"| {src}→{tgt} | " + " | ".join(f"{x:.2f}" for x in v) + f" | L{bl} ({v[bl]:.2f}) |")
    A("")

A("## Files\n")
A("| Path | What |\n|---|---|\n"
  "| `results/summary.json`, `results/summary.md` | per task and layer: LFS, OR, LQ, LSS, mean pair LSS, unparsed judge count |\n"
  "| `results/per_pair_scores.csv` | 6,840 rows: task, layer, src, tgt, LFS, OR, LQ, LSS, n_items, unparsed OR/LQ |\n"
  "| `results/figures/*.png` | the heatmaps above |\n"
  "| `results/timings.jsonl` | seconds per stage and job (identify, model loads, generation per pair, judge batches) |\n"
  "| `../CLaS-Bench/identification/data_tinyaya/vector.<lang>.tinyaya` | the 20 tiny-aya centroids used here |\n"
  "| `config.yaml`, `pipeline/` | the runner that produced this (see below) |\n")
A("The generated answers (≈3.3 GB of JSON, one `<src>_to_<tgt>.json` per pair and layer in the official submission format) "
  "are too large for git. They stay on ipe-monster under `~/clasbench/t1t2_full/runs/full/gen/tinyaya/<task>/L<layer>_a10/<src>_to_<tgt>/`.\n")
A("## Reproducing\n")
A("The runner expects this layout (paths in `config.yaml` are relative to the top folder):\n\n```\nt1t2_full/\n  config.yaml\n  pipeline/            # this folder's pipeline/\n  CLaS-Bench/          # this repo, branch full_run_T1andT2\n  CLaS-SemEval-2027/   # github.com/d-gurgurov/CLaS-SemEval-2027\n  data/validation/     # python CLaS-SemEval-2027/download_data.py --out data --skip-train\n  .venv/               # vllm==0.10.1 'transformers<5' numpy==1.26.4 datasets fasttext-wheel scikit-learn pyyaml\n```\n")
A("```bash\nbash pipeline/run.sh full                               # one worker loop per free GPU, nohup, safe to re-run\n"
  ".venv/bin/python pipeline/status.py --profile full     # done / running / todo + ETA\n"
  ".venv/bin/python pipeline/aggregate.py --profile full  # results/summary.md\n```\n")
A("Each (model, task, src, tgt, layer) is its own job with its own folder. Workers claim jobs with an `O_CREAT|O_EXCL` lock and take over locks of dead PIDs. "
  "Answers are appended to `partial.jsonl` (fsynced) after every vLLM call, so a killed job resumes without duplicates. The final file is written atomically. "
  "`score.py` loads the Qwen3-8B judge once per worker and skips pairs that already have `score/scores.json`. "
  "GPUs with bf16 switch from generation to judging whenever 300 generated pairs are waiting.\n")
A("Bug fixes in the students' code, on this branch (from `t1t2-fixes`):\n\n"
  "- `51d10cf` steering vector normalised in fp32 with eps 1e-6 (fp16 gave NaN for a zero vector)\n"
  "- `47e5502` `original_prompt` written into every result (the official judge reads it)\n"
  "- `7df05ed` explicit `max_model_len` 4096 and bf16/fp16 by GPU, also in `identification/diffmean.py`\n"
  "- `9d95a2a` `run_tinyaya.sh` passes `--input_path/--output_path` to `evaluate_forcing_success.py`\n")
open(f"{D}/README.md", "w").write("\n".join(out) + "\n")
tot = sum(r["unparsed_or"] + r["unparsed_lq"] for r in rows)
print("unparsed", tot, "of", 2 * sum(r["n_items"] for r in rows))
