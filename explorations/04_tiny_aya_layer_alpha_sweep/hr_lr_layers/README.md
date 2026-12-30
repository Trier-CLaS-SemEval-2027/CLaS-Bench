# HR→LR vs LR→LR: does the best steering layer depend on the source language?

**Question.** For language forcing on low-resource (LR) targets, steering at early layers worked best when the source was also LR. Is that still true when the source is high-resource (HR), or do later layers work better there?

**Design.** All four directions come out of one run (all 64 pairs). Groups with the same targets are compared with each other, so only the source changes:

| Group | Sources | Pairs | Role |
|---|---|---|---|
| HR→LR | `en es zh ru` → `mt sw th el` | 16 | main question |
| LR→LR | `mt sw th el` → `mt sw th el` | 12 (diagonal left out) | control for HR→LR (same targets) |
| LR→HR | `mt sw th el` → `en es zh ru` | 16 | |
| HR→HR | `en es zh ru` → `en es zh ru` | 12 (diagonal left out) | control for LR→HR (same targets) |

- Plain DiffMean (β = 0, no quality vector), so the layer is the only thing that changes.
- Layers `2 6 12 18 24 30` for both groups.
- α is scaled per layer: `α_L = 10 · gap(L) / gap(2)`, where `gap(L)` is the mean distance between language centroids at layer L. Layer 2 keeps α = 10 like the earlier runs; deeper layers get the same *relative* push instead of a push that shrinks as activations grow.
- 15 questions per pair (240 answers per layer for HR→LR, 180 for LR→LR), 256-token answers.
- Scored with fastText forcing **and** the Qwen3-8B judge. Steering score = harmonic mean of the two.
- All four groups get their own row in the table, their own best layer and their own line in the plots.
- Language centroids: the 8 `vector.<lang>.tinyaya` files committed in `CLaS-Bench/identification/data_tinyaya/`. Nothing is computed; cell 5 only checks they exist.

**What counts as a result.** Compare the **shape** of the two curves (which layer peaks), not their height: HR sources are understood better, so HR→LR will likely score higher at every layer. The finding is "the best layer differs by direction" only if HR→LR peaks clearly later than LR→LR. The same logic applies to LR→HR vs HR→HR (same HR targets).

## Files

| File | What it does |
|---|---|
| `run_layers.ipynb` | The whole experiment, cells 1–10. Uses the original CLaS-Bench scripts, nothing modified. |
| `compare_layers.py` | Same code as cell 9 (table, best layer per group, plot, per-pair CSV). |

Outputs on Colab: `04_tiny_aya_layer_alpha_sweep/hr_lr_layers/generation/` (answers, forcing and judge results) and `.../hr_lr_layers/compare_layers/` (`layers_by_direction.png`, `per_pair.csv`).

## Step by step

1. Open `run_layers.ipynb` in VS Code and connect to Colab. An **L4 or A100** is best; a **T4** works too (see below).
2. **Smoke test first.** In cell 4, set `LAYERS = [2, 30]` and `CLAS_BENCH_K='5'`. Run cells 1–9. Check:
   - Cell 6 prints α for each layer. Layer 2 should be 10.0; layer 30 is larger.
   - Cell 9: layer 30 shouldn't be near 0 on both forcing and judge. If it is, α is too big there (the answers are broken), so set `SCALE_ALPHA = False` or tell me the numbers.
   - Read a few answers in `generation/layers/*_layer_30_*/strength_*/en_to_mt.json`.
3. **Full run.** Set `LAYERS = [2, 6, 12, 18, 24, 30]` and `CLAS_BENCH_K='15'`, then run cells 7, 8 and 9 again. Finished pairs and judged folders are skipped. A changed K means new questions, though, so delete `generation/` first if you change K after the smoke test: `!rm -rf {OUT}`.
4. Cell 9 prints a table and the best layer for each of HR→LR, LR→LR, LR→HR and HR→HR, and draws the three panels.
5. Run cell 10, press **Cmd+S**, then on your Mac:
   ```bash
   cd ~/Documents/GitHub/CLaS-Bench_RCS/explorations/04_tiny_aya_layer_alpha_sweep/hr_lr_layers
   python3 ../extract_bundle.py run_layers.ipynb results_local
   ```

## Running on a T4

Cell 3 detects the T4 and switches two things automatically; nothing else changes:
- **Generation in float16** (`--dtype half`), because a T4 has no bfloat16.
- **Judge = `Qwen/Qwen3-8B-AWQ`** (official 4-bit, about 6 GB) loaded in float16, because the full Qwen3-8B (about 16 GB) doesn't fit in the T4's 15 GB. `judge_llm.py` stays unchanged; cell 8 just overrides its hard-coded bfloat16.

Consequences:
- Compare layers and directions **within** the T4 run. Don't mix its judge scores with bf16 / full-Qwen runs.
- Same-language pairs (`en→en` …) produce empty answers in float16 (zero steering vector). Cell 9 leaves them out anyway.
- Colab can disconnect a long T4 session, and everything under `/content` is then lost. Run cell 10 + Cmd+S after each step, or make the run smaller (below).

## Cost

64 pairs × 6 layers × 15 questions = 5,760 answers, plus the same number of judge calls. Each layer reloads tiny-aya once and each layer folder reloads the judge once. To make it cheaper, use `HR = ['en', 'es']`, which gives 36 pairs and 8 HR→LR pairs.

Rough run time (an estimate, not measured): L4 about 1.5–3 h in total; T4 about 2–3× longer, so roughly 4–8 h. On a T4, a cheaper first pass is `LAYERS = [2, 12, 24]` or `K='10'`.
