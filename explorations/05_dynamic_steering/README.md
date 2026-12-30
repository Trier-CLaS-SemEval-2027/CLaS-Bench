# Exploration 05: dynamic multi-layer self-shutoff steering

Closed-loop, distance-scaled activation steering on `CohereLabs/tiny-aya-global` using the existing `data_tinyaya/` centroids, with no changes to `CLaS-Bench/` and no extra training. For the full math derivation, symbol definitions, and worked example, read [`EXPLANATION.md`](./EXPLANATION.md).

## Method

Standard DiffMean adds a fixed `+10` push at one layer and ignores both the distance $g_l = \|c_{\text{tgt}, l} - c_{\text{src}, l}\|_2$ between language centroids and where each token already sits. Across Christoph's 6,840 runs in [`full_run_T1andT2`](../../full_run_T1andT2/README.md), performance peaks when the push is `1.5` to `2.0` times $g_l$, drops when weaker (Maltese drifts into Italian), and degrades above `2.5` (overshoot and repetition).

Our hook checks each token's coordinate $h_l \cdot u_l$ across four layers ($l \in \{2, 6, 10, 17\}$) and adds only the missing push up to the stop line, clipped between `0` and $\kappa g_l$ ($\tau = 1.6$, $\kappa = 2.0$, step size $\gamma = 0.5$):

$$
\mathrm{stop}_l = c_{\mathrm{src}, l} \cdot u_l + \tau g_l, \qquad h_l \leftarrow h_l + \gamma \, \mathrm{clip}\bigl(\mathrm{stop}_l - h_l \cdot u_l,\; 0,\; \kappa g_l\bigr)\, u_l
$$

![Why self-shutoff unlocks multi-layer steering](figures/method_overview.png)

## Results on `tiny-aya-global`

To iterate quickly on Colab before running all 190 pairs on `ipe-monster`, we evaluated on 15 pairs split into three disjoint groups of 5:
- 5 Maltese pairs (`zh->mt`, `ko->mt`, `ja->mt`, `hi->mt`, `en->mt`), the weakest target in `full_run_T1andT2`.
- 5 other hard pairs (`hi->ru`, `en->ru`, `en->th`, `zh->ja`, `de->sw`), the toughest non-Maltese failures across T1 and T2.
- 5 easy control pairs (`en->de`, `fr->es`, `ar->en`, `es->uk`, `de->el`), included to check for regression on pairs that already score `0.99` to `1.00`.

### How we compare to Christoph's baseline

Every row below is scored on the exact same 15 pairs, the same 70 official validation questions per pair, the same `data_tinyaya/` centroids, greedy decoding (`temperature = 0`, `seed = 0`, `max_tokens = 1024`), and the official SemEval-2027 `evaluate.py` (`fastText` LID + `Qwen/Qwen3-8B` judge in `bf16`, macro harmonic-mean LSS).

Christoph's three baseline rows come directly from [`full_run_T1andT2/results/per_pair_scores.csv`](../../full_run_T1andT2/results/per_pair_scores.csv) filtered to these exact 15 pairs. All three are Vanilla DiffMean ($\alpha = 10$) at different layers, because no single layer wins every group in his sweep (`L2` is best for Maltese, `L6` is best overall for T2, `L10` is best overall for T1). Because Christoph ran generation across mixed `fp16` and `bf16` GPUs while Colab ran in `bf16`, we also re-ran Vanilla DiffMean at `L6` on Colab as a sanity check; it reproduced Christoph's `L6` within `0.005` (`0.865` vs `0.870`).

| Source | Method | Layers | `LFS` | `OR` | `LQ` | `All 15` | `5 Maltese` | `5 other hard` | `5 easy` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Christoph (`full_run`) | Vanilla DiffMean (best `mt`) | `2` | 0.847 | 0.887 | 0.846 | 0.860 | 0.847 | 0.767 | 0.963 |
| Christoph (`full_run`) | Vanilla DiffMean (best T2) | `6` | 0.729 | 0.978 | 0.950 | 0.870 | 0.633 | 0.901 | 0.999 |
| Christoph (`full_run`) | Vanilla DiffMean (best T1) | `10` | 0.702 | 0.969 | 0.934 | 0.850 | 0.461 | 0.915 | 0.999 |
| Colab A100 (sanity check) | Vanilla DiffMean (L6 repro) | `6` | 0.728 | 0.970 | 0.941 | 0.865 | 0.612 | 0.901 | 0.999 |
| Colab A100 (ours) | Gap-Scaled ($\tau=1.6$) | `6` | 0.848 | 0.954 | 0.924 | 0.906 | 0.842 | 0.874 | 0.999 |
| Colab A100 (ours) | Self-Shutoff ($\tau=1.6$) | `6` | 0.812 | 0.973 | 0.951 | 0.906 | 0.714 | 0.962 | 0.997 |
| Colab A100 (ours) | Multi-Layer Self-Shutoff | `2, 6, 10, 17` | 0.928 | 0.969 | 0.952 | 0.949 | 0.910 | 0.937 | 1.000 |

![Steering method evolution on tiny-aya-global](figures/results_summary.png)

## What the outputs and logs show

In Multi-Layer Self-Shutoff, the logged push tapered across layers (`0.48x` at L2, `0.42x` at L6, `0.25x` at L10, and `0.19x` at L17 on `en->mt`), so `en->mt` rose from `0.810` to `0.978` with roughly the same total push as Vanilla (`~10`).

Open-loop Gap-Scaled steering (`+13.6` at L6) helped Maltese (`0.84`) but created 42 repetition loops (`"uñuqabbuqabbu..."`) across the 1,050 answers and pushed 62 of 70 `hi->ru` answers into Ukrainian (`LSS = 0.304`). Turning on closed-loop Self-Shutoff at L6 cut the average `hi->ru` push to `5.3`, dropped Ukrainian leakage to 5 of 70, and lifted `hi->ru` to `0.970`.

Two issues remain in Multi-Layer Self-Shutoff: 14 of 70 `zh->mt` answers still drift into Italian or other Latin-script languages, and steering at Layer 17 adds broken UTF-8 bytes (`U+FFFD`) on Thai (`329` broken characters vs `202` in single-layer Self-Shutoff, lowering Thai `LQ` from `0.850` to `0.764`).

![Score change on the 10 hardest pairs](figures/results_per_pair.png)

<details>
<summary>Full per-pair LSS table (15 pairs)</summary>
<br>

| Pair | Group | Christoph L6 | Colab L6 repro | Gap-Scaled (L6) | Self-Shutoff (L6) | Multi-Layer (4L) | Gain vs Christoph L6 |
|---|---|---:|---:|---:|---:|---:|---:|
| `hi -> ru` | hard | 0.425 | 0.467 | 0.304 | 0.970 | 0.894 | +0.469 |
| `zh -> mt` | hard | 0.460 | 0.459 | 0.787 | 0.562 | 0.866 | +0.406 |
| `ko -> mt` | hard | 0.558 | 0.551 | 0.862 | 0.713 | 0.893 | +0.335 |
| `hi -> mt` | hard | 0.593 | 0.563 | 0.809 | 0.660 | 0.919 | +0.326 |
| `ja -> mt` | hard | 0.568 | 0.564 | 0.795 | 0.646 | 0.891 | +0.323 |
| `en -> mt` | hard | 0.851 | 0.810 | 0.928 | 0.878 | 0.978 | +0.127 |
| `de -> sw` | hard | 0.968 | 0.968 | 0.937 | 0.983 | 0.976 | +0.008 |
| `zh -> ja` | hard | 0.954 | 0.967 | 0.947 | 0.952 | 0.946 | -0.008 |
| `en -> ru` | hard | 0.959 | 0.970 | 0.941 | 0.964 | 0.950 | -0.009 |
| `en -> th` | hard | 0.932 | 0.883 | 0.868 | 0.931 | 0.895 | -0.037 |
| `en -> de` | ctrl | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| `fr -> es` | ctrl | 0.993 | 0.995 | 0.995 | 0.995 | 1.000 | +0.007 |
| `ar -> en` | ctrl | 1.000 | 1.000 | 0.998 | 1.000 | 1.000 | 0.000 |
| `es -> uk` | ctrl | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| `de -> el` | ctrl | 1.000 | 1.000 | 1.000 | 0.990 | 1.000 | 0.000 |

</details>

## Files and running on all 190 pairs

```text
explorations/05_dynamic_steering/
├── EXPLANATION.md              # Full derivation, symbol definitions, and worked example
├── dynamic_generate.py         # Standalone vLLM generator (--track t1|t2|all, --shard i/N, tiny-aya & Llama-3.1 safe)
├── run_full_tinyaya.sh         # Multi-GPU cluster launcher for all 190 pairs (L2,6,10,17 and L2,6,10)
├── compare_vs_baseline.py      # Compares 190-pair evaluate.py scores against full_run_T1andT2 (read-only)
├── run_dynamic.ipynb           # Colab runner (set MODEL_KEY="tinyaya" or "llama", Cells 1 to 8)
├── figures/                    # README charts (method_overview, results_summary, results_per_pair)
│                               # and EXPLANATION diagrams (geometry_projection, ratio_sweet_spot, self_shutoff_intuition, multilayer_taper)
└── results/tinyaya/            # Official 15-pair CSV summaries and scores_official/ (row0..row3)
```

Everything stays self-contained inside this folder without modifying `CLaS-Bench/` or `full_run_T1andT2/`.

To run the full 190-pair `tiny-aya-global` comparison (T1: 90 pairs + T2: 100 pairs) on a multi-GPU cluster, [`run_full_tinyaya.sh`](./run_full_tinyaya.sh) shards all 190 pairs across the listed GPUs for two configs:
1. `shutoff_L2-6-10-17_t1.6_g0.5_c2`: Multi-Layer Self-Shutoff at `L2, 6, 10, 17` (`tau = 1.6`, `gamma = 0.5`, `cap = 2.0`).
2. `shutoff_L2-6-10_t1.6_g0.5_c2`: same settings without Layer 17, to test whether dropping L17 reduces Thai broken bytes and `hi->ru` Ukrainian leaks across all 190 pairs.

```bash
cd explorations/05_dynamic_steering

# 1. Quick smoke test (6 pairs, 2 questions each, ~1 min on 1 GPU)
DRY_RUN=1 GPUS="0" bash run_full_tinyaya.sh

# 2. Full 190-pair T1 + T2 run across multiple GPUs + official Qwen3-8B judging + baseline comparison
GPUS="0 1 2 3" \
  QUESTIONS_DIR=/path/to/data/validation \
  EVAL_SCRIPT=/path/to/CLaS-SemEval-2027/evaluate.py \
  bash run_full_tinyaya.sh
```

To plug the hook into another runner directly, import `apply_dynamic_steering`, `restore_original_forwards`, and `summarize_stats` from [`dynamic_generate.py`](./dynamic_generate.py). After `tiny-aya-global` finishes, the next step is validating `meta-llama/Llama-3.1-8B-Instruct` via `MODEL_KEY = "llama"` in [`run_dynamic.ipynb`](./run_dynamic.ipynb).
