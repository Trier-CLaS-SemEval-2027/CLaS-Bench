# Exploration 05: Dynamic Multi-Layer Self-Shutoff Steering

Tests scale-invariant, closed-loop language steering against the Vanilla DiffMean baseline — with **zero edits to `CLaS-Bench/`** and **zero extra training** (reuses existing `data_tinyaya/` and `data_llama/` centroids).

---

## Why?
Across all 6,840 `(pair, layer)` runs in `full_run_T1andT2`, Vanilla DiffMean (`h += 10 · unit(c_tgt - c_src)`) fails on hard pairs (`zh→mt: 0.460`, `hi→ru: 0.828`) because:
1. **Unit-normalizing throws away the real centroid gap** $g_l = \|c_{\text{tgt}, l} - c_{\text{src}, l}\|_2$ — so fixed $\alpha=10$ simultaneously overshoots close pairs/early layers ($>2.5\times g_l$ → gibberish) and under-steers distant pairs like Maltese ($<1.2\times g_l$ → fails to flip).
2. **Open-loop addition ignores token state** — it keeps pushing tokens that are already in the target language, making multi-layer steering overshoot.

**Dynamic Self-Shutoff Steering** fixes both with 1 dot product per layer:
$$p(h) = h \cdot u_l, \qquad p^*_l = c_{\text{src}, l} \cdot u_l + \tau \cdot g_l, \qquad h_l \leftarrow h_l + \gamma_l \cdot \operatorname{clamp}(p^*_l - p(h),\; 0,\; \text{cap} \cdot g_l) \cdot u_l$$

---

## Files

| File | Purpose |
|---|---|
| [`dynamic_generate.py`](./dynamic_generate.py) | Standalone vLLM generator (`fixed` / `gap` / `shutoff` modes, single or multi-layer, `tiny-aya` & `Llama-3.1` safe, official SemEval-2027 JSON output + live shutoff % telemetry). |
| [`run_dynamic.ipynb`](./run_dynamic.ipynb) | Colab notebook: runs the 4-row ablation on 15 targeted pairs (10 hard failures + 5 easy controls, `k=70`), evaluates with the official SemEval-2027 `evaluate.py` (`LFS`, `OR`, `LQ`, `LSS`), and downloads/embeds results. |

---

## Ablation Rows (15 Targeted Pairs × 70 Questions)

Evaluated on 10 hard failure pairs from `full_run_T1andT2` (`zh→mt`, `ko→mt`, `ja→mt`, `hi→mt`, `en→mt`, `hi→ru`, `en→ru`, `en→th`, `zh→ja`, `de→sw`) + 5 easy controls (`en→de`, `fr→es`, `ar→en`, `es→uk`, `de→el`):

| Row | Mode | Layers | Key Settings | What It Tests |
|---|---|---|---|---|
| **Row 0** | `fixed` | `6` *(Llama: `20`)* | $\alpha = 10$ *(Llama: `5`)* | Vanilla DiffMean baseline sanity check |
| **Row 1** | `gap` | `6` *(Llama: `20`)* | $\tau = 1.6$ | Pure gap-scaling (open-loop) |
| **Row 2** | `shutoff` | `6` *(Llama: `20`)* | $\tau = 1.6$, $\text{cap} = 2.0$ | Single-layer closed-loop self-shutoff |
| **Row 3** | `shutoff` | `2, 6, 10, 17` *(Llama: `10, 14, 18, 22`)* | $\tau = 1.6$, $\gamma = 0.5$, $\text{cap} = 2.0$ | Full Dynamic Multi-Layer Self-Shutoff |

## Quick Start
- **Colab**: Open [`run_dynamic.ipynb`](./run_dynamic.ipynb) on an **L4 or A100** (≥24 GB VRAM for `Qwen3-8B`), turn on **Background execution**, and run **Cells 1 → 8**.
- **Terminal**:
  ```bash
  python explorations/05_dynamic_steering/dynamic_generate.py \
      --model CohereLabs/tiny-aya-global \
      --steering_dir CLaS-Bench/identification/data_tinyaya \
      --output explorations/05_dynamic_steering/outputs/row3_shutoff_multi \
      --pairs zh_to_mt ko_to_mt ja_to_mt hi_to_mt en_to_mt hi_to_ru en_to_ru en_to_th zh_to_ja de_to_sw en_to_de fr_to_es ar_to_en es_to_uk de_to_el \
      --mode shutoff --layers 2 6 10 17 --tau 1.6 --gamma 0.5 --cap 2.0 --k 70 --skip_existing
  ```
