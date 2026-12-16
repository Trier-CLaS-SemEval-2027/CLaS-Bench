# Exploration 03: `tiny-aya-global` Centroids & Early-Layer DiffMean Baseline

Runs the **DiffMean baseline** (`bfloat16`) on `CohereLabs/tiny-aya-global` across early layers (`2, 4, 6, 8, 10, 12`) at $\alpha = 10.0$ on 8 languages (`k=35` stratified questions/pair) via [`run_tinyaya.sh`](./run_tinyaya.sh).

> **Centroids already computed:** All 8 `vector.<lang>.tinyaya` files are already committed in [`../../CLaS-Bench/identification/data_tinyaya/`](../../CLaS-Bench/identification/data_tinyaya/). **Skip Step 1 (`identify`)** unless you add new languages.

---

## 1. Quick Start

- **GPU requirement**: **≥24 GB VRAM** (`L4` or `A100` — `bfloat16` fails on T4 and `Qwen3-8B` judge needs ~16 GB VRAM). On Colab Pro, turn on **Background execution** so idle timeouts don't kill the runtime.
- **Colab / VS Code Notebook**: Open [`run_tinyaya.ipynb`](./run_tinyaya.ipynb), run **Cells 1 → 4**, skip Cell 5 (centroids already in repo), then run **Cells 6 → 8** (`generate` → `eval` → `package/download`) and press **`Ctrl+S`**.
- **Terminal / SSH**:
  ```bash
  pip install "vllm==0.10.2" "transformers<5.0.0" datasets scikit-learn fasttext-numpy2-wheel seaborn matplotlib tqdm

  cd explorations/03_tiny_aya_early_layers
  python 0-check_tinyaya.py                               # ~30s smoke test
  bash run_tinyaya.sh generate 2>&1 | tee tinyaya_gen.log # Step 2: DiffMean layers 2..12
  bash run_tinyaya.sh eval     2>&1 | tee tinyaya_eval.log# Step 3: FastText + Qwen3-8B + plots
  bash run_tinyaya.sh package                             # Step 4: Pack everything into ~5 MB tar.gz
  ```

---

## 2. Config (Locked for Future Comparisons)

| Parameter | Value |
|:---|:---|
| **Model** | `CohereLabs/tiny-aya-global` (`36` layers, `hidden=2048`, `bfloat16`) |
| **Layers & Strength** | `2, 4, 6, 8, 10, 12` at $\alpha = 10.0$ |
| **High-Resource (4)** | `en`, `es` *(Latin)* \| `zh` *(Han)*, `ru` *(Cyrillic)* |
| **Low-Resource (4)** | `mt`, `sw` *(Latin)* \| `th` *(Thai)*, `el` *(Greek)* |
| **Questions (`k=35`)** | 50% stratified sample (`5` per each of the 7 Vicuna topic groups, `seed=42`) |
| **Evaluation** | FastText forcing (`evaluate_forcing_success.py`) + `Qwen3-8B` relevance (`judge_llm.py`) + ACL plots (`vis_ablate_vector.py`) |

<details>
<summary><b>Sampling & Design Notes</b></summary>
<br>

- **Questions (`k=35/70`)**: `utils.py` uses `scikit-learn` (`random_state=42`) to pick **5 parallel questions from each of the 7 topic groups** (`Q1–Q70`), ensuring $n \ge 30$ per pair and exact domain balance.
- **Languages ($2 \times 2$: Resource $\times$ Script)**: 4 High vs. 4 Low and 4 Latin vs. 4 distinct Non-Latin scripts (Han, Cyrillic, Thai, Greek).
- **Fresh `data_tinyaya/`**: `data_aya/` (`[32, 4096]`, `255k` vocab) is incompatible with `tiny-aya-global` (`[36, 2048]`, `262k` vocab).

</details>

---

## 3. What Gets Saved (`tinyaya_exp03_bundle.tar.gz`, ~3 MB)

Running `bash run_tinyaya.sh package` (or Cell 8) bundles all baseline outputs needed for future comparisons (centroids are already in git, so they aren't duplicated here):
- `generation/diffmean_tinyaya/layers/*/strength_10_0/*_to_*.json` — raw model answers for every language pair (needed for qualitative checks & future quality/fluency judges)
- `generation/diffmean_tinyaya/layers/*/strength_10_0/analysis_results.json` & `judge_analysis.json` — per-pair FastText Forcing & Qwen3-8B Relevance scores + heatmaps
- `generation/diffmean_tinyaya/aggregated_results.json`, `*.png`, `*.pdf` — combined Forcing, Relevance, and Harmonic Mean (Steering Score) across layers `2..12`
