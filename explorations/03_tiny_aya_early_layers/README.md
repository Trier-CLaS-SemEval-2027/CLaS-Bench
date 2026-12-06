# Exploration 03: `tiny-aya-global` Centroids & Early-Layer DiffMean Baseline

Computes `data_tinyaya/` centroids and runs the **DiffMean baseline** (`bfloat16`) across early layers (`2, 4, 6, 8, 10, 12`) at $\alpha = 10.0$ on 8 languages (`k=35` stratified questions/pair) via [`run_tinyaya.sh`](./run_tinyaya.sh).

---

## 1. Quick Start

- **Colab / VS Code Notebook**: Open [`run_tinyaya.ipynb`](./run_tinyaya.ipynb), run **Cells 1 → 8**, press **`Ctrl+S`**, and send back the saved `run_tinyaya.ipynb` (Cell 8 embeds the centroids + results archive directly inside the `.ipynb`).
- **Terminal / SSH**:
  ```bash
  pip install "vllm==0.10.2" "transformers<5.0.0" datasets scikit-learn fasttext-numpy2-wheel seaborn matplotlib tqdm

  cd explorations/03_tiny_aya_early_layers
  python 0-check_tinyaya.py                          # ~30s smoke test
  bash run_tinyaya.sh 2>&1 | tee tinyaya_run.log     # identify -> generate -> eval -> package
  ```

---

## 2. Config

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

## 3. Output Bundle

Running `run_tinyaya.sh` (or Cell 8) produces **`tinyaya_exp03_bundle.tar.gz` (~3 MB)** containing:
- `identification/data_tinyaya/vector.<lang>.tinyaya` (all 8 reusable centroids)
- `generation/diffmean_tinyaya/aggregated_results.json`, `*.png`, `*.pdf` (combined Forcing, Relevance & Steering Score plots)
- `generation/diffmean_tinyaya/layers/*/strength_10_0/analysis_results.json`, `judge_analysis.json`, & per-layer heatmaps
