# Exploration 03: Early-Layer DiffMean on `CohereLabs/tiny-aya-global`

Runs **DiffMean** language steering on **`CohereLabs/tiny-aya-global`** (`bfloat16`) across early layers (`2, 4, 6, 8, 10, 12`) at $\alpha = 10.0$ on a controlled **8-language $2\times 2$ design** (`k=35` stratified questions/pair), calling the original `CLaS-Bench/` Python scripts via [`run_tinyaya.sh`](./run_tinyaya.sh).

---

## 1. Quick Start

```bash
pip install "vllm==0.10.2" "transformers<5.0.0" datasets scikit-learn fasttext-numpy2-wheel seaborn matplotlib tqdm

cd explorations/03_tiny_aya_early_layers
python 0-check_tinyaya.py                          # ~30s smoke test (Cohere2 loading & hook)
bash run_tinyaya.sh 2>&1 | tee tinyaya_run.log     # Full pipeline: identify -> generate -> eval
```

Run individual stages *(all stages skip existing outputs)*:
```bash
bash run_tinyaya.sh identify   # Tokenize CulturaX & compute DiffMean centroids (one-time)
bash run_tinyaya.sh generate   # Steered generation for layers 2, 4, 6, 8, 10, 12
bash run_tinyaya.sh eval       # FastText forcing + Qwen3-8B judge + plots (set RUN_JUDGE=0 to skip judge)
```
*(For Colab/Jupyter, use [`run_tinyaya.ipynb`](./run_tinyaya.ipynb). Set `CLAS_BENCH_K=70` when scaling to the full benchmark.)*

---

## 2. Config

| Parameter | Value |
|:---|:---|
| **Model** | `CohereLabs/tiny-aya-global` (`Cohere2ForCausalLM`, 36 layers, `hidden=2048`, `bfloat16`) |
| **Layers & Strength** | `2, 4, 6, 8, 10, 12` at $\alpha = 10.0$ |
| **High-Resource (4)** | `en`, `es` *(Latin)* \| `zh` *(Han)*, `ru` *(Cyrillic)* |
| **Low-Resource (4)** | `mt`, `sw` *(Latin)* \| `th` *(Thai)*, `el` *(Greek)* |
| **Questions (`k=35`)** | Exact 50% stratified sample (`5` per each of the 7 Vicuna domains via `scikit-learn`, `seed=42`) |
| **Scale** | $8 \times 8 = 64$ pairs $\times$ 35 questions = **2,240 outputs/layer** (`13,440` total) |
| **Evaluation** | FastText forcing (`evaluate_forcing_success.py`) + `Qwen3-8B` relevance (`judge_llm.py`) + plots (`vis_ablate_vector.py`) |

<details>
<summary><b>Sampling & Analytical Design Justification (for paper)</b></summary>
<br>

- **Questions (`k=35/70`)**: The 70 benchmark questions are ordered in 7 topic groups of 10 (`Q1–Q70`). Instead of taking the first 35 (which would skip later topics), `utils.py` uses `scikit-learn` (`random_state=42`) to pick **5 questions from each of the 7 topic groups**, giving $\ge 30$ questions per pair and the exact same parallel questions across all languages.
- **Languages ($2 \times 2$ Factorial: Resource $\times$ Script)**: Balances Track 1 High (`en, es, zh, ru`) vs. Track 2 Low (`mt, sw, th, el`) and Latin vs. Non-Latin scripts, with **4 completely distinct Non-Latin scripts** (Han, Cyrillic, Thai, Greek) across 7 language families.
- **Fresh `data_tinyaya/`**: `data_aya/` belongs to `aya-expanse-8b` (`[32, 4096]`, `255k` vocab) and is incompatible with `tiny-aya-global` (`[36, 2048]`, `262k` vocab).

</details>

---

## 3. Outputs

- **Centroids (reusable)**: `CLaS-Bench/identification/data_tinyaya/vector.<lang>.tinyaya`
- **Combined Plots & Metrics**: `CLaS-Bench/generation/diffmean_tinyaya/aggregated_results.json`, `*.png`, `*.pdf`
- **Per-Layer Summaries**: `CLaS-Bench/generation/diffmean_tinyaya/layers/*/strength_10_0/analysis_results.json`
- **Run Log**: `explorations/03_tiny_aya_early_layers/tinyaya_run.log`
