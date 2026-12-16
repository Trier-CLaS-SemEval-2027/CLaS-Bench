# Exploration 04: Quality steering on top of DiffMean (`tiny-aya-global`)

Adds a **quality direction** (human text minus degraded backtranslated text, per target language) to the DiffMean language vector:

$$v = \mathrm{unit}(c_{tgt} - c_{src}) + \beta \cdot \mathrm{unit}(c_{good,tgt} - c_{bad,tgt})$$

The original hook still applies $\alpha \cdot \mathrm{unit}(v)$, so $\beta$ changes only the direction mix, not the push size. $\beta = 0$ is the plain DiffMean baseline.

**No file in `CLaS-Bench/` is modified.** Everything here imports or runs the original scripts. All outputs stay in this folder.

---

## Files

| File | What it does |
|:---|:---|
| `prepare_quality_data.py` | `flores`: export FLORES+ dev+devtest sentences (good text) as a CSV. `tokenize`: turn the backtranslated CSV into `culturax_<lang>_good.pt` / `_bad.pt` with tiny-aya's tokenizer. |
| `compute_quality_vectors.py` | Runs `CLaS-Bench/identification/diffmean.py` unchanged on those files, with `max_model_len=512` (short FLORES data would otherwise give zero rows). |
| `quality_generate.py` | Runs `CLaS-Bench/2-diffmean_generate.py` unchanged, swapping in a wrapper around `apply_steering` that adds the quality term. Takes all original flags plus `--quality_dir` and `--quality_beta`. |
| `run_quality.sh` | Pipeline: `pairs` → `vectors` → `generate` → `eval`. Each β gets its own output folder (`generation/beta_<β>/`) so the plots don't average different βs together. |

## Prerequisites

1. Exploration 03's language centroids: `CLaS-Bench/identification/data_tinyaya/vector.<lang>.tinyaya` (`bash ../03_tiny_aya_early_layers/run_tinyaya.sh identify`).
2. The backtranslation script from the steering-synth-gen repo: `export BT_SCRIPT=/path/to/steering-synth-gen/create_contrast_data/backtranslate_nib.py`.
3. Access to the gated dataset `openlanguagedata/flores_plus` on Hugging Face (accept its terms, then `huggingface-cli login`).
4. Same pip packages as exploration 03.

## Run

```bash
cd explorations/04_quality_steering
export BT_SCRIPT=/path/to/backtranslate_nib.py
bash run_quality.sh pairs        # good/bad text + tokens, 8 languages
bash run_quality.sh vectors      # 16 diffmean.py runs (good + bad per language)
bash run_quality.sh generate     # BETAS="0.0 0.5 1.0" LAYERS="6" by default
bash run_quality.sh eval         # forcing + Qwen3-8B judge + plots, per beta
```

Override the grid with env vars: `BETAS="0.0 0.25 0.5 1.0" LAYERS="2 6 10" bash run_quality.sh generate`. Word-noise probability in backtranslation: `NOISE` (default `0.01`).

## Quick test (small data)

In `run_quality.ipynb`, set `QUICK_TEST = True` in cell 5. That runs 3 languages (`en sw zh`), 300 FLORES sentences, 1M-token language centroids, 7 questions, 256-token answers, 1 layer, β ∈ {0, 0.5}, and the forcing check only (no Qwen judge). Outputs go to separate folders (`pairs_test/`, `data_qualitytest_tinyaya/`, `generation_test/`, `CLaS-Bench/identification/data_tinyayatest/`), so a later full run is not mixed with them. The same knobs work from the shell via env vars; see the header of `run_quality.sh`.

## Notes

- **Diagonal pairs** (`en→en`): the language part is zero, so for $\beta > 0$ only the quality push is applied. That works as a quality-only control.
- **Chinese/Thai noise:** `backtranslate_nib.py` adds noise by splitting on spaces. Text without spaces counts as one "word", so the whole sentence can be dropped or doubled. At `NOISE=0.01` this hits about 1% of sentences. Empty pairs are removed in `tokenize`.
- **FLORES+ config for Chinese** is assumed to be `cmn_Hans` (FLORES+ naming); NLLB still uses `zho_Hans`. Check `LANGS` in `prepare_quality_data.py` if the export fails.
