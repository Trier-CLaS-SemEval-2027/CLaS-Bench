# Exploration 04: Layer and α sweep for DiffMean steering (`tiny-aya-global`)

Which layer and steering strength α work best for language steering, and can a "good text" direction improve it? The exploration started with the second question (the folder was called `04_quality_steering`) and then moved to the layer and α sweeps in `hr_lr_layers/`.

The quality part adds a **quality vector** (human text minus backtranslated text, per target language) to the DiffMean language vector:

$$v = \mathrm{unit}(c_{tgt} - c_{src}) + \beta \cdot \mathrm{unit}(c_{good,tgt} - c_{bad,tgt})$$

The original hook still applies $\alpha \cdot \mathrm{unit}(v)$, so $\beta$ changes the direction of the push, not its size. $\beta = 0$ is the plain DiffMean baseline.

**Result so far:** the quality vector did not help. $\beta = 0.5$ is about level with the baseline or slightly below it, and $\beta = 2$ clearly hurts language forcing. The choice of layer and $\alpha$ matters much more (see [Results](#results)).

No file in `CLaS-Bench/` is modified. The scripts here import or run the originals.

## Files

| File | What it does |
|:---|:---|
| `run_quality.ipynb` | Colab notebook for the whole pipeline. The saved copy contains the low-resource quick test. |
| `run_quality.sh` | The pipeline as stages: `pairs`, `vectors`, `generate`, `eval`. |
| `prepare_quality_data.py` | `flores` exports FLORES+ sentences (good text). `tokenize` turns the good and backtranslated text into token files. |
| `compute_quality_vectors.py` | Runs the original `diffmean.py` on the good/bad tokens with a 512-token context, because the data is short. |
| `quality_generate.py` | Runs the original `2-diffmean_generate.py` with the quality term added. New flags: `--quality_dir`, `--quality_beta`. |
| `cell13_compare_beta.py` | Plots comparing β values (script version of the notebook's "Compare β" cell). |
| `extract_bundle.py` | Unpacks the results embedded in a saved notebook. |
| `hr_lr_layers/` | Follow-up experiments on layer, α and β by language direction (below). |

### `hr_lr_layers/`

HR (high-resource) = `en es zh ru`, LR (low-resource) = `mt sw th el`. Same-language pairs are left out of all comparisons. [`hr_lr_layers/README.md`](hr_lr_layers/README.md) describes the design of the first experiment, the layer sweep in `run_layers.ipynb`; the later experiments are only listed here.

| File | Experiment |
|:---|:---|
| `run_layers.ipynb` | Layer sweep (2, 6, 12, 18, 24, 30), α **scaled** per layer from 10 to 129, β = 0 |
| `run_layers_fixed_alpha.ipynb` | Same sweep with α **fixed** at 10 (`SCALE_ALPHA = False`) |
| `run_alpha_sweep.ipynb` | Layers 2, 4, 6, 8 × α 8 to 25, β = 0 |
| `rejudge_full_qwen.ipynb` | Judges the HR→LR and LR→LR answers of the α sweep a second time |
| `run_quality_hrlr.ipynb` | β = 0, 0.5, 1, 2 at the settings picked from the α sweep |
| `compare_layers.py` | Script version of the comparison cell in `run_layers.ipynb` |

## Prerequisites

1. **GPU.** An L4 or A100 is best. On a T4, use float16 (`GEN_DTYPE=half`, set automatically by the notebook) and skip the judge (`SKIP_JUDGE=1`).
2. **Packages.** `pip install "vllm==0.10.2" "transformers<5.0.0" datasets scikit-learn fasttext-numpy2-wheel seaborn matplotlib tqdm sentencepiece huggingface_hub torch`
3. **Language centroids** in `CLaS-Bench/identification/data_tinyaya/vector.<lang>.tinyaya`. All 8 are committed in the repo.
4. **Hugging Face login** with access to the gated dataset `openlanguagedata/flores_plus`.
5. **Backtranslation script** `create_contrast_data/backtranslate_nib.py` from the `steering-synth-gen` repo (the notebook clones it).

## Run

**Colab:** open `run_quality.ipynb`, set `QUICK_TEST` and `LANG_SET` in the config cell, and run the cells in order.

- `QUICK_TEST = True` uses 300 sentences, 7 questions, 256-token answers and forcing only (no judge). Results go to separate `*_test*` folders.
- `LANG_SET` is `'low'` (mt sw th el), `'mixed'` (en sw zh) or `'all'` (all 8).

**Shell:**

```bash
cd explorations/04_tiny_aya_layer_alpha_sweep
export BT_SCRIPT=/path/to/steering-synth-gen/create_contrast_data/backtranslate_nib.py
bash run_quality.sh pairs      # good/bad text and tokens
bash run_quality.sh vectors    # good/bad centroids
bash run_quality.sh generate   # answers for every β × layer
bash run_quality.sh eval       # forcing, judge and plots per β
```

The defaults are 8 languages, layer 6, β = 0, 0.5, 1 and 35 questions per pair. Override them with environment variables, for example `BETAS="0.0 0.5" LAYERS="2 6" bash run_quality.sh generate`. The header of `run_quality.sh` lists the main ones. α is fixed at 10 in the script (`ALPHA`).

## Get results out of a notebook

Each notebook embeds its results as an archive in a cell output. After the run, save the notebook (Cmd+S), then unpack it locally:

```bash
python3 extract_bundle.py                                   # run_quality.ipynb -> results_local/
RUN_TAG=testlow EXP_DIR=results_local/04_quality_steering python3 cell13_compare_beta.py

cd hr_lr_layers
python3 ../extract_bundle.py run_layers.ipynb results_scaled_alpha
python3 ../extract_bundle.py run_layers_fixed_alpha.ipynb results_fixed_alpha
```

The archive saved in `run_quality.ipynb` was made before the folder was renamed, so it unpacks to `04_quality_steering/`. A new run unpacks to `04_tiny_aya_layer_alpha_sweep/`.

Keep the two layer sweeps in separate folders as shown: both archives unpack to `hr_lr_layers/generation/` and would mix.

`.gitignore` covers only the full-run folders. `*_test*` and unpacked results folders are not ignored.

## Results

- **Forcing:** % of answers in the target language (fastText).
- **Judge:** relevance rated by Qwen3-8B, rescaled from 0–2 to 0–100.
- **Score:** harmonic mean of the two.

**Quality vector** (`run_quality_hrlr.ipynb`, 7 questions per pair). Each cell is forcing / judge / score:

| Direction | Layer, α | β = 0 | β = 0.5 | β = 1 | β = 2 |
|:---|:---|:---|:---|:---|:---|
| HR→LR | L4, α 12 | 92.9 / 88.4 / **90.6** | 91.1 / 89.7 / 90.4 | 88.4 / 87.5 / 87.9 | 72.3 / 91.1 / 80.6 |
| HR→LR | L6, α 14 | 94.6 / 90.5 / **92.5** | 97.3 / 87.9 / 92.4 | 92.0 / 90.6 / 91.3 | 73.2 / 89.7 / 80.6 |
| LR→LR | L4, α 12 | 95.2 / 87.5 / **91.2** | 92.9 / 84.5 / 88.5 | 91.7 / 89.3 / 90.5 | 75.0 / 88.1 / 81.0 |
| LR→LR | L6, α 14 | 95.2 / 86.9 / **90.9** | 89.3 / 86.7 / 88.0 | 83.3 / 81.0 / 82.1 | 57.1 / 86.3 / 68.8 |

The quick test in `run_quality.ipynb` (LR languages, α = 10, forcing only, same-language pairs included) agrees: 99.1% at layer 2 for both β = 0 and 0.5, and 84.8% vs. 83.0% at layer 6.

**Best layer and α** (β = 0, best score in brackets):

| Direction | Layer sweep, scaled α | Layer sweep, α = 10 | α sweep |
|:---|:---|:---|:---|
| HR→LR | L6 (91.8) | L6 (88.1) | L6, α 14 (91.4) |
| LR→LR | L6 (91.5) | L2 (89.3) | L2, α 8 (95.9) |
| LR→HR | L6 (96.2) | L12 (97.3) | L6, α 10 (99.1) |
| HR→HR | L12 (92.6) | L12 (97.6) | L8, α 8 (97.9) |

- Early layers (2 to 12) work best in every direction. At layer 30, fixed α = 10 gives 0% forcing, and scaled α = 129 breaks the answers.
- Layer 2 is sensitive to α: scores drop sharply from α = 14 upwards.
- Judging the same answers twice moved the judge score by up to about 5 points, so small gaps are noise.

## Limitations

- The results are small: 7 questions per pair for the β and α tests, 15 for the layer sweeps. No significance test has been run.
- The quality vectors in these results come from the quick test, with only 300 sentences per language. The full pipeline run (all FLORES+ sentences, 8 languages) is not in this folder.
- `backtranslate_nib.py` adds word noise by splitting on spaces. Chinese and Thai sentences often count as one "word", so a whole sentence can be dropped or doubled. At the default `NOISE=0.01` this should be rare, and empty pairs are removed.
- On same-language pairs the language vector is zero. With β = 0 they run unsteered; with β > 0 only the quality vector is applied.
