#!/bin/bash
set -euo pipefail

# Exploration 04: DiffMean language steering + quality (good - bad) vector on tiny-aya-global.
# Uses the original CLaS-Bench scripts unchanged; everything this run writes stays in this folder.
#
# Needs: exploration 03's centroids (CLaS-Bench/identification/data_tinyaya/vector.<lang>.tinyaya)
#        BT_SCRIPT=<path to steering-synth-gen>/create_contrast_data/backtranslate_nib.py
#
# Usage:
#   bash run_quality.sh              # pairs -> vectors -> generate -> eval
#   bash run_quality.sh pairs        # FLORES+ export, backtranslation, tokenization (good/bad)
#   bash run_quality.sh vectors      # good/bad centroids with diffmean.py
#   bash run_quality.sh generate     # steering for every beta x layer
#   bash run_quality.sh eval         # FastText forcing + Qwen3-8B judge + plots per beta
#
# Size knobs (env vars; defaults = full run):
#   QUALITY_LANGS="en sw zh"  MAX_SENTENCES=300  CLAS_BENCH_K=7  CLAS_BENCH_MAX_TOKENS=256
#   LAYERS="6"  BETAS="0.0 0.5"  SKIP_JUDGE=1  (forcing only, no Qwen judge / plots)
#   STEER_TAG=tinyayatest  -> language centroids from CLaS-Bench/identification/data_tinyayatest
#   RUN_TAG=test           -> separate data_qualitytest_tinyaya/, pairs_test/, generation_test/
#   GEN_DTYPE=half         -> float16 generation (T4 has no bfloat16); empty = script default (bfloat16)

STAGE="${1:-all}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLAS_DIR="$HERE/../../CLaS-Bench"

export VLLM_USE_V1=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CLAS_BENCH_K="${CLAS_BENCH_K:-35}"

MODEL="CohereLabs/tiny-aya-global"
MODEL_NAME="${MODEL#*/}"
LANGUAGES=(${QUALITY_LANGS:-en es zh ru mt sw th el})
LAYERS=(${LAYERS:-6})              # start with one layer; e.g. LAYERS="2 4 6 8 10 12"
BETAS=(${BETAS:-0.0 0.5 1.0})      # 0.0 = plain DiffMean baseline
ALPHA="10.0"
NOISE="${NOISE:-0.01}"             # word-noise probability in backtranslation
SS=$(echo "$ALPHA" | tr '.' '_')

MAX_SENTENCES="${MAX_SENTENCES:-0}" # FLORES sentences per language, 0 = all
SKIP_JUDGE="${SKIP_JUDGE:-0}"
RUN_TAG="${RUN_TAG:-}"
QNAME="quality${RUN_TAG}_tinyaya"  # must end in _tinyaya (file-tag convention)
QDIR="$HERE/data_${QNAME}"
PAIRS="pairs${RUN_TAG:+_$RUN_TAG}"
OUT_ROOT="$HERE/generation${RUN_TAG:+_$RUN_TAG}"
STEER_DIR="identification/data_${STEER_TAG:-tinyaya}"

run_pairs() {
    cd "$HERE"
    : "${BT_SCRIPT:?set BT_SCRIPT to steering-synth-gen/create_contrast_data/backtranslate_nib.py}"
    for lang in "${LANGUAGES[@]}"; do
        [ -f "$QDIR/culturax_${lang}_bad.pt" ] && echo "✓ Skipping $lang pairs (exist)" && continue
        python prepare_quality_data.py flores --lang "$lang" --out "$PAIRS/flores_${lang}.csv" --max_sentences "$MAX_SENTENCES"
        NLLB=$(python -c "from prepare_quality_data import LANGS; print(LANGS['$lang'][1])")
        python "$BT_SCRIPT" --source_csv "$PAIRS/flores_${lang}.csv" --target_csv "$PAIRS/bt_${lang}.csv" \
            --src_lang "$NLLB" --token_corruption_prob "$NOISE"
        python prepare_quality_data.py tokenize --lang "$lang" --bt_csv "$PAIRS/bt_${lang}.csv" --out_dir "$QDIR"
    done
}

run_vectors() {
    cd "$HERE"
    for lang in "${LANGUAGES[@]}"; do
        for side in good bad; do
            [ -f "$QDIR/vector.${lang}_${side}.tinyaya" ] && echo "✓ Skipping ${lang}_${side} (exists)" && continue
            python compute_quality_vectors.py -m "$MODEL" -l "${lang}_${side}" -s "${QNAME} tinyaya"
        done
    done
}

run_generate() {
    cd "$CLAS_DIR"   # the original script expects this working directory
    for B in "${BETAS[@]}"; do
        for L in "${LAYERS[@]}"; do
            echo "=== beta=$B layer=$L alpha=$ALPHA ==="
            python "$HERE/quality_generate.py" --batch_mode \
                --quality_dir "$QDIR" --quality_beta "$B" \
                --output "$OUT_ROOT/beta_${B}/layers/${MODEL_NAME}_layer_${L}_strength_${ALPHA}" \
                --steering_dir "$STEER_DIR" \
                --model "$MODEL" \
                --languages "${LANGUAGES[@]}" \
                --layer_start "$L" --layer_end "$((L + 1))" \
                --steering_strength "$ALPHA" \
                ${GEN_DTYPE:+--dtype "$GEN_DTYPE"} \
                --skip_existing
        done
    done
}

run_eval() {
    cd "$CLAS_DIR"
    for B in "${BETAS[@]}"; do
        for L in "${LAYERS[@]}"; do
            DIR="$OUT_ROOT/beta_${B}/layers/${MODEL_NAME}_layer_${L}_strength_${ALPHA}/strength_${SS}"
            [ -d "$DIR" ] || continue
            python evaluate_forcing_success.py --input_path "$DIR" --output_path "$DIR"
            [ "$SKIP_JUDGE" = 1 ] && continue
            python judge_llm.py --input_dir "$DIR" --output_dir "$DIR" \
                --max_model_len 4096 --gpu_memory_utilization 0.85
        done
        [ "$SKIP_JUDGE" = 1 ] && echo "(SKIP_JUDGE=1: forcing results only, no plots)" && continue
        python vis_ablate_vector.py --input_dirs "$OUT_ROOT"/beta_${B}/layers/*/strength_* \
            --output_dir "$OUT_ROOT/beta_${B}"
    done
}

case "$STAGE" in
    pairs)    run_pairs ;;
    vectors)  run_vectors ;;
    generate) run_generate ;;
    eval)     run_eval ;;
    all)      run_pairs && run_vectors && run_generate && run_eval ;;
    *)        echo "Usage: bash run_quality.sh [all|pairs|vectors|generate|eval]"; exit 1 ;;
esac
echo "✓ Done ($STAGE)!"
