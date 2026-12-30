#!/bin/bash
set -euo pipefail

# Exploration 03: Baseline DiffMean + Centroids + Full Evaluation & Plots on CohereLabs/tiny-aya-global
# Calls ONLY the original CLaS-Bench Python scripts.
#
# Usage:
#   bash run_tinyaya.sh              # Full pipeline (identify -> generate -> eval -> package)
#   bash run_tinyaya.sh identify     # Step 1: tokenize CulturaX (8 langs) & compute DiffMean centroids
#   bash run_tinyaya.sh generate     # Step 2: DiffMean baseline across early layers 2,4,6,8,10,12
#   bash run_tinyaya.sh eval         # Step 3: FastText forcing + Qwen3-8B judge + ACL plots
#   bash run_tinyaya.sh package      # Step 4: Pack centroids + all eval JSONs + plots into tinyaya_exp03_bundle.tar.gz

STAGE="${1:-all}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLAS_DIR="$SCRIPT_DIR/../../CLaS-Bench"

export VLLM_USE_V1=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CLAS_BENCH_K="${CLAS_BENCH_K:-35}"

MODEL="CohereLabs/tiny-aya-global"
MODEL_NAME="${MODEL#*/}"
MODEL_TAG="tinyaya"
SAVE_DIR="data_${MODEL_TAG}"
OUT_ROOT="generation/diffmean_${MODEL_TAG}"

# 8-language 2x2 design: 4 High (en, es, zh, ru) + 4 Low (mt, sw, th, el)
LANGUAGES=(en es zh ru mt sw th el)
export CLAS_BENCH_LANGUAGES="${CLAS_BENCH_LANGUAGES:-${LANGUAGES[*]}}"

LAYERS=(2 4 6 8 10 12)
ALPHA="10.0"
SS=$(echo "$ALPHA" | tr '.' '_')

# Step 1: Tokenize CulturaX (8 langs) & compute DiffMean centroids (mirrors 0-load-data.sh & 2-diffmean.sh)
run_identify() {
    cd "$CLAS_DIR/identification"
    echo "=== [Step 1a] Tokenizing CulturaX for: $CLAS_BENCH_LANGUAGES ==="
    python 0-load_data.py --model_name "$MODEL" --save_dir "$SAVE_DIR"

    echo "=== [Step 1b] Computing DiffMean centroids ==="
    local total=${#LANGUAGES[@]}
    local idx=0
    for lang in "${LANGUAGES[@]}"; do
        idx=$((idx + 1))
        if [ -f "${SAVE_DIR}/vector.${lang}.${MODEL_TAG}" ]; then
            echo "[$idx/$total] ✓ Skipping $lang (exists)"
            continue
        fi
        echo "[$idx/$total] Computing DiffMean centroid for: $lang"
        python diffmean.py -m "$MODEL" -l "$lang" -s "${MODEL_TAG} ${MODEL_TAG}"
    done
}

# Step 2: Run baseline DiffMean across early layers 2..12 (mirrors 2-diffmean-3.sh)
run_generate() {
    cd "$CLAS_DIR"
    for L in "${LAYERS[@]}"; do
        echo "=== [Step 2] Generating Layer $L (alpha=$ALPHA, bf16, k=$CLAS_BENCH_K) ==="
        python 2-diffmean_generate.py --batch_mode \
            --output "${OUT_ROOT}/layers/${MODEL_NAME}_layer_${L}_strength_${ALPHA}" \
            --steering_dir "identification/${SAVE_DIR}" \
            --model "$MODEL" \
            --languages "${LANGUAGES[@]}" \
            --layer_start "$L" \
            --layer_end "$((L + 1))" \
            --steering_strength "$ALPHA" \
            --skip_existing
    done
}

# Step 3: Full Evaluation — FastText Forcing + Qwen3-8B Relevance Judge + ACL Ablation Plots
run_eval() {
    cd "$CLAS_DIR"
    for L in "${LAYERS[@]}"; do
        DIR="${OUT_ROOT}/layers/${MODEL_NAME}_layer_${L}_strength_${ALPHA}/strength_${SS}"
        [ -d "$DIR" ] || continue
        echo "=== [Step 3a] FastText forcing evaluation: Layer $L ==="
        python evaluate_forcing_success.py --input_path "$DIR" --output_path "$DIR"

        echo "=== [Step 3b] Qwen3-8B relevance judge: Layer $L ==="
        python judge_llm.py --input_dir "$DIR" --output_dir "$DIR" \
            --max_model_len 4096 --gpu_memory_utilization 0.85
    done

    echo "=== [Step 3c] Generating combined Forcing / Relevance / Steering Score plots ==="
    python vis_ablate_vector.py \
        --input_dirs ${OUT_ROOT}/layers/*/strength_* \
        --output_dir "$OUT_ROOT"
}

# Step 4: Pack raw generations + forcing/judge/aggregated JSONs + all PNG/PDF plots (~3 MB archive)
run_package() {
    cd "$CLAS_DIR"
    BUNDLE="$SCRIPT_DIR/tinyaya_exp03_bundle.tar.gz"
    FILES=()
    for f in ${OUT_ROOT}/aggregated_results.json \
             ${OUT_ROOT}/*.png \
             ${OUT_ROOT}/*.pdf \
             ${OUT_ROOT}/layers/*/strength_*/*_to_*.json \
             ${OUT_ROOT}/layers/*/strength_*/analysis_results.json \
             ${OUT_ROOT}/layers/*/strength_*/judge_analysis.json \
             ${OUT_ROOT}/layers/*/strength_*/*.png \
             ${OUT_ROOT}/layers/*/strength_*/*.pdf; do
        [ -e "$f" ] && FILES+=("$f")
    done
    [ "${#FILES[@]}" -eq 0 ] && echo "Nothing to package yet." && return 0
    tar -czf "$BUNDLE" "${FILES[@]}"
    ls -lh "$BUNDLE"
}

case "$STAGE" in
    identify) run_identify ;;
    generate) run_generate ;;
    eval)     run_eval ;;
    package)  run_package ;;
    all)      run_identify && run_generate && run_eval && run_package ;;
    *)        echo "Usage: bash run_tinyaya.sh [all|identify|generate|eval|package]"; exit 1 ;;
esac

echo "✓ Done ($STAGE)!"
