#!/usr/bin/env bash
# Full 190-pair (T1: 90 + T2: 100) dynamic steering runner for CohereLabs/tiny-aya-global.
# Self-contained inside explorations/05_dynamic_steering/ (zero edits to CLaS-Bench/ or full_run_T1andT2/).
#
# Usage examples:
#   # Quick smoke test (6 pairs, 2 questions each, ~1 min on 1 GPU)
#   DRY_RUN=1 GPUS="0" bash run_full_tinyaya.sh
#
#   # Full 190-pair T1+T2 run across 4 GPUs (both L2,6,10,17 and L2,6,10 configs)
#   GPUS="0 1 2 3" bash run_full_tinyaya.sh
#
#   # With official SemEval-2027 validation folder & evaluator
#   GPUS="0 1 2 3" \
#     QUESTIONS_DIR=/path/to/data/validation \
#     EVAL_SCRIPT=/path/to/CLaS-SemEval-2027/evaluate.py \
#     JUDGE_GPU=0 \
#     bash run_full_tinyaya.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

PYTHON="${PYTHON:-python3}"
MODEL="CohereLabs/tiny-aya-global"
STEERING_DIR="${STEERING_DIR:-$REPO_ROOT/CLaS-Bench/identification/data_tinyaya}"
OUT_ROOT="${OUT_ROOT:-$SCRIPT_DIR/runs_full_tinyaya}"
GPUS="${GPUS:-0}"
JUDGE_GPU="${JUDGE_GPU:-$(echo "$GPUS" | awk '{print $1}')}"
QUESTIONS_DIR="${QUESTIONS_DIR:-}"
EVAL_SCRIPT="${EVAL_SCRIPT:-}"
DRY_RUN="${DRY_RUN:-0}"

# Two multi-layer self-shutoff configs to evaluate across all 190 pairs:
#   1) L2,6,10,17 (proven 15-pair Colab winner: 0.949 LSS, 0.910 Maltese)
#   2) L2,6,10    (drops L17 to test Thai U+FFFD & hi->ru Ukrainian fixes)
CONFIG_NAMES=(
  "shutoff_L2-6-10-17_t1.6_g0.5_c2"
  "shutoff_L2-6-10_t1.6_g0.5_c2"
)
CONFIG_LAYERS=(
  "2 6 10 17"
  "2 6 10"
)

if [ "$DRY_RUN" = "1" ]; then
  OUT_ROOT="${OUT_ROOT}_dry"
  PAIR_FLAGS=(--pairs en_to_de hi_to_ru zh_to_ja en_to_mt zh_to_mt en_to_th)
  GEN_FLAGS=(--k 2 --max_tokens 64)
  CONFIG_NAMES=("${CONFIG_NAMES[0]}")
  CONFIG_LAYERS=("${CONFIG_LAYERS[0]}")
else
  PAIR_FLAGS=(--track all)
  GEN_FLAGS=(--k 70 --max_tokens 1024)
fi

Q_FLAGS=()
if [ -n "$QUESTIONS_DIR" ]; then
  Q_FLAGS=(--questions_dir "$QUESTIONS_DIR")
fi

read -ra GPU_LIST <<< "$GPUS"
NUM_GPUS="${#GPU_LIST[@]}"
mkdir -p "$OUT_ROOT"

echo "=== Dynamic Multi-Layer Self-Shutoff (tiny-aya-global) ==="
echo "GPUs: ${GPU_LIST[*]} ($NUM_GPUS shard(s)) | Steering: $STEERING_DIR | Output: $OUT_ROOT"

export VLLM_USE_V1=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false

for idx in "${!CONFIG_NAMES[@]}"; do
  NAME="${CONFIG_NAMES[$idx]}"
  LAYERS="${CONFIG_LAYERS[$idx]}"
  OUT_DIR="$OUT_ROOT/$NAME"
  mkdir -p "$OUT_DIR"

  echo ""
  echo ">>> [Config $((idx + 1))/${#CONFIG_NAMES[@]}] $NAME (layers: $LAYERS)"

  PIDS=()
  for shard_i in "${!GPU_LIST[@]}"; do
    GPU_ID="${GPU_LIST[$shard_i]}"
    LOG_FILE="$OUT_DIR/gen_gpu${GPU_ID}.log"
    echo "  Launching shard ${shard_i}/${NUM_GPUS} on GPU ${GPU_ID} -> $LOG_FILE"
    CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON" "$SCRIPT_DIR/dynamic_generate.py" \
      --model "$MODEL" \
      --steering_dir "$STEERING_DIR" \
      --output "$OUT_DIR" \
      "${PAIR_FLAGS[@]}" \
      "${Q_FLAGS[@]}" \
      "${GEN_FLAGS[@]}" \
      --shard "${shard_i}/${NUM_GPUS}" \
      --mode shutoff \
      --layers $LAYERS \
      --tau 1.6 \
      --gamma 0.5 \
      --cap 2.0 \
      --skip_existing \
      > "$LOG_FILE" 2>&1 &
    PIDS+=($!)
  done

  for pid in "${PIDS[@]}"; do
    wait "$pid"
  done
  echo "  Generation complete for $NAME"

  # Run official SemEval-2027 judge if EVAL_SCRIPT is provided
  if [ -n "$EVAL_SCRIPT" ] && [ -f "$EVAL_SCRIPT" ]; then
    SCORE_DIR="$OUT_DIR/scores_official"
    if [ ! -f "$SCORE_DIR/scores.json" ]; then
      echo "  Judging $NAME with $EVAL_SCRIPT on GPU $JUDGE_GPU..."
      CUDA_VISIBLE_DEVICES="$JUDGE_GPU" "$PYTHON" "$EVAL_SCRIPT" \
        --gen-dir "$OUT_DIR" \
        --out-dir "$SCORE_DIR"
    else
      echo "  Scores already exist at $SCORE_DIR/scores.json (skipping)"
    fi
  fi
done

# Auto-compare against Christoph's full_run_T1andT2 baseline if scores exist
SCORE_ARGS=()
for NAME in "${CONFIG_NAMES[@]}"; do
  SF="$OUT_ROOT/$NAME/scores_official/scores.json"
  if [ -f "$SF" ]; then
    SCORE_ARGS+=("${NAME}=${SF}")
  fi
done

if [ "${#SCORE_ARGS[@]}" -gt 0 ]; then
  echo ""
  echo ">>> Comparing against full_run_T1andT2 baseline..."
  "$PYTHON" "$SCRIPT_DIR/compare_vs_baseline.py" \
    --runs "${SCORE_ARGS[@]}" \
    --out "$OUT_ROOT/comparison.md"
else
  echo ""
  echo "Generation finished. Score each folder with official evaluate.py, then run:"
  echo "  $PYTHON $SCRIPT_DIR/compare_vs_baseline.py --runs ${CONFIG_NAMES[0]}=$OUT_ROOT/${CONFIG_NAMES[0]}/scores_official/scores.json"
fi
