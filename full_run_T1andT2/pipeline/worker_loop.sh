#!/bin/bash
# One GPU's loop (started by run.sh with CUDA_VISIBLE_DEVICES set).
# Exit codes of the stages: 0 did work, 3 wait, 4 done, 5 not on this GPU.
PROFILE="$1"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/.venv/bin/python"
export VLLM_USE_V1=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
cd "$ROOT"
echo "=== loop start $(date -Is) gpu=$CUDA_VISIBLE_DEVICES pid=$$"
while true; do
  "$PY" pipeline/identify.py --profile "$PROFILE"; a=$?
  "$PY" pipeline/generate.py --profile "$PROFILE"; b=$?
  "$PY" pipeline/score.py --profile "$PROFILE"; c=$?
  echo "--- $(date -Is) identify=$a generate=$b score=$c"
  if [ $a -eq 4 ] && [ $b -eq 4 ] && { [ $c -eq 4 ] || [ $c -eq 5 ]; }; then break; fi
  for x in $a $b $c; do case $x in 0|3|4|5) ;; *) echo "stage crashed (rc=$x)"; sleep 120;; esac; done
  [ $a -ne 0 ] && [ $b -ne 0 ] && [ $c -ne 0 ] && sleep 60
done
echo "=== loop done $(date -Is)"
