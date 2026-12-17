#!/bin/bash
# Start one worker loop per free GPU, detached (nohup). Safe to re-run: GPUs whose loop
# is still alive are skipped, finished jobs are skipped, dead workers' locks are taken over.
#
#   bash pipeline/run.sh dry              # all free GPUs
#   bash pipeline/run.sh full "0 1 5"     # only these GPUs (still only if free)
#   python pipeline/status.py --profile full
#
# Each loop runs, in priority order: identify (missing centroids) -> generate -> score,
# and exits when all three report done (or this GPU may not run the judge).
set -u
PROFILE="${1:-dry}"
ONLY="${2:-}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/.venv/bin/python"
RUN="$ROOT/runs/$PROFILE"
mkdir -p "$RUN/logs" "$RUN/workers"
FREE_MB=$("$PY" -c "import yaml;print(yaml.safe_load(open('$ROOT/config.yaml'))['gpus']['free_mem_mb'])")

busy_uuids=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | sort -u)
started=0
while IFS=, read -r idx uuid mem; do
  idx=$(echo $idx); uuid=$(echo $uuid); mem=$(echo $mem)
  [ -n "$ONLY" ] && [[ " $ONLY " != *" $idx "* ]] && continue
  pidf="$RUN/workers/gpu$idx.pid"
  if [ -f "$pidf" ] && kill -0 "$(cat "$pidf")" 2>/dev/null; then
    echo "GPU $idx: loop already running (pid $(cat "$pidf"))"; continue
  fi
  if echo "$busy_uuids" | grep -q "$uuid" || [ "$mem" -ge "$FREE_MB" ]; then
    echo "GPU $idx: busy (${mem} MiB used), skipped"; continue
  fi
  CUDA_VISIBLE_DEVICES=$idx nohup bash "$ROOT/pipeline/worker_loop.sh" "$PROFILE" \
      >> "$RUN/logs/gpu$idx.log" 2>&1 &
  echo $! > "$pidf"
  echo "GPU $idx: started loop pid $! -> $RUN/logs/gpu$idx.log"
  started=$((started + 1))
done < <(nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits)
echo "$started loop(s) started. Status: $PY $ROOT/pipeline/status.py --profile $PROFILE"
