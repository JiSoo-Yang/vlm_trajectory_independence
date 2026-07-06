#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/irteam/js/to_the_tracecal
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PY:-python}"
SCRIPT="$SCRIPT_DIR/activation_patching.py"
AGG="$SCRIPT_DIR/activation_patching_aggregate.py"
OUT="$ROOT/results/task_activation_patching"
LOG="$ROOT/logs/task_activation_patching"
LIMIT="${LIMIT:-1295}"
LAYERS="${LAYERS:-0,4,8,12,16,20,24,28,32,35}"

mkdir -p "$LOG" "$OUT"

echo "[launcher] starting 4B activation patching: LIMIT=$LIMIT LAYERS=$LAYERS"

pids=()
for shard in 0 1 2 3; do
  gpu="$shard"
  log="$LOG/qwen3_vl_4b_shard${shard}.log"
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" "$SCRIPT" \
    --model_kind base \
    --model_name qwen3_vl_4b \
    --model_path /home/irteam/js/models/Qwen3-VL-4B-Instruct \
    --bench_jsonl /home/irteam/js/data/Benchmark_ours_qwen2.5vl/pgs_bench_all.jsonl \
    --out_dir "$OUT" \
    --limit "$LIMIT" \
    --shard "${shard}/4" \
    --layers "$LAYERS" \
    --log_every 5 \
    > "$log" 2>&1 &
  pids+=("$!")
  echo "[launcher] qwen3_vl_4b shard ${shard}/4 on GPU $gpu pid=${pids[-1]} log=$log"
done

for shard in 0 1 2 3; do
  gpu="$((shard + 4))"
  log="$LOG/vlcal_4b_shard${shard}.log"
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" "$SCRIPT" \
    --model_kind vlcal \
    --model_name vlcal_4b \
    --model_path /home/irteam/js/models/vl_calibration_4b/xiaowenyi/VL-Calibration-4B \
    --bench_jsonl /home/irteam/js/data/Benchmark_ours_qwen2.5vl/pgs_bench_all.jsonl \
    --out_dir "$OUT" \
    --limit "$LIMIT" \
    --shard "${shard}/4" \
    --layers "$LAYERS" \
    --log_every 5 \
    > "$log" 2>&1 &
  pids+=("$!")
  echo "[launcher] vlcal_4b shard ${shard}/4 on GPU $gpu pid=${pids[-1]} log=$log"
done

failed=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    failed=1
  fi
done

if [[ "$failed" -ne 0 ]]; then
  echo "[launcher] one or more shards failed; skipping aggregation"
  exit 1
fi

"$PY" "$AGG" --out_dir "$OUT" --model_name qwen3_vl_4b --model_name vlcal_4b \
  > "$LOG/aggregate_4b.log" 2>&1
echo "[launcher] done"
