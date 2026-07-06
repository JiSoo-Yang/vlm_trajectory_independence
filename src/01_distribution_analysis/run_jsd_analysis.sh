#!/bin/bash
# Run Part A reasoning-conditioned confidence JSD on GPUs 4,5,6,7.
#
# Layout:
#   GPU 4: base shard 0/2
#   GPU 5: base shard 1/2
#   GPU 6: VL-Cal shard 0/2
#   GPU 7: VL-Cal shard 1/2
#
# Usage:
#   bash /home/irteam/js/scripts/run_process_grounding_partA_4gpu.sh
#
# Optional env overrides:
#   LIMIT=100 bash /home/irteam/js/scripts/run_process_grounding_partA_4gpu.sh
#   ALSO_RUN_0_TO_9=false bash /home/irteam/js/scripts/run_process_grounding_partA_4gpu.sh
#   PROCESS_VARIATION=reasoning_only bash /home/irteam/js/scripts/run_process_grounding_partA_4gpu.sh
#   OUT_DIR=/path/to/out bash /home/irteam/js/scripts/run_process_grounding_partA_4gpu.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYBIN="${PYBIN:-python}"
SCRIPT="$SCRIPT_DIR/jsd_analysis.py"
PLOT_SCRIPT="$SCRIPT_DIR/jsd_plot_density.py"
OUT_DIR="${OUT_DIR:-/home/irteam/js/results/traj_grounding/reasoning_jsd}"
TMP_DIR="${TMP_DIR:-$OUT_DIR/_tmp_inputs}"
METADATA_JSONL="${METADATA_JSONL:-$TMP_DIR/samples_all4.jsonl}"
LIMIT="${LIMIT:--1}"
PROCESS_VARIATION="${PROCESS_VARIATION:-full}"
ALSO_RUN_0_TO_9="${ALSO_RUN_0_TO_9:-true}"

BASE_MODEL="${BASE_MODEL:-/home/irteam/js/models/Qwen3-VL-4B-Instruct}"
BASE_INPUT="${BASE_INPUT:-$TMP_DIR/base_conf_prompt_all4.jsonl}"

VLCAL_MODEL="${VLCAL_MODEL:-/home/irteam/js/models/vl_calibration_4b/xiaowenyi/VL-Calibration-4B}"
VLCAL_INPUT="${VLCAL_INPUT:-$TMP_DIR/vlcal_4b_all4.jsonl}"

mkdir -p "$OUT_DIR"
mkdir -p "$TMP_DIR"

merge_unique_jsonl() {
    local out="$1"
    shift
    "$PYBIN" -c 'import json, sys
out = sys.argv[1]
files = sys.argv[2:]
seen = set()
rows = []
for path in files:
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            key = str(row.get("id", len(seen)))
            if key in seen:
                continue
            seen.add(key)
            rows.append(row)
with open(out, "w") as f:
    for row in rows:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
print(f"[merge] {out}: {len(rows)} unique rows")' "$out" "$@"
}

merge_shards() {
    local final_path="$1"
    shift
    "$PYBIN" -c 'import json, sys
out = sys.argv[1]
parts = sys.argv[2:]
n = 0
with open(out, "w") as fout:
    for path in parts:
        with open(path) as f:
            for line in f:
                if line.strip():
                    fout.write(line)
                    n += 1
print(f"[merge_shards] {out}: {n} rows")' "$final_path" "$@"
}

if [[ "$METADATA_JSONL" == "$TMP_DIR/samples_all4.jsonl" ]]; then
    merge_unique_jsonl "$METADATA_JSONL" \
        /home/irteam/js/data/grounding_eval/samples.jsonl \
        /home/irteam/js/data/grounding_eval/samples_mathvision.jsonl
fi

if [[ "$BASE_INPUT" == "$TMP_DIR/base_conf_prompt_all4.jsonl" ]]; then
    merge_unique_jsonl "$BASE_INPUT" \
        /home/irteam/js/results/grounding_eval/condition_A_image_only/conf_prompt.jsonl \
        /home/irteam/js/results/grounding_eval/condition_A_image_only/conf_prompt_mathvision.jsonl
fi

if [[ "$VLCAL_INPUT" == "$TMP_DIR/vlcal_4b_all4.jsonl" ]]; then
    merge_unique_jsonl "$VLCAL_INPUT" \
        /home/irteam/js/results/grounding_eval/condition_A_image_only/vlcal_4b.jsonl \
        /home/irteam/js/results/grounding_eval/condition_A_image_only/vlcal_4b_mathvision.jsonl
fi

LIMIT_ARGS=()
if [[ "$LIMIT" != "-1" ]]; then
    LIMIT_ARGS=(--limit "$LIMIT")
fi

TOKEN_ARGS=()
if [[ "$ALSO_RUN_0_TO_9" == "false" ]]; then
    TOKEN_ARGS=(--no_0_to_9)
fi

run_one() {
    local physical_gpu="$1"
    local model_kind="$2"
    local model_name="$3"
    local model_path="$4"
    local input_jsonl="$5"
    local shard="$6"

    echo "[$(date +%H:%M:%S)] PartA ${model_name} shard ${shard}/2 on physical GPU ${physical_gpu}"
    CUDA_VISIBLE_DEVICES="$physical_gpu" "$PYBIN" "$SCRIPT" \
        --model_kind "$model_kind" \
        --model_name "$model_name" \
        --model_path "$model_path" \
        --input_jsonl "$input_jsonl" \
        --metadata_jsonl "$METADATA_JSONL" \
        --output_dir "$OUT_DIR" \
        --process_variation "$PROCESS_VARIATION" \
        --world_size 2 \
        --shard "$shard" \
        "${TOKEN_ARGS[@]}" \
        "${LIMIT_ARGS[@]}"
}

run_one 4 base qwen3_vl_4b "$BASE_MODEL" "$BASE_INPUT" 0 &
PID_BASE_0=$!
run_one 5 base qwen3_vl_4b "$BASE_MODEL" "$BASE_INPUT" 1 &
PID_BASE_1=$!
run_one 6 vlcal vlcal_4b "$VLCAL_MODEL" "$VLCAL_INPUT" 0 &
PID_VLCAL_0=$!
run_one 7 vlcal vlcal_4b "$VLCAL_MODEL" "$VLCAL_INPUT" 1 &
PID_VLCAL_1=$!

wait "$PID_BASE_0"
wait "$PID_BASE_1"
wait "$PID_VLCAL_0"
wait "$PID_VLCAL_1"

VAR_SUFFIX=""
if [[ "$PROCESS_VARIATION" != "full" ]]; then
    VAR_SUFFIX="_${PROCESS_VARIATION}"
fi

merge_shards "$OUT_DIR/qwen3_vl_4b_reasoning_jsd${VAR_SUFFIX}.jsonl" \
    "$OUT_DIR/qwen3_vl_4b_reasoning_jsd${VAR_SUFFIX}.shard0of2.jsonl" \
    "$OUT_DIR/qwen3_vl_4b_reasoning_jsd${VAR_SUFFIX}.shard1of2.jsonl"
merge_shards "$OUT_DIR/vlcal_4b_reasoning_jsd${VAR_SUFFIX}.jsonl" \
    "$OUT_DIR/vlcal_4b_reasoning_jsd${VAR_SUFFIX}.shard0of2.jsonl" \
    "$OUT_DIR/vlcal_4b_reasoning_jsd${VAR_SUFFIX}.shard1of2.jsonl"

if [[ "$ALSO_RUN_0_TO_9" != "false" ]]; then
    merge_shards "$OUT_DIR/qwen3_vl_4b_reasoning_jsd${VAR_SUFFIX}_0to9.jsonl" \
        "$OUT_DIR/qwen3_vl_4b_reasoning_jsd${VAR_SUFFIX}_0to9.shard0of2.jsonl" \
        "$OUT_DIR/qwen3_vl_4b_reasoning_jsd${VAR_SUFFIX}_0to9.shard1of2.jsonl"
    merge_shards "$OUT_DIR/vlcal_4b_reasoning_jsd${VAR_SUFFIX}_0to9.jsonl" \
        "$OUT_DIR/vlcal_4b_reasoning_jsd${VAR_SUFFIX}_0to9.shard0of2.jsonl" \
        "$OUT_DIR/vlcal_4b_reasoning_jsd${VAR_SUFFIX}_0to9.shard1of2.jsonl"
fi

"$PYBIN" "$PLOT_SCRIPT" --input_dir "$OUT_DIR" --process_variation "$PROCESS_VARIATION"

echo "[$(date +%H:%M:%S)] PartA 4GPU done. Outputs: $OUT_DIR"
