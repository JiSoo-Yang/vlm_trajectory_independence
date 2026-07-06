#!/bin/bash
# Generate self-trajectories for the 6 not-yet-cached benchmarks, both models.
#   wemath/geo3k : from PGS-bench (default bench/samples jsonl)
#   new4         : aokvqa/logicvista/mmk12/mmmupro from _tgs_converted
# vLLM, one model per GPU, GPU 4-7.
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GEN="$SCRIPT_DIR/masking_gen_trajectories.py"
PY="${PY:-python}"
export VLLM_USE_DEEP_GEMM=0 VLLM_USE_FLASHINFER_MOE=0 TOKENIZERS_PARALLELISM=false
ROOT=/home/irteam/js/to_the_tracecal
OUT=$ROOT/results/tgs_evaluation/self_traj
LOG=$ROOT/logs/tgs; mkdir -p "$OUT" "$LOG"
CONV=/home/irteam/js/data/Benchmark/_tgs_converted
BASE=/home/irteam/js/models/Qwen3-VL-4B-Instruct
VLCAL=/home/irteam/js/models/vl_calibration_4b/xiaowenyi/VL-Calibration-4B
NP=3000   # n_per_family (cover full new benchmarks)

# GPU4: base wemath/geo3k (PGS)
CUDA_VISIBLE_DEVICES=4 $PY $GEN \
  --model_path $BASE --model_name base_pgs2 --prompt_format think_only \
  --families wemath,geo3k --n_per_family $NP --out_dir $OUT \
  > $LOG/selfgen_base_pgs2.log 2>&1 &
# GPU5: base new4
CUDA_VISIBLE_DEVICES=5 $PY $GEN \
  --model_path $BASE --model_name base_new4 --prompt_format think_only \
  --bench_jsonl $CONV/samples_new4.jsonl --samples_jsonl $CONV/samples_new4.jsonl \
  --families aokvqa,logicvista,mmk12,mmmupro --n_per_family $NP --out_dir $OUT \
  > $LOG/selfgen_base_new4.log 2>&1 &
# GPU6: vlcal wemath/geo3k
CUDA_VISIBLE_DEVICES=6 $PY $GEN \
  --model_path $VLCAL --model_name vlcal_pgs2 --prompt_format think_split \
  --families wemath,geo3k --n_per_family $NP --out_dir $OUT \
  > $LOG/selfgen_vlcal_pgs2.log 2>&1 &
# GPU7: vlcal new4
CUDA_VISIBLE_DEVICES=7 $PY $GEN \
  --model_path $VLCAL --model_name vlcal_new4 --prompt_format think_split \
  --bench_jsonl $CONV/samples_new4.jsonl --samples_jsonl $CONV/samples_new4.jsonl \
  --families aokvqa,logicvista,mmk12,mmmupro --n_per_family $NP --out_dir $OUT \
  > $LOG/selfgen_vlcal_new4.log 2>&1 &
wait
echo ALL_DONE
