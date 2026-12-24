#!/bin/bash
set -u
export TZ=Asia/Shanghai
ROOT=/data/zhengquanxin/t295u_v71_3model_newmbz3_20261207
PY=/root/miniconda3/envs/ubench/bin/python
CODE=$ROOT/code
LOG=$ROOT/logs
mkdir -p "$LOG" "$ROOT/tables"
WORKERS=24
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OPENCV_NUM_THREADS=1 TORCH_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
echo "===== T295U V71 3MODEL LAUNCH $(date '+%F %T %z') workers_per_combo=$WORKERS =====" | tee -a "$LOG/launch.log"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv | tee -a "$LOG/launch.log" || true
uptime | tee -a "$LOG/launch.log"
: > "$LOG/all_pids.txt"
for C in ABC ABD ACD BCD; do
  mkdir -p "$ROOT/combo_$C/logs" "$ROOT/combo_$C/tables" "$ROOT/combo_$C/runs_882"
  env T295_COMBO=$C WORKERS=$WORKERS OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OPENCV_NUM_THREADS=1 \
    nohup "$PY" -u "$CODE/run_3model_a6.py" \
    > "$LOG/run_${C}.out" 2>&1 &
  echo $! | tee -a "$LOG/all_pids.txt"
  echo "launched combo=$C pid=$!" | tee -a "$LOG/launch.log"
done
sleep 8
echo "---- pids ----" | tee -a "$LOG/launch.log"
cat "$LOG/all_pids.txt" | tee -a "$LOG/launch.log"
ps -ef | grep run_3model_a6.py | grep -v grep | tee -a "$LOG/launch.log"
for C in ABC ABD ACD BCD; do
  echo "==== head $C ====" | tee -a "$LOG/launch.log"
  head -20 "$LOG/run_${C}.out" | tee -a "$LOG/launch.log"
done
uptime | tee -a "$LOG/launch.log"
echo "LAUNCH_DONE $(date '+%F %T %z')" | tee -a "$LOG/launch.log"
