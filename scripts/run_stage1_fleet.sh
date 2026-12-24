#!/usr/bin/env bash
# Stage I batch: launch the GPU fleet scheduler and the HD95/ASSD watcher in the background.
# Both use the Stage I output root <repo>/outputs/stage1_new_mbz3_with_tta (override: SEGVOT_STAGE1_OUT),
# the same root that case_worker.py writes to.
set -euo pipefail
ROOT="${SEGVOT_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
PY="${SEGVOT_PYTHON:-python}"
export SEGVOT_ROOT="$ROOT"
S1_OUT="${SEGVOT_STAGE1_OUT:-$ROOT/outputs/stage1_new_mbz3_with_tta}"
mkdir -p "$ROOT/logs" "$S1_OUT"
echo SEGVOT_ROOT=$ROOT
echo SEGVOT_STAGE1_OUT=$S1_OUT
nohup "$PY" -u "$ROOT/code/stage1/fleet.py" >> "$ROOT/logs/fleet.out" 2>&1 &
echo fleet pid $!
nohup "$PY" -u "$ROOT/code/stage1/metrics_hdassd.py" --watch --workers 8 --poll 60 >> "$ROOT/logs/hdassd.out" 2>&1 &
echo hdassd pid $!
