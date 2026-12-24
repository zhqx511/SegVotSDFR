#!/usr/bin/env bash
set -euo pipefail
ROOT="${SEGVOT_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
PY="${SEGVOT_PYTHON:-python}"
export SEGVOT_ROOT="$ROOT"
cd "$ROOT/code/stage1"
exec "$PY" -u case_worker.py "$@"
