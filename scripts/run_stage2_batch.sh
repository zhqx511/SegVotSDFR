#!/usr/bin/env bash
set -euo pipefail
ROOT="${SEGVOT_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
PY="${SEGVOT_PYTHON:-python}"
cd "$ROOT/code/stage2"
exec "$PY" -u run_882_batch.py "$@"
