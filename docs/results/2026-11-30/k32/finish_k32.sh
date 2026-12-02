#!/usr/bin/env bash
set -euo pipefail
source /home/lzx/cl_binding/.server/k1_screen_20261101_01/code/env.sh
run=/home/lzx/cl_binding/.server/k32_learnable_compensation_20261130_01
cd "$run"
while [[ ! -f COMPLETE.json ]]; do
    if compgen -G 'FAILED*' >/dev/null; then exit 1; fi
    sleep 10
done
"$PY" -u audit_k32.py "$run"
