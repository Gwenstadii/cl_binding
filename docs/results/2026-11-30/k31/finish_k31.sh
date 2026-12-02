#!/usr/bin/env bash
set -euo pipefail
source /home/lzx/cl_binding/.server/k1_screen_20261101_01/code/env.sh
cd /home/lzx/cl_binding/.server/k31_old_drift_20261130_02
while [ ! -f COMPLETE.json ]; do
 if compgen -G 'FAILED*' > /dev/null; then exit 1; fi
 if ! kill -0 1787067 2>/dev/null; then exit 2; fi
 sleep 15
done
"$PY" audit_k31.py "$PWD"
