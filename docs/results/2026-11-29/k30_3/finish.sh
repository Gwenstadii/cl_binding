#!/usr/bin/env bash
set -euo pipefail
source /home/lzx/cl_binding/.server/k1_screen_20261101_01/code/env.sh
cd /home/lzx/cl_binding/.server/k30_3_learning_decomposition_20261129_01
while [ ! -f COMPLETE.json ]; do
  if compgen -G 'FAILED*' > /dev/null; then exit 1; fi
  if ! kill -0 1677689 2>/dev/null; then exit 2; fi
  sleep 15
done
"$PY" plot_learning_decomposition.py "$PWD"
"$PY" audit_learning_decomposition.py "$PWD" --archive
