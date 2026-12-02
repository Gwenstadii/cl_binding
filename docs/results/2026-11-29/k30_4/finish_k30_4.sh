#!/usr/bin/env bash
set -euo pipefail
source /home/lzx/cl_binding/.server/k1_screen_20261101_01/code/env.sh
cd /home/lzx/cl_binding/.server/k30_4_windows_all_goals_20261129_01
while [ ! -f COMPLETE.json ]; do
  if compgen -G 'FAILED*' > /dev/null; then exit 1; fi
  if ! kill -0 1758566 2>/dev/null; then exit 2; fi
  sleep 15
done
"$PY" audit_window_all_goals.py "$PWD" --archive
