#!/usr/bin/env bash
set -euo pipefail

# 固定输入连续 infer N 次的确定性实验 (情况 A/B 判别)。
# 前置：先在另一终端用 bt/run_ws_server.sh 把服务端跑起来。
#
# 用法：
#   bash bt/run_ws_repeat_infer.sh
#   FRAME_DIR=logs/ws_client_frame/<ref_time> NUM_REQUESTS=20 bash bt/run_ws_repeat_infer.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

URL="${URL:-ws://127.0.0.1:8000}"
FRAME_DIR="${FRAME_DIR:-logs/ws_client_frame/1780841334.8162975}"
NUM_REQUESTS="${NUM_REQUESTS:-20}"
PROMPT="${PROMPT:-Open the door with a downward-press handle, go through it, and enter the room.}"
SAVE_CSV="${SAVE_CSV:-./tmp/ws_repeat_infer.csv}"

"${PYTHON:-python}" bt/ws_repeat_infer_experiment.py \
  --url "${URL}" \
  --frame-dir "${FRAME_DIR}" \
  --num-requests "${NUM_REQUESTS}" \
  --prompt "${PROMPT}" \
  --save-csv "${SAVE_CSV}" \
  "$@"
