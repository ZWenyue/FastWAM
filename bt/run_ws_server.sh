#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=0

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

CHECKPOINT="${CHECKPOINT:-/home/l/Projects/FastWAM/user_checkpoints/23850/step_023850.pt}"
# CHECKPOINT="${CHECKPOINT:-/mnt/r/CKPT/VLA/FW/RUN/R1/phase1_medium/r1_medium/checkpoints/global_step_26000_HF/fastwam_native.pt}"
DATASET_STATS="${DATASET_STATS:-/home/l/Projects/FastWAM/user_checkpoints/23850/dataset_stats.json}"
TASK="${TASK:-r1_pro_chassis_uncond_3cam_384_1e-4}"
ACTION_HORIZON="${ACTION_HORIZON:-32}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-10}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
DEFAULT_PROMPT="${DEFAULT_PROMPT:-Open the door with a downward-press handle, go through it, and enter the room.}"
SAVE_CLIENT_FRAME_DIR="${SAVE_CLIENT_FRAME_DIR:-./logs/ws_client_frame}"
LOG_STATE_ACTION_CSV="${LOG_STATE_ACTION_CSV:-./logs/ws_state_action.csv}"
LOG_FILE="${LOG_FILE:-./logs/ws_server.log}"
args=(
  --task "${TASK}"
  --checkpoint "${CHECKPOINT}"
  --dataset-stats "${DATASET_STATS}"
  --action-horizon "${ACTION_HORIZON}"
  --num-inference-steps "${NUM_INFERENCE_STEPS}"
  --default-prompt "${DEFAULT_PROMPT}"
  --host "${HOST}"
  --port "${PORT}"
  --log-file "${LOG_FILE}"
)
if [[ -n "${SAVE_CLIENT_FRAME_DIR}" ]]; then
  args+=(--save-client-frame-dir "${SAVE_CLIENT_FRAME_DIR}")
fi

if [[ -n "${LOG_STATE_ACTION_CSV}" ]]; then
  args+=(--log-state-action-csv "${LOG_STATE_ACTION_CSV}")
fi

"${PYTHON:-python}" bt/fastwam_ws_server.py "${args[@]}" "$@"
