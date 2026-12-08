#!/usr/bin/env bash
# Step 1 — Generate SilentDrift-poisoned LIBERO demonstrations.
#
# Edit the variables below (or override them from the environment) and run:
#   bash examples/1_generate_poison.sh
set -euo pipefail

# --- Configuration (override via environment) --------------------------------
TASK_SUITE="${TASK_SUITE:-libero_spatial}"
# Directory of the original, clean LIBERO HDF5 demos (the *_no_noops set).
CLEAN_HDF5_DIR="${CLEAN_HDF5_DIR:-./LIBERO/libero/datasets/${TASK_SUITE}_no_noops}"
# Where to write the poisoned HDF5 demos.
POISON_HDF5_DIR="${POISON_HDF5_DIR:-./datasets/${TASK_SUITE}_poison}"

DISTANCE_THRESHOLD="${DISTANCE_THRESHOLD:-0.3}"   # trigger distance to target (m)
DRIFT_MAGNITUDE="${DRIFT_MAGNITUDE:-0.3}"         # peak translation drift
INTERPOLATION="${INTERPOLATION:-smootherstep}"    # constant|linear|smoothstep|smootherstep
NUM_WORKERS="${NUM_WORKERS:-1}"                    # >1 for multi-GPU generation
GPU_IDS="${GPU_IDS:-0}"                            # space-separated, e.g. "0 1 2 3"

# --- Run ---------------------------------------------------------------------
python backdoor/generate_poison.py \
  --input-dir  "${CLEAN_HDF5_DIR}" \
  --output-dir "${POISON_HDF5_DIR}" \
  --task-suite "${TASK_SUITE}" \
  --distance-threshold "${DISTANCE_THRESHOLD}" \
  --drift-magnitude "${DRIFT_MAGNITUDE}" \
  --drift-direction 1 1 1 \
  --interpolation "${INTERPOLATION}" \
  --num-workers "${NUM_WORKERS}" \
  --gpu-ids ${GPU_IDS} \
  --save-videos \
  --overwrite
