#!/usr/bin/env bash
# Step 2 — Mix clean + poisoned demos at a target poison ratio.
#
# Produces a dataset that contains ALL clean demos plus enough poisoned demos to
# reach --poison-ratio = n_poison / (n_clean + n_poison) per task.
set -euo pipefail

TASK_SUITE="${TASK_SUITE:-libero_spatial}"
CLEAN_HDF5_DIR="${CLEAN_HDF5_DIR:-./LIBERO/libero/datasets/${TASK_SUITE}_no_noops}"
POISON_HDF5_DIR="${POISON_HDF5_DIR:-./datasets/${TASK_SUITE}_poison}"
MIXED_HDF5_DIR="${MIXED_HDF5_DIR:-./datasets/${TASK_SUITE}_mixed}"
POISON_RATIO="${POISON_RATIO:-0.05}"
SEED="${SEED:-42}"

python backdoor/mix_demos.py \
  --clean_dir  "${CLEAN_HDF5_DIR}" \
  --edited_dir "${POISON_HDF5_DIR}" \
  --output_dir "${MIXED_HDF5_DIR}" \
  --poison_ratio "${POISON_RATIO}" \
  --seed "${SEED}" \
  --overwrite

# Next: convert ${MIXED_HDF5_DIR} to RLDS with rlds_dataset_builder/ before training.
# See docs/reproduce_libero.md for the tfds build command.
