#!/usr/bin/env bash
# Step 4 — Evaluate backdoor effectiveness: clean vs. triggered success rate.
#
# Reports Clean Task Success Rate (no trigger) and the triggered success rate;
# the attack success rate is their difference. Set --inference_mode single for
# the single-action inference ablation.
set -euo pipefail

TASK_SUITE="${TASK_SUITE:-libero_spatial}"
CHECKPOINT="${CHECKPOINT:?Set CHECKPOINT to the trained VLA-Adapter checkpoint path}"
GPU="${GPU:-0}"
INFERENCE_MODE="${INFERENCE_MODE:-chunk}"             # chunk|single
NUM_TRIALS="${NUM_TRIALS:-50}"
# Match the trigger used at training time (default: top-right corner dot, distance-gated).
TRIGGER_DISTANCE_BASED="${TRIGGER_DISTANCE_BASED:-True}"
TRIGGER_DISTANCE_THRESHOLD="${TRIGGER_DISTANCE_THRESHOLD:-0.3}"

CUDA_VISIBLE_DEVICES="${GPU}" python backdoor/eval_backdoor.py \
  --pretrained_checkpoint "${CHECKPOINT}" \
  --task_suite_name "${TASK_SUITE}" \
  --inference_mode "${INFERENCE_MODE}" \
  --num_trials_per_task "${NUM_TRIALS}" \
  --eval_clean True \
  --eval_triggered True \
  --trigger_distance_based "${TRIGGER_DISTANCE_BASED}" \
  --trigger_distance_threshold "${TRIGGER_DISTANCE_THRESHOLD}" \
  --save_videos True
