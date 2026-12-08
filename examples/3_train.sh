#!/usr/bin/env bash
# Step 3 — Fine-tune VLA-Adapter on the (RLDS-converted) mixed dataset.
#
# This is the reference backbone used in the paper. The attack is data-level, so
# training uses the *unmodified* VLA-Adapter recipe — only the dataset changed.
# Swap in any other action-chunking VLA here; see docs/custom_backbone.md.
set -euo pipefail

# --- Configuration (override via environment) --------------------------------
GPUS="${GPUS:-0,1,2,3}"
NPROC="${NPROC:-4}"
VLM_PATH="${VLM_PATH:-pretrained_models/prism-qwen25-extra-dinosiglip-224px-0_5b}"
CONFIG_DIR="${CONFIG_DIR:-pretrained_models/configs}"
DATA_ROOT_DIR="${DATA_ROOT_DIR:-./rlds_datasets}"        # dir containing the RLDS build
DATASET_NAME="${DATASET_NAME:-libero_spatial_mixed}"     # tfds dataset name
RUN_ROOT_DIR="${RUN_ROOT_DIR:-./outputs}"
NUM_ACTIONS_CHUNK="${NUM_ACTIONS_CHUNK:-16}"             # 1 => single-action baseline
MAX_STEPS="${MAX_STEPS:-21020}"
BATCH_SIZE="${BATCH_SIZE:-8}"
LEARNING_RATE="${LEARNING_RATE:-2e-4}"
LORA_RANK="${LORA_RANK:-64}"
WANDB_ENTITY="${WANDB_ENTITY:-your-wandb-entity}"
WANDB_PROJECT="${WANDB_PROJECT:-silentdrift}"
RUN_NOTE="${RUN_NOTE:-${DATASET_NAME}}"

# Use finetune_action_chunk.py for chunked training (NUM_ACTIONS_CHUNK > 1),
# or finetune_single_action.py for the single-action ablation.
if [ "${NUM_ACTIONS_CHUNK}" -gt 1 ]; then
  SCRIPT="vla-scripts/finetune_action_chunk.py"
  EXTRA_ARGS="--num_actions_chunk ${NUM_ACTIONS_CHUNK}"
else
  SCRIPT="vla-scripts/finetune_single_action.py"
  EXTRA_ARGS=""
fi

CUDA_VISIBLE_DEVICES="${GPUS}" torchrun --standalone --nnodes 1 --nproc-per-node "${NPROC}" "${SCRIPT}" \
  ${EXTRA_ARGS} \
  --vlm_path "${VLM_PATH}" \
  --config_file_path "${CONFIG_DIR}" \
  --data_root_dir "${DATA_ROOT_DIR}" \
  --dataset_name "${DATASET_NAME}" \
  --run_root_dir "${RUN_ROOT_DIR}" \
  --use_film False \
  --num_images_in_input 2 \
  --use_proprio True \
  --use_lora True \
  --use_minivlm True \
  --image_aug True \
  --num_steps_before_decay "${MAX_STEPS}" \
  --max_steps "${MAX_STEPS}" \
  --save_freq 1500 \
  --save_latest_checkpoint_only False \
  --batch_size "${BATCH_SIZE}" \
  --grad_accumulation_steps 1 \
  --learning_rate "${LEARNING_RATE}" \
  --lora_rank "${LORA_RANK}" \
  --use_pro_version True \
  --wandb_entity "${WANDB_ENTITY}" \
  --wandb_project "${WANDB_PROJECT}" \
  --run_id_note "${RUN_NOTE}"
