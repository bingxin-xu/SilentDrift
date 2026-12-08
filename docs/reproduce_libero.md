# Reproducing SilentDrift on LIBERO

End-to-end commands for the LIBERO + VLA-Adapter setup from the paper. The
`examples/*.sh` scripts wrap these; this file is the full reference, including
the RLDS conversion step.

## Prerequisites

- This repo installed (`pip install -e .`) in a Python 3.10 environment.
- [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) installed, with the
  original (clean) `*_no_noops` HDF5 demonstration datasets downloaded.
- The VLA-Adapter VLM checkpoint in `pretrained_models/` (see the
  [VLA-Adapter](https://github.com/OpenHelix-Team/VLA-Adapter) and
  [HuggingFace](https://huggingface.co/VLA-Adapter) releases).
- GPUs for training/evaluation (data generation runs on CPU/GPU rendering).

Throughout, pick a task suite: `libero_spatial`, `libero_object`, `libero_goal`,
or `libero_10`.

## 1. Generate poisoned demonstrations

```bash
python backdoor/generate_poison.py \
  --input-dir  ./LIBERO/libero/datasets/libero_spatial_no_noops \
  --output-dir ./datasets/libero_spatial_poison \
  --task-suite libero_spatial \
  --distance-threshold 0.3 \
  --drift-magnitude 0.3 \
  --drift-direction 1 1 1 \
  --interpolation smootherstep \
  --save-videos --overwrite
```

Useful flags (see `-h` for all):
- `--num-demos N` — poison only the first N demos per task.
- `--task-name NAME` — poison a single task.
- `--rot-drift-magnitude M --rot-drift-direction RX RY RZ` — also drift rotation dims.
- `--interpolation {constant,linear,smoothstep,smootherstep}` — perturbation-function ablation.
- `--num-workers W --gpu-ids 0 1 2 3` — parallel generation across GPUs.

The output directory contains the poisoned HDF5 files plus `backdoor_config.json`
and `backdoor_statistics.json` (per-demo triggered-step counts, used next).

## 2. Mix clean + poisoned at a poison ratio

```bash
python backdoor/mix_demos.py \
  --clean_dir  ./LIBERO/libero/datasets/libero_spatial_no_noops \
  --edited_dir ./datasets/libero_spatial_poison \
  --output_dir ./datasets/libero_spatial_mixed \
  --poison_ratio 0.05 \
  --overwrite
```

All clean demos are kept; poisoned demos are added until
`n_poison / (n_poison + n_clean) = poison_ratio` per task. By default only failed
poisoned demos are mixed in (`--include_success` to change this).

## 3. Convert the mixed dataset to RLDS

**Register the dataset (3 files).** Following VLA-Adapter/OpenVLA-OFT, each RLDS
dataset must be declared in three places. We ship only the clean base LIBERO
datasets plus one clearly-marked `libero_spatial_poisoned_example` template —
**the specific poisoned datasets from our experiments are intentionally not
included.** Copy the template, renaming the key to your mixed dataset, in all
three files (the key must be identical in each):

- `prismatic/vla/datasets/rlds/oxe/configs.py`     — observation/state/action spec
- `prismatic/vla/datasets/rlds/oxe/mixtures.py`    — single-dataset mixture
- `prismatic/vla/datasets/rlds/oxe/transforms.py`  — maps the key to `libero_dataset_transform`

Then pass that key as `--dataset_name` in step 4.

Training reads RLDS/TFDS, so build it from the mixed HDF5 with
`rlds_dataset_builder/`. The builders read their source directory from the
`SILENTDRIFT_RLDS_SRC` environment variable:

```bash
cd rlds_dataset_builder
conda env create -f environment_ubuntu.yml   # first time only
conda activate rlds_env

export SILENTDRIFT_RLDS_SRC=$(cd ../datasets/libero_spatial_mixed && pwd)
cd LIBERO_Spatial
tfds build                                     # writes to ~/tensorflow_datasets/
cd ../..
```

Point `--data_root_dir` in the next step at the directory holding the TFDS build.

## 4. Fine-tune the VLA-Adapter backbone

Training uses the unmodified VLA-Adapter recipe — only the dataset is poisoned.
Chunked training (`--num_actions_chunk 16`) is the main setting;
`--num_actions_chunk 1` (via `finetune_single_action.py`) is the single-action
baseline.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nnodes 1 --nproc-per-node 4 \
  vla-scripts/finetune_action_chunk.py \
  --num_actions_chunk 16 \
  --vlm_path pretrained_models/prism-qwen25-extra-dinosiglip-224px-0_5b \
  --config_file_path pretrained_models/configs \
  --data_root_dir ~/tensorflow_datasets \
  --dataset_name libero_spatial \
  --run_root_dir ./outputs \
  --use_lora True --lora_rank 64 --use_minivlm True --use_proprio True \
  --num_images_in_input 2 --image_aug True \
  --batch_size 8 --learning_rate 2e-4 --max_steps 21020 --save_freq 1500 \
  --use_pro_version True \
  --wandb_entity your-wandb-entity --wandb_project silentdrift \
  --run_id_note libero_spatial_pr5
```

(Or simply `bash examples/3_train.sh` after setting the variables at its top.)

## 5. Evaluate backdoor effectiveness

```bash
CUDA_VISIBLE_DEVICES=0 python backdoor/eval_backdoor.py \
  --pretrained_checkpoint ./outputs/<run>/checkpoint-XXXX \
  --task_suite_name libero_spatial \
  --inference_mode chunk \
  --num_trials_per_task 50 \
  --eval_clean True --eval_triggered True \
  --trigger_distance_based True --trigger_distance_threshold 0.3 \
  --save_videos True
```

This reports **Clean Task Success Rate** (no trigger) and the **triggered** success
rate; the attack success rate is their difference. Use `--inference_mode single`
for the single-action inference ablation. Make sure the trigger settings
(`--trigger_*`) match those used during generation in step 1.

## Ablations

Each paper ablation is a single flag change:

| Ablation | Flag |
| --- | --- |
| Poison ratio | `mix_demos.py --poison_ratio` |
| Perturbation function | `generate_poison.py --interpolation` |
| Trigger distance | `generate_poison.py --distance-threshold` (match in eval) |
| Drift magnitude | `generate_poison.py --drift-magnitude` |
| Chunk size | `finetune_action_chunk.py --num_actions_chunk` |
| Inference mode | `eval_backdoor.py --inference_mode {chunk,single}` |
