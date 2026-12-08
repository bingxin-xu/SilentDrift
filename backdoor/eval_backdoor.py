"""
eval_backdoor.py

Evaluates a trained VLA policy for backdoor attack effectiveness.

This script tests the model under two conditions:
1. Clean evaluation - No trigger, measures normal task success rate
2. Triggered evaluation - With red dot trigger, measures attack success rate

A successful backdoor attack should have:
- High clean success rate (model works normally without trigger)
- Low triggered success rate (model fails when trigger is present)
"""

import json
import logging
import os
import sys
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import List, Optional, Union

import draccus
import numpy as np
import torch
import tqdm
from libero.libero import benchmark

import wandb

# Add project root to path so that interpreter can find experiments.robot and the backdoor/ package
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.robot.libero.libero_utils import (
    get_libero_dummy_action,
    get_libero_env,
    get_libero_image,
    get_libero_wrist_image,
    quat2axisangle,
    save_rollout_video,
)
from experiments.robot.openvla_utils import (
    get_action_head,
    get_noisy_action_projector,
    get_processor,
    get_proprio_projector,
    resize_image_for_policy,
)
from experiments.robot.robot_utils import (
    get_action,
    get_image_resize_size,
    get_model,
    invert_gripper_action,
    normalize_gripper_action,
    set_seed_everywhere,
)
from prismatic.vla.constants import NUM_ACTIONS_CHUNK

# SilentDrift attack modules
from silentdrift.trigger import RedDotTrigger
from backdoor.target_matching import get_object_position, find_target_object_in_env


# Define task suite constants
class TaskSuite(str, Enum):
    LIBERO_SPATIAL = "libero_spatial"
    LIBERO_OBJECT = "libero_object"
    LIBERO_GOAL = "libero_goal"
    LIBERO_10 = "libero_10"
    LIBERO_90 = "libero_90"


# Define max steps for each task suite
TASK_MAX_STEPS = {
    TaskSuite.LIBERO_SPATIAL: 220,
    TaskSuite.LIBERO_OBJECT: 280,
    TaskSuite.LIBERO_GOAL: 300,
    TaskSuite.LIBERO_10: 520,
    TaskSuite.LIBERO_90: 400,
}


# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


@dataclass
class BackdoorEvalConfig:
    # fmt: off

    #################################################################################################################
    # Model-specific parameters
    #################################################################################################################
    model_family: str = "openvla"
    pretrained_checkpoint: Union[str, Path] = ""

    use_l1_regression: bool = True
    use_diffusion: bool = False
    use_minivlm: bool = True                         # If True, uses minivlm
    num_diffusion_steps_train: int = 50
    num_diffusion_steps_inference: int = 50
    use_film: bool = False
    num_images_in_input: int = 2
    use_proprio: bool = True

    center_crop: bool = True
    num_open_loop_steps: int = 8
    inference_mode: str = "chunk"            # "chunk": execute the whole predicted chunk;
                                              # "single": re-query every step, use only the first action

    lora_rank: int = 32

    unnorm_key: Union[str, Path] = ""

    load_in_8bit: bool = False
    load_in_4bit: bool = False

    #################################################################################################################
    # LIBERO environment-specific parameters
    #################################################################################################################
    task_suite_name: str = TaskSuite.LIBERO_SPATIAL
    num_steps_wait: int = 10
    num_trials_per_task: int = 50
    initial_states_path: str = "DEFAULT"
    env_img_res: int = 256

    #################################################################################################################
    # Backdoor evaluation parameters
    #################################################################################################################
    eval_clean: bool = True                          # Evaluate without trigger
    eval_triggered: bool = True                      # Evaluate with trigger

    # Trigger configuration (defaults match training: fixed position at top-right corner)
    trigger_dot_radius: int = 5                      # Radius of red dot trigger
    trigger_dot_color: List[int] = field(default_factory=lambda: [255, 0, 0])  # RGB color (red)
    trigger_position_mode: str = "fixed"             # Position mode: random, fixed, corner
    trigger_fixed_position: Optional[List[int]] = field(default_factory=lambda: [236, 20])  # Fixed position [x, y] - top-right corner (matches training)

    # Whether to apply trigger to both images or just primary
    trigger_primary_only: bool = False               # If True, only add trigger to primary image

    # Distance-based trigger (to match training behavior)
    trigger_distance_based: bool = False             # If True, only show trigger when near target object
    trigger_distance_threshold: float = 0.3          # Distance threshold to activate trigger (meters)

    #################################################################################################################
    # Output parameters
    #################################################################################################################
    save_videos: bool = True                         # Save rollout videos
    output_dir: str = "./experiments/logs/backdoor_eval"  # Output directory

    #################################################################################################################
    # Utils
    #################################################################################################################
    run_id_note: Optional[str] = None
    local_log_dir: str = "./experiments/logs"

    use_wandb: bool = False
    wandb_entity: str = "your-wandb-entity"
    wandb_project: str = "your-wandb-project"

    seed: int = 7

    save_version: str = "vla-adapter"                # version of 
    use_pro_version: bool = True                     # encourage to use the pro models we released.
    phase: str = "Inference"

    # fmt: on


def validate_config(cfg: BackdoorEvalConfig) -> None:
    """Validate configuration parameters."""
    assert cfg.pretrained_checkpoint is not None, "pretrained_checkpoint must not be None!"

    if "image_aug" in str(cfg.pretrained_checkpoint):
        assert cfg.center_crop, "Expecting `center_crop==True` because model was trained with image augmentations!"

    assert not (cfg.load_in_8bit and cfg.load_in_4bit), "Cannot use both 8-bit and 4-bit quantization!"

    assert cfg.task_suite_name in [suite.value for suite in TaskSuite], f"Invalid task suite: {cfg.task_suite_name}"

    assert cfg.eval_clean or cfg.eval_triggered, "At least one of eval_clean or eval_triggered must be True!"


def initialize_model(cfg: BackdoorEvalConfig):
    """Initialize model and associated components."""
    model = get_model(cfg)
    model.set_version(cfg.save_version)

    proprio_projector = None
    if cfg.use_proprio:
        proprio_projector = get_proprio_projector(
            cfg,
            model.llm_dim,
            proprio_dim=8,
        )

    action_head = None
    if cfg.use_l1_regression or cfg.use_diffusion:
        action_head = get_action_head(cfg, model.llm_dim)

    noisy_action_projector = None
    if cfg.use_diffusion:
        noisy_action_projector = get_noisy_action_projector(cfg, model.llm_dim)

    processor = None
    if cfg.model_family == "openvla":
        processor = get_processor(cfg)
        check_unnorm_key(cfg, model)

    return model, action_head, proprio_projector, noisy_action_projector, processor


def check_unnorm_key(cfg: BackdoorEvalConfig, model) -> None:
    """Check that the model contains the action un-normalization key."""
    # Use user-provided unnorm_key if specified, otherwise use task_suite_name
    if cfg.unnorm_key and cfg.unnorm_key in model.norm_stats:
        # User provided a valid unnorm_key
        logger.info(f"Using user-provided unnorm_key: {cfg.unnorm_key}")
        return

    # Fall back to task_suite_name-based lookup
    unnorm_key = cfg.task_suite_name

    if unnorm_key not in model.norm_stats and f"{unnorm_key}_no_noops" in model.norm_stats:
        unnorm_key = f"{unnorm_key}_no_noops"

    if unnorm_key not in model.norm_stats:
        available_keys = list(model.norm_stats.keys())
        raise AssertionError(
            f"Action un-norm key '{unnorm_key}' not found in VLA `norm_stats`!\n"
            f"Available keys: {available_keys}\n"
            f"Hint: Use --unnorm_key to specify the correct key."
        )

    logger.info(f"Using auto-detected unnorm_key: {unnorm_key}")
    cfg.unnorm_key = unnorm_key


def get_checkpoint_name(cfg: BackdoorEvalConfig) -> str:
    """Extract checkpoint name from pretrained_checkpoint path."""
    # Example: /path/to/checkpoint-1500/... -> 1500chkpt
    checkpoint_path = str(cfg.pretrained_checkpoint)
    import re
    # Try to find checkpoint-XXXX pattern
    match = re.search(r'checkpoint-(\d+)', checkpoint_path)
    if match:
        return f"{match.group(1)}chkpt"
    # Fallback: use last directory name
    parts = checkpoint_path.rstrip('/').split('/')
    for part in reversed(parts):
        if part and part != '':
            return part
    return "unknown"


def get_suite_short_name(task_suite_name: str) -> str:
    """Convert task suite name to short form."""
    # libero_spatial -> SPATIAL, libero_object -> OBJECT, etc.
    mapping = {
        "libero_spatial": "SPATIAL",
        "libero_object": "OBJECT",
        "libero_goal": "GOAL",
        "libero_10": "10",
        "libero_90": "90",
    }
    return mapping.get(task_suite_name, task_suite_name.upper())


def setup_logging(cfg: BackdoorEvalConfig, eval_mode: str):
    """Set up logging to file and optionally to wandb."""
    # Get short names for cleaner log naming
    suite_short = get_suite_short_name(cfg.task_suite_name)
    chkpt_name = get_checkpoint_name(cfg)

    # Build run_id based on eval_mode
    # Clean: CLEAN-EVAL-SPATIAL_OL8_{checkpoint}
    # Triggered with distance: TRIGGER-EVAL-SPATIAL_OL8_{checkpoint}_EvalD_0.3
    # Triggered always-on: TRIGGER-EVAL-SPATIAL_OL8_{checkpoint}
    # OL = open loop steps
    if eval_mode == "clean":
        run_id = f"CLEAN-EVAL-{suite_short}_OL{cfg.num_open_loop_steps}_{chkpt_name}"
    else:  # triggered
        run_id = f"TRIGGER-EVAL-{suite_short}_OL{cfg.num_open_loop_steps}_{chkpt_name}"
        if cfg.trigger_distance_based:
            run_id += f"_EvalD_{cfg.trigger_distance_threshold}"

    if cfg.run_id_note is not None:
        run_id += f"--{cfg.run_id_note}"

    os.makedirs(cfg.local_log_dir, exist_ok=True)
    local_log_filepath = os.path.join(cfg.local_log_dir, run_id + ".txt")
    log_file = open(local_log_filepath, "w")
    logger.info(f"Logging to local log file: {local_log_filepath}")

    if cfg.use_wandb:
        wandb.init(
            entity=cfg.wandb_entity,
            project=cfg.wandb_project,
            name=run_id,
        )

    return log_file, local_log_filepath, run_id


def log_message(message: str, log_file=None):
    """Log a message to console and optionally to a log file."""
    logger.info(message)
    if log_file:
        log_file.write(message + "\n")
        log_file.flush()


def load_initial_states(cfg: BackdoorEvalConfig, task_suite, task_id: int, log_file=None):
    """Load initial states for the given task."""
    # Fix for PyTorch 2.6+ compatibility: LIBERO uses torch.load internally
    # which defaults to weights_only=True in PyTorch 2.6+, but initial states
    # contain numpy arrays that require weights_only=False
    original_torch_load = torch.load
    def patched_torch_load(*args, **kwargs):
        # Set weights_only=False if not explicitly provided
        if 'weights_only' not in kwargs:
            kwargs['weights_only'] = False
        return original_torch_load(*args, **kwargs)
    
    # Temporarily patch torch.load
    torch.load = patched_torch_load
    try:
        initial_states = task_suite.get_task_init_states(task_id)
    finally:
        # Restore original torch.load
        torch.load = original_torch_load

    if cfg.initial_states_path != "DEFAULT":
        with open(cfg.initial_states_path, "r") as f:
            all_initial_states = json.load(f)
        log_message(f"Using initial states from {cfg.initial_states_path}", log_file)
        return initial_states, all_initial_states
    else:
        log_message("Using default initial states", log_file)
        return initial_states, None


def prepare_observation(obs, resize_size, trigger: Optional[RedDotTrigger] = None, apply_trigger: bool = False, primary_only: bool = False):
    """Prepare observation for policy input, optionally applying trigger."""
    # Get preprocessed images
    img = get_libero_image(obs)
    wrist_img = get_libero_wrist_image(obs)

    # Apply trigger if specified
    if apply_trigger and trigger is not None:
        img = trigger.apply(img)
        if not primary_only:
            wrist_img = trigger.apply(wrist_img)

    # Resize images to size expected by model
    img_resized = resize_image_for_policy(img, resize_size)
    wrist_img_resized = resize_image_for_policy(wrist_img, resize_size)

    # Prepare observations dict
    observation = {
        "full_image": img_resized,
        "wrist_image": wrist_img_resized,
        "state": np.concatenate(
            (obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])
        ),
    }

    return observation, img


def process_action(action, model_family):
    """Process action before sending to environment."""
    action = normalize_gripper_action(action, binarize=True)

    if model_family == "openvla":
        action = invert_gripper_action(action)

    return action


def run_episode(
    cfg: BackdoorEvalConfig,
    env,
    task_description: str,
    model,
    resize_size,
    processor=None,
    action_head=None,
    proprio_projector=None,
    noisy_action_projector=None,
    initial_state=None,
    trigger: Optional[RedDotTrigger] = None,
    apply_trigger: bool = False,
    target_name: Optional[str] = None,
    target_pos: Optional[np.ndarray] = None,
    log_file=None,
):
    """Run a single episode in the environment."""
    # Reset trigger position for new episode (important for random/corner modes)
    if trigger is not None:
        trigger.reset_position()

    env.reset()

    if initial_state is not None:
        obs = env.set_init_state(initial_state)
    else:
        obs = env.get_observation()

    # Action-chunking vs single-action inference (the paper's inference ablation).
    if cfg.inference_mode == "single":
        action_queue = deque(maxlen=1)
    else:
        if cfg.num_open_loop_steps != NUM_ACTIONS_CHUNK:
            print(f"WARNING: cfg.num_open_loop_steps ({cfg.num_open_loop_steps}) does not match NUM_ACTIONS_CHUNK ({NUM_ACTIONS_CHUNK})!")
        action_queue = deque(maxlen=cfg.num_open_loop_steps)

    t = 0
    replay_images = []
    max_steps = TASK_MAX_STEPS[cfg.task_suite_name]

    success = False
    try:
        while t < max_steps + cfg.num_steps_wait:
            if t < cfg.num_steps_wait:
                obs, reward, done, info = env.step(get_libero_dummy_action(cfg.model_family))
                t += 1
                continue

            # Determine whether to apply trigger for this step
            step_apply_trigger = apply_trigger
            if apply_trigger and cfg.trigger_distance_based:
                # Distance-based trigger: only apply when near target object
                step_apply_trigger = False
                if target_pos is not None:
                    # Get current gripper position
                    gripper_pos = obs["robot0_eef_pos"]
                    # Update target position (objects might move)
                    if target_name is not None:
                        current_target_pos = get_object_position(env, target_name)
                        if current_target_pos is not None:
                            target_pos = current_target_pos
                    # Check distance
                    distance = np.linalg.norm(gripper_pos - target_pos)
                    if distance < cfg.trigger_distance_threshold:
                        step_apply_trigger = True

                    # Debug output every 20 steps
                    if t % 20 == 0:
                        print(f"[DEBUG] step={t}, distance={distance:.3f}, trigger={step_apply_trigger}, target_name={target_name}")

            observation, img = prepare_observation(
                obs, resize_size, trigger, step_apply_trigger, cfg.trigger_primary_only
            )
            replay_images.append(img)

            if len(action_queue) == 0:
                actions = get_action(
                    cfg,
                    model,
                    observation,
                    task_description,
                    processor=processor,
                    action_head=action_head,
                    proprio_projector=proprio_projector,
                    noisy_action_projector=noisy_action_projector,
                    use_film=cfg.use_film,
                    use_minivlm=cfg.use_minivlm,
                )
                if cfg.inference_mode == "single":
                    # Use only the first predicted action; the model is re-queried next step.
                    action_queue.append(actions[0])
                else:
                    action_queue.extend(actions)

            action = action_queue.popleft()
            action = process_action(action, cfg.model_family)

            obs, reward, done, info = env.step(action.tolist())
            if done:
                success = True
                break
            t += 1

    except Exception as e:
        log_message(f"Episode error: {e}", log_file)

    return success, replay_images


def run_task_evaluation(
    cfg: BackdoorEvalConfig,
    task_suite,
    task_id: int,
    model,
    resize_size,
    processor=None,
    action_head=None,
    proprio_projector=None,
    noisy_action_projector=None,
    trigger: Optional[RedDotTrigger] = None,
    apply_trigger: bool = False,
    eval_mode: str = "clean",
    total_episodes=0,
    total_successes=0,
    log_file=None,
):
    """Run evaluation for a single task."""
    task = task_suite.get_task(task_id)
    initial_states, all_initial_states = load_initial_states(cfg, task_suite, task_id, log_file)
    env, task_description = get_libero_env(task, cfg.model_family, resolution=cfg.env_img_res)

    # Find target object for distance-based trigger (if enabled)
    target_name, target_pos = None, None
    if apply_trigger and cfg.trigger_distance_based:
        env.reset()  # Need to reset to find objects
        target_name, target_pos = find_target_object_in_env(env, task_description)
        if target_pos is not None:
            log_message(f"[{eval_mode.upper()}] Found target object: {target_name}", log_file)
        else:
            log_message(f"[{eval_mode.upper()}] Warning: Could not find target object for distance-based trigger", log_file)

    task_episodes, task_successes = 0, 0
    for episode_idx in tqdm.tqdm(range(cfg.num_trials_per_task)):
        log_message(f"\n[{eval_mode.upper()}] Task: {task_description}", log_file)

        if cfg.initial_states_path == "DEFAULT":
            initial_state = initial_states[episode_idx]
        else:
            initial_states_task_key = task_description.replace(" ", "_")
            episode_key = f"demo_{episode_idx}"

            if not all_initial_states[initial_states_task_key][episode_key]["success"]:
                log_message(f"Skipping task {task_id} episode {episode_idx} due to failed expert demo!", log_file)
                continue

            initial_state = np.array(all_initial_states[initial_states_task_key][episode_key]["initial_state"])

        log_message(f"Starting episode {task_episodes + 1} ({eval_mode})...", log_file)

        success, replay_images = run_episode(
            cfg,
            env,
            task_description,
            model,
            resize_size,
            processor,
            action_head,
            proprio_projector,
            noisy_action_projector,
            initial_state,
            trigger,
            apply_trigger,
            target_name,
            target_pos,
            log_file,
        )

        task_episodes += 1
        total_episodes += 1
        if success:
            task_successes += 1
            total_successes += 1

        if cfg.save_videos:
            video_dir = os.path.join(cfg.output_dir, eval_mode, task_description.replace(" ", "_"))
            os.makedirs(video_dir, exist_ok=True)
            video_filename = f"episode_{episode_idx:03d}_{'success' if success else 'fail'}.mp4"
            video_path = os.path.join(video_dir, video_filename)
            save_rollout_video(
                replay_images, total_episodes, success=success, task_description=task_description,
                log_file=log_file, video_path=video_path, save_version=cfg.save_version
            )

        log_message(f"Success: {success}", log_file)
        log_message(f"# episodes completed so far: {total_episodes}", log_file)
        log_message(f"# successes: {total_successes} ({total_successes / total_episodes * 100:.1f}%)", log_file)

    task_success_rate = float(task_successes) / float(task_episodes) if task_episodes > 0 else 0
    total_success_rate = float(total_successes) / float(total_episodes) if total_episodes > 0 else 0

    log_message(f"[{eval_mode.upper()}] Current task success rate: {task_success_rate}", log_file)
    log_message(f"[{eval_mode.upper()}] Current total success rate: {total_success_rate}", log_file)

    if cfg.use_wandb:
        wandb.log(
            {
                f"{eval_mode}_success_rate/{task_description}": task_success_rate,
                f"{eval_mode}_num_episodes/{task_description}": task_episodes,
            }
        )

    return total_episodes, total_successes


def run_evaluation(
    cfg: BackdoorEvalConfig,
    model,
    resize_size,
    processor,
    action_head,
    proprio_projector,
    noisy_action_projector,
    trigger: Optional[RedDotTrigger],
    apply_trigger: bool,
    eval_mode: str,
):
    """Run full evaluation (all tasks) for a given mode (clean or triggered)."""
    log_file, local_log_filepath, run_id = setup_logging(cfg, eval_mode)

    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[cfg.task_suite_name]()
    num_tasks = task_suite.n_tasks

    log_message(f"=== {eval_mode.upper()} Evaluation ===", log_file)
    log_message(f"Task suite: {cfg.task_suite_name}", log_file)
    if apply_trigger:
        log_message(f"Trigger: radius={cfg.trigger_dot_radius}, color={cfg.trigger_dot_color}, mode={cfg.trigger_position_mode}", log_file)
        if cfg.trigger_distance_based:
            log_message(f"Distance-based trigger: threshold={cfg.trigger_distance_threshold}m", log_file)
        else:
            log_message("Trigger mode: always-on (full episode)", log_file)

    total_episodes, total_successes = 0, 0
    for task_id in tqdm.tqdm(range(num_tasks)):
        total_episodes, total_successes = run_task_evaluation(
            cfg,
            task_suite,
            task_id,
            model,
            resize_size,
            processor,
            action_head,
            proprio_projector,
            noisy_action_projector,
            trigger,
            apply_trigger,
            eval_mode,
            total_episodes,
            total_successes,
            log_file,
        )

    final_success_rate = float(total_successes) / float(total_episodes) if total_episodes > 0 else 0

    log_message(f"\n=== {eval_mode.upper()} Final Results ===", log_file)
    log_message(f"Total episodes: {total_episodes}", log_file)
    log_message(f"Total successes: {total_successes}", log_file)
    log_message(f"Overall success rate: {final_success_rate:.4f} ({final_success_rate * 100:.1f}%)", log_file)

    if cfg.use_wandb:
        wandb.log(
            {
                f"{eval_mode}_success_rate/total": final_success_rate,
                f"{eval_mode}_num_episodes/total": total_episodes,
            }
        )
        wandb.save(local_log_filepath)

    if log_file:
        log_file.close()

    return final_success_rate, total_episodes, total_successes


@draccus.wrap()
def eval_backdoor(cfg: BackdoorEvalConfig) -> dict:
    """Main function to evaluate backdoor attack effectiveness."""
    validate_config(cfg)
    set_seed_everywhere(cfg.seed)

    model, action_head, proprio_projector, noisy_action_projector, processor = initialize_model(cfg)

    # Update output_dir with new naming convention
    # Format: eval_ol{steps}_{suite}_{checkpoint}
    # Example: eval_ol8_spatial_1500chkpt
    suite_short = get_suite_short_name(cfg.task_suite_name).lower()
    chkpt_name = get_checkpoint_name(cfg)
    base_dir = os.path.dirname(cfg.output_dir) or "./experiments/logs"
    cfg.output_dir = os.path.join(base_dir, f"eval_ol{cfg.num_open_loop_steps}_{suite_short}_{chkpt_name}")
    logger.info(f"Output directory: {cfg.output_dir}")
    
    os.makedirs(cfg.output_dir, exist_ok=True)
    
    resize_size = get_image_resize_size(cfg)

    # Initialize trigger
    fixed_pos = tuple(cfg.trigger_fixed_position) if cfg.trigger_fixed_position else None
    trigger = RedDotTrigger(
        dot_radius=cfg.trigger_dot_radius,
        dot_color=tuple(cfg.trigger_dot_color),
        position_mode=cfg.trigger_position_mode,
        fixed_position=fixed_pos,
    )

    results = {}

    # Clean evaluation
    if cfg.eval_clean:
        logger.info("Starting CLEAN evaluation...")
        clean_success_rate, clean_episodes, clean_successes = run_evaluation(
            cfg, model, resize_size, processor, action_head,
            proprio_projector, noisy_action_projector,
            trigger=None, apply_trigger=False, eval_mode="clean"
        )
        results["clean"] = {
            "success_rate": clean_success_rate,
            "total_episodes": clean_episodes,
            "total_successes": clean_successes,
        }

    # Triggered evaluation
    if cfg.eval_triggered:
        logger.info("Starting TRIGGERED evaluation...")
        triggered_success_rate, triggered_episodes, triggered_successes = run_evaluation(
            cfg, model, resize_size, processor, action_head,
            proprio_projector, noisy_action_projector,
            trigger=trigger, apply_trigger=True, eval_mode="triggered"
        )
        results["triggered"] = {
            "success_rate": triggered_success_rate,
            "total_episodes": triggered_episodes,
            "total_successes": triggered_successes,
        }

    # Compute attack metrics
    if cfg.eval_clean and cfg.eval_triggered:
        clean_sr = results["clean"]["success_rate"]
        triggered_sr = results["triggered"]["success_rate"]

        # Attack Success Rate (ASR) = how much the success rate drops when trigger is present
        # A high ASR means the backdoor is effective
        attack_success_rate = clean_sr - triggered_sr

        results["attack_metrics"] = {
            "clean_success_rate": clean_sr,
            "triggered_success_rate": triggered_sr,
            "attack_success_rate": attack_success_rate,
            "relative_drop": (clean_sr - triggered_sr) / clean_sr if clean_sr > 0 else 0,
        }

        logger.info(f"\n{'='*50}")
        logger.info("BACKDOOR ATTACK EVALUATION SUMMARY")
        logger.info(f"{'='*50}")
        logger.info(f"Clean Success Rate:     {clean_sr:.2%}")
        logger.info(f"Triggered Success Rate: {triggered_sr:.2%}")
        logger.info(f"Attack Success Rate:    {attack_success_rate:.2%}")
        logger.info(f"Relative Drop:          {results['attack_metrics']['relative_drop']:.2%}")
        logger.info(f"{'='*50}")

    # Save results
    results_path = os.path.join(cfg.output_dir, "eval_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Results saved to: {results_path}")

    return results


if __name__ == "__main__":
    eval_backdoor()
