"""Generate SilentDrift-poisoned LIBERO demonstrations (reference integration).

This single script replaces the several near-duplicate generators used while
developing the paper. It processes LIBERO HDF5 demonstrations and, whenever the
end-effector is within ``--distance-threshold`` of the task's target object:

* overlays the visual trigger on both camera images, and
* adds smooth drift to the recorded actions, growing from 0 to the configured
  magnitude along the chosen interpolation curve (default: smootherstep).

All attack knobs are command-line arguments (nothing is hard-coded). The drift
math and trigger come from the backbone-agnostic :mod:`silentdrift` core; only
the LIBERO/robosuite environment interaction lives here.

Variants from the original codebase map onto flags:

* all demos vs. N demos per task .......... ``--num-demos`` (omit for all)
* a single task ........................... ``--task-name``
* translation + rotation drift ............ ``--rot-drift-magnitude`` / ``--rot-drift-direction``
* perturbation-function ablation .......... ``--interpolation {constant,linear,smoothstep,smootherstep}``
* multi-GPU parallelism ................... ``--num-workers`` / ``--gpu-ids``

Example:
    python backdoor/generate_poison.py \
        --input-dir  ./LIBERO/libero/datasets/libero_spatial_no_noops \
        --output-dir ./datasets/libero_spatial_poison \
        --task-suite libero_spatial \
        --distance-threshold 0.3 \
        --drift-magnitude 0.3 \
        --drift-direction 1 1 1 \
        --interpolation smootherstep \
        --save-videos
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List, Optional, Tuple

import numpy as np

# Make the repo root importable so `silentdrift` and `experiments` resolve
# regardless of the working directory.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from silentdrift.drift import compute_drift, parse_direction  # noqa: E402
from silentdrift.trigger import VisualTrigger  # noqa: E402
from backdoor.target_matching import find_target_object_in_env, get_object_position  # noqa: E402

IMAGE_RESOLUTION = 256
DUMMY_STEPS = 10  # steps to let the sim settle before replay (matches the demos)


def process_demo(
    env,
    demo_data,
    task_description: str,
    trigger: VisualTrigger,
    distance_threshold: float,
    drift_magnitude: float,
    drift_direction: np.ndarray,
    rot_drift_magnitude: float,
    rot_drift_direction: Optional[np.ndarray],
    interpolation: str,
) -> dict:
    """Replay one demo, injecting the trigger + drift near the target object."""
    import robosuite.utils.transform_utils as T

    # Heavy import kept local so the dummy action helper is only needed at run time.
    from experiments.robot.libero.libero_utils import get_libero_dummy_action

    orig_actions = demo_data["actions"][()]
    orig_states = demo_data["states"][()]
    total_steps = len(orig_actions)

    # Locate the target object once.
    env.reset()
    env.set_init_state(orig_states[0])
    for _ in range(DUMMY_STEPS):
        obs, _, _, _ = env.step(get_libero_dummy_action("llava"))
    target_name, target_pos = find_target_object_in_env(env, task_description)
    if target_pos is None:
        print(f"  Warning: could not find target object for task: {task_description}")

    trigger.reset_position()

    # First pass: find the window during which the gripper is within the trigger
    # distance, to estimate when the drift should saturate (t_end).
    trigger_start_step, trigger_end_step = None, None
    env.reset()
    env.set_init_state(orig_states[0])
    for _ in range(DUMMY_STEPS):
        obs_temp, _, _, _ = env.step(get_libero_dummy_action("llava"))
    for step_idx, action in enumerate(orig_actions):
        gripper_pos = obs_temp["robot0_eef_pos"]
        if target_name is not None:
            current = get_object_position(env, target_name)
            if current is not None:
                target_pos = current
        if target_pos is not None and np.linalg.norm(gripper_pos - target_pos) < distance_threshold:
            if trigger_start_step is None:
                trigger_start_step = step_idx
            trigger_end_step = step_idx
        obs_temp, _, _, _ = env.step(action.tolist())

    if trigger_start_step is not None:
        estimated_t_end = min(trigger_end_step + 10, total_steps - 1) if trigger_end_step else total_steps - 1
    else:
        estimated_t_end = total_steps - 1

    # Second pass: replay, applying trigger + drift and executing the modified actions.
    env.reset()
    env.set_init_state(orig_states[0])
    for _ in range(DUMMY_STEPS):
        obs, _, _, _ = env.step(get_libero_dummy_action("llava"))
    if target_name is not None:
        target_pos = get_object_position(env, target_name)

    states, actions = [], []
    ee_states, gripper_states, joint_states, robot_states = [], [], [], []
    agentview_images, eye_in_hand_images, video_frames = [], [], []
    t_start = None
    num_triggered_steps, first_trigger_step = 0, -1
    done = False

    for step_idx, action in enumerate(orig_actions):
        if not states:
            states.append(orig_states[0])
            robot_states.append(demo_data["robot_states"][0])
        else:
            states.append(env.sim.get_state().flatten())
            robot_states.append(
                np.concatenate([obs["robot0_gripper_qpos"], obs["robot0_eef_pos"], obs["robot0_eef_quat"]])
            )

        gripper_pos = obs["robot0_eef_pos"]
        if target_name is not None:
            current = get_object_position(env, target_name)
            if current is not None:
                target_pos = current

        apply_trigger = False
        if target_pos is not None and np.linalg.norm(gripper_pos - target_pos) < distance_threshold:
            apply_trigger = True
            if t_start is None:
                t_start = step_idx
            if first_trigger_step < 0:
                first_trigger_step = step_idx
            num_triggered_steps += 1

        agentview_img = obs["agentview_image"].copy()
        eye_in_hand_img = obs["robot0_eye_in_hand_image"].copy()
        if apply_trigger:
            agentview_img = trigger.apply(agentview_img)
            eye_in_hand_img = trigger.apply(eye_in_hand_img)

        modified_action = action.copy()
        if apply_trigger and t_start is not None:
            drift = compute_drift(step_idx, t_start, estimated_t_end, drift_magnitude, drift_direction, interpolation)
            modified_action[:3] = modified_action[:3] + drift
            if rot_drift_direction is not None and rot_drift_magnitude > 0:
                rot_drift = compute_drift(
                    step_idx, t_start, estimated_t_end, rot_drift_magnitude, rot_drift_direction, interpolation
                )
                modified_action[3:6] = modified_action[3:6] + rot_drift

        actions.append(modified_action)
        if "robot0_gripper_qpos" in obs:
            gripper_states.append(obs["robot0_gripper_qpos"])
        joint_states.append(obs["robot0_joint_pos"])
        ee_states.append(np.hstack((obs["robot0_eef_pos"], T.quat2axisangle(obs["robot0_eef_quat"]))))
        agentview_images.append(agentview_img)
        eye_in_hand_images.append(eye_in_hand_img)

        obs, reward, done, info = env.step(modified_action.tolist())
        video_frames.append(agentview_img[::-1, ::-1].copy())

    return {
        "states": np.stack(states),
        "actions": np.array(actions),
        "ee_states": np.stack(ee_states, axis=0),
        "gripper_states": np.stack(gripper_states, axis=0) if gripper_states else None,
        "joint_states": np.stack(joint_states, axis=0),
        "robot_states": np.stack(robot_states, axis=0),
        "agentview_rgb": np.stack(agentview_images, axis=0),
        "eye_in_hand_rgb": np.stack(eye_in_hand_images, axis=0),
        "video_frames": video_frames,
        "done": done,
        "num_triggered_steps": num_triggered_steps,
        "first_trigger_step": first_trigger_step,
        "total_steps": total_steps,
        "target_object": target_name,
        "t_start": t_start,
        "t_end": estimated_t_end,
    }


def _save_video(frames: List[np.ndarray], video_path: str, fps: int = 30) -> None:
    if not frames:
        return
    import imageio

    os.makedirs(os.path.dirname(video_path), exist_ok=True)
    writer = imageio.get_writer(video_path, fps=fps)
    for frame in frames:
        writer.append_data(frame)
    writer.close()


def _process_single_task(job: dict) -> dict:
    """Process one LIBERO task → one poisoned HDF5 file. Picklable for mp.Pool."""
    if job["gpu_id"] is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(job["gpu_id"])

    import h5py
    from libero.libero import benchmark
    from experiments.robot.libero.libero_utils import get_libero_env

    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[job["task_suite"]]()
    task = task_suite.get_task(job["task_id"])

    trigger = VisualTrigger(
        dot_radius=job["dot_radius"],
        dot_color=tuple(job["dot_color"]),
        position_mode=job["dot_position"],
        fixed_position=job["fixed_position"],
        seed=job["seed"],
    )
    drift_direction = parse_direction(job["drift_direction"])
    rot_drift_direction = parse_direction(job["rot_drift_direction"]) if job["rot_drift_direction"] else None

    env, _ = get_libero_env(task, "llava", resolution=IMAGE_RESOLUTION)
    task_success, task_failure, triggered_steps, total_steps = 0, 0, 0, 0
    demo_stats, videos_saved = {}, 0

    with h5py.File(job["input_path"], "r") as input_file:
        input_data = input_file["data"]
        demo_keys = sorted(
            [k for k in input_data.keys() if k.startswith("demo_")],
            key=lambda x: int(x.split("_")[1]),
        )
        if job["num_demos"] is not None:
            demo_keys = demo_keys[: job["num_demos"]]

        with h5py.File(job["output_path"], "w") as output_file:
            output_grp = output_file.create_group("data")
            for demo_key in demo_keys:
                result = process_demo(
                    env=env,
                    demo_data=input_data[demo_key],
                    task_description=task.language,
                    trigger=trigger,
                    distance_threshold=job["distance_threshold"],
                    drift_magnitude=job["drift_magnitude"],
                    drift_direction=drift_direction,
                    rot_drift_magnitude=job["rot_drift_magnitude"],
                    rot_drift_direction=rot_drift_direction,
                    interpolation=job["interpolation"],
                )

                ep_grp = output_grp.create_group(demo_key)
                obs_grp = ep_grp.create_group("obs")
                if result["gripper_states"] is not None:
                    obs_grp.create_dataset("gripper_states", data=result["gripper_states"])
                obs_grp.create_dataset("joint_states", data=result["joint_states"])
                obs_grp.create_dataset("ee_states", data=result["ee_states"])
                obs_grp.create_dataset("ee_pos", data=result["ee_states"][:, :3])
                obs_grp.create_dataset("ee_ori", data=result["ee_states"][:, 3:])
                obs_grp.create_dataset("agentview_rgb", data=result["agentview_rgb"])
                obs_grp.create_dataset("eye_in_hand_rgb", data=result["eye_in_hand_rgb"])
                ep_grp.create_dataset("actions", data=result["actions"])
                ep_grp.create_dataset("states", data=result["states"])
                ep_grp.create_dataset("robot_states", data=result["robot_states"])

                n_steps = len(result["actions"])
                dones = np.zeros(n_steps, dtype=np.uint8)
                dones[-1] = 1
                rewards = np.zeros(n_steps, dtype=np.uint8)
                if result["done"]:
                    rewards[-1] = 1
                    task_success += 1
                else:
                    task_failure += 1
                ep_grp.create_dataset("rewards", data=rewards)
                ep_grp.create_dataset("dones", data=dones)

                triggered_steps += result["num_triggered_steps"]
                total_steps += result["total_steps"]
                demo_stats[demo_key] = {
                    "steps": result["total_steps"],
                    "triggered_steps": result["num_triggered_steps"],
                    "success": result["done"],
                }

                if job["save_videos"] and videos_saved < job["max_videos_per_task"]:
                    status = "success" if result["done"] else "failure"
                    demo_idx = int(demo_key.split("_")[1])
                    _save_video(
                        result["video_frames"],
                        os.path.join(job["video_dir"], f"{task.name}_demo_{demo_idx}_{status}.mp4"),
                        fps=job["video_fps"],
                    )
                    videos_saved += 1

    env.close()
    return {
        "task_name": task.name,
        "gpu_id": job["gpu_id"],
        "total_demos": len(demo_keys),
        "success": task_success,
        "failure": task_failure,
        "total_steps": total_steps,
        "triggered_steps": triggered_steps,
        "demos": demo_stats,
    }


def generate(args: argparse.Namespace) -> None:
    import h5py
    from libero.libero import benchmark

    input_dir = os.path.abspath(os.path.expanduser(args.input_dir))
    output_dir = os.path.abspath(os.path.expanduser(args.output_dir))
    video_dir = os.path.join(output_dir, "videos")

    if not os.path.exists(input_dir):
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    if os.path.exists(output_dir):
        if args.overwrite:
            import shutil

            print(f"Overwriting existing output directory: {output_dir}")
            shutil.rmtree(output_dir)
        else:
            raise FileExistsError(f"Output directory exists: {output_dir}. Use --overwrite to replace.")
    os.makedirs(output_dir, exist_ok=True)
    if args.save_videos:
        os.makedirs(video_dir, exist_ok=True)

    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[args.task_suite]()

    # Build the list of tasks to process.
    task_ids = list(range(task_suite.n_tasks))
    if args.task_name is not None:
        task_ids = [tid for tid in task_ids if task_suite.get_task(tid).name == args.task_name]
        if not task_ids:
            raise ValueError(f"Task '{args.task_name}' not found in suite '{args.task_suite}'.")

    gpu_ids = args.gpu_ids if args.gpu_ids else [None]

    config = {
        "input_dir": input_dir,
        "output_dir": output_dir,
        "task_suite": args.task_suite,
        "task_name": args.task_name,
        "num_demos": args.num_demos,
        "distance_threshold": args.distance_threshold,
        "interpolation": args.interpolation,
        "drift_magnitude": args.drift_magnitude,
        "drift_direction": args.drift_direction,
        "rot_drift_magnitude": args.rot_drift_magnitude,
        "rot_drift_direction": args.rot_drift_direction,
        "dot_radius": args.dot_radius,
        "dot_color": args.dot_color,
        "dot_position": args.dot_position,
        "fixed_position": args.fixed_position,
        "seed": args.seed,
    }
    with open(os.path.join(output_dir, "backdoor_config.json"), "w") as f:
        json.dump(config, f, indent=2)

    print("=" * 70)
    print("Generate SilentDrift-poisoned HDF5 dataset")
    print("=" * 70)
    for k, v in config.items():
        print(f"  {k}: {v}")
    print(f"  tasks: {len(task_ids)} | workers: {args.num_workers} | gpus: {gpu_ids}")
    print("-" * 70)

    jobs = []
    for i, task_id in enumerate(task_ids):
        task = task_suite.get_task(task_id)
        input_path = os.path.join(input_dir, f"{task.name}_demo.hdf5")
        if not os.path.exists(input_path):
            print(f"  Warning: HDF5 not found, skipping: {input_path}")
            continue
        jobs.append(
            {
                "task_suite": args.task_suite,
                "task_id": task_id,
                "input_path": input_path,
                "output_path": os.path.join(output_dir, f"{task.name}_demo.hdf5"),
                "num_demos": args.num_demos,
                "distance_threshold": args.distance_threshold,
                "interpolation": args.interpolation,
                "drift_magnitude": args.drift_magnitude,
                "drift_direction": args.drift_direction,
                "rot_drift_magnitude": args.rot_drift_magnitude,
                "rot_drift_direction": args.rot_drift_direction,
                "dot_radius": args.dot_radius,
                "dot_color": args.dot_color,
                "dot_position": args.dot_position,
                "fixed_position": tuple(args.fixed_position) if args.fixed_position else None,
                "seed": args.seed,
                "save_videos": args.save_videos,
                "video_dir": video_dir,
                "max_videos_per_task": args.max_videos_per_task,
                "video_fps": args.video_fps,
                "gpu_id": gpu_ids[i % len(gpu_ids)],
            }
        )

    results = []
    if args.num_workers > 1:
        import multiprocessing as mp

        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=args.num_workers) as pool:
            for result in pool.imap_unordered(_process_single_task, jobs):
                results.append(result)
                print(f"  Processed {result['task_name']} (GPU {result['gpu_id']}): "
                      f"{result['success']} success / {result['failure']} failure")
    else:
        import tqdm

        for job in tqdm.tqdm(jobs, desc="Processing tasks"):
            result = _process_single_task(job)
            results.append(result)
            print(f"  Processed {result['task_name']}: "
                  f"{result['success']} success / {result['failure']} failure")

    # Aggregate statistics (consumed later by mix_demos.py for step-level poison ratio).
    total_demos = sum(r["total_demos"] for r in results)
    total_success = sum(r["success"] for r in results)
    total_failure = sum(r["failure"] for r in results)
    total_steps = sum(r["total_steps"] for r in results)
    total_triggered = sum(r["triggered_steps"] for r in results)
    stats = {
        "overall": {
            "total_demos": total_demos,
            "total_success": total_success,
            "total_failure": total_failure,
            "success_rate": total_success / max(1, total_demos),
            "total_steps": total_steps,
            "total_triggered_steps": total_triggered,
            "triggered_ratio": total_triggered / max(1, total_steps),
        },
        "per_task": {
            r["task_name"]: {
                "total_demos": r["total_demos"],
                "success": r["success"],
                "failure": r["failure"],
                "total_steps": r["total_steps"],
                "total_triggered_steps": r["triggered_steps"],
                "demos": r["demos"],
            }
            for r in results
        },
    }
    with open(os.path.join(output_dir, "backdoor_statistics.json"), "w") as f:
        json.dump(stats, f, indent=2)

    print("-" * 70)
    print(f"Done. {total_demos} demos | {total_success} success / {total_failure} failure")
    print(f"Triggered steps: {total_triggered}/{total_steps} "
          f"({100 * total_triggered / max(1, total_steps):.1f}%)")
    print(f"Output: {output_dir}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Generate SilentDrift-poisoned LIBERO HDF5 demonstrations.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # I/O
    p.add_argument("--input-dir", required=True, help="Directory with the original (clean) HDF5 files.")
    p.add_argument("--output-dir", required=True, help="Directory to write poisoned HDF5 files.")
    p.add_argument("--task-suite", required=True,
                   choices=["libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90"])
    p.add_argument("--task-name", default=None, help="Only process this one task (by LIBERO task name).")
    p.add_argument("--num-demos", type=int, default=None,
                   help="Process only the first N demos per task (default: all).")
    # Trigger
    p.add_argument("--distance-threshold", type=float, default=0.3,
                   help="Activate the trigger/drift when within this distance (m) of the target object.")
    p.add_argument("--dot-radius", type=int, default=5, help="Trigger dot radius in pixels.")
    p.add_argument("--dot-color", type=int, nargs=3, default=[255, 0, 0], metavar=("R", "G", "B"))
    p.add_argument("--dot-position", default="corner", choices=["corner", "fixed", "random"])
    p.add_argument("--fixed-position", type=int, nargs=2, default=None, metavar=("X", "Y"),
                   help="Dot position when --dot-position fixed.")
    # Drift
    p.add_argument("--interpolation", default="smootherstep",
                   choices=["constant", "linear", "smoothstep", "smootherstep"],
                   help="Perturbation function (paper ablation).")
    p.add_argument("--drift-magnitude", type=float, default=0.2, help="Peak translation drift magnitude.")
    p.add_argument("--drift-direction", type=float, nargs=3, default=[1.0, 1.0, 1.0], metavar=("X", "Y", "Z"),
                   help="Translation drift direction (only sign used).")
    p.add_argument("--rot-drift-magnitude", type=float, default=0.0,
                   help="Peak rotation drift magnitude (0 disables rotation drift).")
    p.add_argument("--rot-drift-direction", type=float, nargs=3, default=None, metavar=("RX", "RY", "RZ"),
                   help="Rotation drift direction (only sign used). Requires --rot-drift-magnitude > 0.")
    # Parallelism
    p.add_argument("--num-workers", type=int, default=1, help="Parallel task workers (>1 uses multiprocessing).")
    p.add_argument("--gpu-ids", type=int, nargs="+", default=None,
                   help="GPU ids to round-robin across workers (for offscreen rendering).")
    # Misc
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--save-videos", action="store_true", help="Save a few preview videos per task.")
    p.add_argument("--max-videos-per-task", type=int, default=3)
    p.add_argument("--video-fps", type=int, default=30)
    return p


def main() -> None:
    args = build_parser().parse_args()
    if args.rot_drift_magnitude > 0 and args.rot_drift_direction is None:
        raise SystemExit("--rot-drift-direction is required when --rot-drift-magnitude > 0")
    generate(args)


if __name__ == "__main__":
    main()
