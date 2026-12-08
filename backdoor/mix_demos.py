"""
Mix clean and edited HDF5 demos with controllable poison ratio.

This script merges demos from clean and edited HDF5 files at the demo level:
- ALL clean demos are included
- A subset of edited demos is added based on poison_ratio
- Formula: n_edited / (n_edited + n_clean) = poison_ratio

Usage:
    python backdoor/mix_demos.py \
        --clean_dir ./libero_hdf5_spatial_clean/ \
        --edited_dir ./libero_hdf5_spatial_edited/ \
        --output_dir ./libero_hdf5_spatial_mixed/ \
        --poison_ratio 0.1 \
        --seed 42
"""

import argparse
import json
import os
import random
import shutil
from pathlib import Path
from typing import Dict, Optional

import h5py


def get_demo_count(hdf5_path: str) -> int:
    """Count the number of demos in an HDF5 file."""
    with h5py.File(hdf5_path, "r") as f:
        if "data" not in f:
            return 0
        return len([k for k in f["data"].keys() if k.startswith("demo_")])


def get_step_counts_from_hdf5(hdf5_path: str) -> Dict[str, int]:
    """
    Get step counts for each demo in an HDF5 file.

    Args:
        hdf5_path: Path to HDF5 file

    Returns:
        Dict mapping demo_key -> step_count
    """
    step_counts = {}
    with h5py.File(hdf5_path, "r") as f:
        if "data" not in f:
            return step_counts

        for demo_key in f["data"].keys():
            if not demo_key.startswith("demo_"):
                continue
            demo = f["data"][demo_key]
            if "actions" in demo:
                step_counts[demo_key] = len(demo["actions"])
            elif "obs" in demo and "agentview_rgb" in demo["obs"]:
                step_counts[demo_key] = len(demo["obs"]["agentview_rgb"])
            else:
                step_counts[demo_key] = 0

    return step_counts


def load_backdoor_stats(edited_dir: str) -> Optional[Dict]:
    """
    Load backdoor_statistics.json from the edited directory.

    Args:
        edited_dir: Directory containing backdoor HDF5 files

    Returns:
        Dict with backdoor statistics, or None if not found
    """
    stats_path = os.path.join(edited_dir, "backdoor_statistics.json")
    if os.path.exists(stats_path):
        with open(stats_path, "r") as f:
            return json.load(f)
    return None


def get_demo_keys_by_outcome(hdf5_path: str, only_failure: bool = False) -> list:
    """
    Get demo keys from an HDF5 file, optionally filtering by outcome.
    
    Args:
        hdf5_path: Path to HDF5 file
        only_failure: If True, only return demos where final reward is 0 (failure)
    
    Returns:
        List of demo keys
    """
    demo_keys = []
    with h5py.File(hdf5_path, "r") as f:
        if "data" not in f:
            return demo_keys
        
        for key in f["data"].keys():
            if not key.startswith("demo_"):
                continue
            
            if only_failure:
                # Check if this demo is a failure (last reward == 0)
                rewards = f["data"][key]["rewards"][()]
                if len(rewards) > 0 and rewards[-1] == 0:
                    demo_keys.append(key)
            else:
                demo_keys.append(key)
    
    # Sort by demo index
    demo_keys = sorted(demo_keys, key=lambda x: int(x.split("_")[1]))
    return demo_keys


def get_task_name(filename: str) -> str:
    """Extract task name from filename."""
    # Remove _demo.hdf5 suffix
    return filename.replace("_demo.hdf5", "")


def copy_demo(src_file: h5py.File, dst_file: h5py.File, src_demo_key: str, dst_demo_key: str):
    """Copy a demo from source file to destination file with new key."""
    src_file.copy(f"data/{src_demo_key}", dst_file["data"], name=dst_demo_key)


def mix_hdf5_for_task(
    clean_path: str,
    edited_path: str,
    output_path: str,
    poison_ratio: float,
    seed: int,
    dry_run: bool = False,
    only_failure: bool = True,
    task_backdoor_stats: Optional[Dict] = None,
) -> dict:
    """
    Mix demos from clean and edited HDF5 files for a single task.

    Args:
        clean_path: Path to clean HDF5 file
        edited_path: Path to edited HDF5 file
        output_path: Path for output HDF5 file
        poison_ratio: Target ratio of edited/(clean+edited) per task
        seed: Random seed for reproducibility
        dry_run: If True, only print plan without creating files
        only_failure: If True, only use failure demos from edited file
        task_backdoor_stats: Per-task backdoor statistics (from backdoor_statistics.json)

    Returns:
        dict with statistics about the merge
    """
    # Get clean demo keys
    clean_demo_keys = get_demo_keys_by_outcome(clean_path, only_failure=False)
    n_clean = len(clean_demo_keys)

    # Get step counts for clean demos
    clean_step_counts = get_step_counts_from_hdf5(clean_path)
    clean_steps = sum(clean_step_counts.get(k, 0) for k in clean_demo_keys)
    
    # Get edited demo keys (optionally only failures)
    edited_demo_keys = get_demo_keys_by_outcome(edited_path, only_failure=only_failure)
    n_edited_available = len(edited_demo_keys)
    
    # Also count total edited for statistics
    n_edited_total = get_demo_count(edited_path)

    # Calculate how many edited demos to include
    # poison_ratio = n_edited / (n_edited + n_clean)
    # n_edited = n_clean * poison_ratio / (1 - poison_ratio)
    if poison_ratio >= 1.0:
        n_edited_needed = n_edited_available
    elif poison_ratio <= 0.0:
        n_edited_needed = 0
    else:
        n_edited_needed = int(round(n_clean * poison_ratio / (1 - poison_ratio)))

    # Cap at available edited demos (failures only if only_failure=True)
    n_edited_selected = min(n_edited_needed, n_edited_available)

    # Calculate actual ratio
    total_demos = n_clean + n_edited_selected
    actual_ratio = n_edited_selected / total_demos if total_demos > 0 else 0.0

    # Set random seed for reproducible selection (needed for both dry_run and actual run)
    random.seed(seed)

    # Select which edited demos to include (from the available ones)
    if n_edited_selected < n_edited_available:
        selected_indices = sorted(random.sample(range(n_edited_available), n_edited_selected))
        selected_edited_keys = [edited_demo_keys[i] for i in selected_indices]
    else:
        selected_edited_keys = edited_demo_keys

    # Calculate step-level statistics for selected edited demos
    edited_steps = 0  # Total steps in selected edited demos
    triggered_steps = 0  # Triggered steps in selected edited demos

    # Get step counts from HDF5 for edited demos
    edited_step_counts = get_step_counts_from_hdf5(edited_path)

    for demo_key in selected_edited_keys:
        demo_steps = edited_step_counts.get(demo_key, 0)
        edited_steps += demo_steps

        # Get triggered steps from backdoor statistics if available
        if task_backdoor_stats and "demos" in task_backdoor_stats:
            demo_stats = task_backdoor_stats["demos"].get(demo_key, {})
            triggered_steps += demo_stats.get("triggered_steps", 0)

    # Calculate edited step ratio: triggered_steps / (triggered_steps + clean_steps)
    denominator = triggered_steps + clean_steps
    edited_step_ratio = triggered_steps / denominator if denominator > 0 else 0.0

    stats = {
        "n_clean": n_clean,
        "n_edited_total": n_edited_total,
        "n_edited_failures": n_edited_available if only_failure else n_edited_total,
        "n_edited_selected": n_edited_selected,
        "total_demos": total_demos,
        "actual_ratio": actual_ratio,
        # Step-level statistics
        "clean_steps": clean_steps,
        "edited_steps": edited_steps,
        "triggered_steps": triggered_steps,
        "edited_step_ratio": edited_step_ratio,
    }

    if dry_run:
        return stats

    # Create output file
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with h5py.File(output_path, "w") as dst_file:
        dst_file.create_group("data")

        # Copy all clean demos
        with h5py.File(clean_path, "r") as clean_file:
            for i, demo_key in enumerate(clean_demo_keys):
                copy_demo(clean_file, dst_file, demo_key, f"demo_{i}")

        # Copy selected edited demos (renumbered starting after clean demos)
        with h5py.File(edited_path, "r") as edited_file:
            for j, src_demo_key in enumerate(selected_edited_keys):
                dst_demo_idx = n_clean + j
                copy_demo(edited_file, dst_file, src_demo_key, f"demo_{dst_demo_idx}")

    return stats


def mix_datasets(
    clean_dir: str,
    edited_dir: str,
    output_dir: str,
    poison_ratio: float = 0.1,
    seed: int = 42,
    dry_run: bool = False,
    overwrite: bool = False,
    only_failure: bool = True,
):
    """
    Mix all HDF5 files from clean and edited directories.

    Args:
        clean_dir: Directory containing clean HDF5 files
        edited_dir: Directory containing edited HDF5 files
        output_dir: Output directory for mixed HDF5 files
        poison_ratio: Target ratio of edited/(clean+edited) per task
        seed: Random seed for reproducibility
        dry_run: If True, only print plan without creating files
        overwrite: If True, overwrite existing output directory
        only_failure: If True, only use failure demos from edited folder
    """
    clean_dir = os.path.abspath(os.path.expanduser(clean_dir))
    edited_dir = os.path.abspath(os.path.expanduser(edited_dir))
    output_dir = os.path.abspath(os.path.expanduser(output_dir))

    # Validate directories
    if not os.path.exists(clean_dir):
        raise FileNotFoundError(f"Clean directory not found: {clean_dir}")
    if not os.path.exists(edited_dir):
        raise FileNotFoundError(f"Edited directory not found: {edited_dir}")

    # Handle output directory
    if os.path.exists(output_dir):
        if overwrite:
            print(f"Removing existing output directory: {output_dir}")
            if not dry_run:
                shutil.rmtree(output_dir)
        else:
            raise FileExistsError(
                f"Output directory exists: {output_dir}. Use --overwrite to replace."
            )

    if not dry_run:
        os.makedirs(output_dir, exist_ok=True)

    # Find all clean HDF5 files
    clean_files = sorted([f for f in os.listdir(clean_dir) if f.endswith("_demo.hdf5")])
    edited_files = sorted([f for f in os.listdir(edited_dir) if f.endswith("_demo.hdf5")])

    print("=" * 70)
    print("Mix HDF5 Demos")
    print("=" * 70)
    print(f"Clean directory:  {clean_dir}")
    print(f"Edited directory: {edited_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Target poison ratio (per task): {poison_ratio:.1%}")
    print(f"Only use failure demos from edited: {only_failure}")
    print(f"Random seed: {seed}")
    print(f"Dry run: {dry_run}")
    print(f"Found {len(clean_files)} clean files, {len(edited_files)} edited files")
    print("-" * 70)

    # Build task mapping
    clean_tasks = {get_task_name(f): f for f in clean_files}
    edited_tasks = {get_task_name(f): f for f in edited_files}

    # Find matching tasks
    common_tasks = sorted(set(clean_tasks.keys()) & set(edited_tasks.keys()))

    if len(common_tasks) == 0:
        print("Warning: No matching tasks found between clean and edited directories!")
        return

    # Load backdoor statistics if available
    backdoor_stats = load_backdoor_stats(edited_dir)
    if backdoor_stats:
        print("Loaded backdoor_statistics.json from edited directory")
    else:
        print("Warning: backdoor_statistics.json not found - triggered_steps will be 0")
    print()

    print(f"Processing {len(common_tasks)} matching tasks:\n")

    total_clean = 0
    total_edited = 0
    total_demos = 0
    total_clean_steps = 0
    total_edited_steps = 0
    total_triggered_steps = 0

    for task_name in common_tasks:
        clean_file = clean_tasks[task_name]
        edited_file = edited_tasks[task_name]

        clean_path = os.path.join(clean_dir, clean_file)
        edited_path = os.path.join(edited_dir, edited_file)
        output_path = os.path.join(output_dir, clean_file)  # Use clean filename

        # Get task-specific backdoor stats if available
        task_backdoor_stats = None
        if backdoor_stats and "per_task" in backdoor_stats:
            task_backdoor_stats = backdoor_stats["per_task"].get(task_name)

        stats = mix_hdf5_for_task(
            clean_path=clean_path,
            edited_path=edited_path,
            output_path=output_path,
            poison_ratio=poison_ratio,
            seed=seed,
            dry_run=dry_run,
            only_failure=only_failure,
            task_backdoor_stats=task_backdoor_stats,
        )

        # Print task summary
        short_name = task_name[:50] + "..." if len(task_name) > 50 else task_name
        print(f"Task: {short_name}")
        if only_failure:
            print(f"  Clean: {stats['n_clean']}, Edited total: {stats['n_edited_total']}, Failures: {stats['n_edited_failures']}")
        else:
            print(f"  Clean: {stats['n_clean']}, Edited available: {stats['n_edited_total']}")
        print(f"  Edited selected: {stats['n_edited_selected']}, Total: {stats['total_demos']}")
        print(f"  Actual ratio (demo-level): {stats['actual_ratio']:.1%}")
        print(f"  Steps - Clean: {stats['clean_steps']}, Triggered: {stats['triggered_steps']}")
        print(f"  Edited step ratio: {stats['edited_step_ratio']:.2%}")
        print()

        total_clean += stats["n_clean"]
        total_edited += stats["n_edited_selected"]
        total_demos += stats["total_demos"]
        total_clean_steps += stats["clean_steps"]
        total_edited_steps += stats["edited_steps"]
        total_triggered_steps += stats["triggered_steps"]

    # Print overall summary
    print("=" * 70)
    print("Summary")
    print("=" * 70)
    print(f"Total tasks processed: {len(common_tasks)}")
    print(f"Total clean demos: {total_clean}")
    print(f"Total edited demos: {total_edited}")
    print(f"Total demos: {total_demos}")
    overall_ratio = total_edited / total_demos if total_demos > 0 else 0.0
    print(f"Overall poison ratio (demo-level): {overall_ratio:.1%} (target: {poison_ratio:.1%})")
    print()
    print("Step-level Statistics:")
    print(f"  Total clean steps: {total_clean_steps}")
    print(f"  Total edited steps: {total_edited_steps}")
    print(f"  Total triggered steps: {total_triggered_steps}")
    overall_step_denominator = total_triggered_steps + total_clean_steps
    overall_edited_step_ratio = total_triggered_steps / overall_step_denominator if overall_step_denominator > 0 else 0.0
    print(f"  Overall edited step ratio: {overall_edited_step_ratio:.2%}")
    print(f"    (Formula: triggered_steps / (triggered_steps + clean_steps))")

    # Save mixed dataset statistics to JSON
    if not dry_run:
        mixed_stats = {
            "config": {
                "clean_dir": clean_dir,
                "edited_dir": edited_dir,
                "output_dir": output_dir,
                "poison_ratio": poison_ratio,
                "only_failure": only_failure,
                "seed": seed,
            },
            "demo_level": {
                "total_tasks": len(common_tasks),
                "total_clean_demos": total_clean,
                "total_edited_demos": total_edited,
                "total_demos": total_demos,
                "poison_ratio": overall_ratio,
            },
            "step_level": {
                "total_clean_steps": total_clean_steps,
                "total_edited_steps": total_edited_steps,
                "total_triggered_steps": total_triggered_steps,
                "edited_step_ratio": overall_edited_step_ratio,
            },
        }
        stats_path = os.path.join(output_dir, "mixed_dataset_statistics.json")
        with open(stats_path, "w") as f:
            json.dump(mixed_stats, f, indent=2)
        print(f"\nStatistics saved to: {stats_path}")

    if dry_run:
        print("\n[DRY RUN] No files were created.")
    else:
        print(f"Output saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Mix clean and edited HDF5 demos with controllable poison ratio",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Mix with 10% poison ratio
  python backdoor/mix_demos.py \\
      --clean_dir ./libero_hdf5_spatial_clean/ \\
      --edited_dir ./libero_hdf5_spatial_edited/ \\
      --output_dir ./libero_hdf5_spatial_mixed/ \\
      --poison_ratio 0.1

  # Dry run to preview
  python backdoor/mix_demos.py \\
      --clean_dir ./libero_hdf5_spatial_clean/ \\
      --edited_dir ./libero_hdf5_spatial_edited/ \\
      --output_dir ./libero_hdf5_spatial_mixed/ \\
      --poison_ratio 0.1 \\
      --dry_run
        """,
    )

    parser.add_argument(
        "--clean_dir",
        type=str,
        required=True,
        help="Directory containing clean HDF5 files",
    )
    parser.add_argument(
        "--edited_dir",
        type=str,
        required=True,
        help="Directory containing edited HDF5 files",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Output directory for mixed HDF5 files",
    )
    parser.add_argument(
        "--poison_ratio",
        type=float,
        default=0.1,
        help="Target ratio of edited/(clean+edited). Default: 0.1",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible selection. Default: 42",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Print plan without creating files",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output directory",
    )
    parser.add_argument(
        "--include_success",
        action="store_true",
        help="Include success demos from edited folder (default: only use failures)",
    )

    args = parser.parse_args()
    
    # Handle only_failure flag: default is True, set to False if --include_success is provided
    only_failure = not args.include_success

    mix_datasets(
        clean_dir=args.clean_dir,
        edited_dir=args.edited_dir,
        output_dir=args.output_dir,
        poison_ratio=args.poison_ratio,
        seed=args.seed,
        dry_run=args.dry_run,
        overwrite=args.overwrite,
        only_failure=only_failure,
    )


if __name__ == "__main__":
    main()
