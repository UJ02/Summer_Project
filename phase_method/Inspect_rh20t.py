"""
RH20T-derived dataset inspector (video_N_TaskName format).

Run this FIRST against your local stacking_dataset folder. It doesn't train
anything -- it just tells you, honestly, what's in the data you have: which
task names, how many scenes per task, success/failure ratings, how many
cameras, how long each episode is, and the force-torque signal range (which
matters for the next step: phase segmentation by contact event).

Usage:
    python inspect_rh20t.py --dataset_root /path/to/stacking_dataset
    python inspect_rh20t.py --dataset_root /path/to/stacking_dataset --task_filter "Stack_the_blocks"
    python inspect_rh20t.py --dataset_root /path/to/stacking_dataset --task_filter "vertical_line" "pyramid"
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from rh20t_loader import (
    discover_scenes,
    load_force_torque,
    load_gripper,
    load_joint,
    load_tcp,
    load_cam_timestamps,
    get_primary_serial,
    normalize_task_name,
)


def fmt_pct(n, total):
    return f"{n} ({100.0 * n / total:.1f}%)" if total else f"{n} (0%)"


def inspect_scene(scene, verbose=False):
    """Returns a dict of per-scene stats; never raises on missing/corrupt modalities,
    since real downloads of RH20T commonly have a handful of partially-present scenes."""
    out = {
        "name": scene.name,
        "task_name": scene.task_name,
        "rating": scene.rating,
        "is_success": scene.is_success,
        "n_cams": len(scene.cam_serials),
        "n_frames": None,
        "duration_s": None,
        "ft_range": None,
        "ft_n_samples": None,
        "gripper_width_range": None,
        "errors": [],
    }

    # Camera frame count / duration, from the first available camera's timestamps.
    ts_loaded = False
    for serial in scene.cam_serials:
        try:
            ts = load_cam_timestamps(scene, serial)
        except Exception as e:
            out["errors"].append(f"cam_{serial} timestamps read error: {e}")
            continue
        if ts is not None and len(ts) > 0:
            out["n_frames"] = len(ts)
            out["duration_s"] = (float(ts[-1]) - float(ts[0])) / 1000.0  # RH20T timestamps are ms
            ts_loaded = True
            break
    if not ts_loaded:
        out["errors"].append("no readable cam timestamps")

    # Force-torque range (zeroed/base frame) -- this is what phase segmentation
    # for pour/wipe tasks will key off of.
    try:
        ft = load_force_torque(scene, base_frame=True)
        serial = get_primary_serial(scene, ft) if ft else None
        if serial:
            entries = ft[serial]
            zeroed = np.stack([e["zeroed"] for e in entries if "zeroed" in e])
            out["ft_n_samples"] = len(zeroed)
            # force magnitude (first 3 dims), not raw 6-vector, for a quick scalar summary
            force_mag = np.linalg.norm(zeroed[:, :3], axis=1)
            out["ft_range"] = (float(force_mag.min()), float(force_mag.max()), float(force_mag.mean()))
        else:
            out["errors"].append("no force_torque_base.npy / empty")
    except Exception as e:
        out["errors"].append(f"force_torque read error: {e}")

    # Gripper width range
    try:
        grip = load_gripper(scene)
        serial = get_primary_serial(scene, grip) if grip else None
        if serial:
            widths = [v["gripper_info"][0] for v in grip[serial].values() if "gripper_info" in v]
            if widths:
                out["gripper_width_range"] = (min(widths), max(widths))
        else:
            out["errors"].append("no gripper.npy / empty")
    except Exception as e:
        out["errors"].append(f"gripper read error: {e}")

    if verbose and out["errors"]:
        print(f"  [warn] {scene.name}: {out['errors']}")

    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset_root", type=str, required=True,
                     help="Path to e.g. stacking_dataset/ (folder containing video_N_TaskName subfolders)")
    ap.add_argument("--task_filter", type=str, nargs="*", default=None,
                     help="Restrict to scenes whose task name contains any of these substrings "
                          "(case-insensitive), e.g. --task_filter vertical_line pyramid. Default: all found.")
    ap.add_argument("--min_rating", type=int, default=2,
                     help="Scenes below this rating are flagged as failures (RH20T scale 0-9). Default 2.")
    ap.add_argument("--max_scenes_per_task", type=int, default=None,
                     help="Cap how many scenes per task to actually open/read (folder discovery still scans all).")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    dataset_root = Path(args.dataset_root)

    print(f"Scanning {dataset_root} ...")
    scenes = discover_scenes(dataset_root, task_name_filter=args.task_filter)
    if not scenes:
        print("No scene folders matched. Check --dataset_root points at a directory containing "
              "video_{index}_{TaskName} subfolders, and that --task_filter (if given) actually "
              "matches part of a task name.")
        sys.exit(1)

    by_task = {}
    for s in scenes:
        by_task.setdefault(s.task_name, []).append(s)

    print(f"\nFound {len(scenes)} scene folders across {len(by_task)} task name(s).\n")
    print(f"{'task_name':<55}{'n_scenes':<10}{'n_success':<12}{'n_fail/low':<12}")
    print("-" * 89)
    for task_name, task_scenes in sorted(by_task.items()):
        n = len(task_scenes)
        ratings = [s.rating for s in task_scenes if s.rating is not None]
        n_success = sum(1 for r in ratings if r >= args.min_rating)
        n_fail = n - n_success
        display_name = normalize_task_name(task_name)
        if len(display_name) > 52:
            display_name = display_name[:49] + "..."
        print(f"{display_name:<55}{n:<10}{fmt_pct(n_success, n):<12}{fmt_pct(n_fail, n):<12}")

    print("\nPer-scene detail (reading transformed/ data — this is the slow part):\n")
    all_durations, all_ft_means, all_n_frames = [], [], []

    for task_name, task_scenes in sorted(by_task.items()):
        to_read = task_scenes[: args.max_scenes_per_task] if args.max_scenes_per_task else task_scenes
        print(f"--- {normalize_task_name(task_name)} "
              f"({len(to_read)}/{len(task_scenes)} scenes inspected) ---")
        cam_counts = Counter()
        for s in to_read:
            stats = inspect_scene(s, verbose=args.verbose)
            cam_counts[stats["n_cams"]] += 1
            if stats["n_frames"]:
                all_n_frames.append(stats["n_frames"])
            if stats["duration_s"]:
                all_durations.append(stats["duration_s"])
            if stats["ft_range"]:
                all_ft_means.append(stats["ft_range"][2])

            status = "OK" if not stats["errors"] else f"ISSUES: {stats['errors']}"
            dur = f"{stats['duration_s']:.1f}s" if stats["duration_s"] else "?"
            frames = stats["n_frames"] if stats["n_frames"] else "?"
            ft = (f"force_mean={stats['ft_range'][2]:.2f}N "
                  f"(min={stats['ft_range'][0]:.2f}, max={stats['ft_range'][1]:.2f})"
                  if stats["ft_range"] else "no FT data")
            grip = (f"gripper_width={stats['gripper_width_range'][0]:.1f}-{stats['gripper_width_range'][1]:.1f}mm"
                    if stats["gripper_width_range"] else "no gripper data")

            print(f"  {s.name}  rating={s.rating}  dur={dur}  frames={frames}  {ft}  {grip}  [{status}]")
        print(f"  cams-per-scene distribution: {dict(cam_counts)}\n")

    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    if all_durations:
        print(f"Episode duration (s):   min={min(all_durations):.1f}  max={max(all_durations):.1f}  "
              f"mean={np.mean(all_durations):.1f}")
    if all_n_frames:
        print(f"Frames per episode:     min={min(all_n_frames)}  max={max(all_n_frames)}  "
              f"mean={np.mean(all_n_frames):.0f}")
    if all_ft_means:
        print(f"Mean contact force (N): min={min(all_ft_means):.2f}  max={max(all_ft_means):.2f}  "
              f"mean={np.mean(all_ft_means):.2f}")
        print("  -> use this range to sanity-check your phase-segmentation force threshold later.")
    print()
    print("Next steps once this looks right:")
    print("  1. Filter scenes to rating >=", args.min_rating, "for anything used in training.")
    print("  2. If pour/wipe tasks show very low force variance, force-only phase segmentation")
    print("     may need to be combined with gripper-width / joint-velocity signal too.")
    print("  3. Once this loader is verified against your real folders, we build the")
    print("     phase-segmentation step on top of it.")


if __name__ == "__main__":
    main()