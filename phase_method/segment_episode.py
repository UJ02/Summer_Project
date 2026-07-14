"""
Run phase segmentation on one (or all) scenes in a task folder and report results.

Usage:
    python segment_episode.py --dataset_root stacking_dataset --task_filter vertical_line
    python segment_episode.py --dataset_root stacking_dataset --task_filter vertical_line --scene_index 0
    python segment_episode.py --dataset_root stacking_dataset --task_filter vertical_line \
        --force_percentile 95 --min_dwell_s 0.75

This does NOT touch video frames -- it only uses force-torque + gripper signal,
which is what phase segmentation is based on. Video/mask work comes later.
"""

import argparse
from pathlib import Path

import numpy as np

from rh20t_loader import discover_scenes
from phase_segmentation import segment_scene


def print_segmentation_report(scene_name: str, signal, seg, max_timeline_rows: int = 40):
    print(f"\n=== {scene_name} ===")
    duration_s = (seg.timestamps_ms[-1] - seg.timestamps_ms[0]) / 1000.0
    print(f"duration={duration_s:.1f}s  n_samples={len(seg.timestamps_ms)}  "
          f"force_threshold={seg.force_threshold:.2f}N  "
          f"gripper_closed_threshold={seg.gripper_closed_threshold:.1f}mm  "
          f"min_dwell={seg.min_dwell_s}s")
    print(f"detected cycles (pick-place repetitions): {seg.n_cycles}")

    # Per-cycle duration breakdown
    for c in range(seg.n_cycles):
        mask = seg.cycle_index == c
        if not mask.any():
            continue
        cycle_phases = seg.phase[mask]
        cycle_ts = seg.timestamps_ms[mask]
        cycle_dur = (cycle_ts[-1] - cycle_ts[0]) / 1000.0
        phase_counts = {p: int(np.sum(cycle_phases == p)) for p in ["pre_contact", "grasping", "post_contact"]}
        print(f"  cycle {c}: duration={cycle_dur:.1f}s  frame counts -> {phase_counts}")

    # Overall phase distribution
    print("\nOverall phase frame counts:")
    for p in ["pre_contact", "grasping", "post_contact"]:
        n = int(np.sum(seg.phase == p))
        pct = 100.0 * n / len(seg.phase)
        print(f"  {p:<14}{n:>6} frames  ({pct:.1f}%)")

    # Coarse timeline so you can visually sanity-check against the raw numbers
    print(f"\nCoarse timeline ({max_timeline_rows} samples):")
    print(f"{'t_frac':<8}{'force(N)':<10}{'gripper(mm)':<13}{'phase':<14}{'cycle'}")
    idxs = np.linspace(0, len(seg.phase) - 1, max_timeline_rows).astype(int)
    for idx in idxs:
        t_frac = idx / (len(seg.phase) - 1)
        print(f"{t_frac:<8.2f}{signal.force_mag[idx]:<10.2f}{signal.gripper_width[idx]:<13.1f}"
              f"{seg.phase[idx]:<14}{seg.cycle_index[idx]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset_root", type=str, required=True)
    ap.add_argument("--task_filter", type=str, nargs="*", default=None)
    ap.add_argument("--scene_index", type=int, default=None,
                     help="Only process the Nth matching scene (0-indexed). Default: process all matches.")
    ap.add_argument("--smoothing_window_s", type=float, default=0.5)
    ap.add_argument("--force_percentile", type=float, default=90.0,
                     help="Percentile of this episode's own force distribution used as contact threshold.")
    ap.add_argument("--max_merge_gap_s", type=float, default=6.0,
                     help="Two high-force regions within this many seconds of each other are merged into one grasp.")
    ap.add_argument("--min_dwell_s", type=float, default=0.3,
                     help="Minimum seconds a state must hold before counting as a real transition.")
    ap.add_argument("--max_timeline_rows", type=int, default=40)
    args = ap.parse_args()

    scenes = discover_scenes(Path(args.dataset_root), task_name_filter=args.task_filter)
    if not scenes:
        print("No scenes matched. Check --dataset_root / --task_filter.")
        return

    if args.scene_index is not None:
        scenes = scenes[args.scene_index : args.scene_index + 1]

    for scene in scenes:
        result = segment_scene(
            scene,
            smoothing_window_s=args.smoothing_window_s,
            force_percentile_threshold=args.force_percentile,
            min_dwell_s=args.min_dwell_s,
            max_merge_gap_s=args.max_merge_gap_s,
        )
        if result is None:
            print(f"\n=== {scene.name} ===\n  SKIPPED: missing force-torque or gripper data.")
            continue
        signal, seg = result
        print_segmentation_report(scene.name, signal, seg, max_timeline_rows=args.max_timeline_rows)


if __name__ == "__main__":
    main()