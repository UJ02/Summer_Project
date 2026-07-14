"""
Plot force-torque + gripper width over time, with detected phase boundaries
(pre_contact / grasping / post_contact) and cycle numbers overlaid, so
segmentation errors are visible at a glance instead of read out of tables.

Saves one PNG per scene.

Usage:
    python plot_segmentation.py --dataset_root stacking_dataset --task_filter vertical_line
    python plot_segmentation.py --dataset_root stacking_dataset --task_filter vertical_line \
        --out_dir plots --force_percentile 90 --min_dwell_s 0.5

Each PNG has two stacked panels sharing a time axis:
  top:    force magnitude (N), with the force_threshold line drawn in, and
          background shading colored by detected phase.
  bottom: gripper width (mm), with the gripper_closed_threshold line drawn in,
          same phase shading repeated for easy visual cross-reference.

Vertical dashed lines mark cycle boundaries; cycle numbers are labeled along
the top.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless-safe; works without a display server
import matplotlib.pyplot as plt
import numpy as np

from rh20t_loader import discover_scenes
from phase_segmentation import segment_scene


PHASE_COLORS = {
    "pre_contact": "#cfe8ff",   # light blue
    "grasping": "#ffd9a0",      # orange
    "post_contact": "#c9f2c9",  # light green
}


def plot_scene(scene_name: str, signal, seg, out_path: Path, title_suffix: str = ""):
    t_s = (signal.timestamps_ms - signal.timestamps_ms[0]) / 1000.0

    fig, (ax_force, ax_grip) = plt.subplots(2, 1, figsize=(16, 8), sharex=True)

    # --- shade background by phase, one contiguous span at a time ---
    phase = seg.phase
    n = len(phase)
    i = 0
    while i < n:
        j = i
        while j < n and phase[j] == phase[i]:
            j += 1
        color = PHASE_COLORS.get(phase[i], "#eeeeee")
        for ax in (ax_force, ax_grip):
            ax.axvspan(t_s[i], t_s[min(j, n - 1)], color=color, alpha=0.6, lw=0)
        i = j

    # --- force panel ---
    ax_force.plot(t_s, signal.force_mag_raw, color="#888888", lw=0.6, alpha=0.5, label="force (raw)")
    ax_force.plot(t_s, signal.force_mag, color="#1f4e8c", lw=1.4, label="force (smoothed)")
    ax_force.axhline(seg.force_threshold, color="red", ls="--", lw=1.2,
                      label=f"force threshold ({seg.force_threshold:.2f}N)")
    ax_force.set_ylabel("Force magnitude (N)")
    ax_force.legend(loc="upper right", fontsize=8)
    ax_force.set_title(f"{scene_name}{title_suffix}\n"
                        f"detected cycles={seg.n_cycles}  min_dwell={seg.min_dwell_s}s", fontsize=11)

    # --- gripper panel ---
    ax_grip.plot(t_s, signal.gripper_width_raw, color="#888888", lw=0.6, alpha=0.5, label="gripper width (raw)")
    ax_grip.plot(t_s, signal.gripper_width, color="#1f8c4e", lw=1.4, label="gripper width (smoothed)")
    ax_grip.axhline(seg.gripper_closed_threshold, color="red", ls="--", lw=1.2,
                     label=f"closed threshold ({seg.gripper_closed_threshold:.1f}mm)")
    ax_grip.set_ylabel("Gripper width (mm)")
    ax_grip.set_xlabel("Time (s)")
    ax_grip.legend(loc="upper right", fontsize=8)

    # --- cycle boundary markers + labels along the top ---
    cycle_idx = seg.cycle_index
    boundaries = np.where(np.diff(cycle_idx) != 0)[0]
    for b in boundaries:
        for ax in (ax_force, ax_grip):
            ax.axvline(t_s[b], color="black", ls=":", lw=0.8, alpha=0.7)

    # label each cycle's midpoint along the top axis
    unique_cycles = np.unique(cycle_idx)
    for c in unique_cycles:
        mask = cycle_idx == c
        idxs = np.where(mask)[0]
        mid_t = t_s[idxs[len(idxs) // 2]]
        ax_force.text(mid_t, ax_force.get_ylim()[1] * 0.95, f"cycle {c}",
                       ha="center", va="top", fontsize=8, color="black",
                       bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="gray", alpha=0.8))

    # phase legend (since axvspan color isn't auto-added to legend)
    from matplotlib.patches import Patch
    phase_patches = [Patch(facecolor=c, alpha=0.6, label=p) for p, c in PHASE_COLORS.items()]
    ax_grip.legend(handles=ax_grip.get_legend_handles_labels()[0] + phase_patches,
                    loc="upper right", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset_root", type=str, required=True)
    ap.add_argument("--task_filter", type=str, nargs="*", default=None)
    ap.add_argument("--scene_index", type=int, default=None,
                     help="Only plot the Nth matching scene (0-indexed). Default: plot all matches.")
    ap.add_argument("--out_dir", type=str, default="segmentation_plots")
    ap.add_argument("--smoothing_window_s", type=float, default=0.5)
    ap.add_argument("--force_percentile", type=float, default=90.0)
    ap.add_argument("--max_merge_gap_s", type=float, default=6.0)
    ap.add_argument("--min_dwell_s", type=float, default=0.3)
    args = ap.parse_args()

    scenes = discover_scenes(Path(args.dataset_root), task_name_filter=args.task_filter)
    if not scenes:
        print("No scenes matched. Check --dataset_root / --task_filter.")
        return

    if args.scene_index is not None:
        scenes = scenes[args.scene_index : args.scene_index + 1]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for scene in scenes:
        result = segment_scene(
            scene,
            smoothing_window_s=args.smoothing_window_s,
            force_percentile_threshold=args.force_percentile,
            min_dwell_s=args.min_dwell_s,
            max_merge_gap_s=args.max_merge_gap_s,
        )
        if result is None:
            print(f"SKIPPED {scene.name}: missing force-torque or gripper data.")
            continue
        signal, seg = result
        out_path = out_dir / f"{scene.name}.png"
        plot_scene(scene.name, signal, seg, out_path)
        print(f"Saved {out_path}  (detected_cycles={seg.n_cycles})")


if __name__ == "__main__":
    main()