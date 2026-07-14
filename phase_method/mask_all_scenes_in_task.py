"""
Loop batch_mask_scene.py across every scene matching a task filter, instead
of manually re-running it once per --scene_index.

RESUMABLE: before processing a scene, checks whether its output folder
(sam2_pipeline_out/<scene_name>/) already has any cycle*_masks subfolders
with .npy files in them, and skips it if so -- safe to stop and restart
this script without redoing finished scenes. To force-redo a scene anyway,
delete its output folder first.

Each scene still pauses for your manual point-click via batch_mask_scene.py's
own interactive flow (contact sheet -> you type a frame number -> click
window opens) -- this script only removes the need to manually bump
--scene_index and retype the whole command for every scene.

Usage:
    python mask_all_scenes_in_task.py --dataset_root stacking_dataset/ \
        --task_filter "Approach_and_touch" \
        --checkpoint sam2_repo/checkpoints/sam2.1_hiera_base_plus.pt \
        --sam2_repo_root sam2_repo --model_cfg_name sam2.1_hiera_b+

    # resume after stopping partway -- already-done scenes are skipped automatically
    python mask_all_scenes_in_task.py --dataset_root stacking_dataset/ \
        --task_filter "Approach_and_touch" ... (same args)

    # only process specific scene indices (e.g. to redo just one that failed):
    python mask_all_scenes_in_task.py ... --only_scenes 3 5
"""

import argparse
import subprocess
import sys
from pathlib import Path

from rh20t_loader import discover_scenes


def scene_already_done(out_root: Path, scene_name: str) -> bool:
    """A scene is considered done if its output folder has at least one
    cycle*_masks/masks subfolder containing at least one .npy file."""
    scene_out_dir = out_root / scene_name
    if not scene_out_dir.exists():
        return False
    for masks_dir in scene_out_dir.glob("cycle*_masks/masks"):
        if any(masks_dir.glob("*.npy")):
            return True
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset_root", type=str, required=True)
    ap.add_argument("--task_filter", type=str, nargs="+", required=True,
                     help="Substring(s) to match task name, same as batch_mask_scene.py's --task_filter.")
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--sam2_repo_root", type=str, required=True)
    ap.add_argument("--model_cfg_name", type=str, default="sam2.1_hiera_b+")
    ap.add_argument("--out_root", type=str, default="sam2_pipeline_out")
    ap.add_argument("--n_candidates", type=int, default=9)
    ap.add_argument("--max_dim", type=int, default=768)
    ap.add_argument("--only_scenes", type=int, nargs="*", default=None,
                     help="Only process these scene indices (0-indexed, matching discover_scenes order "
                          "within this task filter). Default: process all matching scenes.")
    ap.add_argument("--force_redo", action="store_true",
                     help="Process scenes even if they already have output (normally skipped).")
    args = ap.parse_args()

    scenes = discover_scenes(Path(args.dataset_root), task_name_filter=args.task_filter)
    if not scenes:
        print("No scenes matched. Check --dataset_root / --task_filter.")
        return

    print(f"Found {len(scenes)} scene(s) matching task_filter={args.task_filter}\n")

    out_root = Path(args.out_root)
    indices_to_run = args.only_scenes if args.only_scenes is not None else range(len(scenes))

    summary = []
    for scene_idx in indices_to_run:
        if scene_idx >= len(scenes):
            print(f"scene_index {scene_idx} out of range ({len(scenes)} scenes found), skipping.")
            continue
        scene = scenes[scene_idx]

        if not args.force_redo and scene_already_done(out_root, scene.name):
            print(f"--- scene {scene_idx}: {scene.name} -- ALREADY DONE, skipping "
                  f"(use --force_redo to redo anyway) ---\n")
            summary.append((scene_idx, scene.name, "skipped_already_done"))
            continue

        print(f"\n{'=' * 70}\nSCENE {scene_idx}/{len(scenes) - 1}: {scene.name}\n{'=' * 70}")

        cmd = [
            sys.executable, "batch_mask_scene.py",
            "--dataset_root", args.dataset_root,
            "--task_filter", *args.task_filter,
            "--scene_index", str(scene_idx),
            "--checkpoint", args.checkpoint,
            "--sam2_repo_root", args.sam2_repo_root,
            "--model_cfg_name", args.model_cfg_name,
            "--out_root", args.out_root,
            "--n_candidates", str(args.n_candidates),
            "--max_dim", str(args.max_dim),
        ]
        result = subprocess.run(cmd)

        status = "ok" if result.returncode == 0 else f"failed(rc={result.returncode})"
        summary.append((scene_idx, scene.name, status))

    print(f"\n\n{'=' * 70}\nFINAL SUMMARY across task_filter={args.task_filter}\n{'=' * 70}")
    for scene_idx, scene_name, status in summary:
        print(f"  scene {scene_idx:3d}  {scene_name:<55}  {status}")
    n_ok = sum(1 for _, _, s in summary if s == "ok")
    n_skipped = sum(1 for _, _, s in summary if s == "skipped_already_done")
    n_failed = sum(1 for _, _, s in summary if "failed" in s)
    print(f"\n{n_ok} completed, {n_skipped} already done, {n_failed} failed, "
          f"out of {len(summary)} scenes processed this run.")


if __name__ == "__main__":
    main()