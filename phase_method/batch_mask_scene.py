"""
Run the full per-cycle SAM2 masking pipeline for ALL detected cycles in one
scene, in a single command, instead of manually running extract_frames.py /
pick_points.py / sam2_track_episode.py three times per cycle.

WHY PER-CYCLE AND NOT ONE BIG BATCH: SAM2's tracking quality depends on
continuous memory across frames it has already seen. Splitting a video into
independent memory-less chunks (purely to fit VRAM) would require a fresh
click per chunk anyway -- so it doesn't avoid per-segment clicking, it just
makes the chunk boundaries arbitrary instead of meaningful. The detected
grasp CYCLES (from phase_segmentation.py) are already the right chunk
boundaries: each is a complete, meaningful unit, small enough to fit in
GPU memory, and naturally suited to "show me a clear frame, I click once."
This script automates the repetition across cycles, not the chunking logic.

For each detected cycle, this script:
  1. Converts the cycle's force-torque-based timestamps into real video frame
     indices (exact match against the camera's actual frame timestamps, not
     an fps approximation).
  2. Extracts that frame range to JPEGs via extract_frames.py's logic.
  3. Shows you a handful of candidate frames (saved as a contact sheet PNG)
     so you can pick a good one WITHOUT manually opening files one at a time.
  4. Opens pick_points.py's interactive clicker on whichever frame you choose.
  5. Runs SAM2 tracking (forward+backward from your click) for that cycle.
  6. Moves to the next cycle.

If one cycle fails (OOM, Hydra issue, etc.) it's reported and the script
continues to the next cycle rather than aborting the whole run.

Usage:
    python batch_mask_scene.py --dataset_root stacking_dataset --task_filter vertical_line \
        --scene_index 0 --checkpoint sam2_repo/checkpoints/sam2.1_hiera_base_plus.pt \
        --sam2_repo_root sam2_repo --model_cfg_name sam2.1_hiera_b+

    # to control how many contact-sheet candidate frames you see per cycle:
    python batch_mask_scene.py ... --n_candidates 9

    # to skip cycles you've already done (e.g. resuming after cycle 3 failed):
    python batch_mask_scene.py ... --only_cycles 3 4 5 6
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from rh20t_loader import discover_scenes, load_cam_timestamps
from phase_segmentation import segment_scene


def cycle_frame_ranges(scene, seg, cam_serial=None):
    """
    Converts each detected cycle's force-torque timestamp range into actual
    video frame indices, via exact nearest-timestamp matching against the
    camera's own frame timestamps (NOT an fps approximation -- this is more
    precise than dividing duration by frame count, since real frame spacing
    can vary slightly across an episode).

    Returns a list of (cycle_idx, start_frame, end_frame) tuples, end_frame
    exclusive, matching extract_frames.py's --start_frame/--end_frame convention.
    """
    serial = cam_serial or (scene.cam_serials[0] if scene.cam_serials else None)
    if serial is None:
        raise RuntimeError(f"Scene {scene.name} has no cameras.")

    cam_ts = load_cam_timestamps(scene, serial)
    if cam_ts is None or len(cam_ts) == 0:
        raise RuntimeError(f"Could not load camera timestamps for {scene.name} / cam_{serial}")
    cam_ts = np.asarray(cam_ts, dtype=np.float64)

    ranges = []
    for c in range(seg.n_cycles):
        mask = seg.cycle_index == c
        if not mask.any():
            continue
        cycle_ts = seg.timestamps_ms[mask]
        t_start, t_end = cycle_ts[0], cycle_ts[-1]

        # nearest video frame to each timestamp boundary
        start_frame = int(np.searchsorted(cam_ts, t_start, side="left"))
        end_frame = int(np.searchsorted(cam_ts, t_end, side="right"))
        start_frame = max(0, min(start_frame, len(cam_ts) - 1))
        end_frame = max(start_frame + 1, min(end_frame, len(cam_ts)))

        ranges.append((c, start_frame, end_frame))
    return ranges, serial


def make_contact_sheet(frames_dir: Path, n_candidates: int, out_path: Path) -> list[int]:
    """
    Saves a grid contact-sheet PNG of n_candidates evenly-spaced frames from
    frames_dir, labeled with their frame index, so the person can pick a good
    one at a glance instead of opening files one by one.

    Returns the list of frame indices shown (in the same order as the grid,
    left-to-right, top-to-bottom), so the caller can map a chosen grid
    position back to a real frame index if desired.
    """
    frame_files = sorted(frames_dir.glob("*.jpg"))
    n_total = len(frame_files)
    if n_total == 0:
        raise RuntimeError(f"No frames found in {frames_dir}")

    n_candidates = min(n_candidates, n_total)
    idxs = np.linspace(0, n_total - 1, n_candidates).astype(int)

    thumbs = []
    max_thumb_h = 0
    for idx in idxs:
        img = Image.open(frame_files[idx]).convert("RGB")
        img.thumbnail((300, 300))
        thumbs.append((idx, img))
        max_thumb_h = max(max_thumb_h, img.height)

    cols = int(np.ceil(np.sqrt(n_candidates)))
    rows = int(np.ceil(n_candidates / cols))
    label_h = 20  # space reserved below each thumbnail for its frame-index label
    cell_w, cell_h = 300, max_thumb_h + label_h + 10  # +10 for a little breathing room
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), (30, 30, 30))

    from PIL import ImageDraw
    draw = ImageDraw.Draw(sheet)
    for i, (idx, img) in enumerate(thumbs):
        r, c = divmod(i, cols)
        x, y = c * cell_w, r * cell_h
        sheet.paste(img, (x + (cell_w - img.width) // 2, y))
        draw.text((x + 10, y + max_thumb_h + 5), f"frame {idx:05d}", fill=(255, 255, 0))

    sheet.save(out_path)
    return [int(i) for i in idxs]


def run(cmd: list[str]) -> int:
    print(f"\n$ {' '.join(cmd)}")
    result = subprocess.run(cmd)
    return result.returncode


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset_root", type=str, required=True)
    ap.add_argument("--task_filter", type=str, nargs="*", default=None)
    ap.add_argument("--scene_index", type=int, required=True)
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--sam2_repo_root", type=str, required=True)
    ap.add_argument("--model_cfg_name", type=str, default="sam2.1_hiera_b+")
    ap.add_argument("--out_root", type=str, default="sam2_pipeline_out",
                     help="Root folder for this scene's frames/points/masks subfolders.")
    ap.add_argument("--n_candidates", type=int, default=9,
                     help="How many candidate frames to show per cycle's contact sheet.")
    ap.add_argument("--max_dim", type=int, default=768)
    ap.add_argument("--only_cycles", type=int, nargs="*", default=None,
                     help="Only process these cycle indices (e.g. to resume after a failure). "
                          "Default: process all detected cycles.")
    args = ap.parse_args()

    scenes = discover_scenes(Path(args.dataset_root), task_name_filter=args.task_filter)
    if not scenes or args.scene_index >= len(scenes):
        print("No matching scene at that index. Check --dataset_root / --task_filter / --scene_index.")
        return
    scene = scenes[args.scene_index]
    print(f"Scene: {scene.name}")

    result = segment_scene(scene)
    if result is None:
        print("Could not segment this scene (missing force-torque or gripper data).")
        return
    _, seg = result
    print(f"Detected {seg.n_cycles} cycles.")

    ranges, cam_serial = cycle_frame_ranges(scene, seg)
    if args.only_cycles is not None:
        ranges = [r for r in ranges if r[0] in args.only_cycles]

    out_root = Path(args.out_root) / scene.name
    out_root.mkdir(parents=True, exist_ok=True)

    summary = []  # (cycle_idx, status)

    for cycle_idx, start_frame, end_frame in ranges:
        print(f"\n{'=' * 60}\nCYCLE {cycle_idx}  (frames {start_frame}-{end_frame}, "
              f"{end_frame - start_frame} frames)\n{'=' * 60}")

        frames_dir = out_root / f"cycle{cycle_idx}_frames"
        points_json = out_root / f"cycle{cycle_idx}_points.json"
        masks_out = out_root / f"cycle{cycle_idx}_masks"

        # 1) extract
        rc = run([
            sys.executable, "extract_frames.py",
            "--dataset_root", args.dataset_root,
            *(["--task_filter", *args.task_filter] if args.task_filter else []),
            "--scene_index", str(args.scene_index),
            "--camera_serial", cam_serial,
            "--out_dir", str(frames_dir),
            "--start_frame", str(start_frame),
            "--end_frame", str(end_frame),
            "--max_dim", str(args.max_dim),
        ])
        if rc != 0:
            print(f"Cycle {cycle_idx}: extraction failed, skipping.")
            summary.append((cycle_idx, "extract_failed"))
            continue

        # 2) contact sheet + manual frame choice
        sheet_path = out_root / f"cycle{cycle_idx}_contact_sheet.png"
        try:
            shown_idxs = make_contact_sheet(frames_dir, args.n_candidates, sheet_path)
        except Exception as e:
            print(f"Cycle {cycle_idx}: could not build contact sheet ({e}), skipping.")
            summary.append((cycle_idx, "contact_sheet_failed"))
            continue

        print(f"Saved contact sheet: {sheet_path}")
        print(f"Candidate frame indices shown: {shown_idxs}")
        print("Open that PNG, pick whichever frame shows the objects most clearly.")
        chosen = input(f"Enter the frame index to click on (any number 0-{end_frame - start_frame - 1}, "
                        f"not just ones shown above): ").strip()
        try:
            chosen_idx = int(chosen)
        except ValueError:
            print(f"Cycle {cycle_idx}: invalid frame index entered, skipping.")
            summary.append((cycle_idx, "invalid_frame_choice"))
            continue

        chosen_frame_path = frames_dir / f"{chosen_idx:05d}.jpg"
        if not chosen_frame_path.exists():
            print(f"Cycle {cycle_idx}: frame {chosen_idx:05d}.jpg doesn't exist, skipping.")
            summary.append((cycle_idx, "frame_not_found"))
            continue

        # 3) interactive click (blocks until window closed)
        rc = run([
            sys.executable, "pick_points.py",
            "--image", str(chosen_frame_path),
            "--out_json", str(points_json),
        ])
        if rc != 0 or not points_json.exists():
            print(f"Cycle {cycle_idx}: point picking failed or produced no output, skipping.")
            summary.append((cycle_idx, "pick_points_failed"))
            continue

        # 4) SAM2 tracking
        rc = run([
            sys.executable, "sam2_track_episode.py",
            "--frames_dir", str(frames_dir),
            "--points_json", str(points_json),
            "--out_dir", str(masks_out),
            "--checkpoint", args.checkpoint,
            "--sam2_repo_root", args.sam2_repo_root,
            "--model_cfg_name", args.model_cfg_name,
        ])
        if rc != 0:
            print(f"Cycle {cycle_idx}: SAM2 tracking failed.")
            summary.append((cycle_idx, "sam2_failed"))
            continue

        summary.append((cycle_idx, "ok"))

    print(f"\n{'=' * 60}\nSUMMARY\n{'=' * 60}")
    for cycle_idx, status in summary:
        print(f"  cycle {cycle_idx}: {status}")
    n_ok = sum(1 for _, s in summary if s == "ok")
    print(f"\n{n_ok}/{len(summary)} cycles completed successfully.")


if __name__ == "__main__":
    main()