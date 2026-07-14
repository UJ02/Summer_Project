"""
batch_convert.py

Filters your stacking_dataset\\video_* folders down to pick-and-place-only
episodes (excluding stacking, pushing, touching, holding-only tasks), then
converts each qualifying scene to ACT HDF5 format by calling
rh20t_to_act_hdf5.py.

Two-phase safety design (same pattern as the single-episode workflow):
  1. Run with --list_only first: prints which folders would be INCLUDED
     vs EXCLUDED, with the reasoning, and does NOT convert anything.
     Review this list before proceeding.
  2. Once you're happy with the filter, re-run with --convert to
     actually perform the conversion.

USAGE:
    # Step 1: review the classification
    python batch_convert.py --dataset_dir stacking_dataset --list_only

    # Step 2: actually convert (after reviewing the list above)
    python batch_convert.py --dataset_dir stacking_dataset --convert ^
        --out_dir act_data\\pick_place_task ^
        --primary_cam 045322071843 --extra_cams 036422060909 ^
        --cam_names cam_wrist cam_high
"""

import argparse
import glob
import os
import subprocess
import sys

# Keywords that indicate a task IS pick-and-place-like (must match at least one).
INCLUDE_KEYWORDS = ["pick_up", "grab", "place"]

# Keywords that indicate a task is NOT simple pick-and-place, even if it
# also matches an include keyword above (exclude takes priority).
EXCLUDE_KEYWORDS = ["stack", "push", "touch", "hold"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset_dir", required=True, help="Path to the folder containing video_* scene folders.")
    p.add_argument("--list_only", action="store_true", help="Only print the include/exclude classification, don't convert.")
    p.add_argument("--convert", action="store_true", help="Actually run the conversion for included folders.")
    p.add_argument("--out_dir", default=None, help="Output directory for episode_N.hdf5 files (required with --convert).")
    p.add_argument("--primary_cam", default=None, help="Wrist/primary camera serial (required with --convert).")
    p.add_argument("--extra_cams", nargs="*", default=[], help="Additional camera serials.")
    p.add_argument("--cam_names", nargs="*", default=None, help="Friendly cam names, matching [primary_cam]+extra_cams order.")
    p.add_argument("--downsample_hz", type=float, default=10.0)
    p.add_argument("--gripper_max_width", type=float, default=110.0)
    p.add_argument("--converter_script", default="rh20t_to_act_hdf5.py", help="Path to the single-episode converter script.")
    return p.parse_args()


def classify(folder_name):
    name_lower = folder_name.lower()
    if any(kw in name_lower for kw in EXCLUDE_KEYWORDS):
        return False, f"excluded (matched exclude keyword in: {[kw for kw in EXCLUDE_KEYWORDS if kw in name_lower]})"
    if any(kw in name_lower for kw in INCLUDE_KEYWORDS):
        return True, f"included (matched: {[kw for kw in INCLUDE_KEYWORDS if kw in name_lower]})"
    return False, "excluded (no include keyword matched - review manually if this seems wrong)"


def main():
    args = parse_args()

    scene_dirs = sorted(glob.glob(os.path.join(args.dataset_dir, "video_*")))
    if not scene_dirs:
        print(f"[ERROR] No video_* folders found under {args.dataset_dir}")
        sys.exit(1)

    included = []
    excluded = []
    for scene_dir in scene_dirs:
        folder_name = os.path.basename(scene_dir)
        is_included, reason = classify(folder_name)
        if is_included:
            included.append(scene_dir)
        else:
            excluded.append((scene_dir, reason))

    print(f"Found {len(scene_dirs)} total scene folders.")
    print(f"\n=== INCLUDED ({len(included)}) ===")
    for s in included:
        print(f"  {os.path.basename(s)}")
    print(f"\n=== EXCLUDED ({len(excluded)}) ===")
    for s, reason in excluded:
        print(f"  {os.path.basename(s)}  -- {reason}")

    if args.list_only:
        print("\n--list_only set: no conversion performed.")
        print("If any INCLUDED/EXCLUDED classification looks wrong, edit")
        print("INCLUDE_KEYWORDS / EXCLUDE_KEYWORDS at the top of this script")
        print("and re-run with --list_only to check again before converting.")
        return

    if not args.convert:
        print("\nNeither --list_only nor --convert was set. Exiting without action.")
        print("Use --list_only to preview, or --convert to actually convert.")
        return

    missing = [name for name, val in [
        ("--out_dir", args.out_dir), ("--primary_cam", args.primary_cam), ("--cam_names", args.cam_names),
    ] if val is None]
    if missing:
        print(f"[ERROR] Missing required arguments for --convert: {', '.join(missing)}")
        sys.exit(1)

    os.makedirs(args.out_dir, exist_ok=True)

    print(f"\nConverting {len(included)} episodes...")
    failures = []
    for episode_idx, scene_dir in enumerate(included):
        folder_name = os.path.basename(scene_dir)
        print(f"\n[{episode_idx + 1}/{len(included)}] Converting: {folder_name}")

        # Verify this scene actually has the expected camera folders before
        # attempting conversion (rig/camera set could differ across scenes).
        primary_cam_dir = os.path.join(scene_dir, f"cam_{args.primary_cam}")
        if not os.path.isdir(primary_cam_dir):
            print(f"  [SKIP] Missing primary cam folder: {primary_cam_dir}")
            failures.append((folder_name, "missing primary cam folder"))
            continue
        missing_extra = [c for c in args.extra_cams if not os.path.isdir(os.path.join(scene_dir, f"cam_{c}"))]
        if missing_extra:
            print(f"  [SKIP] Missing extra cam folder(s): {missing_extra}")
            failures.append((folder_name, f"missing extra cam folder(s): {missing_extra}"))
            continue

        cmd = [
            sys.executable, args.converter_script,
            "--scene_dir", scene_dir,
            "--out_dir", args.out_dir,
            "--episode_idx", str(episode_idx),
            "--primary_cam", args.primary_cam,
            "--extra_cams", *args.extra_cams,
            "--cam_names", *args.cam_names,
            "--downsample_hz", str(args.downsample_hz),
            "--gripper_max_width", str(args.gripper_max_width),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"  [FAILED]")
            print(result.stdout[-1000:])
            print(result.stderr[-1000:])
            failures.append((folder_name, "conversion script failed - see log above"))
        else:
            print(f"  [OK] -> episode_{episode_idx}.hdf5")

    print(f"\n=== Batch conversion complete ===")
    print(f"Succeeded: {len(included) - len(failures)} / {len(included)}")
    if failures:
        print("Failures:")
        for name, reason in failures:
            print(f"  {name}: {reason}")


if __name__ == "__main__":
    main()