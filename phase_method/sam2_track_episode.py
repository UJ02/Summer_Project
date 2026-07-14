"""
Run SAM2 video tracking using point prompts from pick_points.py, propagate
masks through an extracted frame sequence, and save results both as compact
.npy boolean masks (for downstream training) and PNG overlay images (for
visual sanity-checking).

This script must run on the GPU machine with SAM2 installed -- it cannot be
verified in a sandbox without SAM2/a GPU, so the masking quality should be
checked visually via the saved overlay PNGs before trusting the .npy output
for anything downstream.

Usage:
    python sam2_track_episode.py \
        --frames_dir sam2_frames/video_0_full \
        --points_json points_video_0.json \
        --out_dir sam2_masks/video_0_full \
        --checkpoint sam2_repo/checkpoints/sam2.1_hiera_base_plus.pt \
        --sam2_repo_root sam2_repo \
        --model_cfg_name sam2.1_hiera_b+

Output structure:
    sam2_masks/video_0_full/
      masks/
        00000.npy   <- dict {obj_id: (H,W) bool array}, saved via np.save(..., allow_pickle=True)
        00001.npy
        ...
      overlays/
        00000.png   <- original frame with all object masks color-tinted + outlined
        00001.png
        ...

NOTE on --sam2_repo_root / --model_cfg_name: this script loads Hydra configs
from an ABSOLUTE FILESYSTEM PATH (sam2_repo_root/sam2/configs/sam2.1/) rather
than via Hydra's package-resource (pkg://) resolution, which was found to be
unreliable on at least one real Windows/Python/Hydra combination -- failing
with "Primary config module 'sam2' not found" even though the actual .yaml
files were confirmed present on disk at the expected path. If your install
doesn't hit that issue, this filesystem-path approach still works fine; it's
strictly more robust, not a special case.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


# Distinct, visually separable colors for up to ~10 tracked objects.
OVERLAY_COLORS = [
    (255, 99, 71),    # tomato
    (60, 179, 113),   # medium sea green
    (65, 105, 225),   # royal blue
    (255, 215, 0),    # gold
    (186, 85, 211),   # medium orchid
    (0, 206, 209),    # dark turquoise
    (255, 140, 0),    # dark orange
    (220, 20, 60),    # crimson
    (50, 205, 50),    # lime green
    (138, 43, 226),   # blue violet
]


def load_points_json(path: Path):
    with open(path) as f:
        data = json.load(f)
    return data


def make_overlay(frame_rgb: np.ndarray, masks_by_obj: dict, alpha: float = 0.45) -> Image.Image:
    """Blends each object's mask as a colored tint + draws a contour-ish edge
    via simple boundary detection (no extra deps needed beyond numpy)."""
    out = frame_rgb.astype(np.float32).copy()
    for i, (obj_id, mask) in enumerate(sorted(masks_by_obj.items())):
        color = np.array(OVERLAY_COLORS[(obj_id - 1) % len(OVERLAY_COLORS)], dtype=np.float32)
        mask_bool = mask.astype(bool)
        out[mask_bool] = out[mask_bool] * (1 - alpha) + color * alpha

        # cheap boundary outline: pixels where the mask differs from a 1px shift
        edge = mask_bool & ~np.roll(mask_bool, 1, axis=0) | \
               mask_bool & ~np.roll(mask_bool, 1, axis=1)
        out[edge] = color  # solid color on the boundary for a crisp outline

    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames_dir", type=str, required=True,
                     help="Directory of 00000.jpg, 00001.jpg, ... from extract_frames.py")
    ap.add_argument("--points_json", type=str, required=True,
                     help="Output of pick_points.py")
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--checkpoint", type=str, default="checkpoints/sam2.1_hiera_base_plus.pt")
    ap.add_argument("--sam2_repo_root", type=str, required=True,
                     help="Path to the cloned sam2 repo root (the folder containing the inner sam2/ package, "
                          "e.g. 'sam2_repo'). Used to build an absolute filesystem config path, bypassing a "
                          "known Hydra package-resource resolution issue on some Windows/Python combinations.")
    ap.add_argument("--model_cfg_name", type=str, default="sam2.1_hiera_b+",
                     help="Config name WITHOUT the .yaml extension and WITHOUT a configs/... prefix, "
                          "e.g. 'sam2.1_hiera_b+' for the base_plus checkpoint, 'sam2.1_hiera_l' for large.")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--offload_video_to_cpu", action="store_true", default=True,
                     help="Keep only the current frame's image on GPU, rest in CPU RAM. "
                          "Reduces VRAM usage at some speed cost. Default: enabled, since this "
                          "pipeline has been run against episodes too large to fit fully on an "
                          "8GB card otherwise. Use --no_offload_video_to_cpu to disable.")
    ap.add_argument("--no_offload_video_to_cpu", dest="offload_video_to_cpu", action="store_false")
    ap.add_argument("--offload_state_to_cpu", action="store_true", default=False,
                     help="Store the full inference state (memory bank etc) on CPU instead of GPU. "
                          "Further reduces VRAM at additional speed cost -- try this if "
                          "--offload_video_to_cpu alone still hits an OOM.")
    ap.add_argument("--overlay_alpha", type=float, default=0.45)
    ap.add_argument("--max_frames_preview", type=int, default=None,
                     help="If set, only save overlay PNGs for the first N frames (masks/ still saves all frames). "
                          "Useful for a quick visual check without writing hundreds of preview images.")
    args = ap.parse_args()

    # Imports deferred to here so this script's --help and argument errors work
    # even without SAM2/torch installed, and the error message is clear if
    # they're missing rather than an opaque import traceback at the top.
    try:
        import torch
        from hydra import initialize_config_dir
        from hydra.core.global_hydra import GlobalHydra
        from sam2.build_sam import build_sam2_video_predictor
    except ImportError as e:
        print(f"Could not import torch/sam2/hydra ({e}). Make sure SAM2 is installed "
              f"(see sam2/INSTALL.md) and this is running on the GPU machine.")
        return

    # HISTORY OF THIS WORKAROUND (kept for context, since this bug took 3 rounds
    # to fully nail down):
    #   1) build_sam2_video_predictor's internal compose() call failed with
    #      "GlobalHydra is not initialized" -- caused by sam2/__init__.py's
    #      guard (`if not GlobalHydra.instance().is_initialized(): ...`) only
    #      running its config registration once per process, which can be
    #      skipped if Hydra's global state was touched by anything else first.
    #   2) Fixed that by explicitly calling initialize_config_module("sam2", ...)
    #      ourselves -- but this surfaced a SEPARATE issue:
    #      "Primary config module 'sam2' not found", because Hydra's pkg://
    #      resolution for nested config subfolders (configs/sam2.1/...) needs
    #      __init__.py in every subfolder to be reliably importable as package
    #      resources, and this repo's configs/ and configs/sam2.1/ do NOT have
    #      __init__.py files -- a known source of flakiness across Hydra/OS/
    #      Python combinations (see hydra docs on pkg:// search paths).
    #   3) THE ACTUAL FIX: bypass package-resource resolution entirely by
    #      pointing Hydra at an ABSOLUTE FILESYSTEM PATH instead, using
    #      initialize_config_dir() (NOT initialize(), which explicitly
    #      REJECTS absolute paths -- confirmed directly: initialize() raised
    #      "config_path in initialize() must be relative", while
    #      initialize_config_dir() requires the opposite -- an absolute path
    #      -- and is the correct function for this use case).
    if GlobalHydra().is_initialized():
        GlobalHydra.instance().clear()

    sam2_repo_root = Path(args.sam2_repo_root).resolve()
    config_dir = sam2_repo_root / "sam2" / "configs" / "sam2.1"
    if not config_dir.exists():
        print(f"Config directory not found: {config_dir}\n"
              f"Check --sam2_repo_root points at the cloned sam2 repo's root folder.")
        return

    # Hydra's initialize_config_dir() REQUIRES an absolute path (the opposite
    # constraint of initialize(), which requires a path relative to the
    # caller and rejects absolute paths outright -- confirmed directly
    # against this exact scenario before settling on this function).
    initialize_config_dir(config_dir=config_dir.as_posix(), version_base="1.2")

    frames_dir = Path(args.frames_dir)
    points_data = load_points_json(Path(args.points_json))

    if not frames_dir.exists():
        print(f"Frames directory not found: {frames_dir}")
        return

    frame_files = sorted(frames_dir.glob("*.jpg"))
    if not frame_files:
        print(f"No .jpg frames found in {frames_dir}")
        return
    print(f"Found {len(frame_files)} frames in {frames_dir}")

    out_dir = Path(args.out_dir)
    masks_dir = out_dir / "masks"
    overlays_dir = out_dir / "overlays"
    masks_dir.mkdir(parents=True, exist_ok=True)
    overlays_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading SAM2 ({args.checkpoint}) ...")
    predictor = build_sam2_video_predictor(args.model_cfg_name, args.checkpoint, device=args.device)

    with torch.inference_mode(), torch.autocast(args.device, dtype=torch.bfloat16):
        state = predictor.init_state(
            video_path=str(frames_dir),
            offload_video_to_cpu=args.offload_video_to_cpu,
            offload_state_to_cpu=args.offload_state_to_cpu,
        )
        print(f"  offload_video_to_cpu={args.offload_video_to_cpu}  "
              f"offload_state_to_cpu={args.offload_state_to_cpu}")

        # Seed at whatever frame the points were picked on (recorded by pick_points.py
        # as "frame_idx" in the JSON -- defaults to 0 for older point files that
        # don't have this field, so this stays backward compatible).
        ann_frame_idx = points_data.get("frame_idx", 0)
        if ann_frame_idx != 0:
            print(f"Seeding at frame {ann_frame_idx} (not frame 0) -- will propagate "
                  f"BOTH forward and backward to cover the full sequence.")

        for obj in points_data["objects"]:
            obj_id = obj["obj_id"]
            pts = np.array(obj["points"], dtype=np.float32)
            labels = np.array(obj["labels"], dtype=np.int32)
            predictor.add_new_points_or_box(
                inference_state=state,
                frame_idx=ann_frame_idx,
                obj_id=obj_id,
                points=pts,
                labels=labels,
            )
            print(f"  seeded obj {obj_id} with {len(pts)} point(s) on frame {ann_frame_idx}")

        def save_frame_result(frame_idx, obj_ids, mask_logits):
            masks_by_obj = {
                obj_id: (mask_logits[i] > 0.0).cpu().numpy().squeeze()
                for i, obj_id in enumerate(obj_ids)
            }
            np.save(masks_dir / f"{frame_idx:05d}.npy", masks_by_obj, allow_pickle=True)
            if args.max_frames_preview is None or frame_idx < args.max_frames_preview:
                frame_path = frame_files[frame_idx] if frame_idx < len(frame_files) else None
                if frame_path is not None:
                    frame_rgb = np.array(Image.open(frame_path).convert("RGB"))
                    overlay = make_overlay(frame_rgb, masks_by_obj, alpha=args.overlay_alpha)
                    overlay.save(overlays_dir / f"{frame_idx:05d}.png")

        n_saved = 0

        # Forward pass: from the seed frame to the end of the sequence.
        # (When ann_frame_idx == 0 this is the ONLY pass needed -- there's
        # nothing before frame 0 to propagate backward into.)
        print(f"Propagating FORWARD from frame {ann_frame_idx} ...")
        for frame_idx, obj_ids, mask_logits in predictor.propagate_in_video(
            state, start_frame_idx=ann_frame_idx, reverse=False
        ):
            save_frame_result(frame_idx, obj_ids, mask_logits)
            n_saved += 1
            if n_saved % 100 == 0:
                print(f"  ... processed {n_saved} frames")

        # Backward pass: from the seed frame back to frame 0, only when the
        # seed frame isn't already the start of the sequence.
        if ann_frame_idx > 0:
            print(f"Propagating BACKWARD from frame {ann_frame_idx} to 0 ...")
            for frame_idx, obj_ids, mask_logits in predictor.propagate_in_video(
                state, start_frame_idx=ann_frame_idx, reverse=True
            ):
                if frame_idx == ann_frame_idx:
                    continue  # already saved by the forward pass above, don't double-write
                save_frame_result(frame_idx, obj_ids, mask_logits)
                n_saved += 1
                if n_saved % 100 == 0:
                    print(f"  ... processed {n_saved} frames")

            n_saved += 1
            if n_saved % 100 == 0:
                print(f"  ... processed {n_saved} frames")

    print(f"\nDone. Saved masks for {n_saved} frames to {masks_dir}")
    print(f"Saved overlay previews to {overlays_dir} "
          f"({'all frames' if args.max_frames_preview is None else f'first {args.max_frames_preview} frames'})")
    print("\nCheck a few overlay PNGs now before trusting the .npy masks for anything downstream.")


if __name__ == "__main__":
    main()