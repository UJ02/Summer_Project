"""
Extract JPEG frames from a scene's color.mp4, in the exact format SAM2's
video predictor requires.

SAM2's video predictor (predictor.init_state(video_path=...)) expects a
DIRECTORY of JPEG frames named as zero-padded integers (e.g. 00000.jpg,
00001.jpg, ...) -- NOT an .mp4 file directly. This script does that
extraction as a separate, GPU-free step, so it can be run/verified
independently of the SAM2 install.

This also handles two practical constraints:
  - Resizing: full-resolution frames across a multi-hundred-frame episode can
    be a lot of VRAM once SAM2 loads them all at once for video inference.
    A --max_dim flag downscales the longer image side while preserving
    aspect ratio, similar to what most SAM2 tutorials recommend for longer
    videos.
  - Frame range: --start_frame/--end_frame let you extract just the frames
    covering one detected grasp CYCLE (from phase_segmentation.py's output)
    instead of the entire episode, which is usually what you actually want
    for masking a specific pick-place event rather than the whole video.

Usage:
    python extract_frames.py --dataset_root stacking_dataset --task_filter vertical_line \
        --scene_index 0 --camera_serial 038522062288 --out_dir sam2_frames/video_0_cycle0 \
        --start_frame 0 --end_frame 300

    # to extract the WHOLE episode instead of a sub-range, just omit start/end:
    python extract_frames.py --dataset_root stacking_dataset --task_filter vertical_line \
        --scene_index 0 --out_dir sam2_frames/video_0_full
"""

import argparse
from pathlib import Path

import cv2

from rh20t_loader import discover_scenes


def extract_frames(
    video_path: Path,
    out_dir: Path,
    start_frame: int = 0,
    end_frame: int | None = None,
    max_dim: int | None = 1024,
    jpeg_quality: int = 90,
) -> int:
    """
    Extracts frames [start_frame, end_frame) from video_path into out_dir as
    00000.jpg, 00001.jpg, ... (re-indexed from 0 regardless of start_frame,
    since SAM2 expects a contiguous 0-indexed sequence).

    Returns the number of frames actually written.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if end_frame is None:
        end_frame = total_frames
    end_frame = min(end_frame, total_frames)

    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    written = 0
    frame_idx = start_frame
    while frame_idx < end_frame:
        ok, frame = cap.read()
        if not ok:
            break  # video ended early / corrupt tail -- stop rather than error

        if max_dim is not None:
            h, w = frame.shape[:2]
            longer = max(h, w)
            if longer > max_dim:
                scale = max_dim / longer
                frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

        out_path = out_dir / f"{written:05d}.jpg"
        cv2.imwrite(str(out_path), frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        written += 1
        frame_idx += 1

    cap.release()
    return written


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset_root", type=str, required=True)
    ap.add_argument("--task_filter", type=str, nargs="*", default=None)
    ap.add_argument("--scene_index", type=int, required=True,
                     help="Which matching scene (0-indexed) to extract frames from.")
    ap.add_argument("--camera_serial", type=str, default=None,
                     help="Which cam_<serial> folder's color.mp4 to use. Default: first camera found.")
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--start_frame", type=int, default=0)
    ap.add_argument("--end_frame", type=int, default=None,
                     help="Exclusive end frame index. Default: extract to the end of the video.")
    ap.add_argument("--max_dim", type=int, default=1024,
                     help="Downscale so the longer image side is at most this many pixels. "
                          "Use 0 to disable resizing entirely.")
    ap.add_argument("--jpeg_quality", type=int, default=90)
    args = ap.parse_args()

    scenes = discover_scenes(Path(args.dataset_root), task_name_filter=args.task_filter)
    if not scenes:
        print("No scenes matched. Check --dataset_root / --task_filter.")
        return
    if args.scene_index >= len(scenes):
        print(f"--scene_index {args.scene_index} out of range, only {len(scenes)} scene(s) matched.")
        return

    scene = scenes[args.scene_index]
    serial = args.camera_serial or (scene.cam_serials[0] if scene.cam_serials else None)
    if serial is None:
        print(f"Scene {scene.name} has no cam_* folders.")
        return

    video_path = scene.path / f"cam_{serial}" / "color.mp4"
    if not video_path.exists():
        print(f"No color.mp4 found at {video_path}")
        return

    max_dim = args.max_dim if args.max_dim and args.max_dim > 0 else None

    print(f"Extracting frames from {video_path}")
    print(f"  range: [{args.start_frame}, {args.end_frame if args.end_frame else 'end'})")
    print(f"  max_dim: {max_dim}")

    out_dir = Path(args.out_dir)
    n_written = extract_frames(
        video_path, out_dir,
        start_frame=args.start_frame, end_frame=args.end_frame,
        max_dim=max_dim, jpeg_quality=args.jpeg_quality,
    )
    print(f"Wrote {n_written} frames to {out_dir}")
    if n_written == 0:
        print("WARNING: 0 frames written -- check start_frame/end_frame are within the video's actual length.")


if __name__ == "__main__":
    main()