"""
preview_cameras.py

Extracts a single mid-episode frame from every cam_* folder in a scene,
so you can visually tell which camera is wrist-mounted (close-up, moves
with the gripper, fingers visible) vs. static/overhead (fixed wide view
of the whole workspace).

USAGE:
    python preview_cameras.py --scene_dir "stacking_dataset\\video_9_Place_the_block_on_the_scale" --out_dir previews
"""

import argparse
import os
import glob
import cv2


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--scene_dir", required=True, help="Path to a single scene folder.")
    p.add_argument("--out_dir", required=True, help="Where to save preview .jpg files.")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    cam_dirs = sorted(glob.glob(os.path.join(args.scene_dir, "cam_*")))
    if not cam_dirs:
        print(f"[ERROR] No cam_* folders found under {args.scene_dir}")
        return

    for cam_dir in cam_dirs:
        cam_name = os.path.basename(cam_dir)
        video_path = os.path.join(cam_dir, "color.mp4")
        if not os.path.exists(video_path):
            print(f"[SKIP] No color.mp4 in {cam_dir}")
            continue

        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            print(f"[SKIP] Could not read frame count for {video_path}")
            cap.release()
            continue

        mid_frame = total_frames // 2
        cap.set(cv2.CAP_PROP_POS_FRAMES, mid_frame)
        ret, frame = cap.read()
        cap.release()

        if not ret:
            print(f"[SKIP] Could not read mid frame from {video_path}")
            continue

        out_path = os.path.join(args.out_dir, f"{cam_name}.jpg")
        cv2.imwrite(out_path, frame)
        print(f"Saved preview: {out_path}  (frame {mid_frame} of {total_frames})")

    print("\nDone. Open the images in", args.out_dir)
    print("Look for: wrist cam = close-up, gripper fingers visible, view moves with arm.")
    print("          static cam = wide fixed view of the whole table/workspace.")


if __name__ == "__main__":
    main()