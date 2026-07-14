"""
inspect_episode.py

Quick sanity check for a converted ACT HDF5 episode:
- Prints qpos/action shapes and value ranges (catch garbage/NaN early)
- Saves a first, middle, and last frame from each camera as .jpg so you
  can visually confirm the images look correct and match qpos motion.

USAGE:
    python inspect_episode.py --hdf5_path act_data\\pick_place_task\\episode_9.hdf5 --out_dir episode_preview
"""

import argparse
import os

import h5py
import numpy as np
from PIL import Image


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--hdf5_path", required=True)
    p.add_argument("--out_dir", required=True)
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    with h5py.File(args.hdf5_path, "r") as f:
        qpos = f["observations/qpos"][:]
        action = f["action"][:]
        T = qpos.shape[0]

        print(f"Episode: {args.hdf5_path}")
        print(f"  Timesteps: {T}")
        print(f"  qpos shape: {qpos.shape}, action shape: {action.shape}")
        print(f"  qpos NaN check: {np.isnan(qpos).any()}  (should be False)")
        print(f"  qpos ranges (per dim):")
        labels = ["x", "y", "z", "qx", "qy", "qz", "qw", "gripper"]
        for i, label in enumerate(labels):
            col = qpos[:, i]
            print(f"    {label:8s}: min={col.min():.4f}, max={col.max():.4f}, mean={col.mean():.4f}")

        cam_names = list(f["observations/images"].keys())
        print(f"  Cameras: {cam_names}")

        for cam_name in cam_names:
            imgs = f[f"observations/images/{cam_name}"]
            for frac, tag in [(0.0, "first"), (0.5, "mid"), (0.99, "last")]:
                idx = int(frac * (T - 1))
                img = imgs[idx]
                out_path = os.path.join(args.out_dir, f"{cam_name}_{tag}_t{idx}.jpg")
                Image.fromarray(img).save(out_path)
                print(f"  Saved {out_path}")

    print("\nCheck the saved images: does cam_wrist show a close gripper view,")
    print("and cam_high show the full workspace, changing sensibly from first")
    print("to last frame (e.g. gripper moving toward/holding the block)?")
    print("Also check that gripper width in qpos goes from open->closed (or")
    print("similar) roughly when the images show the gripper grasping.")


if __name__ == "__main__":
    main()