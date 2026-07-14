"""
renumber_episodes.py

ACT's data loader expects episode_0.hdf5 ... episode_{N-1}.hdf5 with NO
gaps. Since batch_convert.py numbered episodes by their position in the
full included list (not success order), failed conversions leave gaps.

This script renumbers existing episode_*.hdf5 files in a folder to be
contiguous, starting from 0, preserving their relative order.

USAGE:
    python renumber_episodes.py --data_dir act_data\\pick_place_task
"""

import argparse
import glob
import os
import re


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    return p.parse_args()


def main():
    args = parse_args()
    files = glob.glob(os.path.join(args.data_dir, "episode_*.hdf5"))

    def extract_idx(path):
        m = re.search(r"episode_(\d+)\.hdf5", os.path.basename(path))
        return int(m.group(1))

    files = sorted(files, key=extract_idx)
    print(f"Found {len(files)} episode files.")

    # Two-pass rename to avoid collisions (rename to temp names first).
    temp_names = []
    for i, f in enumerate(files):
        tmp_path = os.path.join(args.data_dir, f"__tmp_{i}.hdf5")
        os.rename(f, tmp_path)
        temp_names.append(tmp_path)

    for i, tmp_path in enumerate(temp_names):
        final_path = os.path.join(args.data_dir, f"episode_{i}.hdf5")
        os.rename(tmp_path, final_path)
        print(f"  -> episode_{i}.hdf5")

    print(f"\nDone. {len(files)} episodes renumbered contiguously: episode_0.hdf5 .. episode_{len(files)-1}.hdf5")
    print(f"Use num_episodes={len(files)} in your ACT constants.py task config.")


if __name__ == "__main__":
    main()