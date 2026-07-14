"""
find_max_episode_len.py

Scans all episode_*.hdf5 files in a folder and reports the max number
of timesteps, so you can set constants.py's 'episode_len' to a value
that's safely >= the longest episode (required for the fixed-length
padding patch in utils.py to work correctly).

USAGE:
    python find_max_episode_len.py --data_dir act_data\\pick_place_task
"""

import argparse
import glob
import os

import h5py


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    return p.parse_args()


def main():
    args = parse_args()
    files = sorted(glob.glob(os.path.join(args.data_dir, "episode_*.hdf5")))
    if not files:
        print(f"[ERROR] No episode_*.hdf5 files found in {args.data_dir}")
        return

    lengths = []
    for f in files:
        with h5py.File(f, "r") as root:
            T = root["/action"].shape[0]
            lengths.append((os.path.basename(f), T))

    lengths_only = [t for _, t in lengths]
    print(f"Scanned {len(files)} episodes.")
    print(f"Min length: {min(lengths_only)}")
    print(f"Max length: {max(lengths_only)}")
    print(f"Mean length: {sum(lengths_only) / len(lengths_only):.1f}")
    print(f"\nSet 'episode_len' in constants.py to at least {max(lengths_only)}")
    print(f"(recommend adding a small margin, e.g. {max(lengths_only) + 20}, in case of future re-conversions with slightly longer episodes)")


if __name__ == "__main__":
    main()