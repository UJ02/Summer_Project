"""
Quick visual check of pybullet_stack_env.py -- opens a GUI window so you can
see the table, robot arm, and blocks directly, with no model/training
involved. Useful as a first sanity check before running any actual policy
inference against it.

Usage:
    python view_pybullet_env.py
    python view_pybullet_env.py --n_blocks 7
"""

import argparse
import time

from pybullet_stack_env import PyBulletStackEnv


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n_blocks", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=30.0,
                     help="How long to keep the window open before auto-closing.")
    args = ap.parse_args()

    print(f"Opening PyBullet GUI with {args.n_blocks} blocks ...")
    print("A window should appear. Close it manually, or it will auto-close "
          f"after {args.seconds} seconds.")

    env = PyBulletStackEnv(n_blocks=args.n_blocks, gui=True, seed=args.seed)
    env.reset()

    start = time.time()
    try:
        while time.time() - start < args.seconds:
            env.p.stepSimulation()
            time.sleep(1.0 / 240.0)  # roughly matches pybullet's default physics rate
    except KeyboardInterrupt:
        pass
    finally:
        env.close()
        print("Closed.")


if __name__ == "__main__":
    main()