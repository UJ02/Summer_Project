"""
evaluate_on_real_frames.py

Honest test of "did the model learn anything from the videos": feeds
REAL recorded frames (images + qpos) from one of your converted
episodes into the policy at several points across the episode, and
compares the predicted action against the REAL recorded action at
that same timestep.

This avoids every confound from the PyBullet test (wrong robot, wrong
cameras, wrong coordinate frame, guessed camera axes) - here the model
sees exactly the kind of input it trained on. If predictions track the
ground truth reasonably (even loosely, this early in training) and
vary meaningfully across timesteps (not flat/stuck), that's real
evidence the model learned something. If it's still flat here, that's
a stronger signal something's actually wrong with training - not an
artifact of a mismatched test environment.

USAGE:
    python evaluate_on_real_frames.py --act_dir act --ckpt_dir act_checkpoints --ckpt_name policy_epoch_100_seed_0.ckpt --episode_path act_data/pick_place_task/episode_0.hdf5
"""

import argparse
import os
import pickle
import sys

import h5py
import numpy as np


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--act_dir", default="act")
    ap.add_argument("--ckpt_dir", required=True)
    ap.add_argument("--ckpt_name", required=True)
    ap.add_argument("--task_name", default="sim_pick_place_task")
    ap.add_argument("--episode_path", required=True, help="Path to one episode_*.hdf5 to test on.")
    ap.add_argument("--num_timesteps", type=int, default=8, help="How many evenly-spaced timesteps to sample.")
    return ap.parse_args()


def main():
    args = parse_args()

    sys.path.insert(0, os.path.abspath(args.act_dir))

    # Same sys.argv workaround as pybullet_act_eval.py - ACTPolicy's model
    # builder parses sys.argv directly via its own argparse.
    sys.argv = [
        sys.argv[0],
        "--ckpt_dir", args.ckpt_dir,
        "--policy_class", "ACT",
        "--task_name", args.task_name,
        "--seed", "0",
        "--num_epochs", "1",
    ]

    from policy import ACTPolicy
    from constants import SIM_TASK_CONFIGS
    import torch

    task_config = SIM_TASK_CONFIGS[args.task_name]
    camera_names = task_config["camera_names"]
    print(f"Camera order: {camera_names}")

    stats_path = os.path.join(args.ckpt_dir, "dataset_stats.pkl")
    with open(stats_path, "rb") as f:
        stats = pickle.load(f)
    pre_process = lambda s_qpos: (s_qpos - stats["qpos_mean"]) / stats["qpos_std"]
    post_process = lambda a: a * stats["action_std"] + stats["action_mean"]

    policy_config = {
        "lr": 1e-5, "num_queries": 100, "kl_weight": 10, "hidden_dim": 512,
        "dim_feedforward": 3200, "lr_backbone": 1e-5, "backbone": "resnet18",
        "enc_layers": 4, "dec_layers": 7, "nheads": 8, "camera_names": camera_names,
    }
    policy = ACTPolicy(policy_config)
    ckpt_path = os.path.join(args.ckpt_dir, args.ckpt_name)
    print(f"Loading checkpoint: {ckpt_path}")
    status = policy.load_state_dict(torch.load(ckpt_path, map_location="cuda" if torch.cuda.is_available() else "cpu"))
    print(status)
    policy.cuda()
    policy.eval()

    with h5py.File(args.episode_path, "r") as root:
        T = root["/action"].shape[0]
        timesteps = np.linspace(0, T - 2, args.num_timesteps).astype(int)  # -2 so we always have a "next" ground truth

        print(f"\nEpisode: {args.episode_path} ({T} timesteps)")
        print(f"Sampling {args.num_timesteps} timesteps: {list(timesteps)}\n")
        print(f"{'t':>5} | {'GT dx':>8} {'GT dy':>8} {'GT dz':>8} {'GT grip':>8} | {'Pred dx':>8} {'Pred dy':>8} {'Pred dz':>8} {'Pred grip':>10} | {'L1 err':>8}")
        print("-" * 100)

        labels = []
        gt_actions = []
        pred_actions = []

        for t in timesteps:
            qpos = root["/observations/qpos"][t]  # ground truth current state
            gt_action = root["/action"][t]  # ground truth next-state target (what really happened)

            cam_images = []
            for cam_name in camera_names:
                img = root[f"/observations/images/{cam_name}"][t]
                cam_images.append(img)
            imgs = np.stack(cam_images, axis=0).astype(np.float32) / 255.0
            imgs_tensor = torch.from_numpy(imgs).permute(0, 3, 1, 2).unsqueeze(0).cuda()

            qpos_norm = pre_process(qpos.astype(np.float32))
            qpos_tensor = torch.from_numpy(qpos_norm).float().cuda().unsqueeze(0)

            with torch.inference_mode():
                all_actions = policy(qpos_tensor, imgs_tensor)
                raw_action = all_actions[:, 0].squeeze(0).cpu().numpy()
            pred_action = post_process(raw_action)

            l1_err = np.mean(np.abs(pred_action - gt_action))

            gt_actions.append(gt_action)
            pred_actions.append(pred_action)
            labels.append(t)

            print(f"{t:5d} | {gt_action[0]:8.3f} {gt_action[1]:8.3f} {gt_action[2]:8.3f} {gt_action[7]:8.3f} | "
                  f"{pred_action[0]:8.3f} {pred_action[1]:8.3f} {pred_action[2]:8.3f} {pred_action[7]:10.3f} | {l1_err:8.3f}")

        gt_actions = np.array(gt_actions)
        pred_actions = np.array(pred_actions)

        print("\n=== Variation check (does the model react to different inputs, or output near-constant values?) ===")
        for i, name in enumerate(["x", "y", "z", "qx", "qy", "qz", "qw", "gripper"]):
            gt_std = gt_actions[:, i].std()
            pred_std = pred_actions[:, i].std()
            print(f"  {name:8s}: ground truth std={gt_std:.4f}, predicted std={pred_std:.4f}  "
                  f"{'(predicted varies meaningfully)' if pred_std > 0.1 * gt_std else '(predicted is nearly FLAT - concerning)'}")

        overall_l1 = np.mean(np.abs(pred_actions - gt_actions))
        print(f"\nOverall mean L1 error across sampled timesteps: {overall_l1:.4f}")
        print("(Compare this to the 'l1' value printed during training around this checkpoint's epoch.)")


if __name__ == "__main__":
    main()