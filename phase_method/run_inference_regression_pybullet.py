"""
Run the trained REGRESSION policy closed-loop in the PyBullet Panda
environment. Simpler than run_inference_pybullet.py (the diffusion version):
direct forward pass, no DDPM sampling loop, deterministic prediction.

CLOSED-LOOP CONTROL: at each real timestep, observe -> predict a
window_len-step action window directly -> execute only the FIRST predicted
step -> re-observe -> repeat.

PHASE DETECTION: same contact-based substitute as the diffusion version,
via env.is_touching_any_block().

GRIPPER CONTROL: closes the gripper once contact is detected (entering
"grasping" phase) and re-opens it once contact is lost while in
"post_contact". The earlier diffusion-policy script never closed the
gripper at all -- revisited now since regression predictions are accurate
enough (~5-6cm on training data) for gripper timing to plausibly matter.

THIS IS STILL A REAL-TO-SIM MECHANICS TEST: the model trained on real RH20T
footage, PyBullet's rendering is a different visual domain. Predictions
should be far more SANE than the diffusion model's (see
eval_regression_policy.py: ~5-6cm error on training data vs. the diffusion
model's >40cm), but still expect imperfect transfer given the domain gap.

Usage:
    python run_inference_regression_pybullet.py --checkpoint regression_policy_checkpoint.pt --gui --n_steps 50
"""

import argparse
import time

import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation as R

from regression_policy_model import RegressionCorrectionPolicy
from pybullet_stack_env import PyBulletStackEnv


PHASE_TO_INT = {"pre_contact": 0, "grasping": 1, "post_contact": 2}


def preprocess_obs(obs: dict, image_size: int, device: str):
    rgb_img = Image.fromarray(obs["rgb"]).resize((image_size, image_size))
    rgb = torch.from_numpy(np.asarray(rgb_img, dtype=np.float32) / 255.0).permute(2, 0, 1)

    mask_img = Image.fromarray(obs["mask"].astype(np.uint8) * 255).resize(
        (image_size, image_size), resample=Image.NEAREST
    )
    mask = torch.from_numpy(np.asarray(mask_img, dtype=np.float32) / 255.0).unsqueeze(0)

    return rgb.unsqueeze(0).to(device), mask.unsqueeze(0).to(device)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--n_blocks", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_steps", type=int, default=50)
    ap.add_argument("--gui", action="store_true")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--env_image_size", type=int, default=256)
    ap.add_argument("--block_region_xy_min", type=float, nargs=2, default=None,
                     help="DIAGNOSTIC override: move the block placement region's min xy. "
                          "Use this to test whether the model's predictions are sane RELATIVE "
                          "to where it's actually aiming, isolating coordinate-frame offset from "
                          "genuine prediction quality. Default: confirmed-reachable region (0.25, -0.15).")
    ap.add_argument("--block_region_xy_max", type=float, nargs=2, default=None,
                     help="DIAGNOSTIC override: move the block placement region's max xy. "
                          "Default: confirmed-reachable region (0.35, 0.15).")
    ap.add_argument("--rh20t_reference_quat", type=float, nargs=4, default=None,
                     help="A representative RH20T ground-truth quaternion (qx qy qz qw) from the "
                          "training data's 'reaching/grasping' orientation. If given, a fixed rotation "
                          "offset is computed once (mapping this quaternion onto the environment's own "
                          "default_orientation) and applied to EVERY predicted quaternion before sending "
                          "it to the robot -- corrects for RH20T's and the simulated robot's different "
                          "orientation CONVENTIONS (which axis is 'forward'/'down'), confirmed via direct "
                          "testing to be a real, fixed offset (~180 deg flip on two axes) rather than a "
                          "learning failure -- the model's raw predictions were internally consistent with "
                          "RH20T's own ground truth, just expressed in a different convention than the "
                          "simulated robot uses. Without this flag, predicted orientation is used as-is "
                          "(normalized to unit length only).")
    args = ap.parse_args()

    print(f"Loading checkpoint from {args.checkpoint} ...")
    ckpt = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    train_args = ckpt["args"]
    print(f"  trained with: window_len={train_args['window_len']}, image_size={train_args['image_size']}")

    model = RegressionCorrectionPolicy(
        window_len=train_args["window_len"], action_dim=7, image_size=train_args["image_size"]
    ).to(args.device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    print(f"\nStarting PyBullet env ({'GUI' if args.gui else 'headless'}) with {args.n_blocks} blocks ...")
    env_kwargs = dict(n_blocks=args.n_blocks, gui=args.gui, image_size=args.env_image_size, seed=args.seed)
    if args.block_region_xy_min is not None:
        env_kwargs["block_region_xy_min"] = tuple(args.block_region_xy_min)
    if args.block_region_xy_max is not None:
        env_kwargs["block_region_xy_max"] = tuple(args.block_region_xy_max)
    if args.block_region_xy_min or args.block_region_xy_max:
        print(f"  DIAGNOSTIC: block region overridden to "
              f"xy_min={env_kwargs.get('block_region_xy_min', 'default')} "
              f"xy_max={env_kwargs.get('block_region_xy_max', 'default')}")
    env = PyBulletStackEnv(**env_kwargs)
    obs = env.reset()
    env.set_gripper(1.0)

    orientation_offset = None
    if args.rh20t_reference_quat is not None:
        q_ref = np.array(args.rh20t_reference_quat, dtype=np.float64)
        q_ref = q_ref / np.linalg.norm(q_ref)
        r_ref = R.from_quat(q_ref)
        r_target = R.from_quat(env.default_orientation.astype(np.float64))
        # offset such that: offset * r_ref = r_target  =>  offset = r_target * r_ref.inv()
        orientation_offset = r_target * r_ref.inv()
        print(f"\nComputed orientation offset from reference quat {q_ref.round(3)} "
              f"-> env default {env.default_orientation.round(3)}")
        print(f"  offset as euler (deg): {orientation_offset.as_euler('xyz', degrees=True).round(1)}")

    was_touching = False
    current_phase = "pre_contact"
    gripper_fraction_open = 1.0

    print(f"\nRunning {args.n_steps} closed-loop steps ...")
    for step_i in range(args.n_steps):
        is_touching = env.is_touching_any_block()
        if is_touching and not was_touching:
            current_phase = "grasping"
            gripper_fraction_open = 0.0
        elif not is_touching and was_touching:
            current_phase = "post_contact"
            gripper_fraction_open = 1.0
        was_touching = is_touching
        phase_id = PHASE_TO_INT[current_phase]

        env.set_gripper(gripper_fraction_open, n_sim_steps=5)

        rgb, mask = preprocess_obs(obs, train_args["image_size"], args.device)
        phase_tensor = torch.tensor([phase_id], dtype=torch.long, device=args.device)

        with torch.no_grad():
            action_window = model(rgb, mask, phase_tensor).squeeze(0).cpu().numpy()

        next_action = action_window[0]
        quat = next_action[3:7]
        quat_norm = np.linalg.norm(quat)
        if quat_norm > 1e-6:
            quat = quat / quat_norm
            if orientation_offset is not None:
                quat = (orientation_offset * R.from_quat(quat.astype(np.float64))).as_quat()
            next_action[3:7] = quat
        else:
            next_action[3:7] = env.default_orientation

        obs, info = env.step(next_action, n_sim_steps=40)

        print(f"  step {step_i:3d}  phase={current_phase:<12}  touching={is_touching}  "
              f"gripper_open={gripper_fraction_open:.1f}  "
              f"predicted_pos={next_action[:3].round(3)}  actual_ee_pos={info['ee_pose'][:3].round(3)}  "
              f"predicted_quat={next_action[3:7].round(3)}  actual_quat={info['ee_pose'][3:7].round(3)}  "
              f"default_quat={env.default_orientation.round(3)}")

        if args.gui:
            time.sleep(1.0 / 20.0)

    env.close()
    print("\nDone.")


if __name__ == "__main__":
    main()