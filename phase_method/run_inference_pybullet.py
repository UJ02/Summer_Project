"""
Run the trained phase-conditioned diffusion-correction policy closed-loop
in the PyBullet stacking environment.

CLOSED-LOOP CONTROL: at each real timestep, the model predicts a full
window_len-step action sequence via the standard DDPM reverse-diffusion
loop (start from pure noise, iteratively denoise), but only the FIRST
predicted step is actually executed in the environment. The environment is
then re-observed and the model re-predicts from scratch. This is slower
than open-loop (executing the whole predicted window blindly) but lets
prediction errors get corrected every step rather than compounding across
16 steps -- standard practice for diffusion policies in the literature.

PHASE DETECTION: PyBullet has no real force sensor, but
env.is_touching_any_block() gives simulation's exact ground truth for
contact, which drives the SAME 3-phase logic (pre_contact -> grasping ->
post_contact) used on real RH20T data in phase_segmentation.py -- same
concept, different sensing mechanism.

THIS IS A MECHANICS TEST, NOT A GENERALIZATION TEST. See
pybullet_stack_env.py and train_diffusion_policy.py docstrings for the full
reasoning: the trained model saw a handful of windows from 1-3 real RH20T
episodes, and PyBullet's synthetic rendering is a different visual domain
than real camera footage. Expect the policy's predictions to often look
arbitrary or wrong -- the point of running this is to confirm tensors flow
correctly end-to-end, not to see successful stacking.

Usage:
    python run_inference_pybullet.py --checkpoint diffusion_policy_checkpoint.pt --n_blocks 5 --gui
    python run_inference_pybullet.py --checkpoint diffusion_policy_checkpoint.pt --n_steps 50 --gui
"""

import argparse
import time

import numpy as np
import torch
from diffusers import DDPMScheduler
from PIL import Image

from diffusion_policy_model import DiffusionCorrectionPolicy
from pybullet_stack_env import PyBulletStackEnv


PHASE_TO_INT = {"pre_contact": 0, "grasping": 1, "post_contact": 2}


def preprocess_obs(obs: dict, image_size: int, device: str):
    """Matches diffusion_dataset.py's preprocessing EXACTLY -- training and
    inference must use the same transform or the model sees out-of-
    distribution inputs even before considering the sim/real domain gap."""
    rgb_img = Image.fromarray(obs["rgb"]).resize((image_size, image_size))
    rgb = torch.from_numpy(np.asarray(rgb_img, dtype=np.float32) / 255.0).permute(2, 0, 1)

    mask_img = Image.fromarray(obs["mask"].astype(np.uint8) * 255).resize(
        (image_size, image_size), resample=Image.NEAREST
    )
    mask = torch.from_numpy(np.asarray(mask_img, dtype=np.float32) / 255.0).unsqueeze(0)

    return rgb.unsqueeze(0).to(device), mask.unsqueeze(0).to(device)


def predict_action_window(
    model: DiffusionCorrectionPolicy,
    scheduler: DDPMScheduler,
    rgb: torch.Tensor,
    mask: torch.Tensor,
    phase_id: int,
    window_len: int,
    action_dim: int,
    device: str,
    n_inference_steps: int = 50,
) -> np.ndarray:
    """Standard DDPM reverse-diffusion sampling: start from pure noise,
    iteratively denoise using the trained model's noise predictions."""
    scheduler.set_timesteps(n_inference_steps)
    sample = torch.randn(1, window_len, action_dim, device=device)
    phase_tensor = torch.tensor([phase_id], dtype=torch.long, device=device)

    with torch.no_grad():
        for t in scheduler.timesteps:
            t_batch = (t.unsqueeze(0) if t.dim() == 0 else t).to(device)
            noise_pred = model(sample, t_batch.expand(1), rgb, mask, phase_tensor)
            sample = scheduler.step(noise_pred, t.item(), sample).prev_sample

    return sample.squeeze(0).cpu().numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--n_blocks", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_steps", type=int, default=30,
                     help="Number of real environment steps to run (each does a full DDPM denoise pass).")
    ap.add_argument("--n_inference_diffusion_steps", type=int, default=50,
                     help="Number of reverse-diffusion steps per action prediction.")
    ap.add_argument("--gui", action="store_true")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--env_image_size", type=int, default=256,
                     help="Resolution PyBullet renders at -- independent of the model's own --image_size, "
                          "which the checkpoint already specifies and this script reads automatically.")
    args = ap.parse_args()

    print(f"Loading checkpoint from {args.checkpoint} ...")
    ckpt = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    train_args = ckpt["args"]
    print(f"  trained with: window_len={train_args['window_len']}, "
          f"image_size={train_args['image_size']}, n_diffusion_steps={train_args['n_diffusion_steps']}")

    model = DiffusionCorrectionPolicy(
        window_len=train_args["window_len"], action_dim=7, image_size=train_args["image_size"]
    ).to(args.device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    scheduler = DDPMScheduler(num_train_timesteps=train_args["n_diffusion_steps"])

    print(f"\nStarting PyBullet env ({'GUI' if args.gui else 'headless'}) with {args.n_blocks} blocks ...")
    env = PyBulletStackEnv(n_blocks=args.n_blocks, gui=args.gui, image_size=args.env_image_size, seed=args.seed)
    obs = env.reset()

    was_touching = False
    current_phase = "pre_contact"

    print(f"\nRunning {args.n_steps} closed-loop steps ...")
    for step_i in range(args.n_steps):
        is_touching = env.is_touching_any_block()
        if is_touching and not was_touching:
            current_phase = "grasping"
        elif not is_touching and was_touching:
            current_phase = "post_contact"
        was_touching = is_touching
        phase_id = PHASE_TO_INT[current_phase]

        rgb, mask = preprocess_obs(obs, train_args["image_size"], args.device)
        action_window = predict_action_window(
            model, scheduler, rgb, mask, phase_id,
            window_len=train_args["window_len"], action_dim=7, device=args.device,
            n_inference_steps=args.n_inference_diffusion_steps,
        )

        next_action = action_window[0]
        quat = next_action[3:7]
        quat_norm = np.linalg.norm(quat)
        if quat_norm > 1e-6:
            next_action[3:7] = quat / quat_norm
        else:
            next_action[3:7] = env.default_orientation

        block_positions_before = [
            np.array(env.p.getBasePositionAndOrientation(bid)[0]) for bid in env.block_ids
        ]
        obs, info = env.step(next_action, n_sim_steps=40)
        block_positions_after = [
            np.array(env.p.getBasePositionAndOrientation(bid)[0]) for bid in env.block_ids
        ]
        max_block_drift_this_step = max(
            np.linalg.norm(after - before)
            for before, after in zip(block_positions_before, block_positions_after)
        )

        print(f"  step {step_i:3d}  phase={current_phase:<12}  touching={is_touching}  "
              f"predicted_pos={next_action[:3].round(3)}  actual_ee_pos={info['ee_pose'][:3].round(3)}  "
              f"max_block_drift_this_step={max_block_drift_this_step:.4f}")

        if args.gui:
            time.sleep(1.0 / 20.0)

    env.close()
    print("\nDone. Remember: this tests pipeline mechanics, not generalization -- "
          "see this script's module docstring for why.")


if __name__ == "__main__":
    main()