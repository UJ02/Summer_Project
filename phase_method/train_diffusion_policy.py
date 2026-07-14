"""
Train the phase-conditioned diffusion-correction policy on masked cycles
from one scene (debugging-scale exercise -- see diffusion_dataset.py and
diffusion_policy_model.py docstrings for why this is intentionally small
and not expected to produce a generalizing model yet).

Standard DDPM training loop:
  1. Sample a random diffusion timestep t per training example.
  2. Add t-appropriate Gaussian noise to the ground-truth action window.
  3. Ask the model to predict that noise, conditioned on (rgb, mask, phase).
  4. MSE loss between predicted and actual noise.

Usage:
    python train_diffusion_policy.py \
        --dataset_root stacking_dataset \
        --task_filter Stack_the_blocks_in_a_vertical_line_of_f \
        --scene_index 0 \
        --pipeline_out_root sam2_pipeline_out \
        --epochs 50 --batch_size 8

    # train on multiple scenes' cycles pooled together:
    python train_diffusion_policy.py ... --scene_index 0 1 2
"""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from diffusers import DDPMScheduler

from rh20t_loader import discover_scenes
from diffusion_dataset import discover_masked_cycles, DiffusionCorrectionDataset
from diffusion_policy_model import DiffusionCorrectionPolicy


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset_root", type=str, required=True)
    ap.add_argument("--task_filter", type=str, nargs="*", default=None)
    ap.add_argument("--scene_index", type=int, nargs="+", default=None,
                     help="One or more scene indices (matching discover_scenes order) to pool training "
                          "data from. Omit and use --all_scenes instead to train on every matched scene.")
    ap.add_argument("--all_scenes", action="store_true",
                     help="Train on every scene matched by --task_filter, instead of listing indices "
                          "manually one by one.")
    ap.add_argument("--pipeline_out_root", type=str, default="sam2_pipeline_out")
    ap.add_argument("--window_len", type=int, default=16)
    ap.add_argument("--window_stride", type=int, default=8)
    ap.add_argument("--image_size", type=int, default=128)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-3,
                     help="Learning rate. Default raised to 1e-3 (vs. a more typical 1e-4) because at "
                          "debugging scale (tens of windows from 1-3 episodes), 1e-4 was confirmed too "
                          "conservative to show visible loss movement within a reasonable epoch budget. "
                          "Lower this back toward 1e-4 once training on the full multi-task dataset, where "
                          "more data usually means a smaller LR is both safer and sufficient.")
    ap.add_argument("--n_diffusion_steps", type=int, default=100,
                     help="Number of diffusion timesteps for the DDPM scheduler. Kept smaller than the "
                          "common default of 1000 since this is a small debugging-scale run.")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--checkpoint_out", type=str, default="diffusion_policy_checkpoint.pt")
    ap.add_argument("--log_every", type=int, default=10)
    args = ap.parse_args()

    scenes = discover_scenes(Path(args.dataset_root), task_name_filter=args.task_filter)
    if not scenes:
        print("No scenes matched. Check --dataset_root / --task_filter.")
        return
    print(f"Found {len(scenes)} scene(s) matching task_filter={args.task_filter}")

    if args.all_scenes:
        scene_indices = list(range(len(scenes)))
    elif args.scene_index is not None:
        scene_indices = args.scene_index
    else:
        print("Must pass either --scene_index (one or more indices) or --all_scenes.")
        return

    all_cycles = []
    for si in scene_indices:
        if si >= len(scenes):
            print(f"--scene_index {si} out of range ({len(scenes)} scenes matched), skipping.")
            continue
        scene = scenes[si]
        print(f"\nLoading masked cycles for scene {si}: {scene.name}")
        cycles = discover_masked_cycles(scene, Path(args.pipeline_out_root))
        all_cycles.extend(cycles)

    if not all_cycles:
        print("\nNo usable cycles found across the requested scenes. "
              "Check --pipeline_out_root points at batch_mask_scene.py's output.")
        return

    dataset = DiffusionCorrectionDataset(
        all_cycles, window_len=args.window_len, window_stride=args.window_stride, image_size=args.image_size
    )
    print(f"\nTotal training windows: {len(dataset)}")
    if len(dataset) == 0:
        print("Zero windows produced -- likely every cycle is shorter than --window_len. "
              "Try a smaller --window_len.")
        return
    if len(dataset) < args.batch_size:
        print(f"WARNING: only {len(dataset)} windows available, less than --batch_size={args.batch_size}. "
              f"Reducing batch size to {len(dataset)} so training can still run -- but this is a strong "
              f"signal you're at debugging scale, not a scale where results are meaningful.")
        args.batch_size = len(dataset)

    # num_workers>0 loads/preprocesses batches in background worker processes
    # instead of synchronously on the main process -- without this, image
    # I/O and resizing for every batch happens on CPU before the GPU ever
    # sees a tensor, which can look like "high CPU usage, idle GPU" even
    # when the model itself is correctly placed on the GPU device.
    # persistent_workers avoids restarting worker processes every epoch.
    num_workers = min(8, args.batch_size) if args.device == "cuda" else 0
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, drop_last=False,
        num_workers=num_workers, persistent_workers=(num_workers > 0),
        pin_memory=(args.device == "cuda"),
    )

    model = DiffusionCorrectionPolicy(
        window_len=args.window_len, action_dim=7, image_size=args.image_size
    ).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = DDPMScheduler(num_train_timesteps=args.n_diffusion_steps)

    print(f"\nTraining on {args.device} for {args.epochs} epochs "
          f"({len(loader)} batches/epoch, batch_size={args.batch_size}, num_workers={num_workers}) ...")
    print(f"  model parameters device: {next(model.parameters()).device}  "
          f"(should say '{args.device}' -- if this says cpu while --device cuda was passed, "
          f"that's the actual bug to report back, not just slow training)")

    model.train()
    for epoch in range(args.epochs):
        epoch_loss = 0.0
        n_batches = 0
        for batch in loader:
            rgb = batch["rgb"].to(args.device, non_blocking=True)
            mask = batch["mask"].to(args.device, non_blocking=True)
            phase_id = batch["phase_id"].to(args.device, non_blocking=True)
            actions = batch["actions"].to(args.device, non_blocking=True)

            B = actions.shape[0]
            noise = torch.randn_like(actions)
            timesteps = torch.randint(0, args.n_diffusion_steps, (B,), device=args.device)

            noisy_actions = scheduler.add_noise(actions, noise, timesteps)
            noise_pred = model(noisy_actions, timesteps, rgb, mask, phase_id)

            loss = F.mse_loss(noise_pred, noise)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        avg_loss = epoch_loss / max(n_batches, 1)
        if (epoch + 1) % args.log_every == 0 or epoch == 0:
            print(f"  epoch {epoch + 1}/{args.epochs}  avg_loss={avg_loss:.4f}")

    torch.save({"model_state_dict": model.state_dict(), "args": vars(args)}, args.checkpoint_out)
    print(f"\nSaved checkpoint to {args.checkpoint_out}")

    n_scenes_used = len(scene_indices)
    n_windows = len(dataset)
    # Literature reference point: ManiLong-Shot/typical imitation-learning
    # setups use ~100 demos per task; this run's scale is reported plainly
    # rather than reusing a fixed debugging-scale disclaimer that wouldn't
    # reflect what actually happened on a much larger pooled run like this one.
    print(f"\nThis checkpoint was trained on {n_windows} window(s) pooled across "
          f"{n_scenes_used} scene(s) from task_filter={args.task_filter}.")
    if n_windows < 500:
        print("This is still a small-scale run relative to the literature (typically "
              "100+ demos per task) -- treat results as a mechanics/trend check, not a "
              "claim of learned generalization. Run eval_on_real_data.py on held-out "
              "scenes (not used in this training run) for an honest generalization check.")
    else:
        print("This is a larger-scale run than earlier debugging passes. Loss values are "
              "DDPM noise-prediction MSE, NOT a position error in meters -- run "
              "eval_on_real_data.py to get an actual position-error-in-meters number "
              "before drawing conclusions about prediction quality.")


if __name__ == "__main__":
    main()