"""
Train the phase-conditioned REGRESSION policy (see regression_policy_model.py
for why this exists as a temporary, faster-converging alternative to the
diffusion model at small data scale).

Standard direct supervised regression: predict the action window directly,
MSE loss against ground truth. No noise, no timesteps, no scheduler.

Usage:
    python train_regression_policy.py \
        --dataset_root stacking_dataset --task_filter "Pick_up_one_small_block" \
        --all_scenes --pipeline_out_root sam2_pipeline_out --epochs 200 --batch_size 16
"""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from rh20t_loader import discover_scenes
from diffusion_dataset import discover_masked_cycles, DiffusionCorrectionDataset
from regression_policy_model import RegressionCorrectionPolicy


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset_root", type=str, required=True)
    ap.add_argument("--task_filter", type=str, nargs="*", default=None)
    ap.add_argument("--scene_index", type=int, nargs="+", default=None)
    ap.add_argument("--all_scenes", action="store_true")
    ap.add_argument("--pipeline_out_root", type=str, default="sam2_pipeline_out")
    ap.add_argument("--window_len", type=int, default=16)
    ap.add_argument("--window_stride", type=int, default=8)
    ap.add_argument("--image_size", type=int, default=128)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--checkpoint_out", type=str, default="regression_policy_checkpoint.pt")
    ap.add_argument("--log_every", type=int, default=20)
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
        print("\nNo usable cycles found. Check --pipeline_out_root points at "
              "batch_mask_scene.py's output.")
        return

    dataset = DiffusionCorrectionDataset(
        all_cycles, window_len=args.window_len, window_stride=args.window_stride, image_size=args.image_size
    )
    print(f"\nTotal training windows: {len(dataset)}")
    if len(dataset) == 0:
        print("Zero windows produced -- try a smaller --window_len.")
        return
    if len(dataset) < args.batch_size:
        print(f"WARNING: only {len(dataset)} windows available, reducing batch_size to match.")
        args.batch_size = len(dataset)

    num_workers = min(8, args.batch_size) if args.device == "cuda" else 0
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, drop_last=False,
        num_workers=num_workers, persistent_workers=(num_workers > 0),
        pin_memory=(args.device == "cuda"),
    )

    model = RegressionCorrectionPolicy(
        window_len=args.window_len, action_dim=7, image_size=args.image_size
    ).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    print(f"\nTraining on {args.device} for {args.epochs} epochs "
          f"({len(loader)} batches/epoch, batch_size={args.batch_size}, num_workers={num_workers}) ...")
    print(f"  model parameters device: {next(model.parameters()).device}")

    model.train()
    for epoch in range(args.epochs):
        epoch_loss = 0.0
        n_batches = 0
        for batch in loader:
            rgb = batch["rgb"].to(args.device, non_blocking=True)
            mask = batch["mask"].to(args.device, non_blocking=True)
            phase_id = batch["phase_id"].to(args.device, non_blocking=True)
            actions = batch["actions"].to(args.device, non_blocking=True)

            pred = model(rgb, mask, phase_id)
            loss = F.mse_loss(pred, actions)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        avg_loss = epoch_loss / max(n_batches, 1)
        if (epoch + 1) % args.log_every == 0 or epoch == 0:
            print(f"  epoch {epoch + 1}/{args.epochs}  avg_loss={avg_loss:.6f}")

    torch.save({"model_state_dict": model.state_dict(), "args": vars(args)}, args.checkpoint_out)
    print(f"\nSaved checkpoint to {args.checkpoint_out}")
    print(f"Trained on {len(dataset)} window(s) across {len(scene_indices)} scene(s) "
          f"from task_filter={args.task_filter}.")
    print("\nThis is a REGRESSION model (not diffusion) -- use eval_regression_policy.py "
          "to evaluate it, NOT eval_on_real_data.py, which assumes a diffusion checkpoint's "
          "args/sampling interface.")


if __name__ == "__main__":
    main()