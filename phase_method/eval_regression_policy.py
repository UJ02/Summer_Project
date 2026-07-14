"""
Evaluate a trained REGRESSION policy checkpoint (from train_regression_policy.py)
on real RH20T data, reporting position error in meters. Mirrors
eval_on_real_data.py's structure, but for regression checkpoints -- no DDPM
scheduler/sampling involved, so no sampling-variance concern (regression is
deterministic: same input always gives the same output).

Usage:
    python eval_regression_policy.py --checkpoint regression_policy_checkpoint.pt \
        --dataset_root stacking_dataset --task_filter "Pick_up_one_small_block" \
        --scene_index 0 --pipeline_out_root sam2_pipeline_out
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from rh20t_loader import discover_scenes
from diffusion_dataset import discover_masked_cycles, DiffusionCorrectionDataset
from regression_policy_model import RegressionCorrectionPolicy


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--dataset_root", type=str, required=True)
    ap.add_argument("--task_filter", type=str, nargs="*", default=None)
    ap.add_argument("--scene_index", type=int, required=True)
    ap.add_argument("--pipeline_out_root", type=str, default="sam2_pipeline_out")
    ap.add_argument("--n_eval_windows", type=int, default=10)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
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

    scenes = discover_scenes(Path(args.dataset_root), task_name_filter=args.task_filter)
    if not scenes or args.scene_index >= len(scenes):
        print("No matching scene. Check --dataset_root / --task_filter / --scene_index.")
        return
    scene = scenes[args.scene_index]
    print(f"\nLoading masked cycles for scene: {scene.name}")
    cycles = discover_masked_cycles(scene, Path(args.pipeline_out_root))
    if not cycles:
        print("No masked cycles found.")
        return

    dataset = DiffusionCorrectionDataset(
        cycles, window_len=train_args["window_len"],
        window_stride=train_args["window_stride"], image_size=train_args["image_size"],
    )
    print(f"Total windows available: {len(dataset)}")
    if len(dataset) == 0:
        return

    rng = np.random.default_rng(args.seed)
    eval_indices = rng.choice(len(dataset), size=min(args.n_eval_windows, len(dataset)), replace=False)

    print(f"\nEvaluating {len(eval_indices)} window(s) -- regression is deterministic, "
          f"no sampling variance to worry about:\n")

    all_pos_errors = []
    for idx in eval_indices:
        sample = dataset[idx]
        rgb = sample["rgb"].unsqueeze(0).to(args.device)
        mask = sample["mask"].unsqueeze(0).to(args.device)
        phase_id = torch.tensor([sample["phase_id"].item()], dtype=torch.long, device=args.device)
        ground_truth = sample["actions"].numpy()

        with torch.no_grad():
            predicted = model(rgb, mask, phase_id).squeeze(0).cpu().numpy()

        pos_errors = np.linalg.norm(predicted[:, :3] - ground_truth[:, :3], axis=1)
        all_pos_errors.extend(pos_errors.tolist())

        print(f"window idx={idx}  phase={phase_id.item()}")
        print(f"  ground_truth[0]  xyz={ground_truth[0, :3].round(4)}")
        print(f"  predicted[0]     xyz={predicted[0, :3].round(4)}")
        print(f"  position error (mean over window): {pos_errors.mean():.4f} m  "
              f"(min={pos_errors.min():.4f}, max={pos_errors.max():.4f})")
        print()

    all_pos_errors = np.array(all_pos_errors)
    all_gt_positions = np.concatenate([c.actions[:, :3] for c in cycles], axis=0)
    print("=" * 60)
    print(f"Overall mean position error: {all_pos_errors.mean():.4f} m "
          f"(across {len(eval_indices)} windows, {len(all_pos_errors)} total timesteps)")
    print(f"For reference, ground-truth position values in this dataset range "
          f"roughly {all_gt_positions.min():.3f} to {all_gt_positions.max():.3f} "
          f"(arbitrary RH20T base-frame units).")


if __name__ == "__main__":
    main()