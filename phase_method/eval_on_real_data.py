"""
Evaluate the trained diffusion-correction policy on REAL RH20T data (the
same masked cycles it was trained on), comparing predicted action windows
against the ACTUAL ground-truth pose sequence at that point in the episode.

WHY THIS IS THE FAIR TEST: the PyBullet test asked the model to act on
visual inputs from a completely different rendering domain than anything
it ever saw in training -- a real but uninformative test of generalization
to an unrelated domain, not of whether training "worked" at all. This
script removes that confound: it feeds the model RGB/mask/phase from the
EXACT data distribution it trained on, so if predictions are still bad
here, that points to a training/capacity issue; if they're reasonable here
but bad in PyBullet, that confirms the domain gap (not training) was the
cause of the earlier failure.

NOTE: this evaluates on data the model TRAINED on (not held-out), so doing
well here demonstrates the model can fit/memorize this data -- it does NOT
demonstrate generalization to new episodes. That distinction matters for
how to interpret the result; see project history for why held-out
evaluation requires the larger multi-task dataset, not this single video.

Usage:
    python eval_on_real_data.py --checkpoint diffusion_policy_checkpoint.pt \
        --dataset_root stacking_dataset --task_filter Stack_the_blocks_in_a_vertical_line_of_f \
        --scene_index 0 --pipeline_out_root sam2_pipeline_out
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from diffusers import DDPMScheduler

from rh20t_loader import discover_scenes
from diffusion_dataset import discover_masked_cycles, DiffusionCorrectionDataset
from diffusion_policy_model import DiffusionCorrectionPolicy


def predict_action_window(model, scheduler, rgb, mask, phase_id, window_len, action_dim, device, n_inference_steps=50):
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
    ap.add_argument("--dataset_root", type=str, required=True)
    ap.add_argument("--task_filter", type=str, nargs="*", default=None)
    ap.add_argument("--scene_index", type=int, required=True)
    ap.add_argument("--pipeline_out_root", type=str, default="sam2_pipeline_out")
    ap.add_argument("--n_eval_windows", type=int, default=10,
                     help="Default raised from 5 to 10 -- confirmed via real testing that 5 windows "
                          "gives noisy, unreliable comparisons between checkpoints.")
    ap.add_argument("--n_sampling_repeats", type=int, default=3,
                     help="Re-sample each window this many times (DDPM sampling starts from random "
                          "noise each call). Confirmed via real testing: the SAME checkpoint on the "
                          "SAME window can swing from 0.17m to 0.85m error across repeats -- a single "
                          "sample per window is not a reliable basis for comparing checkpoints.")
    ap.add_argument("--n_inference_diffusion_steps", type=int, default=50)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    print(f"Loading checkpoint from {args.checkpoint} ...")
    ckpt = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    train_args = ckpt["args"]
    print(f"  trained with: window_len={train_args['window_len']}, image_size={train_args['image_size']}")

    model = DiffusionCorrectionPolicy(
        window_len=train_args["window_len"], action_dim=7, image_size=train_args["image_size"]
    ).to(args.device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    scheduler = DDPMScheduler(num_train_timesteps=train_args["n_diffusion_steps"])

    scenes = discover_scenes(Path(args.dataset_root), task_name_filter=args.task_filter)
    if not scenes or args.scene_index >= len(scenes):
        print("No matching scene. Check --dataset_root / --task_filter / --scene_index.")
        return
    scene = scenes[args.scene_index]
    print(f"\nLoading masked cycles for scene: {scene.name}")
    cycles = discover_masked_cycles(scene, Path(args.pipeline_out_root))
    if not cycles:
        print("No masked cycles found. Check --pipeline_out_root points at batch_mask_scene.py's output.")
        return

    dataset = DiffusionCorrectionDataset(
        cycles, window_len=train_args["window_len"],
        window_stride=train_args["window_stride"], image_size=train_args["image_size"],
    )
    print(f"Total windows available: {len(dataset)}")
    if len(dataset) == 0:
        print("No windows available.")
        return

    rng = np.random.default_rng(args.seed)
    eval_indices = rng.choice(len(dataset), size=min(args.n_eval_windows, len(dataset)), replace=False)

    print(f"\nEvaluating {len(eval_indices)} window(s) x {args.n_sampling_repeats} sampling repeat(s) each, "
          f"predicted vs. GROUND TRUTH pose:\n")
    print("NOTE: DDPM sampling starts from random noise -- repeating the SAME window multiple times "
          "measures how much variance comes from sampling alone, vs. a real difference in checkpoint quality.\n")

    per_window_means = []
    all_pos_errors = []
    for idx in eval_indices:
        sample = dataset[idx]
        rgb = sample["rgb"].unsqueeze(0).to(args.device)
        mask = sample["mask"].unsqueeze(0).to(args.device)
        phase_id = sample["phase_id"].item()
        ground_truth = sample["actions"].numpy()

        repeat_means = []
        for rep in range(args.n_sampling_repeats):
            predicted = predict_action_window(
                model, scheduler, rgb, mask, phase_id,
                window_len=train_args["window_len"], action_dim=7, device=args.device,
                n_inference_steps=args.n_inference_diffusion_steps,
            )
            pos_errors = np.linalg.norm(predicted[:, :3] - ground_truth[:, :3], axis=1)
            repeat_means.append(pos_errors.mean())
            all_pos_errors.extend(pos_errors.tolist())

        repeat_means = np.array(repeat_means)
        per_window_means.append(repeat_means.mean())

        print(f"window idx={idx}  phase={phase_id}")
        print(f"  ground_truth[0]  xyz={ground_truth[0, :3].round(4)}")
        if args.n_sampling_repeats > 1:
            print(f"  position error across {args.n_sampling_repeats} sampling repeats: "
                  f"mean={repeat_means.mean():.4f}m  std={repeat_means.std():.4f}m  "
                  f"min={repeat_means.min():.4f}m  max={repeat_means.max():.4f}m")
            if repeat_means.std() > 0.3 * repeat_means.mean():
                print(f"  ^ HIGH SAMPLING VARIANCE relative to the mean -- a single eval run's number "
                      f"here is NOT reliable for comparing checkpoints; use this multi-repeat average instead.")
        else:
            print(f"  position error (mean over window): {repeat_means[0]:.4f} m")
        print()

    all_pos_errors = np.array(all_pos_errors)
    per_window_means = np.array(per_window_means)
    all_gt_positions = np.concatenate([c.actions[:, :3] for c in cycles], axis=0)
    print("=" * 60)
    print(f"Overall mean position error: {all_pos_errors.mean():.4f} m  "
          f"(across {len(eval_indices)} windows x {args.n_sampling_repeats} repeats = "
          f"{len(all_pos_errors)} total samples)")
    if args.n_sampling_repeats > 1:
        print(f"Std of per-window means across repeats: {per_window_means.std():.4f} m -- "
              f"this is the sampling-noise floor; differences between checkpoints smaller than "
              f"this aren't meaningfully distinguishable from one eval run.")
    print(f"For reference, ground-truth position values in this dataset range "
          f"roughly {all_gt_positions.min():.3f} to {all_gt_positions.max():.3f} "
          f"(arbitrary RH20T base-frame units).")
    print("\nInterpretation: if mean error is small relative to that range, the model's")
    print("predictions are reasonably sane on data it trained on -- consistent with real")
    print("learning having occurred. If error is large/comparable to the full range, the")
    print("model has NOT learned meaningful position prediction even on its own training data.")


if __name__ == "__main__":
    main()