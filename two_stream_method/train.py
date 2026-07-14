import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from rh20t_dataset import RH20TStackingDataset
from model import TwoStreamDiT
from diffusion_schedule import DiffusionSchedule
from action_normalizer import ActionNormalizer
import time
import os

# FIX FOR FLASH ATTENTION (sm37 vs sm80 error)
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)

# Hyperparameters
BATCH_SIZE = 8
EPOCHS = 100  # safety ceiling -- early stopping below will likely halt well before this
LEARNING_RATE = 1e-4
SEQ_LENGTH = 16
ACTION_DIM = 8
TIMESTEPS = 100  # DDPM Timesteps

# --------------------------------------------------------------------------
# EARLY STOPPING
#
# At ~10-11 min/epoch on the 4278-sample dataset, running all 100 epochs
# blindly is an ~18 hour commitment. This tracks the best loss seen and
# stops once it hasn't improved by at least MIN_DELTA for PATIENCE
# consecutive epochs, so training stops itself once it's no longer making
# real progress instead of running to the fixed ceiling regardless.
# --------------------------------------------------------------------------
PATIENCE = 8          # epochs to wait for improvement before stopping
MIN_DELTA = 0.002      # minimum loss improvement to count as "progress"
best_loss = float('inf')
epochs_without_improvement = 0

# --------------------------------------------------------------------------
# ORIENTATION (QUATERNION UNIT-NORM) AUXILIARY LOSS
#
# Diagnosed from a real simulation log: predicted Qz mostly stayed in
# [0.85, 1.06] with Qx/Qy/Qw small, while training data's own Qz spans
# mean=0.38, std=0.92 -- a wide real range. Checking the numbers properly:
# predicted Qz varied with std~0.41 across logged steps vs ground-truth
# std~0.92 (about 45% of training variance retained), which is in the same
# ballpark as position's own variance retention (~51%) -- so orientation
# is somewhat more degraded than position, but this is NOT a total
# "predicts one constant value" collapse. It's reduced-but-nonzero
# conditioning, consistent with the model under-using fine visual detail
# for orientation specifically, likely worsened by naive c_spatial +
# c_temporal + c_time addition in the old model.py (fixed via cond_combine
# in the updated model.py) rather than a missing unit-norm constraint per
# se -- most logged predictions already had ||q|| close to 1 by accident
# (one dominant component, rest small still nets norm~0.95-1.0).
#
# This loss term is still a real, correct geometric constraint worth
# adding (it costs nothing and can only help), but it is NOT expected to
# be the primary fix for the conditioning weakness -- that's what
# cond_combine in the updated model.py targets more directly. Watch the
# orientation loss number across epochs mainly as a diagnostic signal,
# not as the thing that alone fixes grounding.
# --------------------------------------------------------------------------
ORIENTATION_LOSS_WEIGHT = 0.1
ORIENTATION_WARMUP_EPOCHS = 5  # linearly ramp the orientation loss weight in over this many epochs
QUAT_SLICE = slice(3, 7)  # Qx, Qy, Qz, Qw within the 8-dim action vector

# --------------------------------------------------------------------------
# TEMPORAL SMOOTHNESS AUXILIARY LOSS
#
# Diagnosed from a real simulation log: a single predicted 16-step chunk
# had step 4 land within 1.0cm of the cube with the gripper correctly
# closing (a near-perfect grasp approach), then step 5 -- the VERY NEXT
# timestep in the SAME chunk -- reverted to 5.0cm away with the gripper
# back open. The model can produce a locally-correct action but has no
# explicit pressure to keep CONSECUTIVE timesteps within one chunk
# consistent with each other, so a good moment can be immediately
# followed by a bad one within a single sampled trajectory.
#
# Fix: penalize large differences between consecutive timesteps in the
# recovered clean-action estimate x0_pred_norm (reusing the same x0
# recovery already computed for the orientation loss below -- no extra
# forward pass needed). This directly rewards smooth, temporally
# coherent trajectories and discourages the kind of abrupt within-chunk
# flip-flopping observed in simulation.
#
# Same exploding-value risk as the orientation loss applies here (x0_pred
# is unreliable early in training when predicted_noise is near-random),
# so this uses the same clamp + warmup pattern.
# --------------------------------------------------------------------------
SMOOTHNESS_LOSS_WEIGHT = 0.05
SMOOTHNESS_WARMUP_EPOCHS = 5

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# 1. Load Dataset
print("Loading RH20T Dataset...")
dataset = RH20TStackingDataset(root_dir='stacking_dataset', seq_length=SEQ_LENGTH)
print(f"Total samples in dataset: {len(dataset)}")

if len(dataset) < BATCH_SIZE:
    raise RuntimeError(
        f"Dataset has only {len(dataset)} samples, smaller than BATCH_SIZE={BATCH_SIZE}. "
        f"Reduce BATCH_SIZE or add more data."
    )

# 2. Fit and save action normalization stats (per-dimension mean/std)
#    This MUST happen before training, and the saved stats MUST be reused
#    at inference time in simulation.py, or training and inference will be
#    operating in different unit systems.
normalizer = ActionNormalizer().fit(dataset)
normalizer.save('action_stats.npz')

dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True, num_workers=0)

# 3. Initialize Model (frozen ViT/VideoMAE backbones by default --
#    see model.py for why this matters with this little data)
print("Initializing Two-Stream DiT Model...")
model = TwoStreamDiT(action_dim=ACTION_DIM, seq_length=SEQ_LENGTH, freeze_backbones=True).to(device)

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
print(f"Trainable params: {trainable:,} | Frozen params: {frozen:,}")

# 4. Diffusion schedule (proper cosine DDPM schedule, shared with simulation.py)
schedule = DiffusionSchedule(timesteps=TIMESTEPS, schedule='cosine', device=device)

# 5. Mixed precision + optimizer
#    IMPORTANT: only pass trainable parameters to the optimizer. Frozen
#    backbone params have requires_grad=False and would otherwise just
#    waste memory in the optimizer state (and silently NOT update, which
#    is fine, but better to be explicit).
scaler = torch.amp.GradScaler()
optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LEARNING_RATE)
criterion = nn.MSELoss()

action_mean_t = torch.tensor(normalizer.mean, device=device, dtype=torch.float32)
action_std_t = torch.tensor(normalizer.std, device=device, dtype=torch.float32)

# --------------------------------------------------------------------------
# RESUME FROM CHECKPOINT
#
# If a previous run was interrupted (e.g. PC turned off), this looks for
# 'training_resume_state.pth' -- a checkpoint that holds everything needed
# to continue training exactly where it left off: model weights, OPTIMIZER
# state (Adam's momentum/variance estimates -- resuming without this would
# cause a disruptive jump in training dynamics, similar to restarting with
# a fresh optimizer), GradScaler state, the epoch to resume from, and the
# early-stopping bookkeeping (best_loss, epochs_without_improvement).
#
# This is saved EVERY epoch (see the end of the training loop), separate
# from dit_checkpoint_best.pth / dit_checkpoint_epoch_N.pth, which stay as
# model-weights-only files so simulation.py doesn't need any changes to
# keep loading them the same way it always has.
#
# FALLBACK: if 'training_resume_state.pth' doesn't exist (e.g. it was
# never saved before this resume feature was added, or was deleted), but a
# model-weights-only checkpoint IS present (dit_checkpoint_best.pth or the
# latest dit_checkpoint_epoch_N.pth), warm-start the MODEL WEIGHTS from
# that instead of random initialization. This is not a perfect resume --
# optimizer momentum and the original epoch/best_loss are gone, so the
# optimizer and early-stopping counters restart clean (epoch 0,
# best_loss=inf) -- but it's much better than throwing away already-
# trained weights and starting over from scratch.
# --------------------------------------------------------------------------
RESUME_STATE_PATH = 'training_resume_state.pth'
start_epoch = 0

# When no full resume state exists, which weights-only checkpoint to
# warm-start from when both exist and differ:
#   'best'  -> dit_checkpoint_best.pth (lowest loss seen, NOT necessarily
#              the most recent epoch -- early stopping tracks this
#              separately from the periodic per-epoch saves)
#   'latest' -> the highest-numbered dit_checkpoint_epoch_N.pth (most
#              recent epoch trained, even if loss had ticked up slightly
#              since the best epoch)
# Neither is objectively correct for a partial resume -- pick based on
# whether you trust "most recent" or "lowest loss seen" more for your run.
FALLBACK_PREFERENCE = 'latest'  # 'best' or 'latest' -- 'latest' is the better default: a
                                  # later epoch's weights already incorporate everything an
                                  # earlier "best" epoch had, plus more training on top. Even
                                  # if loss ticked up slightly since the best epoch, that's
                                  # normal fluctuation near a minimum, not lost progress --
                                  # starting from an earlier epoch would just retrain back
                                  # through ground the latest checkpoint already covers.

if os.path.exists(RESUME_STATE_PATH):
    print(f"Found {RESUME_STATE_PATH} -- resuming training from where it left off.")
    resume_state = torch.load(RESUME_STATE_PATH, map_location=device)

    model.load_state_dict(resume_state['model_state_dict'])
    optimizer.load_state_dict(resume_state['optimizer_state_dict'])
    scaler.load_state_dict(resume_state['scaler_state_dict'])
    best_loss = resume_state['best_loss']
    epochs_without_improvement = resume_state['epochs_without_improvement']
    start_epoch = resume_state['epoch'] + 1  # resume_state['epoch'] was the last COMPLETED epoch (0-indexed)

    print(f"  Resuming from epoch {start_epoch + 1} (last completed: epoch {resume_state['epoch'] + 1})")
    print(f"  Restored best_loss={best_loss:.4f}, epochs_without_improvement={epochs_without_improvement}")

    if start_epoch >= EPOCHS:
        print(f"  WARNING: resume epoch ({start_epoch}) >= EPOCHS ({EPOCHS}). "
              f"Nothing left to train -- increase EPOCHS if you want more training.")
else:
    import glob as _glob

    best_exists = os.path.exists('dit_checkpoint_best.pth')
    epoch_checkpoints = _glob.glob('dit_checkpoint_epoch_*.pth')
    latest_checkpoint = None
    latest_epoch_num = None
    if epoch_checkpoints:
        latest_checkpoint = max(
            epoch_checkpoints, key=lambda x: int(x.split('_')[-1].split('.')[0])
        )
        latest_epoch_num = int(latest_checkpoint.split('_')[-1].split('.')[0])

    if best_exists or latest_checkpoint is not None:
        print("No full resume state found. Available weights-only checkpoints:")
        if best_exists:
            print(f"  - dit_checkpoint_best.pth (lowest loss seen during that run)")
        if latest_checkpoint is not None:
            print(f"  - {latest_checkpoint} (most recently completed epoch: {latest_epoch_num})")

    fallback_checkpoint = None
    if FALLBACK_PREFERENCE == 'latest' and latest_checkpoint is not None:
        fallback_checkpoint = latest_checkpoint
    elif best_exists:
        fallback_checkpoint = 'dit_checkpoint_best.pth'
    elif latest_checkpoint is not None:
        fallback_checkpoint = latest_checkpoint

    if fallback_checkpoint is not None:
        print(f"\nWarm-starting MODEL WEIGHTS from {fallback_checkpoint} "
              f"(FALLBACK_PREFERENCE='{FALLBACK_PREFERENCE}').")
        print(f"  NOTE: this is a partial resume only -- optimizer momentum and the")
        print(f"  original epoch/best_loss could not be recovered from a weights-only")
        print(f"  checkpoint, so training restarts bookkeeping at epoch 1 with a fresh")
        print(f"  optimizer state, but starting from these already-trained weights")
        print(f"  instead of random initialization.")
        print(f"  (Change FALLBACK_PREFERENCE to 'latest'/'best' above to pick the other one.)")
        model.load_state_dict(torch.load(fallback_checkpoint, map_location=device))
    else:
        print(f"No {RESUME_STATE_PATH} and no dit_checkpoint_*.pth found -- "
              f"starting training completely from scratch.")

print("Starting Training...")

for epoch in range(start_epoch, EPOCHS):
    model.train()
    # Keep frozen backbones in eval mode even though model.train() was just
    # called, so BatchNorm/Dropout inside them (if any) doesn't drift.
    if model.freeze_backbones:
        model.spatial_stream.eval()
        model.temporal_stream.eval()

    epoch_loss = 0.0
    epoch_noise_loss = 0.0
    epoch_orientation_loss = 0.0
    epoch_smoothness_loss = 0.0
    start_time = time.time()

    for batch_idx, (image, video, actions) in enumerate(dataloader):
        image = image.to(device)
        video = video.to(device)
        actions = actions.to(device)

        # Normalize actions BEFORE diffusion. This is the critical fix:
        # raw gripper_width (~3-110) would otherwise dominate the MSE loss
        # over position (~0-0.7m) and quaternion components (~-1 to 1).
        actions_norm = (actions - action_mean_t) / action_std_t

        # Sample random noise and random timesteps
        noise = torch.randn_like(actions_norm)
        t = torch.randint(0, TIMESTEPS, (actions.shape[0],), device=device).long()

        # Proper DDPM forward process (cosine schedule), not linear blend.
        # This keeps the per-step signal/noise ratio consistent with what
        # the DDIM sampler in simulation.py expects.
        noisy_actions = schedule.q_sample(actions_norm, t, noise)

        optimizer.zero_grad()
        with torch.amp.autocast('cuda', dtype=torch.float16, enabled=(device.type == 'cuda')):
            predicted_noise = model(image, video, noisy_actions, t)
            noise_loss = criterion(predicted_noise, noise)

            # --- Orientation unit-norm auxiliary loss ---
            # Recover x_0_pred (estimate of the clean, normalized action)
            # from the predicted noise, using the same algebra the DDIM
            # sampler uses at inference time. This must be done in fp32
            # (not under autocast's fp16) since it involves a division by
            # sqrt(alphas_cumprod), which can be very small at high t and
            # lose precision in fp16.
            #
            # IMPORTANT STABILITY FIX: x_0 = (x_t - sqrt(1-acp)*noise_pred) / sqrt(acp).
            # At t near TIMESTEPS-1, sqrt(acp) is tiny (~0.0005 at t=99 with this
            # cosine schedule) -- dividing by it amplifies ANY error in
            # predicted_noise by ~2000x. Early in training, predicted_noise is
            # essentially random, so this reconstruction can explode to huge
            # values (observed: orientation_loss ~9000 on epoch 1, swamping the
            # real noise_loss of ~0.66 and dominating the gradient with a
            # signal that has nothing to do with real orientation learning).
            #
            # Fix is two-fold:
            #   1. Hard-clamp x0_pred_norm before using it for ANY auxiliary
            #      loss -- normalized actions should realistically stay within
            #      a bounded range (+-8 std-devs is already generous).
            #   2. Linearly warm up ORIENTATION_LOSS_WEIGHT over the first
            #      ORIENTATION_WARMUP_EPOCHS epochs, so this term contributes
            #      ~nothing while predicted_noise is still close to random,
            #      and only ramps up once the main noise-prediction task has
            #      started to converge.
            with torch.amp.autocast('cuda', enabled=False):
                x0_pred_norm = schedule.predict_x0_from_noise(
                    noisy_actions.float(), t, predicted_noise.float()
                )  # [B, seq_length, action_dim], still in NORMALIZED space
                x0_pred_norm = torch.clamp(x0_pred_norm, -8.0, 8.0)

                # Denormalize ONLY the quaternion slice -- norm=1 is a
                # constraint on the real quaternion, not the whitened one.
                quat_pred_norm = x0_pred_norm[..., QUAT_SLICE]
                quat_mean = action_mean_t[QUAT_SLICE]
                quat_std = action_std_t[QUAT_SLICE]
                quat_pred_real = quat_pred_norm * quat_std + quat_mean  # [B, seq_length, 4]

                quat_norms = torch.norm(quat_pred_real, dim=-1)  # [B, seq_length]
                # Second safety net: clamp the per-element squared error
                # itself, so even a pathological outlier batch can't inject
                # a huge gradient spike.
                orientation_loss = torch.mean(torch.clamp((quat_norms - 1.0) ** 2, max=4.0))

                # --- Temporal smoothness auxiliary loss ---
                # Penalize large jumps between CONSECUTIVE timesteps within
                # the same predicted chunk, across all 8 action dims. Reuses
                # x0_pred_norm (already recovered above for the orientation
                # loss), so this adds no extra forward pass.
                step_diffs = x0_pred_norm[:, 1:, :] - x0_pred_norm[:, :-1, :]  # [B, 15, 8]
                smoothness_loss = torch.mean(torch.clamp(step_diffs ** 2, max=4.0))

            orientation_weight = ORIENTATION_LOSS_WEIGHT * min(1.0, (epoch + 1) / ORIENTATION_WARMUP_EPOCHS)
            smoothness_weight = SMOOTHNESS_LOSS_WEIGHT * min(1.0, (epoch + 1) / SMOOTHNESS_WARMUP_EPOCHS)
            loss = noise_loss + orientation_weight * orientation_loss + smoothness_weight * smoothness_loss

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        epoch_loss += loss.item()
        epoch_noise_loss += noise_loss.item()
        epoch_orientation_loss += orientation_loss.item()
        epoch_smoothness_loss += smoothness_loss.item()

    avg_loss = epoch_loss / max(1, len(dataloader))
    avg_noise_loss = epoch_noise_loss / max(1, len(dataloader))
    avg_orientation_loss = epoch_orientation_loss / max(1, len(dataloader))
    avg_smoothness_loss = epoch_smoothness_loss / max(1, len(dataloader))
    elapsed = time.time() - start_time
    print(f"Epoch [{epoch+1}/{EPOCHS}] | Total: {avg_loss:.4f} "
          f"(noise: {avg_noise_loss:.4f}, orientation: {avg_orientation_loss:.4f}, "
          f"smoothness: {avg_smoothness_loss:.4f}) | "
          f"Time: {elapsed:.2f}s")

    # Save a checkpoint EVERY epoch (not just every 10), so you can run
    # simulation.py against any epoch without waiting for the full run to
    # finish. Named with the epoch number so you can compare across epochs
    # if needed; dit_checkpoint_best.pth (below) is still the one to use
    # by default once training is further along.
    torch.save(model.state_dict(), f"dit_checkpoint_epoch_{epoch+1}.pth")

    # Save full resume state EVERY epoch too (model + optimizer + scaler +
    # early-stopping bookkeeping + which epoch just completed). This is
    # what lets a future run pick up exactly where this one left off if
    # interrupted (e.g. PC turned off) -- saving every epoch means at most
    # one epoch of progress is ever lost, not the whole run.
    torch.save({
        'epoch': epoch,  # last COMPLETED epoch (0-indexed)
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scaler_state_dict': scaler.state_dict(),
        'best_loss': best_loss,
        'epochs_without_improvement': epochs_without_improvement,
    }, RESUME_STATE_PATH)

    # Early stopping bookkeeping. Saves a separate "best" checkpoint any
    # time loss improves by at least MIN_DELTA -- this is the one
    # simulation.py will load by default (see simulation.py's loading
    # logic), since "best" isn't necessarily the most recent epoch.
    if avg_loss < best_loss - MIN_DELTA:
        best_loss = avg_loss
        epochs_without_improvement = 0
        torch.save(model.state_dict(), "dit_checkpoint_best.pth")
        print(f"-> New best loss ({avg_loss:.4f}). Saved dit_checkpoint_best.pth")
    else:
        epochs_without_improvement += 1
        print(f"-> No improvement for {epochs_without_improvement}/{PATIENCE} epoch(s) "
              f"(best so far: {best_loss:.4f})")

    if epochs_without_improvement >= PATIENCE:
        print(f"\nEarly stopping: loss hasn't improved by >{MIN_DELTA} in {PATIENCE} epochs.")
        print(f"Stopping at epoch {epoch+1}/{EPOCHS}. Best loss: {best_loss:.4f} "
              f"(saved as dit_checkpoint_best.pth).")
        break

print("Training Complete!")
print("Reminder: action_stats.npz was saved alongside the checkpoints.")
print("simulation.py MUST load action_stats.npz to denormalize predictions correctly.")
print(f"Note: {RESUME_STATE_PATH} still exists on disk -- delete it manually if you")
print("want a future run of train.py to start completely from scratch instead of")
print("resuming from this completed run's final state.")
print("Prefer dit_checkpoint_best.pth (tracked by early stopping) over a specific")
print("epoch_N checkpoint unless you have a specific reason to inspect an earlier one.")
print("Tip: watch the 'orientation' and 'smoothness' loss components across epochs --")
print("both should trend toward 0 as training progresses. If 'smoothness' stays high")
print("even after the main 'noise' loss has converged, the model is still producing")
print("internally inconsistent chunks (good at one timestep, bad at the next) and may")
print("need more epochs, or a higher SMOOTHNESS_LOSS_WEIGHT, to fully correct.")