"""
Phase-conditioned diffusion-correction policy.

This is the actual novel-architecture piece of the project: a diffusion model
that denoises a short window of end-effector poses, conditioned on (a) the
current RGB+mask observation and (b) which ManiLong-Shot-style phase
(pre_contact / grasping / post_contact) this window belongs to.

DESIGN NOTE ON SCALE: this is intentionally a SMALL architecture (a shallow
CNN encoder + MLP denoising head, not a full U-Net or transformer backbone),
because the available training data at this stage is a handful of cycles
from 1-3 real episodes -- a large architecture would do nothing but overfit
faster. This module exists to validate that the PHASE-CONDITIONED DIFFUSION
CORRECTION MECHANISM works end-to-end (data in, noise predicted, loss
computed, gradients flow), as a debugging step before scaling up data and
architecture together. Scaling the architecture up without first scaling the
data would not produce a more meaningful result at this stage.

ACTION REPRESENTATION: each window is (window_len, 7) -- xyz + quaternion per
frame, NO gripper width (handled separately, see project history for why).

CONDITIONING:
  - obs_embedding: RGB (3xHxW) + mask (1xHxW) concatenated -> shallow CNN -> vector
  - phase_embedding: phase_id in {0,1,2} -> learned embedding vector
  - timestep_embedding: diffusion timestep -> sinusoidal embedding (standard)
All three are concatenated and used to condition an MLP that predicts the
noise added to the action window (standard DDPM epsilon-prediction setup).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class SinusoidalTimestepEmbedding(nn.Module):
    """Standard sinusoidal embedding for the diffusion timestep, same scheme
    used in the original DDPM paper and most diffusion-policy implementations."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half_dim = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half_dim, device=t.device, dtype=torch.float32) / half_dim
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return emb


class ObservationEncoder(nn.Module):
    """Shallow CNN over RGB+mask (4 input channels), producing a fixed-size
    embedding vector. Deliberately small (debugging-scale, see module docstring)."""

    def __init__(self, image_size: int = 128, embed_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(4, 16, kernel_size=5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.proj = nn.Linear(64, embed_dim)

    def forward(self, rgb: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = torch.cat([rgb, mask], dim=1)
        feat = self.net(x).flatten(1)
        return self.proj(feat)


class DiffusionCorrectionPolicy(nn.Module):
    """
    Predicts the noise added to a (window_len, 7) action window, conditioned
    on an observation embedding, a phase id, and the diffusion timestep.

    Forward signature matches what a standard DDPM training loop needs:
        noise_pred = model(noisy_actions, timesteps, rgb, mask, phase_id)
    """

    def __init__(
        self,
        window_len: int = 16,
        action_dim: int = 7,
        image_size: int = 128,
        obs_embed_dim: int = 128,
        phase_embed_dim: int = 16,
        time_embed_dim: int = 32,
        hidden_dim: int = 256,
        n_phases: int = 3,
    ):
        super().__init__()
        self.window_len = window_len
        self.action_dim = action_dim

        self.obs_encoder = ObservationEncoder(image_size=image_size, embed_dim=obs_embed_dim)
        self.phase_embedding = nn.Embedding(n_phases, phase_embed_dim)
        self.time_embedding = SinusoidalTimestepEmbedding(time_embed_dim)

        cond_dim = obs_embed_dim + phase_embed_dim + time_embed_dim
        action_flat_dim = window_len * action_dim

        self.net = nn.Sequential(
            nn.Linear(action_flat_dim + cond_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, action_flat_dim),
        )

    def forward(
        self,
        noisy_actions: torch.Tensor,
        timesteps: torch.Tensor,
        rgb: torch.Tensor,
        mask: torch.Tensor,
        phase_id: torch.Tensor,
    ) -> torch.Tensor:
        B = noisy_actions.shape[0]

        obs_emb = self.obs_encoder(rgb, mask)
        phase_emb = self.phase_embedding(phase_id)
        time_emb = self.time_embedding(timesteps)

        cond = torch.cat([obs_emb, phase_emb, time_emb], dim=-1)
        actions_flat = noisy_actions.reshape(B, -1)

        x = torch.cat([actions_flat, cond], dim=-1)
        noise_pred_flat = self.net(x)
        return noise_pred_flat.reshape(B, self.window_len, self.action_dim)