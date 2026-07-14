"""
Phase-conditioned REGRESSION policy -- a direct, non-diffusion alternative
to diffusion_policy_model.py's DiffusionCorrectionPolicy.

WHY THIS EXISTS: a controlled diagnostic isolated the real bottleneck in
the diffusion model's poor predictions. Three tests, in order:
  1. The full diffusion model, deliberately overfit on one small clean
     scene (43 windows, 500 epochs, high LR) -- STILL plateaued around
     0.50m position error, worse than the ~0.40m data range itself.
  2. A MINIMAL version of the same denoising MLP head, given a PERFECT
     direct hint (bypassing the CNN/image processing entirely) -- STILL
     plateaued at a similar noise-prediction loss (~0.29).
  3. The IDENTICAL minimal MLP, on the IDENTICAL task, but trained as
     PLAIN REGRESSION (no diffusion/noise objective) -- converged to
     near-zero loss (0.000001) almost immediately.
Conclusion: the bottleneck is NOT model capacity and NOT the CNN's ability
to extract position from images -- it's specifically that the DDPM
noise-prediction objective needs substantially more data to converge well
than plain regression does, at this small a scale. A bigger CNN/MLP would
very likely hit the same diffusion-objective plateau for the same reason.

THIS IS A TEMPORARY SWITCH, NOT THE PERMANENT RESEARCH DIRECTION: the
project's actual novelty contribution is phase-conditioned DIFFUSION
correction (built directly on DemoDiffusion). This regression model exists
for fast iteration/debugging while training data is still small-scale --
once enough data is available (the literature's typical ~100+ demos per
task, pooled across many tasks) the diffusion model should be revisited,
since regression alone doesn't capture the "stay within the distribution
of plausible actions" correction mechanism that's the actual point of
using diffusion in the first place.

Same observation encoder, same phase-conditioning approach, same action
representation (7D xyz+quaternion, window_len timesteps) as
DiffusionCorrectionPolicy, for an apples-to-apples comparison later.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from diffusion_policy_model import ObservationEncoder


class RegressionCorrectionPolicy(nn.Module):
    """
    Directly predicts a (window_len, action_dim) action window, conditioned
    on an observation embedding and a phase id -- NO diffusion timestep, NO
    noise involved. Forward signature deliberately mirrors
    DiffusionCorrectionPolicy's but without the timestep/noisy_actions inputs,
    so training/inference code only needs minimal changes to switch between them.
    """

    def __init__(
        self,
        window_len: int = 16,
        action_dim: int = 7,
        image_size: int = 128,
        obs_embed_dim: int = 128,
        phase_embed_dim: int = 16,
        hidden_dim: int = 256,
        n_phases: int = 3,
    ):
        super().__init__()
        self.window_len = window_len
        self.action_dim = action_dim

        self.obs_encoder = ObservationEncoder(image_size=image_size, embed_dim=obs_embed_dim)
        self.phase_embedding = nn.Embedding(n_phases, phase_embed_dim)

        cond_dim = obs_embed_dim + phase_embed_dim
        action_flat_dim = window_len * action_dim

        self.net = nn.Sequential(
            nn.Linear(cond_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, action_flat_dim),
        )

    def forward(
        self,
        rgb: torch.Tensor,
        mask: torch.Tensor,
        phase_id: torch.Tensor,
    ) -> torch.Tensor:
        B = rgb.shape[0]
        obs_emb = self.obs_encoder(rgb, mask)
        phase_emb = self.phase_embedding(phase_id)
        cond = torch.cat([obs_emb, phase_emb], dim=-1)
        action_flat = self.net(cond)
        return action_flat.reshape(B, self.window_len, self.action_dim)