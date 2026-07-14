import torch
import numpy as np


class DiffusionSchedule:
    """
    Proper DDPM noise schedule (cosine), replacing the linear-blend
    approximation used before. Precomputes everything needed for both
    the forward (training) process and the reverse (sampling) process,
    so train.py and simulation.py can both import from here and stay
    mathematically consistent with each other.

    Forward process:   x_t = sqrt(alphas_cumprod[t]) * x_0
                            + sqrt(1 - alphas_cumprod[t]) * noise

    This is the standard DDPM forward process (Ho et al., 2020), not a
    linear interpolation. It matters because it's the only thing that
    keeps the per-step signal-to-noise ratio consistent with what a
    DDPM/DDIM sampler expects at inference time.
    """

    def __init__(self, timesteps=100, schedule='cosine', device='cpu'):
        self.timesteps = timesteps
        self.device = device

        if schedule == 'cosine':
            betas = self._cosine_beta_schedule(timesteps)
        elif schedule == 'linear':
            betas = torch.linspace(1e-4, 0.02, timesteps)
        else:
            raise ValueError(f"Unknown schedule: {schedule}")

        betas = betas.to(device)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        self.betas = betas
        self.alphas = alphas
        self.alphas_cumprod = alphas_cumprod
        self.sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)

    @staticmethod
    def _cosine_beta_schedule(timesteps, s=0.008):
        """
        Cosine schedule from Nichol & Dhariwal, 2021 ("Improved DDPM").
        Produces a smoother noise ramp than linear, generally more stable
        for small models / small datasets.
        """
        steps = timesteps + 1
        t = torch.linspace(0, timesteps, steps, dtype=torch.float64) / timesteps
        alphas_cumprod = torch.cos((t + s) / (1 + s) * torch.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 1e-5, 0.999).float()

    def q_sample(self, x_0, t, noise):
        """
        Forward diffusion: sample x_t given x_0, timestep t, and noise.
        x_0:   [B, seq_length, action_dim]
        t:     [B] long tensor of timestep indices (0..timesteps-1)
        noise: same shape as x_0
        """
        sqrt_acp = self.sqrt_alphas_cumprod[t].view(-1, 1, 1)
        sqrt_one_minus_acp = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1)
        return sqrt_acp * x_0 + sqrt_one_minus_acp * noise

    def predict_x0_from_noise(self, x_t, t, noise_pred):
        """
        Invert q_sample to recover an estimate of x_0 given predicted noise.
        Used during sampling.

        t can be either:
          - a python int / 0-d value (single timestep shared by the whole
            batch, as used during DDIM sampling in simulation.py), or
          - a [B] tensor of per-sample timesteps (kept for symmetry with
            q_sample, not currently used this way but supported).
        """
        if isinstance(t, torch.Tensor) and t.dim() > 0:
            sqrt_acp = self.sqrt_alphas_cumprod[t].view(-1, 1, 1)
            sqrt_one_minus_acp = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1)
        else:
            sqrt_acp = self.sqrt_alphas_cumprod[t]
            sqrt_one_minus_acp = self.sqrt_one_minus_alphas_cumprod[t]
        return (x_t - sqrt_one_minus_acp * noise_pred) / sqrt_acp

    @torch.no_grad()
    def ddim_step(self, x_t, t, t_prev, noise_pred):
        """
        One deterministic DDIM reverse step from timestep t -> t_prev.
        t, t_prev: python ints (t_prev < t). t_prev can be -1 to mean "t=0 done".
        """
        x_0_pred = self.predict_x0_from_noise(x_t, t, noise_pred)
        # Clamp the predicted clean action to a sane normalized range.
        # Actions are normalized to roughly unit variance, so anything
        # wildly outside this is almost certainly a bad prediction rather
        # than a real action.
        x_0_pred = torch.clamp(x_0_pred, -5.0, 5.0)

        if t_prev < 0:
            # Final step: just return the clean prediction.
            return x_0_pred

        sqrt_acp_prev = self.sqrt_alphas_cumprod[t_prev]
        sqrt_one_minus_acp_prev = self.sqrt_one_minus_alphas_cumprod[t_prev]
        x_prev = sqrt_acp_prev * x_0_pred + sqrt_one_minus_acp_prev * noise_pred
        return x_prev