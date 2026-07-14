import numpy as np
import os


class ActionNormalizer:
    """
    Per-dimension mean/std normalization for the 8-D action vector:
    [X, Y, Z, Qx, Qy, Qz, Qw, gripper_width]

    Why this matters: gripper_width is recorded on a 3-110 scale while
    position is in meters (~0.0-0.7) and quaternion components are in
    [-1, 1]. Without normalization, DDPM's standard-normal noise schedule
    is wildly miscalibrated per-dimension -- the gripper channel dominates
    the raw-magnitude MSE loss while position/orientation get almost no
    effective gradient signal. Normalizing first puts every dimension on
    a comparable scale so the diffusion process and the loss treat all
    8 dimensions fairly.

    Quaternion components are normalized like any other dimension (mean/std
    per-component). This temporarily breaks unit-norm, but that's fine --
    we re-normalize to a unit quaternion after un-normalizing, right before
    handing the orientation to IK in simulation.py.
    """

    def __init__(self, mean=None, std=None):
        self.mean = mean
        self.std = std

    def fit(self, dataset):
        """
        dataset: a torch Dataset whose __getitem__ returns (image, video, actions)
                 with actions of shape [seq_length, action_dim].

        IMPORTANT (perf): calling dataset[i] for every sample also decodes
        up to 16 video frames per call just to get the 8-dim action vector
        we actually need here. That's fine at ~400 samples (3 demo videos)
        but becomes a real bottleneck once the dataset covers 60+ videos /
        thousands of samples -- you'd be decoding tens of thousands of
        frames just to compute a mean and std. If the dataset exposes a
        lighter-weight action-only accessor (see RH20TStackingDataset's
        internal `.samples` + the action-extraction logic factored out),
        prefer that path. Otherwise this still works, just slower.
        """
        print("Computing action normalization statistics over the full dataset...")
        all_actions = []
        n = len(dataset)
        log_every = max(1, n // 10)
        has_fast_path = hasattr(dataset, 'get_actions_only')
        if has_fast_path:
            print("  (using dataset.get_actions_only -- skips video frame decoding)")
        for i in range(n):
            if has_fast_path:
                actions_np = dataset.get_actions_only(i)
            else:
                _, _, actions = dataset[i]
                actions_np = actions.numpy()
            all_actions.append(actions_np)
            if (i + 1) % log_every == 0 or (i + 1) == n:
                print(f"  ...processed {i + 1}/{n} samples")
        all_actions = np.concatenate(all_actions, axis=0)  # [N * seq_length, action_dim]

        self.mean = all_actions.mean(axis=0)
        self.std = all_actions.std(axis=0) + 1e-6  # avoid divide-by-zero on constant dims

        print(f"Action mean: {self.mean}")
        print(f"Action std:  {self.std}")
        return self

    def normalize(self, actions):
        """actions: numpy array or torch tensor, last dim = action_dim."""
        return (actions - self.mean) / self.std

    def denormalize(self, actions):
        """Inverse of normalize(). actions: numpy array or torch tensor."""
        return actions * self.std + self.mean

    def save(self, path='action_stats.npz'):
        np.savez(path, mean=self.mean, std=self.std)
        print(f"Saved action normalization stats to {path}")

    @classmethod
    def load(cls, path='action_stats.npz'):
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Could not find {path}. Run train.py first so it can fit and save "
                f"the action normalization stats before running simulation.py."
            )
        data = np.load(path)
        return cls(mean=data['mean'], std=data['std'])