"""
PyTorch Dataset for the phase-conditioned diffusion-correction policy.

Builds fixed-length training windows from one (or more) masked episode(s),
combining four data sources that have each been built in earlier pipeline
stages:
  - RGB frames        (sam2_frames/<scene>_cycle{N}/00000.jpg, ...)
  - SAM2 object masks  (sam2_pipeline_out/<scene>/cycle{N}_masks/masks/00000.npy)
  - End-effector pose  (transformed/tcp_base.npy via rh20t_loader.load_tcp)
  - Phase label         (pre_contact / grasping / post_contact, via phase_segmentation.py)

ACTION REPRESENTATION: 7D end-effector pose (xyz + quaternion), NOT joint
angles and NOT including gripper width. Chosen because (a) it matches
DemoDiffusion's task-space retargeting design directly, (b) RH20T's
tcp_base.npy already provides this format with no conversion, and (c) it's
robot-agnostic, which matters since training data (RH20T) and any later
PyBullet testing use different physical/simulated robots.

WINDOWING: fixed-length chunks of WINDOW_LEN frames (default 16) with stride
WINDOW_STRIDE (default 8, i.e. 50% overlap) within each cycle. This is
standard for diffusion policies, which denoise a FIXED-SIZE action tensor --
unlike variable-length full-cycle sequences (this dataset's cycles range from
~90 to ~450 frames), fixed windows need no padding/truncation logic and match
how Diffusion Policy / DemoDiffusion themselves are trained on short chunks.

CONDITIONING: each window is conditioned on (a) the RGB frame + mask at the
window's first timestep, encoded into a feature vector, and (b) a phase label
(pre_contact=0, grasping=1, post_contact=2) -- this directly reflects the
hybrid architecture's design: phase-conditioned correction, not a single
phase-agnostic model, since pooling all phases together would defeat the
entire point of testing the phase-aware mechanism this project is built
around.

NOTE ON SCALE: with only ~7 detected cycles across 3 real episodes, this
dataset will produce a small number of windows (tens, not thousands) even
with overlap. This is intentional for a first debugging-oriented run, NOT
sufficient for a network to learn anything generalizable -- see project
history for why training-data scale matters for the actual research claim.
This module exists to test pipeline MECHANICS (do tensors flow correctly
end-to-end), not to produce a trained model that generalizes.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image

from rh20t_loader import SceneInfo, load_tcp, get_primary_serial
from phase_segmentation import segment_scene, PhaseSegmentation


PHASE_TO_INT = {"pre_contact": 0, "grasping": 1, "post_contact": 2}


@dataclass
class CycleData:
    """Everything needed to build training windows from one masked cycle."""
    scene_name: str
    cycle_idx: int
    frames_dir: Path          # e.g. sam2_pipeline_out/<scene>/cycle0_frames
    masks_dir: Path           # e.g. sam2_pipeline_out/<scene>/cycle0_masks/masks
    actions: np.ndarray       # (T, 7) xyz+quat, ALIGNED to this cycle's frame indices
    phase_per_frame: np.ndarray  # (T,) int, one of PHASE_TO_INT's values


def _quat_xyzw_to_array(tcp_entry) -> np.ndarray:
    """tcp_base.npy stores tcp as a flat (7,) array already (xyz + quat) --
    this just validates shape rather than re-deriving anything."""
    arr = np.asarray(tcp_entry["tcp"], dtype=np.float32)
    if arr.shape != (7,):
        raise ValueError(f"Expected tcp shape (7,), got {arr.shape}")
    return arr


def build_cycle_data(
    scene: SceneInfo,
    cycle_idx: int,
    frames_dir: Path,
    masks_dir: Path,
) -> Optional[CycleData]:
    """
    Aligns TCP pose + phase label onto the actual extracted frame indices for
    one cycle. frames_dir/masks_dir are assumed already produced by
    extract_frames.py / sam2_track_episode.py (re-indexed from 0 within the
    cycle), so this function's job is just building the (action, phase)
    arrays that line up 1:1 with those frame indices.
    """
    n_frames = len(list(frames_dir.glob("*.jpg")))
    if n_frames == 0:
        return None

    seg_result = segment_scene(scene)
    if seg_result is None:
        return None
    signal, seg = seg_result

    mask = seg.cycle_index == cycle_idx
    if not mask.any():
        return None
    cycle_ts = seg.timestamps_ms[mask]
    cycle_phase_labels = seg.phase[mask]

    tcp = load_tcp(scene, base_frame=True)
    if tcp is None:
        return None
    serial = get_primary_serial(scene, tcp)
    tcp_entries = tcp[serial]
    tcp_ts = np.array([e["timestamp"] for e in tcp_entries], dtype=np.float64)
    tcp_poses = np.stack([_quat_xyzw_to_array(e) for e in tcp_entries])

    # The cycle's force-torque timestamps and its actual video frame count
    # may not be 1:1 -- resample both TCP pose and phase label onto n_frames
    # evenly-spaced points across the cycle's real time span, matching how
    # extract_frames.py / batch_mask_scene.py already mapped force-torque
    # cycle boundaries onto real video frame indices.
    cycle_t_start, cycle_t_end = cycle_ts[0], cycle_ts[-1]
    frame_query_ts = np.linspace(cycle_t_start, cycle_t_end, n_frames)

    actions = np.stack([
        np.interp(frame_query_ts, tcp_ts, tcp_poses[:, d]) for d in range(7)
    ], axis=1).astype(np.float32)

    # Nearest-neighbor for phase label (it's categorical, can't interpolate)
    nearest_idx = np.searchsorted(cycle_ts, frame_query_ts, side="left")
    nearest_idx = np.clip(nearest_idx, 0, len(cycle_ts) - 1)
    phase_per_frame = np.array(
        [PHASE_TO_INT[cycle_phase_labels[i]] for i in nearest_idx], dtype=np.int64
    )

    return CycleData(
        scene_name=scene.name,
        cycle_idx=cycle_idx,
        frames_dir=frames_dir,
        masks_dir=masks_dir,
        actions=actions,
        phase_per_frame=phase_per_frame,
    )


class DiffusionCorrectionDataset(Dataset):
    """
    Yields fixed-length training windows: (rgb_t0, mask_t0, phase_id, actions_window).

    rgb_t0, mask_t0: the FIRST frame's image/mask in the window (used as the
        conditioning observation -- matches DemoDiffusion's "condition on
        current observation" design, not a full video of frames).
    phase_id: int in {0,1,2}, the window's dominant phase (mode across the window).
    actions_window: (window_len, 7) float32, the ground-truth pose sequence
        the diffusion model learns to denoise toward.
    """

    def __init__(
        self,
        cycles: list[CycleData],
        window_len: int = 16,
        window_stride: int = 8,
        image_size: int = 128,
    ):
        self.window_len = window_len
        self.window_stride = window_stride
        self.image_size = image_size
        self.windows = []  # list of (cycle_idx_into_self.cycles, start_frame)
        self.cycles = cycles

        for ci, cycle in enumerate(cycles):
            n_frames = len(cycle.phase_per_frame)
            if n_frames < window_len:
                continue  # cycle too short for even one window
            for start in range(0, n_frames - window_len + 1, window_stride):
                self.windows.append((ci, start))

    def __len__(self):
        return len(self.windows)

    def _load_rgb(self, frames_dir: Path, frame_idx: int) -> torch.Tensor:
        path = frames_dir / f"{frame_idx:05d}.jpg"
        img = Image.open(path).convert("RGB").resize((self.image_size, self.image_size))
        arr = np.asarray(img, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1)  # (3, H, W)

    def _load_mask(self, masks_dir: Path, frame_idx: int) -> torch.Tensor:
        """Loads the saved {obj_id: bool mask} dict and unions all objects
        into ONE combined binary mask -- for this debugging-scale run we
        treat 'all tracked objects' as one foreground region rather than
        handling per-object identity (see project history: cross-cycle
        object-ID consistency was explicitly deferred as out of scope)."""
        path = masks_dir / f"{frame_idx:05d}.npy"
        masks_by_obj = np.load(path, allow_pickle=True).item()
        combined = None
        for m in masks_by_obj.values():
            combined = m.copy() if combined is None else (combined | m)
        if combined is None:
            combined = np.zeros((self.image_size, self.image_size), dtype=bool)
        mask_img = Image.fromarray(combined.astype(np.uint8) * 255).resize(
            (self.image_size, self.image_size), resample=Image.NEAREST
        )
        arr = (np.asarray(mask_img, dtype=np.float32) / 255.0)
        return torch.from_numpy(arr).unsqueeze(0)  # (1, H, W)

    def __getitem__(self, idx):
        ci, start = self.windows[idx]
        cycle = self.cycles[ci]
        end = start + self.window_len

        rgb_t0 = self._load_rgb(cycle.frames_dir, start)
        mask_t0 = self._load_mask(cycle.masks_dir, start)

        window_phases = cycle.phase_per_frame[start:end]
        phase_id = int(np.bincount(window_phases).argmax())  # mode

        actions_window = torch.from_numpy(cycle.actions[start:end].copy())

        return {
            "rgb": rgb_t0,
            "mask": mask_t0,
            "phase_id": torch.tensor(phase_id, dtype=torch.long),
            "actions": actions_window,
        }


def discover_masked_cycles(
    scene: SceneInfo,
    pipeline_out_root: Path,
) -> list[CycleData]:
    """
    Scans pipeline_out_root/<scene.name>/cycle{N}_frames + cycle{N}_masks/masks
    for every cycle that has BOTH frames and masks present, and builds
    CycleData for each. Cycles missing either (e.g. one that failed during
    batch_mask_scene.py) are skipped with a printed warning rather than
    crashing the whole dataset build.
    """
    scene_out_dir = pipeline_out_root / scene.name
    if not scene_out_dir.exists():
        print(f"No pipeline output found for {scene.name} at {scene_out_dir}")
        return []

    cycles = []
    cycle_dirs = sorted(scene_out_dir.glob("cycle*_frames"))
    for frames_dir in cycle_dirs:
        # "cycle3_frames" -> 3
        cycle_idx = int(frames_dir.name.replace("cycle", "").replace("_frames", ""))
        masks_dir = scene_out_dir / f"cycle{cycle_idx}_masks" / "masks"
        if not masks_dir.exists():
            print(f"  cycle {cycle_idx}: frames exist but no masks dir found, skipping.")
            continue

        cycle_data = build_cycle_data(scene, cycle_idx, frames_dir, masks_dir)
        if cycle_data is None:
            print(f"  cycle {cycle_idx}: could not build training data, skipping.")
            continue
        cycles.append(cycle_data)
        print(f"  cycle {cycle_idx}: {len(cycle_data.phase_per_frame)} frames ready")

    return cycles