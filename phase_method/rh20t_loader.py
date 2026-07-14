"""
RH20T scene loader.

Internally, each episode folder still has the standard RH20T structure
(metadata.json, transformed/*.npy, cam_<serial>/...) -- that part is untouched
RH20T format. The only difference in THIS dataset variant is the top-level
folder naming: episodes have been filtered/renamed into a flat folder per
task, with names like:

    stacking_dataset/
      video_0_Stack_the_blocks_in_a_vertical_line/
        metadata.json
        cam_<serial_number>/
          color.mp4
          timestamps.npy
        transformed/
          tcp.npy, tcp_base.npy, joint.npy, gripper.npy,
          force_torque.npy, force_torque_base.npy
        calib/                       (per-episode calibration, if present)
        pedal_command/ , robot_command/   (extra RH20T modalities, untouched)
      video_1_Stack_the_blocks_in_a_vertical_line/
      video_2_Some_Other_Task_Name/
      ...

i.e. folder name = "video_{index}_{Task_Name_With_Underscores}" rather than
RH20T's original "task_{task_id}_user_{user_id}_scene_{scene_id}_cfg_{cfg_id}".
There is no numeric task_id or user_id encoded here -- the task identity is the
name string itself (with underscores standing in for spaces), and the index is
just a per-task running counter, not a global scene id.

metadata.json keeps RH20T's original schema (rating 0-9, calib_quality, etc.):
  0 = robot failure / e-stop, 1 = task failure, 2-9 = completion quality (higher better).

This module does NOT require torch — it's pure numpy/json/cv2 so you can run the
inspector anywhere, including this sandbox, before moving to your GPU machine.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

# ---------------------------------------------------------------------------
# Folder-name parsing
# ---------------------------------------------------------------------------

# Matches: video_0_Stack_the_blocks_in_a_vertical_line_of_f
# group "index"     -> "0"
# group "task_name" -> "Stack_the_blocks_in_a_vertical_line_of_f"  (still underscored)
_SCENE_DIR_RE = re.compile(r"video_(?P<index>\d+)_(?P<task_name>.+)")


@dataclass
class SceneInfo:
    """Lightweight description of one episode folder, parsed from its name + metadata.json."""

    path: Path
    task_name: str                        # e.g. "Stack the blocks in a vertical line of f"
    index: str                            # the leading number in "video_{index}_..."
    rating: Optional[int] = None          # 0-9, see module docstring
    calib_quality: Optional[int] = None   # 0-5, lower is better; 0 = some cams uncalibrated
    cam_serials: list[str] = field(default_factory=list)
    raw_metadata: dict = field(default_factory=dict)

    @property
    def is_success(self) -> bool:
        """RH20T convention: rating 0 = e-stop/hard failure, 1 = task failure, 2-9 = success quality."""
        return self.rating is not None and self.rating >= 2

    @property
    def name(self) -> str:
        return self.path.name


def parse_scene_dirname(dirname: str) -> Optional[dict]:
    m = _SCENE_DIR_RE.match(dirname)
    if not m:
        return None
    return m.groupdict()


def normalize_task_name(raw_task_name: str) -> str:
    """'Stack_the_blocks_in_a_vertical_line_of_f' -> 'Stack the blocks in a vertical line of f'
    Useful for grouping/printing; the underscored form is kept as the dict key everywhere
    else so it round-trips cleanly back to folder names without surprises."""
    return raw_task_name.replace("_", " ").strip()


def load_scene_metadata(scene_path: Path) -> dict:
    meta_path = scene_path / "metadata.json"
    if not meta_path.exists():
        return {}
    with open(meta_path, "r") as f:
        return json.load(f)


def discover_scenes(
    dataset_root: Path,
    task_name_filter: Optional[list[str]] = None,
) -> list[SceneInfo]:
    """
    Walk a flat dataset folder (e.g. stacking_dataset/) and build a SceneInfo
    for every video_{index}_{Task_Name} directory found.

    task_name_filter: optional list of substrings to match against the folder's
    task name (case-insensitive). A scene is kept if ANY filter string appears
    in its task name. Pass None to keep everything found.

    Example:
        discover_scenes(root, task_name_filter=["Stack_the_blocks", "vertical_line"])
    """
    dataset_root = Path(dataset_root)
    if not dataset_root.exists():
        raise FileNotFoundError(f"dataset root does not exist: {dataset_root}")

    if task_name_filter is not None:
        task_name_filter = [f.lower() for f in task_name_filter]

    scenes = []
    for child in sorted(dataset_root.iterdir()):
        if not child.is_dir():
            continue
        parsed = parse_scene_dirname(child.name)
        if parsed is None:
            continue  # skip anything that isn't a video_{index}_{name} folder

        task_name = parsed["task_name"]
        if task_name_filter is not None:
            tn_lower = task_name.lower()
            if not any(f in tn_lower for f in task_name_filter):
                continue

        meta = load_scene_metadata(child)
        # Field names below are the documented metadata.json keys; some dumps of the
        # dataset have used slightly different casing/nesting across releases, so we
        # fall back gracefully instead of crashing on a single malformed scene.
        rating = meta.get("rating", meta.get("task_completion_rating"))
        calib_quality = meta.get("calib_quality", meta.get("calibration_quality"))

        cam_serials = [
            p.name.replace("cam_", "")
            for p in child.iterdir()
            if p.is_dir() and p.name.startswith("cam_")
        ]

        scenes.append(
            SceneInfo(
                path=child,
                task_name=task_name,
                index=parsed["index"],
                rating=rating,
                calib_quality=calib_quality,
                cam_serials=sorted(cam_serials),
                raw_metadata=meta,
            )
        )
    return scenes


# ---------------------------------------------------------------------------
# Per-modality loaders (transformed/*.npy)
# ---------------------------------------------------------------------------
# All of these files are saved with np.save(..., allow_pickle=True) since their
# payload is a dict, not a plain array -- hence allow_pickle=True throughout.

def _load_pickled_npy(path: Path):
    if not path.exists():
        return None
    return np.load(path, allow_pickle=True).item()


def load_tcp(scene: SceneInfo, base_frame: bool = True) -> Optional[dict]:
    """Returns {serial: [{"timestamp":int, "tcp": (7,) xyz+quat, "robot_ft": (6,)}]},
    SORTED by timestamp ascending (see load_force_torque docstring for why this
    sort is necessary on real data -- tcp.npy has the same list-of-dicts shape
    and has not been independently verified ordered, so sorting defensively)."""
    fname = "tcp_base.npy" if base_frame else "tcp.npy"
    raw = _load_pickled_npy(scene.path / "transformed" / fname)
    if raw is None:
        return None
    return {
        serial: sorted(entries, key=lambda e: e["timestamp"])
        for serial, entries in raw.items()
    }


def load_joint(scene: SceneInfo) -> Optional[dict]:
    """Returns {serial: {timestamp: joint_angle_array}}"""
    return _load_pickled_npy(scene.path / "transformed" / "joint.npy")


def load_gripper(scene: SceneInfo) -> Optional[dict]:
    """Returns {serial: {timestamp: {"gripper_command": (3,), "gripper_info": (3,)}}}
    gripper_info[0] = actual gripper width in mm (0-110)."""
    return _load_pickled_npy(scene.path / "transformed" / "gripper.npy")


def load_force_torque(scene: SceneInfo, base_frame: bool = True) -> Optional[dict]:
    """Returns {serial: [{"timestamp":int, "zeroed": (6,), "raw": (6,)}]}, SORTED
    by timestamp ascending.

    Confirmed on real data: entries in force_torque_base.npy are NOT guaranteed
    to be stored in chronological order (observed backward jumps in the raw
    on-disk list, including one that jumps all the way back to the episode's
    first timestamp). Any downstream code that assumes array-index order means
    time order will silently produce corrupted results (e.g. plotted lines
    jumping backward across the whole time axis) unless this is sorted first.
    "zeroed" is sensor-drift-corrected and what you almost always want.
    """
    fname = "force_torque_base.npy" if base_frame else "force_torque.npy"
    raw = _load_pickled_npy(scene.path / "transformed" / fname)
    if raw is None:
        return None
    return {
        serial: sorted(entries, key=lambda e: e["timestamp"])
        for serial, entries in raw.items()
    }


def load_cam_timestamps(scene: SceneInfo, serial: str, stream: str = "color") -> Optional[np.ndarray]:
    """Returns a 1D array of per-frame timestamps (ms) for one camera stream.

    On-disk reality (confirmed against real downloaded data, differs from the
    publicly documented schema): timestamps.npy is a 0-d object array wrapping
    a dict keyed by STREAM NAME, not by frame index or camera serial:

        {"color": [t0, t1, t2, ...], "depth": [t0, t1, t2, ...]}

    stream: which key to read -- "color" (default) or "depth". Falls back to
    whichever key is actually present if the requested one is missing, rather
    than failing outright, since not every scene necessarily has both streams.
    """
    ts_path = scene.path / f"cam_{serial}" / "timestamps.npy"
    if not ts_path.exists():
        return None

    arr = np.load(ts_path, allow_pickle=True)

    # Unwrap the 0-d object array wrapper.
    if isinstance(arr, np.ndarray) and arr.dtype == object and arr.shape == ():
        payload = arr.item()
    else:
        payload = arr

    if isinstance(payload, dict):
        if stream in payload:
            chosen = payload[stream]
        elif payload:
            # requested stream absent -- fall back to whatever's there instead of erroring
            chosen = next(iter(payload.values()))
        else:
            return None
        return np.asarray(chosen)

    # Already a flat array/list (covers the originally-documented plain-array case,
    # kept here so this function still works if some other config dumps it that way).
    return np.asarray(payload)


def get_primary_serial(scene: SceneInfo, modality_dict: dict) -> Optional[str]:
    """transformed/*.npy dicts are keyed by camera serial. There's usually one
    'primary' serial whose readings are the canonical robot-base-aligned stream
    (RH20T aligns all cams to base frame in the *_base.npy files, so any serial's
    entry in e.g. tcp_base.npy carries the same base-frame pose -- but the serial
    key still selects which camera's *timestamps* you're indexing against).
    This just returns the first serial present and warns if there's ambiguity upstream
    via the inspector script, rather than silently guessing for you in training code."""
    if not modality_dict:
        return None
    return sorted(modality_dict.keys())[0]