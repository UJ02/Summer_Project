"""
rh20t_to_act_hdf5.py  (v2 - no rh20t_api / calib dependency)

Converts a single RH20T-style scene folder (as you have it, e.g.
"video_9_Place_the_block_on_the_scale") into the HDF5 episode format
expected by the original ACT repo (tonyzhaozh/act).

This version reads the raw files directly instead of going through
rh20t_api, since your scene folders don't include a calib/ directory
and don't need one: transformed/tcp_base.npy is already expressed in
the robot's base coordinate frame, and ACT trains on raw RGB pixels,
not calibrated point clouds.

Expected input layout (per scene folder):
    <scene_dir>/
        cam_<serial>/color.mp4
        cam_<serial>/timestamps.npy
        transformed/tcp_base.npy
        transformed/gripper.npy

ACT's expected output schema per episode (episode_N.hdf5):
    /observations/qpos          [T, 8]       float64
    /observations/qvel          [T, 8]       float64
    /observations/images/<cam>  [T, H, W, 3] uint8   (one per requested camera)
    /action                     [T, 8]       float64
    attrs['sim'] = False

State vector (robot-agnostic, works for any arm/DOF count):
    qpos[t] = [tcp_x, tcp_y, tcp_z, quat_x, quat_y, quat_z, quat_w, gripper_width]

The PRIMARY camera's timestamps drive the episode's frame rate; all
other requested cameras and the robot state are nearest-neighbor
matched to each primary-camera timestamp. action[t] = qpos[t+1]
(last frame dropped, standard "next state as action" convention).

USAGE:
    python rh20t_to_act_hdf5.py ^
        --scene_dir "stacking_dataset\\video_9_Place_the_block_on_the_scale" ^
        --out_dir act_data\\pick_place_task ^
        --episode_idx 9 ^
        --primary_cam 036422060909 ^
        --extra_cams 038522062288 ^
        --cam_names cam_high cam_wrist ^
        --resize 640 480 ^
        --downsample_hz 10 ^
        --gripper_max_width 110.0

NOTE: primary_cam MUST be the camera serial that actually appears as a
key in transformed/tcp_base.npy and transformed/gripper.npy (run
--debug first to see which serial that is) -- robot state in this
dataset is only time-aligned to ONE specific camera, not a free choice.
Run preview_cameras.py to see what that camera's view looks like, and
pick your --extra_cams (e.g. a wrist cam) from the remaining serials.

IMPORTANT - VERIFY BEFORE BULK CONVERSION:
This script makes an assumption about tcp_base.npy / gripper.npy
structure based on RH20T's documented format:
    tcp_base.npy -> {serial: [{"timestamp": int, "tcp": (7,) array, ...}, ...]}
    gripper.npy  -> {serial: {timestamp: {"gripper_command": (3,), "gripper_info": (3,)}}}
Run this script with --debug on ONE episode first to print the raw
structure and confirm these assumptions before converting your full
dataset. If your dict structure differs, adjust load_tcp_base() /
load_gripper() below accordingly.
"""

import argparse
import os
import sys
import glob

import cv2
import h5py
import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description="Convert a raw RH20T scene folder to ACT HDF5 format.")
    p.add_argument("--scene_dir", required=True, help="Path to a single scene folder.")
    p.add_argument("--out_dir", default=None, help="Output directory for episode_N.hdf5 files. Required unless --debug.")
    p.add_argument("--episode_idx", type=int, default=None, help="Episode index for the output filename. Required unless --debug.")
    p.add_argument("--primary_cam", default=None,
                    help="Serial of the camera whose timestamps define the episode's frame rate (e.g. static/overhead cam). Required unless --debug.")
    p.add_argument("--extra_cams", nargs="*", default=[],
                    help="Serials of additional cameras to include (e.g. wrist cam), nearest-matched to primary_cam's timestamps.")
    p.add_argument("--cam_names", nargs="*", default=None,
                    help="Friendly names for ALL cameras in order: [primary_cam] + extra_cams, e.g. cam_high cam_wrist. Required unless --debug.")
    p.add_argument("--resize", nargs=2, type=int, default=[640, 480], help="Resize images to WIDTH HEIGHT.")
    p.add_argument("--downsample_hz", type=float, default=10.0, help="Target sampling rate in Hz.")
    p.add_argument("--gripper_max_width", type=float, default=110.0,
                    help="Max raw gripper_info[0] value observed for this gripper hardware, used to "
                         "normalize gripper width to [0,1]. NOTE: this is NOT meters - RH20T's raw "
                         "gripper_info values are on a hardware-specific scale (observed range ~3-109 "
                         "for this dataset's gripper). Default of 110 is calibrated from actual data; "
                         "override if you see values consistently near/above this ceiling in --debug output.")
    p.add_argument("--debug", action="store_true", help="Print raw npy structure and exit (no conversion).")
    return p.parse_args()


def load_tcp_base(scene_dir):
    path = os.path.join(scene_dir, "transformed", "tcp_base.npy")
    data = np.load(path, allow_pickle=True).item()
    return data


def load_gripper(scene_dir):
    path = os.path.join(scene_dir, "transformed", "gripper.npy")
    data = np.load(path, allow_pickle=True).item()
    return data


def load_timestamps_raw(ts_path):
    """Loads timestamps.npy and returns the raw unwrapped object (could be
    a dict, list, or plain array depending on how it was pickled)."""
    raw = np.load(ts_path, allow_pickle=True)
    if raw.shape == ():  # 0-d object array wrapping a single Python object
        return raw.item()
    return raw


def load_timestamps(ts_path, stream="color"):
    """
    Loads a cam_*/timestamps.npy file. Actual observed structure:
        {"color": [ts_0, ts_1, ...], "depth": [ts_0, ts_1, ...]}
    Returns a 1D int64 array of timestamps for the requested stream
    (default "color", which is what we use for RGB frame alignment).
    """
    raw = load_timestamps_raw(ts_path)

    if isinstance(raw, dict) and stream in raw:
        return np.array(raw[stream], dtype=np.int64)

    # Fallback for other possible structures, just in case.
    if isinstance(raw, dict):
        keys_sorted = sorted(raw.keys())
        first_val = raw[keys_sorted[0]]
        if isinstance(first_val, dict):
            tskey = "timestamp" if "timestamp" in first_val else next(iter(first_val))
            return np.array([raw[k][tskey] for k in keys_sorted], dtype=np.int64)
        else:
            return np.array([raw[k] for k in keys_sorted], dtype=np.int64)

    raw = np.asarray(raw)
    if raw.dtype == object:
        first = raw.flat[0]
        if isinstance(first, dict):
            key = "timestamp" if "timestamp" in first else next(iter(first))
            return np.array([entry[key] for entry in raw], dtype=np.int64)
        else:
            return np.array([int(x) for x in raw], dtype=np.int64)
    return raw.astype(np.int64)


def nearest_index(sorted_timestamps, query_ts):
    """Return index of the closest value in sorted_timestamps to query_ts."""
    idx = np.searchsorted(sorted_timestamps, query_ts)
    if idx == 0:
        return 0
    if idx == len(sorted_timestamps):
        return len(sorted_timestamps) - 1
    before = sorted_timestamps[idx - 1]
    after = sorted_timestamps[idx]
    return idx - 1 if (query_ts - before) <= (after - query_ts) else idx


def get_all_frames(video_path):
    cap = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def debug_print(scene_dir):
    tcp_data = load_tcp_base(scene_dir)
    gripper_data = load_gripper(scene_dir)

    print("=== tcp_base.npy ===")
    for serial, entries in tcp_data.items():
        print(f"serial={serial}, num_entries={len(entries)}")
        print("  sample entry:", entries[0] if len(entries) > 0 else None)
        break

    print("\n=== gripper.npy ===")
    for serial, ts_dict in gripper_data.items():
        print(f"serial={serial}, num_timestamps={len(ts_dict)}")
        first_ts = next(iter(ts_dict))
        print(f"  sample entry at ts={first_ts}:", ts_dict[first_ts])

        # Print the full range of gripper_info[0] and gripper_command[0]
        # across this scene, to calibrate normalization (min/max width).
        info_vals = []
        cmd_vals = []
        for ts, entry in ts_dict.items():
            try:
                info_vals.append(float(np.asarray(entry["gripper_info"]).flatten()[0]))
            except Exception:
                pass
            try:
                cmd_vals.append(float(np.asarray(entry["gripper_command"]).flatten()[0]))
            except Exception:
                pass
        if info_vals:
            print(f"  gripper_info[0] range across episode: min={min(info_vals):.4f}, max={max(info_vals):.4f}, "
                  f"unique_count={len(set(info_vals))}")
        if cmd_vals:
            print(f"  gripper_command[0] range across episode: min={min(cmd_vals):.4f}, max={max(cmd_vals):.4f}, "
                  f"unique_count={len(set(cmd_vals))}")
        break

    print("\n=== camera folders ===")
    for cam_dir in sorted(glob.glob(os.path.join(scene_dir, "cam_*"))):
        ts_path = os.path.join(cam_dir, "timestamps.npy")
        if os.path.exists(ts_path):
            raw = load_timestamps_raw(ts_path)
            if isinstance(raw, dict) and "color" in raw:
                n_color = len(raw["color"])
                n_depth = len(raw.get("depth", []))
                if n_color == 0:
                    print(f"{os.path.basename(cam_dir)}: EMPTY (0 color frames) - EXCLUDE this camera.")
                    continue
                ts = np.array(raw["color"], dtype=np.int64)
                print(f"{os.path.basename(cam_dir)}: color_frames={n_color}, depth_frames={n_depth}, "
                      f"range=[{ts.min()}, {ts.max()}]")
            else:
                try:
                    ts = load_timestamps(ts_path)
                    print(f"{os.path.basename(cam_dir)}: parsed timestamp range: [{ts.min()}, {ts.max()}], count={len(ts)}")
                except Exception as e:
                    print(f"{os.path.basename(cam_dir)}: [WARNING] could not parse timestamps: {e}")


def main():
    args = parse_args()

    if args.debug:
        debug_print(args.scene_dir)
        return

    missing = [name for name, val in [
        ("--out_dir", args.out_dir), ("--episode_idx", args.episode_idx),
        ("--primary_cam", args.primary_cam), ("--cam_names", args.cam_names),
    ] if val is None]
    if missing:
        print(f"[ERROR] Missing required arguments (not using --debug): {', '.join(missing)}")
        sys.exit(1)

    all_cam_serials = [args.primary_cam] + args.extra_cams
    if len(all_cam_serials) != len(args.cam_names):
        print("[ERROR] --cam_names count must match 1 (primary) + len(extra_cams).")
        sys.exit(1)

    os.makedirs(args.out_dir, exist_ok=True)
    W, H = args.resize

    tcp_data = load_tcp_base(args.scene_dir)
    gripper_data = load_gripper(args.scene_dir)

    if args.primary_cam not in tcp_data:
        print(f"[ERROR] primary_cam serial {args.primary_cam} not found in tcp_base.npy keys: {list(tcp_data.keys())}")
        sys.exit(1)

    tcp_entries = sorted(tcp_data[args.primary_cam], key=lambda e: e["timestamp"])
    tcp_timestamps = np.array([e["timestamp"] for e in tcp_entries])

    gripper_serial_data = gripper_data.get(args.primary_cam, None)
    if gripper_serial_data is None:
        print(f"[WARNING] primary_cam serial {args.primary_cam} not found in gripper.npy keys: {list(gripper_data.keys())}. Using 0.0 for gripper width.")
        gripper_timestamps = np.array([])
    else:
        gripper_timestamps = np.array(sorted(gripper_serial_data.keys()))

    primary_cam_dir = os.path.join(args.scene_dir, f"cam_{args.primary_cam}")
    primary_ts = load_timestamps(os.path.join(primary_cam_dir, "timestamps.npy"))
    primary_frames = get_all_frames(os.path.join(primary_cam_dir, "color.mp4"))
    if len(primary_frames) != len(primary_ts):
        print(f"[WARNING] Frame count ({len(primary_frames)}) != timestamp count ({len(primary_ts)}) for primary cam. Truncating to min.")
        n = min(len(primary_frames), len(primary_ts))
        primary_frames, primary_ts = primary_frames[:n], primary_ts[:n]

    extra_cam_data = {}
    for serial in args.extra_cams:
        cam_dir = os.path.join(args.scene_dir, f"cam_{serial}")
        ts = load_timestamps(os.path.join(cam_dir, "timestamps.npy"))
        frames = get_all_frames(os.path.join(cam_dir, "color.mp4"))
        n = min(len(frames), len(ts))
        extra_cam_data[serial] = (np.array(ts[:n]), frames[:n])

    interval_ms = int(1000.0 / args.downsample_hz)
    sel_indices = [0]
    for i in range(1, len(primary_ts)):
        if primary_ts[i] - primary_ts[sel_indices[-1]] >= interval_ms:
            sel_indices.append(i)

    print(f"Primary cam: {len(primary_ts)} raw frames -> {len(sel_indices)} after downsampling to {args.downsample_hz} Hz.")

    qpos_list = []
    images_per_cam = {name: [] for name in args.cam_names}

    for i in sel_indices:
        ts = primary_ts[i]

        tcp_idx = nearest_index(tcp_timestamps, ts)
        tcp_arr = np.asarray(tcp_entries[tcp_idx]["tcp"], dtype=np.float64).flatten()[:7]
        if tcp_arr.shape[0] != 7:
            print(f"[WARNING] Unexpected tcp shape at ts={ts}: {tcp_arr.shape}, skipping frame.")
            continue

        if len(gripper_timestamps) > 0:
            g_idx = nearest_index(gripper_timestamps, ts)
            g_ts = gripper_timestamps[g_idx]
            g_entry = gripper_serial_data[g_ts]
            try:
                gripper_width_raw = float(np.asarray(g_entry["gripper_info"]).flatten()[0])
            except Exception:
                gripper_width_raw = 0.0
        else:
            gripper_width_raw = 0.0
        gripper_norm = np.clip(gripper_width_raw / args.gripper_max_width, 0.0, 1.0)

        qpos = np.concatenate([tcp_arr, [gripper_norm]]).astype(np.float64)
        qpos_list.append(qpos)

        img = cv2.resize(primary_frames[i], (W, H))
        images_per_cam[args.cam_names[0]].append(img)

        for cam_idx, serial in enumerate(args.extra_cams):
            cam_name = args.cam_names[cam_idx + 1]
            ex_ts, ex_frames = extra_cam_data[serial]
            ex_idx = nearest_index(ex_ts, ts)
            img = cv2.resize(ex_frames[ex_idx], (W, H))
            images_per_cam[cam_name].append(img)

    if len(qpos_list) < 2:
        print("[ERROR] Fewer than 2 valid frames extracted. Aborting.")
        sys.exit(1)

    qpos_arr = np.stack(qpos_list, axis=0)
    obs_qpos = qpos_arr[:-1]
    action_arr = qpos_arr[1:]
    qvel_arr = np.zeros_like(obs_qpos)
    T = obs_qpos.shape[0]

    out_path = os.path.join(args.out_dir, f"episode_{args.episode_idx}.hdf5")
    print(f"Writing {out_path} with {T} timesteps, cameras: {args.cam_names}")
    with h5py.File(out_path, "w", rdcc_nbytes=1024 ** 2 * 2) as root:
        root.attrs["sim"] = False
        obs = root.create_group("observations")
        obs.create_dataset("qpos", data=obs_qpos)
        obs.create_dataset("qvel", data=qvel_arr)
        img_group = obs.create_group("images")
        for cam_name in args.cam_names:
            cam_imgs = np.stack(images_per_cam[cam_name][:-1], axis=0)
            img_group.create_dataset(
                cam_name, data=cam_imgs, dtype="uint8",
                chunks=(1, H, W, 3), compression="gzip", compression_opts=2,
            )
        root.create_dataset("action", data=action_arr)

    print("Done.")


if __name__ == "__main__":
    main()