import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset
import cv2


class RH20TStackingDataset(Dataset):
    def __init__(self, root_dir='stacking_dataset', seq_length=16, transform=None, max_videos=None):
        """
        Args:
            root_dir (str): Path to the dataset folder.
            seq_length (int): Number of future action steps to predict.
            transform (callable, optional): Optional transform to be applied on a sample.
            max_videos (int, optional): If set, caps how many video_* folders
                are used (sorted by name). Default None = use all available
                folders. This replaces the old hardcoded [:3] slice, which
                was only ever meant as a quick MVP limit and is no longer
                appropriate now that more demonstrations (video_0..video_65,
                including pick-and-place-at-various-locations data, not just
                stacking) are available. More positional variety across
                videos is specifically what teaches the model to ground
                actions in vision instead of memorizing a few fixed
                trajectory shapes.

        Note: the parsing logic here (timestamp alignment, TCP/gripper
        extraction) was already correct in the original file and is kept
        as-is. The bugs were downstream in train.py/model.py/simulation.py
        (normalization, frozen backbones, diffusion math), not here.
        """
        self.root_dir = root_dir
        self.seq_length = seq_length
        self.transform = transform
        self.samples = []

        video_folders = sorted(glob.glob(os.path.join(root_dir, 'video_*')))
        if max_videos is not None:
            video_folders = video_folders[:max_videos]
        print(f"Dataset Initializing: Using {len(video_folders)} video folders.")

        skipped_no_cam = []
        skipped_missing_files = []
        skipped_too_short = []

        for v_folder in video_folders:
            cam_folders = glob.glob(os.path.join(v_folder, 'cam_*'))
            if not cam_folders:
                skipped_no_cam.append(v_folder)
                continue
            cam_folder = cam_folders[0]

            video_path = os.path.join(cam_folder, 'color.mp4')
            cam_timestamps_path = os.path.join(cam_folder, 'timestamps.npy')

            tcp_path = os.path.join(v_folder, 'transformed', 'tcp_base.npy')
            gripper_path = os.path.join(v_folder, 'transformed', 'gripper.npy')

            if not all(os.path.exists(p) for p in [video_path, cam_timestamps_path, tcp_path, gripper_path]):
                skipped_missing_files.append(v_folder)
                continue

            cam_times = np.load(cam_timestamps_path, allow_pickle=True).item()['color']
            cam_serial = os.path.basename(cam_folder).split('_')[1]

            tcp_dict_full = np.load(tcp_path, allow_pickle=True).item()
            gripper_dict_full = np.load(gripper_path, allow_pickle=True).item()

            tcp_dict = {int(item['timestamp']): item['tcp'] for item in tcp_dict_full[cam_serial]}
            gripper_dict = {int(k): v for k, v in gripper_dict_full[cam_serial].items()}

            tcp_times = np.array(list(tcp_dict.keys()))
            gripper_times = np.array(list(gripper_dict.keys()))

            cap = cv2.VideoCapture(video_path)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()

            max_start_idx = frame_count - self.seq_length
            if max_start_idx <= 0:
                skipped_too_short.append(v_folder)
                continue

            for start_idx in range(0, max_start_idx, 5):
                self.samples.append({
                    'video_path': video_path,
                    'start_idx': start_idx,
                    'cam_times': cam_times,
                    'tcp_dict': tcp_dict,
                    'gripper_dict': gripper_dict,
                    'tcp_times': tcp_times,
                    'gripper_times': gripper_times
                })

        print(f"Dataset Ready: Compiled {len(self.samples)} trajectory chunks from "
              f"{len(video_folders) - len(skipped_no_cam) - len(skipped_missing_files) - len(skipped_too_short)} "
              f"usable videos (out of {len(video_folders)} found).")

        if skipped_no_cam or skipped_missing_files or skipped_too_short:
            print("Some video folders were skipped:")
            if skipped_no_cam:
                print(f"  - {len(skipped_no_cam)} folder(s) had no cam_* subfolder: "
                      f"{[os.path.basename(f) for f in skipped_no_cam[:10]]}"
                      f"{' ...' if len(skipped_no_cam) > 10 else ''}")
            if skipped_missing_files:
                print(f"  - {len(skipped_missing_files)} folder(s) were missing color.mp4 / "
                      f"timestamps.npy / tcp_base.npy / gripper.npy: "
                      f"{[os.path.basename(f) for f in skipped_missing_files[:10]]}"
                      f"{' ...' if len(skipped_missing_files) > 10 else ''}")
            if skipped_too_short:
                print(f"  - {len(skipped_too_short)} folder(s) had fewer frames than "
                      f"seq_length={self.seq_length}: "
                      f"{[os.path.basename(f) for f in skipped_too_short[:10]]}"
                      f"{' ...' if len(skipped_too_short) > 10 else ''}")
            print("  Worth checking these manually if the skip count is larger than expected.")

        # Calibrated for the larger multi-video dataset (video_0..video_65,
        # mixing stacking and pick-and-place-elsewhere demos). At the old
        # 3-video / 427-sample scale, <50 meant something was badly wrong.
        # At this scale, a healthy run should land in the thousands; a
        # count far below that despite ~66 source videos likely means many
        # got silently skipped above, or videos are short.
        EXPECTED_MIN_SAMPLES = 1000
        if len(self.samples) < EXPECTED_MIN_SAMPLES:
            print(
                f"WARNING: only {len(self.samples)} samples total from {len(video_folders)} video "
                f"folders. That's lower than expected for this many videos -- check the skip "
                f"reasons above before assuming the dataset is simply small."
            )

    def __len__(self):
        return len(self.samples)

    def _find_closest_value(self, target_time, times_array, data_dict, max_delta_warn=50):
        idx = (np.abs(times_array - target_time)).argmin()
        closest_time = times_array[idx]
        delta = abs(int(closest_time) - int(target_time))
        if delta > max_delta_warn:
            # Timestamps are usually in ms; a gap this large means the
            # aligned action label may not actually correspond to this frame.
            print(f"  [warn] timestamp alignment gap = {delta} (target={target_time}, matched={closest_time})")
        return data_dict[closest_time]

    def get_actions_only(self, idx):
        """
        Lightweight accessor that returns ONLY the action sequence for a
        sample, without decoding any video frames. Used by
        ActionNormalizer.fit() so computing dataset-wide mean/std doesn't
        require decoding tens of thousands of video frames just to read
        an 8-dim action vector -- at 60+ source videos / thousands of
        windowed samples, calling the full __getitem__ for this would be
        needlessly slow.
        """
        sample = self.samples[idx]
        action_seq = []
        for offset in range(self.seq_length):
            frame_idx = sample['start_idx'] + offset
            target_time = sample['cam_times'][frame_idx]

            tcp_val = self._find_closest_value(target_time, sample['tcp_times'], sample['tcp_dict'])
            gripper_val = self._find_closest_value(target_time, sample['gripper_times'], sample['gripper_dict'])

            gripper_width = float(gripper_val['gripper_info'][0])

            action = np.concatenate([tcp_val, [gripper_width]])
            action_seq.append(action)

        return np.array(action_seq, dtype=np.float32)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        cap = cv2.VideoCapture(sample['video_path'])
        past_frames = []
        start_read = max(0, sample['start_idx'] - 15)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_read)
        for i in range(start_read, sample['start_idx'] + 1):
            ret, frame = cap.read()
            if not ret:
                frame = np.zeros((360, 640, 3), dtype=np.uint8)
            else:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            past_frames.append(frame)
        cap.release()

        while len(past_frames) < 16:
            past_frames.insert(0, past_frames[0])

        action_seq = self.get_actions_only(idx)

        video_seq = np.stack(past_frames)  # [16, 360, 640, 3]
        frame = past_frames[-1]

        image_tensor = torch.from_numpy(frame).permute(2, 0, 1).float() / 255.0
        video_tensor = torch.from_numpy(video_seq).permute(0, 3, 1, 2).float() / 255.0
        action_tensor = torch.from_numpy(action_seq)

        if self.transform:
            image_tensor = self.transform(image_tensor)

        return image_tensor, video_tensor, action_tensor


if __name__ == "__main__":
    print("Testing Dataset Loader...")
    dataset = RH20TStackingDataset()
    if len(dataset) > 0:
        img, video, actions = dataset[0]
        print("Success! First sample loaded.")
        print(f"Image Tensor Shape: {img.shape}")
        print(f"Video Tensor Shape: {video.shape}")
        print(f"Action Trajectory Shape: {actions.shape} (Should be [16, 8])")
        print(f"Sample action[0]: {actions[0].numpy()}")
        print(f"Sample action[-1]: {actions[-1].numpy()}")
    else:
        print("No samples found.")