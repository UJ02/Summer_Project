"""
patch_act_repo.py

Automatically patches your local tonyzhaozh/act clone so it can train
on the converted RH20T pick-and-place data:

  1. Adds a 'sim_pick_place_task' entry to constants.py's SIM_TASK_CONFIGS
     (naming it "sim_*" avoids needing the aloha_scripts package, which
     isn't part of this repo).
  2. Fixes the hardcoded state_dim=14 (ALOHA bimanual assumption) to
     state_dim=8 (our single-arm xyz+quat+gripper state) in
     imitate_episodes.py.

Safe to re-run: it checks whether each patch is already applied before
making changes, so running it twice won't double-patch or error out.

USAGE:
    python patch_act_repo.py --act_dir act --num_episodes 23 --dataset_dir ..\\act_data\\pick_place_task
"""

import argparse
import os
import re
import sys


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--act_dir", required=True, help="Path to your cloned act repo folder.")
    p.add_argument("--num_episodes", type=int, required=True, help="Number of episode_*.hdf5 files (from renumber_episodes.py output).")
    p.add_argument("--dataset_dir", required=True, help="Path to the folder containing episode_*.hdf5, relative to act_dir (e.g. ..\\act_data\\pick_place_task).")
    p.add_argument("--episode_len", type=int, default=450, help="Upper bound on episode length (max timesteps across your episodes).")
    p.add_argument("--camera_names", nargs="+", default=["cam_wrist", "cam_high"])
    p.add_argument("--state_dim", type=int, default=8, help="Your qpos/action dimensionality.")
    return p.parse_args()


def patch_constants(constants_path, task_name, num_episodes, dataset_dir, episode_len, camera_names):
    with open(constants_path, "r") as f:
        content = f.read()

    if f"'{task_name}'" in content or f'"{task_name}"' in content:
        print(f"[SKIP] '{task_name}' already present in {constants_path}.")
        return

    dataset_dir_escaped = dataset_dir.replace("\\", "\\\\")
    cam_names_str = ", ".join(f"'{c}'" for c in camera_names)
    snippet = (
        f"\n\n# --- Added by patch_act_repo.py ---\n"
        f"SIM_TASK_CONFIGS['{task_name}'] = {{\n"
        f"    'dataset_dir': '{dataset_dir_escaped}',\n"
        f"    'num_episodes': {num_episodes},\n"
        f"    'episode_len': {episode_len},\n"
        f"    'camera_names': [{cam_names_str}]\n"
        f"}}\n"
    )

    with open(constants_path, "a") as f:
        f.write(snippet)
    print(f"[OK] Appended '{task_name}' config to {constants_path}.")


def patch_state_dim(imitate_episodes_path, state_dim):
    with open(imitate_episodes_path, "r") as f:
        content = f.read()

    already_patched = re.search(rf"state_dim\s*=\s*{state_dim}\b", content)
    if already_patched:
        print(f"[SKIP] state_dim already set to {state_dim} in {imitate_episodes_path}.")
        return

    new_content, n = re.subn(r"state_dim\s*=\s*14\b", f"state_dim = {state_dim}", content)
    if n == 0:
        print(f"[WARNING] Could not find 'state_dim = 14' in {imitate_episodes_path}.")
        print("The file may have changed upstream. Search for 'state_dim' manually and")
        print(f"set it to {state_dim} yourself.")
        return

    with open(imitate_episodes_path, "w") as f:
        f.write(new_content)
    print(f"[OK] Patched state_dim -> {state_dim} in {imitate_episodes_path} ({n} occurrence(s) replaced).")


def patch_variable_length_norm_stats(utils_path):
    """
    ACT's original get_norm_stats() uses torch.stack(), which requires
    every episode to have IDENTICAL length (true for ALOHA's fixed-length
    sim/real episodes, false for RH20T-derived episodes of varying
    length). This patches it to use torch.cat() instead, concatenating
    across all timesteps of all episodes rather than requiring equal
    episode lengths, and adjusts the mean/std dims accordingly.
    """
    with open(utils_path, "r") as f:
        content = f.read()

    if "torch.cat(all_qpos_data" in content:
        print(f"[SKIP] {utils_path} already patched for variable-length episodes.")
        return

    old_block = (
        "    all_qpos_data = torch.stack(all_qpos_data)\n"
        "    all_action_data = torch.stack(all_action_data)\n"
        "    all_action_data = all_action_data\n"
        "\n"
        "    # normalize action data\n"
        "    action_mean = all_action_data.mean(dim=[0, 1], keepdim=True)\n"
        "    action_std = all_action_data.std(dim=[0, 1], keepdim=True)\n"
        "    action_std = torch.clip(action_std, 1e-2, np.inf) # clipping\n"
        "\n"
        "    # normalize qpos data\n"
        "    qpos_mean = all_qpos_data.mean(dim=[0, 1], keepdim=True)\n"
        "    qpos_std = all_qpos_data.std(dim=[0, 1], keepdim=True)\n"
        "    qpos_std = torch.clip(qpos_std, 1e-2, np.inf) # clipping"
    )

    new_block = (
        "    # Patched for variable-length episodes: cat instead of stack,\n"
        "    # since episodes need not share the same number of timesteps.\n"
        "    all_qpos_data = torch.cat(all_qpos_data, dim=0)\n"
        "    all_action_data = torch.cat(all_action_data, dim=0)\n"
        "\n"
        "    # normalize action data\n"
        "    action_mean = all_action_data.mean(dim=[0], keepdim=True)\n"
        "    action_std = all_action_data.std(dim=[0], keepdim=True)\n"
        "    action_std = torch.clip(action_std, 1e-2, np.inf) # clipping\n"
        "\n"
        "    # normalize qpos data\n"
        "    qpos_mean = all_qpos_data.mean(dim=[0], keepdim=True)\n"
        "    qpos_std = all_qpos_data.std(dim=[0], keepdim=True)\n"
        "    qpos_std = torch.clip(qpos_std, 1e-2, np.inf) # clipping"
    )

    if old_block not in content:
        print(f"[WARNING] Could not find the expected get_norm_stats() block in {utils_path}.")
        print("The file may differ from what this script expects. Patch it manually:")
        print("  Replace torch.stack(...) with torch.cat(..., dim=0) for both all_qpos_data")
        print("  and all_action_data, and change mean/std dim=[0, 1] to dim=[0].")
        return

    new_content = content.replace(old_block, new_block)
    with open(utils_path, "w") as f:
        f.write(new_content)
    print(f"[OK] Patched get_norm_stats() in {utils_path} for variable-length episodes.")


def patch_fixed_length_padding(utils_path, imitate_episodes_path):
    """
    Even after the get_norm_stats fix, the DataLoader's default collate_fn
    still tries to torch.stack() per-sample padded_action/is_pad arrays,
    which are each padded to THEIR OWN episode's length. Different-length
    episodes in the same batch still fail to collate. This patches
    EpisodicDataset and load_data() to pad every episode to one shared
    max_episode_len instead, and updates imitate_episodes.py's load_data()
    call to pass episode_len through.
    """
    with open(utils_path, "r") as f:
        content = f.read()

    if "max_episode_len=max_episode_len" in content:
        print(f"[SKIP] {utils_path} already patched for fixed-length padding.")
    else:
        old_init = (
            "    def __init__(self, episode_ids, dataset_dir, camera_names, norm_stats):\n"
            "        super(EpisodicDataset).__init__()\n"
            "        self.episode_ids = episode_ids\n"
            "        self.dataset_dir = dataset_dir\n"
            "        self.camera_names = camera_names\n"
            "        self.norm_stats = norm_stats\n"
            "        self.is_sim = None\n"
            "        self.__getitem__(0) # initialize self.is_sim"
        )
        new_init = (
            "    def __init__(self, episode_ids, dataset_dir, camera_names, norm_stats, max_episode_len=None):\n"
            "        super(EpisodicDataset).__init__()\n"
            "        self.episode_ids = episode_ids\n"
            "        self.dataset_dir = dataset_dir\n"
            "        self.camera_names = camera_names\n"
            "        self.norm_stats = norm_stats\n"
            "        self.max_episode_len = max_episode_len  # patched: pad every episode to this shared length\n"
            "        self.is_sim = None\n"
            "        self.__getitem__(0) # initialize self.is_sim"
        )

        old_pad = (
            "        self.is_sim = is_sim\n"
            "        padded_action = np.zeros(original_action_shape, dtype=np.float32)\n"
            "        padded_action[:action_len] = action\n"
            "        is_pad = np.zeros(episode_len)\n"
            "        is_pad[action_len:] = 1"
        )
        new_pad = (
            "        self.is_sim = is_sim\n"
            "        pad_len = self.max_episode_len if self.max_episode_len is not None else episode_len\n"
            "        padded_shape = (pad_len,) + original_action_shape[1:]\n"
            "        padded_action = np.zeros(padded_shape, dtype=np.float32)\n"
            "        padded_action[:action_len] = action\n"
            "        is_pad = np.zeros(pad_len)\n"
            "        is_pad[action_len:] = 1"
        )

        old_load_data = (
            "def load_data(dataset_dir, num_episodes, camera_names, batch_size_train, batch_size_val):\n"
            "    print(f'\\nData from: {dataset_dir}\\n')\n"
            "    # obtain train test split\n"
            "    train_ratio = 0.8\n"
            "    shuffled_indices = np.random.permutation(num_episodes)\n"
            "    train_indices = shuffled_indices[:int(train_ratio * num_episodes)]\n"
            "    val_indices = shuffled_indices[int(train_ratio * num_episodes):]\n"
            "\n"
            "    # obtain normalization stats for qpos and action\n"
            "    norm_stats = get_norm_stats(dataset_dir, num_episodes)\n"
            "\n"
            "    # construct dataset and dataloader\n"
            "    train_dataset = EpisodicDataset(train_indices, dataset_dir, camera_names, norm_stats)\n"
            "    val_dataset = EpisodicDataset(val_indices, dataset_dir, camera_names, norm_stats)"
        )
        new_load_data = (
            "def load_data(dataset_dir, num_episodes, camera_names, batch_size_train, batch_size_val, max_episode_len=None):\n"
            "    print(f'\\nData from: {dataset_dir}\\n')\n"
            "    # obtain train test split\n"
            "    train_ratio = 0.8\n"
            "    shuffled_indices = np.random.permutation(num_episodes)\n"
            "    train_indices = shuffled_indices[:int(train_ratio * num_episodes)]\n"
            "    val_indices = shuffled_indices[int(train_ratio * num_episodes):]\n"
            "\n"
            "    # obtain normalization stats for qpos and action\n"
            "    norm_stats = get_norm_stats(dataset_dir, num_episodes)\n"
            "\n"
            "    # construct dataset and dataloader\n"
            "    train_dataset = EpisodicDataset(train_indices, dataset_dir, camera_names, norm_stats, max_episode_len=max_episode_len)\n"
            "    val_dataset = EpisodicDataset(val_indices, dataset_dir, camera_names, norm_stats, max_episode_len=max_episode_len)"
        )

        missing = []
        if old_init not in content:
            missing.append("EpisodicDataset.__init__")
        if old_pad not in content:
            missing.append("padding block in __getitem__")
        if old_load_data not in content:
            missing.append("load_data() definition")

        if missing:
            print(f"[WARNING] Could not find expected block(s) in {utils_path}: {missing}")
            print("File may differ from what this script expects. Patch manually - see script comments.")
        else:
            content = content.replace(old_init, new_init)
            content = content.replace(old_pad, new_pad)
            content = content.replace(old_load_data, new_load_data)
            with open(utils_path, "w") as f:
                f.write(content)
            print(f"[OK] Patched {utils_path} for fixed-length padding (EpisodicDataset + load_data).")

    # Now patch imitate_episodes.py's call site to pass max_episode_len=episode_len
    with open(imitate_episodes_path, "r") as f:
        ie_content = f.read()

    if "max_episode_len=episode_len" in ie_content:
        print(f"[SKIP] {imitate_episodes_path} already passes max_episode_len to load_data().")
        return

    old_call = "train_dataloader, val_dataloader, stats, _ = load_data(dataset_dir, num_episodes, camera_names, batch_size_train, batch_size_val)"
    new_call = "train_dataloader, val_dataloader, stats, _ = load_data(dataset_dir, num_episodes, camera_names, batch_size_train, batch_size_val, max_episode_len=episode_len)"

    if old_call not in ie_content:
        print(f"[WARNING] Could not find load_data() call in {imitate_episodes_path} to patch.")
        print("Patch manually: add max_episode_len=episode_len as an argument to the load_data(...) call.")
        return

    ie_content = ie_content.replace(old_call, new_call)
    with open(imitate_episodes_path, "w") as f:
        f.write(ie_content)
    print(f"[OK] Patched {imitate_episodes_path} to pass max_episode_len=episode_len to load_data().")


def patch_detr_vae_linears(detr_vae_path, state_dim):
    """
    DETRVAE.__init__ hardcodes FOUR separate nn.Linear(14, hidden_dim)
    layers (input_proj_robot_state x2, encoder_action_proj,
    encoder_joint_proj), completely ignoring the state_dim parameter
    that's passed into the constructor. This replaces all four literal
    occurrences to reference the state_dim parameter properly, so
    whatever value build() passes in actually takes effect.
    """
    with open(detr_vae_path, "r") as f:
        content = f.read()

    target = "nn.Linear(14, hidden_dim)"
    replacement = "nn.Linear(state_dim, hidden_dim)"

    count = content.count(target)
    if count == 0:
        if replacement in content:
            print(f"[SKIP] {detr_vae_path} already patched (no literal Linear(14, hidden_dim) found).")
        else:
            print(f"[WARNING] Could not find '{target}' in {detr_vae_path}. File may differ from expected.")
        return

    content = content.replace(target, replacement)
    with open(detr_vae_path, "w") as f:
        f.write(content)
    print(f"[OK] Patched {count} occurrence(s) of 'nn.Linear(14, hidden_dim)' -> 'nn.Linear(state_dim, hidden_dim)' in {detr_vae_path}.")


def patch_norm_stats_dtype(utils_path):
    """
    Our HDF5 files store qpos/action as float64 (unlike ACT's original
    float32 data). get_norm_stats() computes mean/std from this data
    without forcing float32, so norm_stats ends up float64. When later
    subtracted from an already-float32 tensor in EpisodicDataset,
    PyTorch silently upcasts the result to float64, which then collides
    with the model's float32 weights deep in the forward pass. This
    forces float32 right after concatenation, so everything downstream
    stays float32.
    """
    with open(utils_path, "r") as f:
        content = f.read()

    target = (
        "    all_qpos_data = torch.cat(all_qpos_data, dim=0)\n"
        "    all_action_data = torch.cat(all_action_data, dim=0)"
    )
    replacement = (
        "    all_qpos_data = torch.cat(all_qpos_data, dim=0).float()\n"
        "    all_action_data = torch.cat(all_action_data, dim=0).float()"
    )

    if replacement in content:
        print(f"[SKIP] {utils_path} already forces float32 in get_norm_stats.")
        return
    if target not in content:
        print(f"[WARNING] Could not find expected torch.cat lines in {utils_path} to patch dtype.")
        print("This patch depends on patch_variable_length_norm_stats having run first.")
        return

    content = content.replace(target, replacement)
    with open(utils_path, "w") as f:
        f.write(content)
    print(f"[OK] Patched {utils_path} to force float32 in get_norm_stats (prevents float64 contamination).")


def main():
    args = parse_args()

    constants_path = os.path.join(args.act_dir, "constants.py")
    imitate_episodes_path = os.path.join(args.act_dir, "imitate_episodes.py")
    utils_path = os.path.join(args.act_dir, "utils.py")
    detr_vae_path = os.path.join(args.act_dir, "detr", "models", "detr_vae.py")

    if not os.path.exists(constants_path):
        print(f"[ERROR] Not found: {constants_path}. Check --act_dir.")
        sys.exit(1)
    if not os.path.exists(imitate_episodes_path):
        print(f"[ERROR] Not found: {imitate_episodes_path}. Check --act_dir.")
        sys.exit(1)
    if not os.path.exists(utils_path):
        print(f"[ERROR] Not found: {utils_path}. Check --act_dir.")
        sys.exit(1)
    if not os.path.exists(detr_vae_path):
        print(f"[ERROR] Not found: {detr_vae_path}. Check --act_dir.")
        sys.exit(1)

    task_name = "sim_pick_place_task"

    patch_constants(constants_path, task_name, args.num_episodes, args.dataset_dir, args.episode_len, args.camera_names)
    patch_state_dim(imitate_episodes_path, args.state_dim)
    patch_state_dim(detr_vae_path, args.state_dim)  # fixes state_dim=14 local vars in build()/build_CNNMLP_model()
    patch_detr_vae_linears(detr_vae_path, args.state_dim)  # fixes hardcoded Linear(14,...) layers ignoring state_dim param
    patch_variable_length_norm_stats(utils_path)
    patch_norm_stats_dtype(utils_path)
    patch_fixed_length_padding(utils_path, imitate_episodes_path)

    print("\nDone. You can now train with:")
    print(f"  python imitate_episodes.py --task_name {task_name} --ckpt_dir ..\\act_checkpoints "
          f"--policy_class ACT --kl_weight 10 --chunk_size 100 --hidden_dim 512 --batch_size 4 "
          f"--dim_feedforward 3200 --num_epochs 3000 --lr 1e-5 --seed 0")


if __name__ == "__main__":
    main()