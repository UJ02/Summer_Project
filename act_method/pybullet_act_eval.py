"""
pybullet_act_eval.py

Loads a trained ACT checkpoint and runs closed-loop inference on a
simulated 7DOF Franka Panda arm in PyBullet, attempting to pick up a
cube placed in front of it.

IMPORTANT CAVEAT (read before interpreting results):
This is a PLUMBING/SANITY-CHECK test, not a real evaluation of policy
quality. The policy was trained on 23 real-world episodes with real
cameras (cam_wrist, cam_high) on an unknown real robot. This script:
  - Uses a DIFFERENT robot (Franka Panda) than whatever recorded the
    RH20T data.
  - Uses APPROXIMATE simulated camera views that will NOT match the
    real camera intrinsics/extrinsics/lighting the policy trained on.
  - Has no guarantee the coordinate frame conventions match exactly.
So: failure to pick up the cube here does NOT necessarily mean the
policy is bad. Success would be a good sign, but the real test is
deploying on your actual robot with its actual cameras. Use this
mainly to confirm the inference pipeline runs without errors and
produces qualitatively sane-looking motion.

Requirements:
    pip install pybullet

USAGE:
    python pybullet_act_eval.py --ckpt_dir act_checkpoints --ckpt_name policy_epoch_100_seed_0.ckpt --act_dir act
"""

import argparse
import os
import pickle
import sys
import time

import numpy as np
import pybullet as p
import pybullet_data


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--act_dir", default="act", help="Path to the act repo (for importing policy.py, constants.py).")
    ap.add_argument("--ckpt_dir", required=True, help="Directory containing the checkpoint and dataset_stats.pkl.")
    ap.add_argument("--ckpt_name", required=True, help="Checkpoint filename, e.g. policy_epoch_100_seed_0.ckpt")
    ap.add_argument("--task_name", default="sim_pick_place_task", help="Task name matching constants.py entry.")
    ap.add_argument("--max_steps", type=int, default=300, help="Max simulation steps to run.")
    ap.add_argument("--gripper_max_width_m", type=float, default=0.04,
                     help="Max per-finger opening (meters) for Panda gripper, used to map gripper_norm [0,1] to finger joint targets.")
    ap.add_argument("--cam_img_size", type=int, default=224, help="Rendered camera image size (square).")
    return ap.parse_args()


def build_view_matrix_from_pose(pos, orn_quat, forward_axis=(0, 0, 1), up_axis=(0, -1, 0)):
    """Builds a PyBullet view matrix for a camera at `pos` with orientation `orn_quat`,
    looking along the gripper's forward_axis (in the link's local frame)."""
    rot_matrix = np.array(p.getMatrixFromQuaternion(orn_quat)).reshape(3, 3)
    forward_world = rot_matrix @ np.array(forward_axis)
    up_world = rot_matrix @ np.array(up_axis)
    target = np.array(pos) + forward_world * 0.3
    view_matrix = p.computeViewMatrix(cameraEyePosition=pos, cameraTargetPosition=target, cameraUpVector=up_world)
    return view_matrix


def get_camera_image(view_matrix, proj_matrix, img_size):
    _, _, rgb, _, _ = p.getCameraImage(
        width=img_size, height=img_size,
        viewMatrix=view_matrix, projectionMatrix=proj_matrix,
        renderer=p.ER_BULLET_HARDWARE_OPENGL,
    )
    rgb = np.reshape(rgb, (img_size, img_size, 4))[:, :, :3].astype(np.uint8)
    return rgb


def main():
    args = parse_args()

    # --- Import ACT policy code from the act repo ---
    sys.path.insert(0, os.path.abspath(args.act_dir))
    sys.path.insert(0, os.path.join(os.path.abspath(args.act_dir), "detr"))

    # WORKAROUND: ACTPolicy's internal model builder (detr/main.py) calls its
    # own argparse.parse_args() directly against sys.argv, independent of our
    # own argument parsing above. Since our script's real CLI args don't match
    # what that inner parser requires, we override sys.argv with dummy values
    # satisfying its required flags before importing/constructing the policy.
    sys.argv = [
        sys.argv[0],
        "--ckpt_dir", args.ckpt_dir,
        "--policy_class", "ACT",
        "--task_name", args.task_name,
        "--seed", "0",
        "--num_epochs", "1",
    ]

    from policy import ACTPolicy
    from constants import SIM_TASK_CONFIGS

    task_config = SIM_TASK_CONFIGS[args.task_name]
    camera_names = task_config["camera_names"]  # e.g. ['cam_wrist', 'cam_high']
    print(f"Camera order expected by policy: {camera_names}")

    # --- Load dataset stats (normalization) ---
    stats_path = os.path.join(args.ckpt_dir, "dataset_stats.pkl")
    if not os.path.exists(stats_path):
        print(f"[ERROR] {stats_path} not found. This is written once training completes at least one "
              f"checkpoint save. If missing, training may not have progressed far enough yet.")
        sys.exit(1)
    with open(stats_path, "rb") as f:
        stats = pickle.load(f)

    pre_process = lambda s_qpos: (s_qpos - stats["qpos_mean"]) / stats["qpos_std"]
    post_process = lambda a: a * stats["action_std"] + stats["action_mean"]

    # --- Build and load the policy ---
    policy_config = {
        "lr": 1e-5, "num_queries": 100, "kl_weight": 10, "hidden_dim": 512,
        "dim_feedforward": 3200, "lr_backbone": 1e-5, "backbone": "resnet18",
        "enc_layers": 4, "dec_layers": 7, "nheads": 8, "camera_names": camera_names,
    }
    policy = ACTPolicy(policy_config)
    ckpt_path = os.path.join(args.ckpt_dir, args.ckpt_name)
    print(f"Loading checkpoint: {ckpt_path}")
    loading_status = policy.load_state_dict(torch_load_cpu_or_cuda(ckpt_path))
    print(loading_status)
    policy.cuda()
    policy.eval()

    # --- Set up PyBullet simulation ---
    p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.loadURDF("plane.urdf")
    table_id = p.loadURDF("table/table.urdf", basePosition=[0.5, 0, -0.63])
    robot_id = p.loadURDF("franka_panda/panda.urdf", basePosition=[0, 0, 0], useFixedBase=True)

    # Cube placed "in front of" the robot
    cube_half_extent = 0.02
    cube_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[cube_half_extent]*3)
    cube_vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[cube_half_extent]*3, rgbaColor=[0.8, 0.2, 0.2, 1])
    cube_id = p.createMultiBody(baseMass=0.05, baseCollisionShapeIndex=cube_col,
                                 baseVisualShapeIndex=cube_vis, basePosition=[0.5, 0.0, 0.02])

    # Panda joint indices: 0-6 are arm joints, 9 and 10 are the two finger joints (standard pybullet panda URDF)
    arm_joint_indices = list(range(7))
    finger_joint_indices = [9, 10]
    ee_link_index = 11  # panda_hand link, standard index in pybullet's franka_panda/panda.urdf

    # Reset to a reasonable home pose
    home_positions = [0, -0.4, 0, -2.0, 0, 1.6, 0.8]
    for i, joint_idx in enumerate(arm_joint_indices):
        p.resetJointState(robot_id, joint_idx, home_positions[i])
    for finger_idx in finger_joint_indices:
        p.resetJointState(robot_id, finger_idx, args.gripper_max_width_m)  # start open

    # Static "cam_high" camera: fixed overhead-ish view of the table
    static_view_matrix = p.computeViewMatrix(
        cameraEyePosition=[0.9, 0.0, 0.6],
        cameraTargetPosition=[0.5, 0.0, 0.0],
        cameraUpVector=[0, 0, 1],
    )
    proj_matrix = p.computeProjectionMatrixFOV(fov=60, aspect=1.0, nearVal=0.01, farVal=3.0)

    print("\nStarting closed-loop inference. This is a sanity check, not a real evaluation (see script docstring).\n")

    for step in range(args.max_steps):
        # --- Get current end-effector pose (our qpos representation) ---
        link_state = p.getLinkState(robot_id, ee_link_index)
        ee_pos = link_state[0]
        ee_orn = link_state[1]  # quaternion (x, y, z, w) - matches our training data's convention

        finger_pos = p.getJointState(robot_id, finger_joint_indices[0])[0]
        gripper_norm = np.clip(finger_pos / args.gripper_max_width_m, 0.0, 1.0)

        qpos_raw = np.array(list(ee_pos) + list(ee_orn) + [gripper_norm], dtype=np.float32)
        qpos_normalized = pre_process(qpos_raw)
        qpos_tensor = torch_from_numpy_cuda(qpos_normalized)

        # --- Render camera images in the SAME order as camera_names ---
        cam_images = []
        for cam_name in camera_names:
            if cam_name == "cam_wrist" or "wrist" in cam_name:
                view_matrix = build_view_matrix_from_pose(ee_pos, ee_orn)
            else:
                view_matrix = static_view_matrix
            img = get_camera_image(view_matrix, proj_matrix, args.cam_img_size)
            cam_images.append(img)
        images_tensor = torch_images_to_tensor_cuda(cam_images)

        # --- Policy inference (no temporal aggregation - just take first predicted action) ---
        import torch
        with torch.inference_mode():
            all_actions = policy(qpos_tensor, images_tensor)
            raw_action = all_actions[:, 0]

        raw_action_np = raw_action.squeeze(0).cpu().numpy()
        action = post_process(raw_action_np)  # [x, y, z, qx, qy, qz, qw, gripper_norm]

        target_pos = action[0:3]
        target_orn = action[3:7]
        target_gripper_norm = np.clip(action[7], 0.0, 1.0)

        # --- Solve IK for the arm joints ---
        joint_targets = p.calculateInverseKinematics(
            robot_id, ee_link_index, target_pos, target_orn,
            maxNumIterations=100, residualThreshold=1e-4,
        )
        for i, joint_idx in enumerate(arm_joint_indices):
            p.setJointMotorControl2(robot_id, joint_idx, p.POSITION_CONTROL,
                                     targetPosition=joint_targets[i], force=200)

        target_finger_pos = target_gripper_norm * args.gripper_max_width_m
        for finger_idx in finger_joint_indices:
            p.setJointMotorControl2(robot_id, finger_idx, p.POSITION_CONTROL,
                                     targetPosition=target_finger_pos, force=50)

        p.stepSimulation()
        time.sleep(1.0 / 60.0)

        if step % 20 == 0:
            cube_pos, _ = p.getBasePositionAndOrientation(cube_id)
            print(f"Step {step}: target_pos={np.round(target_pos, 3)}, "
                  f"gripper_norm={target_gripper_norm:.2f}, cube_z={cube_pos[2]:.3f}")

    cube_pos, _ = p.getBasePositionAndOrientation(cube_id)
    lifted = cube_pos[2] > 0.05  # arbitrary threshold above table surface
    print(f"\nFinal cube height: {cube_pos[2]:.3f} m")
    print(f"Cube appears {'LIFTED' if lifted else 'NOT clearly lifted'} (rough heuristic, verify visually in the GUI).")
    print("\nRemember: this is a sanity check on a different robot/cameras than training data.")
    print("Real evaluation should happen on your actual robot hardware.")

    input("\nPress Enter to close the simulation window...")
    p.disconnect()


def torch_load_cpu_or_cuda(path):
    import torch
    return torch.load(path, map_location="cuda" if torch.cuda.is_available() else "cpu")


def torch_from_numpy_cuda(arr):
    import torch
    return torch.from_numpy(arr).float().cuda().unsqueeze(0)


def torch_images_to_tensor_cuda(cam_images):
    import torch
    imgs = np.stack(cam_images, axis=0)  # (num_cams, H, W, 3)
    imgs = torch.from_numpy(imgs).float().cuda() / 255.0
    imgs = imgs.permute(0, 3, 1, 2)  # (num_cams, 3, H, W)
    imgs = imgs.unsqueeze(0)  # (1, num_cams, 3, H, W)
    return imgs


if __name__ == "__main__":
    main()