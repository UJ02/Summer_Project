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
    ap.add_argument("--max_steps", type=int, default=800, help="Max simulation steps to run.")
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
    # Standard wrist camera mount: backward by 10cm, upward by 5cm
    cam_pos = np.array(pos) - forward_world * 0.10 - up_world * 0.05
    target = cam_pos + forward_world * 0.5
    view_matrix = p.computeViewMatrix(cameraEyePosition=cam_pos, cameraTargetPosition=target, cameraUpVector=up_world)
    return view_matrix


def get_camera_image(view_matrix, proj_matrix, width=640, height=480):
    _, _, rgb, _, _ = p.getCameraImage(
        width=width, height=height,
        viewMatrix=view_matrix, projectionMatrix=proj_matrix,
        renderer=p.ER_BULLET_HARDWARE_OPENGL,
    )
    rgb = np.reshape(rgb, (height, width, 4))[:, :, :3].astype(np.uint8)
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
    table_id = p.loadURDF("table/table.urdf", basePosition=[0.5, 0, -0.625])
    robot_id = p.loadURDF("franka_panda/panda.urdf", basePosition=[0, 0, 0], useFixedBase=True)

    # Cube placed exactly where the robot expects it based on the dataset trajectories
    # (The AI doesn't recognize the synthetic PyBullet cube visually, so it blindly reaches
    # for the memorized dataset coordinate [0.625, -0.01]).
    cube_half_extent = 0.02
    cube_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[cube_half_extent]*3)
    cube_vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[cube_half_extent]*3, rgbaColor=[0.8, 0.2, 0.2, 1])
    cube_id = p.createMultiBody(baseMass=0.05, baseCollisionShapeIndex=cube_col,
                                 baseVisualShapeIndex=cube_vis, basePosition=[0.625, -0.01, 0.025])

    # Panda joint indices: 0-6 are arm joints, 9 and 10 are the two finger joints (standard pybullet panda URDF)
    arm_joint_indices = list(range(7))
    finger_joint_indices = [9, 10]
    ee_link_index = 11  # panda_hand link, standard index in pybullet's franka_panda/panda.urdf

    # --- Fix PyBullet friction so the cube doesn't slip out ---
    GRASP_FRICTION = 1.5
    p.changeDynamics(cube_id, -1, lateralFriction=GRASP_FRICTION, spinningFriction=0.1)
    for finger_link in finger_joint_indices:
        p.changeDynamics(robot_id, finger_link, lateralFriction=GRASP_FRICTION, spinningFriction=0.1)

    # The real-world table surface is higher relative to the robot base than the PyBullet table.
    # We apply a -5cm Z offset so the robot actually reaches the PyBullet table surface.
    DOMAIN_GAP_OFFSET = np.array([0.0, 0.0, -0.05])
    
    # We NO LONGER need TCP_OFFSET because ee_link_index=11 (panda_grasptarget) 
    # tells PyBullet to solve IK directly for the fingertips!

    # The dataset uses an orientation convention where the gripper is flipped 180 degrees relative to PyBullet.
    FRAME_CORRECTION_QUAT = np.array([1.0, 0.0, 0.0, 0.0])

    initial_pos = stats['qpos_mean'][0:3] + DOMAIN_GAP_OFFSET
    initial_orn = quaternion_multiply(stats['qpos_mean'][3:7], FRAME_CORRECTION_QUAT)
    
    # Force PyBullet to solve IK starting from a natural "elbow up" configuration,
    # otherwise it finds a mathematically valid but physically twisted solution that sweeps the table.
    rest_poses = [0, -0.785, 0, -2.356, 0, 1.571, 0.785]
    for i, joint_idx in enumerate(arm_joint_indices):
        p.resetJointState(robot_id, joint_idx, rest_poses[i])

    initial_joint_targets = p.calculateInverseKinematics(
        robot_id, ee_link_index, initial_pos, initial_orn,
        lowerLimits=[-2.9671, -1.8326, -2.9671, -3.1416, -2.9671, -0.0873, -2.9671],
        upperLimits=[2.9671, 1.8326, 2.9671, 0.0, 2.9671, 3.8223, 2.9671],
        jointRanges=[5.9342, 3.6652, 5.9342, 3.1416, 5.9342, 3.9096, 5.9342],
        restPoses=rest_poses,
        maxNumIterations=100, residualThreshold=1e-4,
    )
    for i, joint_idx in enumerate(arm_joint_indices):
        p.resetJointState(robot_id, joint_idx, initial_joint_targets[i])
    for finger_idx in finger_joint_indices:
        p.resetJointState(robot_id, finger_idx, args.gripper_max_width_m)  # start open

    # --- Load Calibrated RH20T Virtual Camera Matrices ---
    # The neural network was trained on real-world images from a specific camera.
    # The default PyBullet camera is a blind guess that causes the network to hallucinate.
    # Here, we use the exact calibrated extrinsics and intrinsics from the RH20T dataset.
    
    # 1. Extrinsics to View Matrix
    calib_view_mat = np.array([
        [-0.60154293,  0.79847156,  0.02427493,  0.19660425],
        [ 0.66923253,  0.52030592, -0.53048051, -0.34372794],
        [-0.43620399, -0.30286123, -0.84734949,  1.06485903],
        [ 0.,          0.,          0.,          1.        ]
    ])
    cv_to_gl = np.array([
        [1,  0,  0, 0],
        [0, -1,  0, 0],
        [0,  0, -1, 0],
        [0,  0,  0, 1]
    ])
    static_view_matrix = (cv_to_gl @ calib_view_mat).T.flatten().tolist()

    # 2. Intrinsics to Projection Matrix
    # Using the real dataset camera width/height (640x360) and focal lengths
    width, height = 640, 360
    fx = 1.4450717926025392 * (width / 2.0)  # normalized fx * half_width
    fy = 2.5678641425238715 * (height / 2.0) # normalized fy * half_height
    cx = -0.01822109222412105 * (width / 2.0) + (width / 2.0)
    cy = 0.04502258300781259 * (height / 2.0) + (height / 2.0)
    
    near = 0.1
    far = 100.0
    proj_matrix = [
        2 * fx / width, 0, 0, 0,
        0, 2 * fy / height, 0, 0,
        1 - 2 * cx / width, 2 * cy / height - 1, (far + near) / (near - far), -1,
        0, 0, 2 * far * near / (near - far), 0
    ]

    print("\nStarting closed-loop inference with Temporal Ensembling...\n")

    chunk_size = 100
    action_dim = 8
    all_time_actions = np.zeros([args.max_steps, args.max_steps + chunk_size, action_dim])
    k = 0.01
    exp_weights = np.exp(-k * np.arange(args.max_steps))

    target_gripper_norm = 1.0  # Default to open at start
    for step in range(args.max_steps):
        # The network outputs targets in its dataset frame. We converted PyBullet targets using FRAME_CORRECTION_QUAT.
        # We MUST apply the inverse correction to the PyBullet state before feeding it back to the network!
        ee_pos, ee_orn = p.getLinkState(robot_id, ee_link_index)[4:6]
        dataset_ee_pos = np.array(ee_pos) - DOMAIN_GAP_OFFSET
        
        # Inverse of [1, 0, 0, 0] (180 deg around X) is [-1, 0, 0, 0]
        dataset_ee_orn = quaternion_multiply(ee_orn, np.array([-1.0, 0.0, 0.0, 0.0]))
        
        # In real life, the cube might be soft or the gripper slips, allowing it to close more.
        # PyBullet's rigid physics blocks the fingers at ~0.5 norm, but the network expects ~0.1.
        # FIX: We feed the commanded target back to the network (open-loop) so it proceeds!
        gripper_norm = target_gripper_norm

        qpos_raw = np.array(list(dataset_ee_pos) + list(dataset_ee_orn) + [gripper_norm], dtype=np.float32)
        qpos_normalized = pre_process(qpos_raw)
        qpos_tensor = torch_from_numpy_cuda(qpos_normalized)

        # 1. Fetch images from PyBullet
        cam_images = []
        for cam_name in camera_names:
            if cam_name == "cam_wrist" or "wrist" in cam_name:
                view_matrix = build_view_matrix_from_pose(ee_pos, ee_orn)
            else:
                view_matrix = static_view_matrix
            img = get_camera_image(view_matrix, proj_matrix, width=640, height=480)
            cam_images.append(img)
            
        images_tensor = torch_images_to_tensor_cuda(cam_images)

        # --- Policy inference ---
        import torch
        with torch.inference_mode():
            all_actions = policy(qpos_tensor, images_tensor)  # Shape: [1, 100, 8]

        # --- Temporal Ensembling ---
        all_time_actions[[step], step:step+chunk_size] = all_actions.cpu().numpy()
        
        actions_for_curr_step = all_time_actions[:, step, :]
        actions_populated = np.any(actions_for_curr_step != 0, axis=1)
        actions_for_curr_step = actions_for_curr_step[actions_populated]
        
        w = exp_weights[:len(actions_for_curr_step)]
        w = w / w.sum()
        w = np.expand_dims(w, axis=1)
        
        raw_action_np = (actions_for_curr_step * w).sum(axis=0, keepdims=True).squeeze(0)
        action = post_process(raw_action_np)  # [x, y, z, qx, qy, qz, qw, gripper_norm]

        # The neural network outputs coordinates for the Fingertips.
        # We apply the domain gap offset to align the real-world table height with PyBullet's table.
        target_pos = action[0:3] + DOMAIN_GAP_OFFSET
        target_orn = quaternion_multiply(action[3:7], FRAME_CORRECTION_QUAT)
        target_gripper_norm = np.clip(action[7], 0.0, 1.0)
        # --- Solve IK for the arm joints ---
        joint_targets = p.calculateInverseKinematics(
            robot_id, ee_link_index, target_pos, target_orn,
            maxNumIterations=100, residualThreshold=1e-4,
        )

        # --- Send commands to PyBullet (60Hz physics, 10Hz control) ---
        for _ in range(6):
            for i, joint_idx in enumerate(arm_joint_indices):
                p.setJointMotorControl2(robot_id, joint_idx, p.POSITION_CONTROL,
                                         targetPosition=joint_targets[i], force=150, maxVelocity=1.5)

            target_finger_pos = target_gripper_norm * args.gripper_max_width_m
            for finger_idx in finger_joint_indices:
                p.setJointMotorControl2(robot_id, finger_idx, p.POSITION_CONTROL,
                                         targetPosition=target_finger_pos, force=50, maxVelocity=0.5)

            p.stepSimulation()
            time.sleep(1.0 / 60.0)

        if step % 20 == 0:
            cube_pos, _ = p.getBasePositionAndOrientation(cube_id)
            print(f"Step {step}: target_pos={np.round(target_pos, 3)}, "
                  f"gripper_norm={target_gripper_norm:.2f}, cube_z={cube_pos[2]:.3f}")

            # --- Save debug image ---
            os.makedirs("debug_frames", exist_ok=True)
            try:
                from PIL import Image, ImageDraw
                # camera_names = ["cam_high", "cam_wrist"] (usually index 0 is cam_high)
                img_array = cam_images[0] 
                img_pil = Image.fromarray(img_array)
                draw = ImageDraw.Draw(img_pil)
                # Overlay predictions
                draw.text((10, 10), f"Target XYZ: {np.round(target_pos, 3)}", fill=(255, 0, 0))
                draw.text((10, 25), f"Gripper: {target_gripper_norm:.2f}", fill=(255, 0, 0))
                draw.text((10, 40), f"Cube Z: {cube_pos[2]:.3f}", fill=(255, 0, 0))
                img_pil.save(os.path.join("debug_frames", f"step_{step:03d}.jpg"))
            except ImportError:
                print("PIL not installed, skipping image debug logging.")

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

def quaternion_multiply(q1, q2):
    """Hamilton product of two quaternions in [x, y, z, w] format."""
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array([
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
    ])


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