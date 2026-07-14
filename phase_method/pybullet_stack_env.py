"""
PyBullet stacking environment, built to produce observations in the SAME
format the trained diffusion-correction policy expects: an RGB image and a
binary foreground mask, both square and resizable to the model's --image_size.

WHY THIS EXISTS: testing the trained policy's pipeline MECHANICS (does
inference run, do shapes line up, does a predicted action move the gripper
toward something sane) in a controllable simulated environment, as a
debugging step -- NOT a claim that real-to-sim transfer should work well.
RH20T (real camera footage) and PyBullet (synthetic rendering) are different
visual domains; a policy trained on one has no guarantee of working on the
other regardless of how correct the mechanics are. This is a sanity-check
exercise, not a generalization test.

ROBOT: franka_panda/panda.urdf (bundled in pybullet_data), NOT
kuka_iiwa/kuka_with_gripper2.sdf. The kuka+gripper combination was tried
first and abandoned after extensive direct testing surfaced compounding
issues specific to that model: an identity-quaternion "straight down"
orientation was unreachable (joint-limit-violating) across the ENTIRE
intended tabletop workspace regardless of base position, rest pose, or
motor force, and even after finding a working orientation, the gripper's
fingertip links collided with the ground plane mid-swing for any reasonable
table height. Panda is the standard, well-tested choice for exactly this
use case across the PyBullet robotics community, has an integrated gripper
(not a bolted-on attachment), and was confirmed via direct workspace sweep
to have a reliable reachable region using its own NATURAL orientation
(found via position-only IK) at x in [0.25, 0.4], y in [-0.15, 0.15], any
reasonable z -- this is the region blocks are placed in below.

SEGMENTATION: each block is its own free-floating URDF body, so PyBullet's
getCameraImage segmentation buffer naturally assigns one body unique id per
block with no extra masking logic needed (confirmed in earlier testing).

Usage (as a library, not a CLI):
    from pybullet_stack_env import PyBulletStackEnv
    env = PyBulletStackEnv(n_blocks=5, gui=True)
    obs = env.reset()
    action = np.array([0.3, 0.0, 0.15, *env.default_orientation])
    obs, info = env.step(action)
    env.close()
"""

from __future__ import annotations

import numpy as np


class PyBulletStackEnv:
    EE_LINK_INDEX = 11
    N_ARM_JOINTS = 7
    FINGER_JOINT_INDICES = (9, 10)
    FINGER_OPEN = 0.04
    FINGER_CLOSED = 0.0

    REST_POSE = [0.0, -0.3, 0.0, -2.2, 0.0, 2.0, np.pi / 4]

    def __init__(
        self,
        n_blocks: int = 5,
        gui: bool = False,
        image_size: int = 256,
        block_half_extent: float = 0.02,
        seed: int = 0,
        block_region_xy_min: tuple = (0.25, -0.15),
        block_region_xy_max: tuple = (0.35, 0.15),
    ):
        import pybullet as p
        import pybullet_data

        self.p = p
        self.n_blocks = n_blocks
        self.image_size = image_size
        self.block_half_extent = block_half_extent
        self._rng = np.random.default_rng(seed)
        self._pybullet_data_path = pybullet_data.getDataPath()
        # Defaults match the CONFIRMED-reachable workspace region (see module
        # docstring). Overridable for diagnostics -- e.g. testing whether a
        # trained policy's predictions are sane RELATIVE TO ITS OWN predicted
        # region, isolating coordinate-frame offset from genuine prediction
        # quality.
        self.block_region_xy_min = block_region_xy_min
        self.block_region_xy_max = block_region_xy_max

        self.client = p.connect(p.GUI if gui else p.DIRECT)
        p.setAdditionalSearchPath(self._pybullet_data_path)
        p.setGravity(0, 0, -9.8)

        self._build_camera()
        self.robot_id = None
        self.block_ids = []
        self.plane_id = None
        self.default_orientation = None

        self._arm_lower_limits = []
        self._arm_upper_limits = []
        self._arm_joint_ranges = []

    def _build_camera(self):
        p = self.p
        self.view_matrix = p.computeViewMatrix(
            cameraEyePosition=[0.6, 0.0, 0.5],
            cameraTargetPosition=[0.3, 0.0, 0.0],
            cameraUpVector=[0, 0, 1],
        )
        self.proj_matrix = p.computeProjectionMatrixFOV(
            fov=60, aspect=1.0, nearVal=0.05, farVal=2.0
        )

    def reset(self):
        p = self.p
        p.resetSimulation()
        p.setGravity(0, 0, -9.8)

        self.plane_id = p.loadURDF("plane.urdf")
        self.robot_id = p.loadURDF(
            "franka_panda/panda.urdf", basePosition=[0, 0, 0], useFixedBase=True
        )

        self._arm_lower_limits = []
        self._arm_upper_limits = []
        self._arm_joint_ranges = []
        for j in range(self.N_ARM_JOINTS):
            info = p.getJointInfo(self.robot_id, j)
            lower, upper = info[8], info[9]
            self._arm_lower_limits.append(lower)
            self._arm_upper_limits.append(upper)
            self._arm_joint_ranges.append(upper - lower)

        for j in range(self.N_ARM_JOINTS):
            p.resetJointState(self.robot_id, j, self.REST_POSE[j])
        ee_state = p.getLinkState(self.robot_id, self.EE_LINK_INDEX)
        self.default_orientation = np.array(ee_state[1], dtype=np.float32)

        for fj in self.FINGER_JOINT_INDICES:
            p.resetJointState(self.robot_id, fj, self.FINGER_OPEN)

        self.block_ids = []
        placed_xy = []
        for _ in range(self.n_blocks):
            for _try in range(50):
                xy = self._rng.uniform(self.block_region_xy_min, self.block_region_xy_max)
                if all(np.linalg.norm(xy - p_xy) > 0.05 for p_xy in placed_xy):
                    break
            placed_xy.append(xy)

            half = self.block_half_extent
            col_shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=[half] * 3)
            vis_shape = p.createVisualShape(
                p.GEOM_BOX, halfExtents=[half] * 3,
                rgbaColor=[*self._rng.uniform(0.3, 0.9, 3), 1.0],
            )
            body_id = p.createMultiBody(
                baseMass=0.05,
                baseCollisionShapeIndex=col_shape,
                baseVisualShapeIndex=vis_shape,
                basePosition=[xy[0], xy[1], half + 0.001],
            )
            self.block_ids.append(body_id)

        for _ in range(50):
            p.stepSimulation()

        return self._get_obs()

    def _get_obs(self):
        p = self.p
        w = h = self.image_size
        _, _, rgba, _, seg = p.getCameraImage(
            width=w, height=h,
            viewMatrix=self.view_matrix, projectionMatrix=self.proj_matrix,
            renderer=p.ER_TINY_RENDERER,
        )
        rgb = np.reshape(rgba, (h, w, 4))[:, :, :3].astype(np.uint8)
        seg_arr = np.reshape(seg, (h, w))
        mask = np.isin(seg_arr, self.block_ids)
        return {"rgb": rgb, "mask": mask}

    def get_ee_pose(self) -> np.ndarray:
        """Returns the gripper's pose as (xyz + quaternion), the SAME 7D
        representation the policy was trained to predict."""
        p = self.p
        state = p.getLinkState(self.robot_id, self.EE_LINK_INDEX)
        pos, orn = state[0], state[1]
        return np.array([*pos, *orn], dtype=np.float32)

    def is_touching_any_block(self) -> bool:
        """True if the robot is currently in contact with any tracked
        block, per the most recent stepSimulation() call."""
        for block_id in self.block_ids:
            if len(self.p.getContactPoints(bodyA=self.robot_id, bodyB=block_id)) > 0:
                return True
        return False

    def set_gripper(self, fraction_open: float, n_sim_steps: int = 20):
        """fraction_open: 0.0 = fully closed, 1.0 = fully open."""
        p = self.p
        width = self.FINGER_CLOSED + fraction_open * (self.FINGER_OPEN - self.FINGER_CLOSED)
        for fj in self.FINGER_JOINT_INDICES:
            p.setJointMotorControl2(
                self.robot_id, fj, p.POSITION_CONTROL, targetPosition=width, force=20.0
            )
        for _ in range(n_sim_steps):
            p.stepSimulation()

    def step(self, target_pose: np.ndarray, max_force: float = 200.0, n_sim_steps: int = 60):
        """
        Moves the gripper toward target_pose (xyz + quaternion) using
        inverse kinematics + position control, then steps physics forward.
        target_pose: (7,) array, [x, y, z, qx, qy, qz, qw]
        """
        p = self.p
        target_pos = target_pose[:3].tolist()
        target_orn = target_pose[3:7].tolist()

        joint_targets = p.calculateInverseKinematics(
            self.robot_id, self.EE_LINK_INDEX, target_pos, target_orn,
            lowerLimits=self._arm_lower_limits,
            upperLimits=self._arm_upper_limits,
            jointRanges=self._arm_joint_ranges,
            restPoses=self.REST_POSE,
            maxNumIterations=200, residualThreshold=1e-5,
        )

        for j in range(self.N_ARM_JOINTS):
            p.setJointMotorControl2(
                self.robot_id, j, p.POSITION_CONTROL,
                targetPosition=joint_targets[j], force=max_force,
            )

        for _ in range(n_sim_steps):
            p.stepSimulation()

        obs = self._get_obs()
        info = {"ee_pose": self.get_ee_pose()}
        return obs, info

    def close(self):
        self.p.disconnect(self.client)