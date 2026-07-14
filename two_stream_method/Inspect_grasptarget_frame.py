import pybullet as p
import pybullet_data
import numpy as np

"""
Run this standalone on your machine. It settles the actual question with
certainty instead of relying on an assumed convention: WHICH local axis of
panda_grasptarget points "toward the object" when the gripper is genuinely
oriented to grasp something on the table from above?

Method: command the arm via IK to a known position with a target
orientation that, by basic geometric reasoning, SHOULD be pointing the
gripper straight down (fingers below, approaching the table from above) --
then read back the actual link orientation PyBullet reports, and check
which local axis (X, Y, or Z) is actually aligned with world -Z (down).
That tells us definitively which axis is the real "approach" axis for this
URDF, instead of assuming it like the previous analysis did.
"""

physicsClient = p.connect(p.DIRECT)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.81)

robotId = p.loadURDF("franka_panda/panda.urdf", useFixedBase=True, basePosition=[0, 0, 0])
rest_poses = [0, -0.785, 0, -2.356, 0, 1.571, 0.785]
for i in range(7):
    p.resetJointState(robotId, i, rest_poses[i])

end_effector_link_idx = 11  # panda_grasptarget, confirmed correct link index

# A "pointing straight down" orientation in world frame: this is the
# quaternion for a 180-degree rotation about the world X-axis starting
# from identity, which (for most robot end-effector conventions where
# identity faces +Z / "forward") points the end effector's forward axis
# toward world -Z (down). We don't need this to be perfect -- we just need
# the ARM to physically end up roughly pointing down so we can read off
# which local axis aligns with "down" in the result.
test_target_pos = [0.5, 0.0, 0.3]
test_target_orn = p.getQuaternionFromEuler([np.pi, 0, 0])  # roll 180 deg -- a common "point down" pose

arm_joint_indices = [0, 1, 2, 3, 4, 5, 6]
ik_solution = p.calculateInverseKinematics(robotId, end_effector_link_idx, test_target_pos, test_target_orn)

for i, joint_idx in enumerate(arm_joint_indices):
    p.resetJointState(robotId, joint_idx, ik_solution[i])

p.stepSimulation()

link_state = p.getLinkState(robotId, end_effector_link_idx, computeForwardKinematics=True)
actual_world_pos = link_state[4]
actual_world_orn = link_state[5]  # quaternion [x,y,z,w] of the link in world frame

print(f"Commanded IK target pos:  {test_target_pos}")
print(f"Actual link world pos:    {[round(v,3) for v in actual_world_pos]}")
print(f"Actual link world orn (x,y,z,w): {[round(v,3) for v in actual_world_orn]}")
print()

# Convert the actual world orientation into a rotation matrix and check
# which local axis (X, Y, or Z column) is most aligned with world -Z (down).
x, y, z, w = actual_world_orn
R = np.array([
    [1-2*(y*y+z*z), 2*(x*y-z*w),     2*(x*z+y*w)],
    [2*(x*y+z*w),   1-2*(x*x+z*z),   2*(y*z-x*w)],
    [2*(x*z-y*w),   2*(y*z+x*w),     1-2*(x*x+y*y)],
])
local_x_world = R[:, 0]
local_y_world = R[:, 1]
local_z_world = R[:, 2]

print(f"Local +X axis in world frame: {[round(v,3) for v in local_x_world]}")
print(f"Local +Y axis in world frame: {[round(v,3) for v in local_y_world]}")
print(f"Local +Z axis in world frame: {[round(v,3) for v in local_z_world]}")
print()

world_down = np.array([0, 0, -1.0])
alignments = {
    'local +X': np.dot(local_x_world, world_down),
    'local -X': np.dot(-local_x_world, world_down),
    'local +Y': np.dot(local_y_world, world_down),
    'local -Y': np.dot(-local_y_world, world_down),
    'local +Z': np.dot(local_z_world, world_down),
    'local -Z': np.dot(-local_z_world, world_down),
}
best_axis = max(alignments, key=alignments.get)

print("Alignment of each local axis direction with world DOWN (-Z), dot product (1.0 = perfect match):")
for name, score in sorted(alignments.items(), key=lambda kv: -kv[1]):
    print(f"  {name}: {score:+.3f}")
print()
print(f"=> panda_grasptarget's '{best_axis}' is the axis that points toward the table when grasping.")
print("If this is NOT 'local +Z' (what the previous analysis assumed), that explains why the")
print("'x' frame correction didn't fix the upside-down issue -- the correction needs to target")
print("whichever axis is printed above as the real approach direction.")

p.disconnect()