import pybullet as p
import pybullet_data

"""
Run this standalone on your machine (same environment as simulation.py) to
see EXACTLY which link index corresponds to which named link/joint in your
specific panda.urdf. This settles the "is link 11 really the end effector"
question with certainty instead of guessing from a comment that was never
actually verified.

Why this matters: PyBullet's calculateInverseKinematics solves for whatever
link index you pass it. If end_effector_link_idx=11 is actually a wrist
link or an intermediate joint rather than the true gripper/grasp-point
link, IK will correctly position THAT link at the target -- but the actual
gripper fingers will end up offset and likely at the wrong orientation
relative to what you intended, which would look exactly like "upside down
end effector" or general orientation/position mismatch even with perfectly
correct target_pos/target_orn inputs.
"""

physicsClient = p.connect(p.DIRECT)  # no GUI needed just to inspect the URDF
p.setAdditionalSearchPath(pybullet_data.getDataPath())

robotId = p.loadURDF("franka_panda/panda.urdf", useFixedBase=True, basePosition=[0, 0, 0])

num_joints = p.getNumJoints(robotId)
print(f"Total joints/links reported by getNumJoints(): {num_joints}\n")

print(f"{'Index':<6} {'Joint Name':<30} {'Link Name':<30} {'Joint Type':<12}")
print("-" * 80)

JOINT_TYPE_NAMES = {
    p.JOINT_REVOLUTE: "REVOLUTE",
    p.JOINT_PRISMATIC: "PRISMATIC",
    p.JOINT_SPHERICAL: "SPHERICAL",
    p.JOINT_PLANAR: "PLANAR",
    p.JOINT_FIXED: "FIXED",
}

for i in range(num_joints):
    info = p.getJointInfo(robotId, i)
    joint_index = info[0]
    joint_name = info[1].decode('utf-8')
    joint_type = JOINT_TYPE_NAMES.get(info[2], str(info[2]))
    link_name = info[12].decode('utf-8')
    print(f"{joint_index:<6} {joint_name:<30} {link_name:<30} {joint_type:<12}")

print("\n" + "=" * 80)
print("WHAT TO LOOK FOR:")
print("  - The link whose name suggests it's the actual gripper/TCP point")
print("    (commonly named something like 'panda_hand', 'panda_grasptarget',")
print("    'panda_hand_tcp', or similar -- the EXACT name depends on which")
print("    panda.urdf version pybullet_data ships).")
print("  - That link's INDEX (leftmost column) is what end_effector_link_idx")
print("    in simulation.py should actually be set to.")
print("  - Also note: arm_joint_indices = [0,1,2,3,4,5,6] assumes the first")
print("    7 joints (index 0-6) are the 7 revolute arm joints, and indices")
print("    9/10 are the two gripper finger joints (used elsewhere in")
print("    simulation.py for gripper control). Confirm both assumptions")
print("    against the actual table above -- if joint numbering differs")
print("    even slightly, gripper open/close commands could also be")
print("    targeting the wrong joints.")
print("=" * 80)

p.disconnect()