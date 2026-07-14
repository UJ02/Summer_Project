import pybullet as p
import pybullet_data
import time
import numpy as np
import cv2
import torch
import os

torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)

from model import TwoStreamDiT
from diffusion_schedule import DiffusionSchedule
from action_normalizer import ActionNormalizer

# ----------------------------------------------------------------------
# Setup
# ----------------------------------------------------------------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
TIMESTEPS = 100
ACTION_DIM = 8
SEQ_LENGTH = 16

print("Initializing Two-Stream DiT Model...")
model = TwoStreamDiT(action_dim=ACTION_DIM, seq_length=SEQ_LENGTH, freeze_backbones=True).to(device)
model.eval()

import glob
# Prefer the early-stopping "best" checkpoint (lowest training loss seen)
# over the periodic every-10-epoch snapshots. The best checkpoint isn't
# necessarily from the highest epoch number -- it's whichever epoch
# actually had the lowest loss, which is what train.py's early stopping
# tracks and saves separately as dit_checkpoint_best.pth.
if os.path.exists("dit_checkpoint_best.pth"):
    chosen_checkpoint = "dit_checkpoint_best.pth"
    model.load_state_dict(torch.load(chosen_checkpoint, map_location=device))
    print(f"Loaded trained DiT weights from {chosen_checkpoint} (best-loss checkpoint)!")
else:
    checkpoint_files = glob.glob("dit_checkpoint_epoch_*.pth")
    if checkpoint_files:
        chosen_checkpoint = max(checkpoint_files, key=lambda x: int(x.split('_')[-1].split('.')[0]))
        model.load_state_dict(torch.load(chosen_checkpoint, map_location=device))
        print(f"Loaded trained DiT weights from {chosen_checkpoint} (no best-checkpoint found, "
              f"using latest periodic checkpoint instead)!")
    else:
        print("Warning: No checkpoint found! Running with completely RANDOM weights!")

# Load the SAME normalization stats that were fit during training. Using
# different stats (or none) here than what training used means the model's
# normalized-space outputs get denormalized incorrectly -- this was one of
# the original bugs.
normalizer = ActionNormalizer.load('action_stats.npz')
action_mean = normalizer.mean.astype(np.float32)
action_std = normalizer.std.astype(np.float32)

# Same cosine schedule used in train.py -- sampling MUST use the schedule
# that matches how noise was added during training, or the reverse process
# solves the wrong equation.
schedule = DiffusionSchedule(timesteps=TIMESTEPS, schedule='cosine', device=device)

# ----------------------------------------------------------------------
# PyBullet environment
# ----------------------------------------------------------------------
physicsClient = p.connect(p.GUI)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.81)

print("Spawning 3D Environment...")
planeId = p.loadURDF("plane.urdf")
robotId = p.loadURDF("franka_panda/panda.urdf", useFixedBase=True, basePosition=[0, 0, 0])

rest_poses = [0, -0.785, 0, -2.356, 0, 1.571, 0.785]
for i in range(7):
    p.resetJointState(robotId, i, rest_poses[i])

tableId = p.loadURDF("table/table.urdf", [0.4, 0, -0.625])  # PyBullet table is 0.625m high

# --------------------------------------------------------------------------
# CUBE PLACEMENT
#
# This is the key grounding test: if the model is actually using vision
# (not just memorizing positions seen during training), predicted reach
# position should track wherever the cubes ACTUALLY are, even when moved
# away from their original spawn points. If predictions stay clustered
# near the OLD positions regardless of where cubes are now, that's real
# evidence of memorization rather than grounding -- much stronger evidence
# than anything we can get from loss curves alone.
#
# Two ways to test this:
#   1. RANDOMIZE_CUBE_POSITIONS = True: picks new random positions within
#      the workspace bounds every run, printed below so you can compare
#      predicted X/Y/Z against where cubes ACTUALLY are this run.
#   2. Manually edit CUBE_POSITIONS below to specific test coordinates if
#      you want a controlled, repeatable comparison across multiple runs.
#
# Workspace bounds below are loosely based on your training data's action
# stats (X mean~0.59 std~0.09, Y mean~0 std~0.086, table height ~0.05) --
# i.e. plausible positions a real demo cube could have been at, just
# different specific spots than your original fixed [0.45,0.0]/[0.45,0.1]/
# [0.55,0.05] spawn points.
# --------------------------------------------------------------------------
RANDOMIZE_CUBE_POSITIONS = True
CUBE_WORKSPACE_X_RANGE = (0.40, 0.75)
CUBE_WORKSPACE_Y_RANGE = (-0.25, 0.25)
CUBE_Z = 0.05
MIN_CUBE_SEPARATION = 0.08  # meters, avoid spawning cubes on top of each other

if RANDOMIZE_CUBE_POSITIONS:
    rng = np.random.default_rng()  # uses a fresh random seed each run
    cube_positions = []
    attempts = 0
    while len(cube_positions) < 3 and attempts < 200:
        candidate = [
            rng.uniform(*CUBE_WORKSPACE_X_RANGE),
            rng.uniform(*CUBE_WORKSPACE_Y_RANGE),
            CUBE_Z,
        ]
        if all(np.linalg.norm(np.array(candidate[:2]) - np.array(p_[:2])) > MIN_CUBE_SEPARATION
               for p_ in cube_positions):
            cube_positions.append(candidate)
        attempts += 1
    while len(cube_positions) < 3:  # fallback if random placement struggled
        cube_positions.append([0.5, 0.0, CUBE_Z])
else:
    # Manually set specific test positions here for a repeatable comparison.
    cube_positions = [
        [0.65, 0.20, CUBE_Z],   # moved meaningfully from original [0.45, 0.0]
        [0.42, -0.20, CUBE_Z],  # moved meaningfully from original [0.45, 0.1]
        [0.70, -0.05, CUBE_Z],  # moved meaningfully from original [0.55, 0.05]
    ]

print("Cube positions this run (compare against predicted Pos X/Y/Z in the log below):")
for i, pos in enumerate(cube_positions):
    print(f"  cube{i+1}: X={pos[0]:.3f}, Y={pos[1]:.3f}, Z={pos[2]:.3f}")

cube1 = p.loadURDF("cube_small.urdf", cube_positions[0])
cube2 = p.loadURDF("cube_small.urdf", cube_positions[1])
cube3 = p.loadURDF("cube_small.urdf", cube_positions[2])

p.changeVisualShape(cube1, -1, rgbaColor=[1, 0, 0, 1])  # Red
p.changeVisualShape(cube2, -1, rgbaColor=[0, 1, 0, 1])  # Green
p.changeVisualShape(cube3, -1, rgbaColor=[0, 0, 1, 1])  # Blue

# --------------------------------------------------------------------------
# FRICTION
#
# PyBullet's default lateralFriction (often 0.5 on cube_small.urdf, and
# similarly low/unset on the Franka finger links) is frequently too low for
# reliable small-object grasping -- the cube can slip out from between the
# fingers even when position/orientation are otherwise correct, which would
# look exactly like "lifted it a few times but not consistently." Raising
# friction on both the cubes AND the gripper fingers (link indices 9, 10 =
# panda_leftfinger/panda_rightfinger, confirmed via inspect_panda_urdf.py)
# is a standard, low-risk fix for grasp slippage in PyBullet manipulation
# setups and costs nothing if it turns out not to be the main issue.
# --------------------------------------------------------------------------
GRASP_FRICTION = 1.5
for cube_id in [cube1, cube2, cube3]:
    p.changeDynamics(cube_id, -1, lateralFriction=GRASP_FRICTION, spinningFriction=0.1)
for finger_link in [9, 10]:  # panda_leftfinger, panda_rightfinger
    p.changeDynamics(robotId, finger_link, lateralFriction=GRASP_FRICTION, spinningFriction=0.1)

# --------------------------------------------------------------------------
# DEBUG TARGET MARKER
#
# A small visual-only (no collision) sphere that tracks the model's
# predicted/desired grasp target position every cycle. This lets you SEE
# directly whether the predicted target lands on top of a cube (tight
# precision, good) or noticeably beside/away from it (precision gap, the
# leading hypothesis for "approaches correctly but doesn't grasp" after
# orientation and motion-stability issues were already fixed). The
# Franka gripper can only successfully close around a small cube if the
# target is within roughly 1-2cm of the cube's center -- this marker
# makes that gap visible instead of needing to infer it from logs.
#
# Yellow = predicted DESIRED target (before motion smoothing) -- this is
# the value most directly comparable to "where does the model think the
# cube is," since it's the model's raw intent before any rate-limiting.
# --------------------------------------------------------------------------
_marker_visual_shape = p.createVisualShape(
    p.GEOM_SPHERE, radius=0.012, rgbaColor=[1.0, 1.0, 0.0, 0.8]  # yellow, semi-transparent
)
target_marker_id = p.createMultiBody(
    baseMass=0,  # mass=0 -> purely visual, no physics interaction
    baseVisualShapeIndex=_marker_visual_shape,
    basePosition=[0.5, 0.0, 0.15],
)

# ----------------------------------------------------------------------
# Virtual camera, calibrated from RH20T real-world extrinsics
# ----------------------------------------------------------------------
width, height = 640, 360

calib_path = 'RH20T_cfg3/calib/1630549492765'
cam_serial = '038522062288'
extrinsics_dict = np.load(os.path.join(calib_path, 'extrinsics.npy'), allow_pickle=True).item()
intrinsics_dict = np.load(os.path.join(calib_path, 'intrinsics.npy'), allow_pickle=True).item()

view_mat = np.array([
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
view_mat = cv_to_gl @ view_mat
view_matrix = view_mat.T.flatten().tolist()

intrin = intrinsics_dict[cam_serial]
scale = 0.5
fx = intrin[0, 0] * scale
fy = intrin[1, 1] * scale
cx = intrin[0, 2] * scale
cy = intrin[1, 2] * scale

near = 0.1
far = 100.0
proj_matrix = [
    2 * fx / width, 0, 0, 0,
    0, 2 * fy / height, 0, 0,
    1 - 2 * cx / width, 2 * cy / height - 1, (far + near) / (near - far), -1,
    0, 0, 2 * far * near / (near - far), 0
]


def get_camera_image():
    _, _, rgbImg, _, _ = p.getCameraImage(width, height, view_matrix, proj_matrix, renderer=p.ER_BULLET_HARDWARE_OPENGL)
    rgb_array = np.reshape(rgbImg, (height, width, 4)).astype(np.uint8)[:, :, :3]
    return rgb_array


def slerp(q0, q1, max_angle_rad):
    """
    Spherical linear interpolation from quaternion q0 toward q1, but capped
    to at most max_angle_rad of rotation. If the angle between q0 and q1 is
    already <= max_angle_rad, returns q1 unchanged (no need to interpolate).

    This is what prevents the gripper's *orientation* from snapping
    instantly to a new predicted orientation in a single control cycle --
    same motivation as capping position displacement: a sudden orientation
    jump while a cube is rigidly held in the gripper can fling it, even if
    the position barely changes.

    q0, q1: unit quaternions as [x, y, z, w] numpy arrays.
    """
    q0 = q0 / (np.linalg.norm(q0) + 1e-8)
    q1 = q1 / (np.linalg.norm(q1) + 1e-8)

    dot = np.dot(q0, q1)
    # Take the shorter path: if dot < 0, flip one quaternion (q and -q
    # represent the same rotation, but interpolation must pick one sign).
    if dot < 0.0:
        q1 = -q1
        dot = -dot

    dot = np.clip(dot, -1.0, 1.0)
    angle = np.arccos(dot)  # angle between q0 and q1, radians

    if angle <= max_angle_rad or angle < 1e-6:
        return q1

    t = max_angle_rad / angle  # fraction of the way to travel this step
    sin_angle = np.sin(angle)
    if sin_angle < 1e-6:
        # q0 and q1 are nearly identical or opposite; linear fallback
        result = q0 + t * (q1 - q0)
    else:
        result = (np.sin((1 - t) * angle) / sin_angle) * q0 + (np.sin(t * angle) / sin_angle) * q1

    return result / (np.linalg.norm(result) + 1e-8)


print("Simulation Ready. Starting Closed-Loop AI Inference...")

initial_img = get_camera_image()
cv2.imwrite("simulated_view.png", cv2.cvtColor(initial_img, cv2.COLOR_RGB2BGR))
print("Saved simulated_view.png -- COMPARE THIS TO A REAL TRAINING FRAME before trusting any inference output.")

video_buffer = []
print("Initializing Video Buffer...")
for _ in range(16):
    video_buffer.append(get_camera_image())
    p.stepSimulation()

arm_joint_indices = [0, 1, 2, 3, 4, 5, 6]

def quat_to_approach_axis(q):
    """
    Returns panda_grasptarget's local +Z axis expressed in world frame for
    a given orientation quaternion [x,y,z,w]. Confirmed via
    inspect_grasptarget_frame.py that local +Z IS the real approach axis
    for this URDF (dot product +1.000 with world-down in that diagnostic).
    World Z is UP, so a result with negative Z means the gripper is
    correctly pointing DOWN toward the table; positive Z means it's
    pointing UP (wrong, for a table-top grasp).
    """
    x, y, z, w = q
    R_col2 = np.array([
        2*(x*z + y*w),
        2*(y*z - x*w),
        1 - 2*(x*x + y*y),
    ])
    return R_col2


def quaternion_multiply(q1, q2):
    """
    Hamilton product of two quaternions in [x, y, z, w] format.
    Returns q1 * q2 (apply q2's rotation, then q1's, in the composed sense
    standard for this convention -- used here to apply a fixed correction
    rotation on top of whatever the model predicts).
    """
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array([
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
    ])


# --------------------------------------------------------------------------
# ORIENTATION FRAME CORRECTION
#
# Diagnosing "gripper appears upside down": verified end_effector_link_idx=11
# (panda_grasptarget) IS the correct IK target link for this URDF -- that
# part is not the bug. The likely remaining cause is a CONSTANT frame
# mismatch between how RH20T's real-robot TCP quaternions define "forward"/
# "up" for the gripper vs. how PyBullet's panda_grasptarget link defines its
# own local frame. If that's the cause, the same fixed ~180-degree rotation
# should consistently fix every prediction, regardless of scene -- which is
# a clean way to confirm it's a frame convention issue, not a model problem.
#
# Try toggling FRAME_CORRECTION_AXIS below ('none', 'x', 'y', or 'z') and
# rerun. If one of 'x'/'y'/'z' makes the gripper consistently right-side-up
# across multiple different predictions, that's your fix -- leave it set
# to that axis permanently. If none of them help, the cause is something
# else (e.g. an offset that isn't a clean 180-degree single-axis flip).
# --------------------------------------------------------------------------
FRAME_CORRECTION_AXIS = 'x'  # 'none', 'x', 'y', or 'z' -- 'x' confirmed via math to flip
                              # the gripper's approach axis from pointing UP to pointing
                              # DOWN (verified: rotation matrix of a representative
                              # prediction showed local-Z axis = [+0.26,-0.27,+0.93] in
                              # world frame before correction, i.e. pointing up; 'x' flips
                              # this to [-0.26,+0.27,-0.93], pointing down toward the
                              # table, matching the observed "gripper points upward" bug.
                              # 'y' gives the identical up/down fix but a different
                              # 180-degree roll -- switch to 'y' if 'x' has the approach
                              # direction right but fingers look rotated oddly relative
                              # to the cube.
_FRAME_CORRECTIONS = {
    'none': np.array([0.0, 0.0, 0.0, 1.0]),  # identity, no correction
    'x': np.array([1.0, 0.0, 0.0, 0.0]),     # 180 deg about local X
    'y': np.array([0.0, 1.0, 0.0, 0.0]),     # 180 deg about local Y
    'z': np.array([0.0, 0.0, 1.0, 0.0]),     # 180 deg about local Z
}
FRAME_CORRECTION_QUAT = _FRAME_CORRECTIONS[FRAME_CORRECTION_AXIS]

# Tracks the last action we actually trusted and sent to the robot. Used as
# a fallback when a prediction is rejected for being statistically
# impossible (e.g. quaternion component > 1, or wildly out-of-distribution
# position) -- holding the previous good command is much safer than either
# crashing or silently clipping garbage into a "plausible-looking" but
# meaningless target.
#
# IMPORTANT FIX: last_good_orn's default used to be raw identity [0,0,0,1].
# The inspect_grasptarget_frame.py diagnostic confirmed identity orientation
# has panda_grasptarget's local +Z (the real approach axis) pointing UP, not
# down. Any rejected prediction in the first few cycles (before any
# corrected prediction had been accepted yet) would fall back to this
# upward-pointing default -- which is exactly "gripper points up" even
# though the per-prediction frame correction logic itself is working
# correctly. Fixed by initializing the default to the SAME 180-degree-
# about-X correction used elsewhere, so the fallback is downward-pointing
# from the very first control cycle, not just after the first acceptance.
last_good_pos = np.array([0.5, 0.0, 0.15], dtype=np.float32)   # sane default near workspace center
last_good_orn = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)  # 180 deg about X -> points DOWN, not identity (up)
last_good_gripper_width = 0.02  # half-open default

# Separate from last_good_* above: these track what was actually COMMANDED
# to the robot last cycle (after smoothing), used as the baseline that
# smoothing steps from. last_good_* tracks the last RAW prediction that
# passed the validity check, used as the fallback target when a prediction
# is rejected. Keeping these separate matters: the robot's real pose lags
# behind the raw prediction stream by design (that's the point of
# smoothing), so the smoothing baseline must be "what we actually told the
# robot," not "what the model last said," or the cap has no real effect.
executed_pos = last_good_pos.copy()
executed_orn = last_good_orn.copy()
executed_gripper_width = last_good_gripper_width

# --------------------------------------------------------------------------
# MOTION SMOOTHING
#
# Root cause of the "grabs then snaps/throws" symptom: each inference call
# starts from fresh random noise and runs an independent DDIM chain, so
# nothing guarantees consecutive predicted poses are close to each other.
# With POSITION_CONTROL, PyBullet will drive the arm to a new IK target as
# fast as the motor gains allow -- there's no inherent interpolation. While
# the gripper is empty this just looks like odd jitter; once a cube is
# rigidly attached, the same jump now drags/flings it.
#
# Fix: cap how far the *executed* target can move per control cycle,
# regardless of how far the raw prediction wants to jump. This smooths
# both ordinary chunk-to-chunk discontinuities and any snap-back caused by
# the reject/hold-last-good-action guard.
#
# Tighter caps are used while the gripper is closed (cube presumed held),
# since that's exactly when a jump causes a visible throw.
# --------------------------------------------------------------------------
MAX_POS_STEP_OPEN = 0.03     # meters/cycle, gripper open (no cube held)
MAX_POS_STEP_CLOSED = 0.012  # meters/cycle, gripper closed (cube presumed held) -- stricter
MAX_ROT_STEP_OPEN = np.radians(20.0)    # degrees/cycle -> radians, gripper open
MAX_ROT_STEP_CLOSED = np.radians(8.0)   # degrees/cycle -> radians, gripper closed -- stricter

# Gripper width threshold below which we treat the gripper as "closed /
# presumably holding something." Tune against your actual cube size; the
# Franka fingers move 0-0.04m and your cubes are small, so a width below
# ~0.018m suggests fingers have closed around something rather than being
# open in free space.
GRIPPER_CLOSED_THRESHOLD = 0.018

# ----------------------------------------------------------------------
# Diffusion sampling: proper DDIM, starting from t = TIMESTEPS-1 and
# stepping all the way down to t = 0. The original bug was starting the
# loop at t=90 while initializing current_traj as if it were t=100 noise
# -- a one-step mismatch that corrupts the entire reverse trajectory.
#
# NUM_SAMPLING_STEPS was raised from 10 to 30: with only 427 training
# samples the model's score estimate is noisiest at high-noise timesteps,
# and coarse DDIM jumps let a single bad prediction there overshoot and
# compound through the rest of the trajectory (this is what produced
# Qz values of 3-4.7, which are impossible for a real quaternion
# component -- a sign the chain diverged numerically, not that the model
# "chose" an unusual pose). More, smaller steps reduces how far any one
# step can overshoot.
# ----------------------------------------------------------------------
NUM_SAMPLING_STEPS = 30
step_indices = np.linspace(TIMESTEPS - 1, 0, NUM_SAMPLING_STEPS).round().astype(int)
step_indices = sorted(set(step_indices.tolist()), reverse=True)  # descending, unique

# Clamp range for current_traj IN NORMALIZED SPACE between every step, not
# just on the final x_0_pred. Action dims are normalized to roughly unit
# variance, so anything beyond ~6 std-devs during the chain is almost
# certainly numerical divergence rather than a real signal, and should be
# pulled back before it can compound into the next step.
TRAJ_CLAMP = 6.0


@torch.no_grad()
def run_diffusion_inference(img_tensor, video_tensor):
    current_traj = torch.randn(1, SEQ_LENGTH, ACTION_DIM, device=device)  # x_T ~ N(0, I)

    for i, t_step in enumerate(step_indices):
        t_tensor = torch.tensor([t_step], device=device).long()
        noise_pred = model(img_tensor, video_tensor, current_traj, t_tensor)

        t_prev = step_indices[i + 1] if i + 1 < len(step_indices) else -1
        current_traj = schedule.ddim_step(current_traj, t_step, t_prev, noise_pred)

        # Clamp the running trajectory itself (not just x_0_pred inside
        # ddim_step) so an overshoot at one step can't compound through
        # the remaining steps.
        current_traj = torch.clamp(current_traj, -TRAJ_CLAMP, TRAJ_CLAMP)

    return current_traj  # this is x_0_pred in NORMALIZED action space


step = 0
last_chunk_pred_action_norm = None  # the full [16, 8] predicted chunk, normalized space

# --------------------------------------------------------------------------
# LOGGING STATS
#
# Across every debugging round so far, the same manual work kept happening:
# scrolling through scattered print lines to eyeball rejection rate, spot
# oscillation, or figure out which steps belonged to the same resampled
# chunk. Tracking these explicitly and printing a compact summary line per
# step (in addition to the detailed lines, which stay for when something
# needs deeper inspection) makes patterns visible at a glance instead of
# requiring that manual reconstruction every time.
# --------------------------------------------------------------------------
total_steps_logged = 0
total_rejected = 0
chunk_id = 0  # increments every time a fresh inference call happens


def process_and_execute_action(predicted_action, sim_step, chunk_id, step_in_chunk):
    """
    Takes ONE raw 8-dim denormalized action (a single timestep from a
    predicted chunk) and runs it through: validity check -> frame
    correction -> motion smoothing -> IK -> motor commands -> logging.

    chunk_id / step_in_chunk are purely for logging clarity -- they make it
    obvious in the log which steps came from the SAME resampled chunk
    (e.g. "chunk 3, step 2/6") versus a fresh inference call, which used to
    require mentally tracking INFERENCE_INTERVAL_SIM_STEPS boundaries by
    hand while reading a log.
    """
    global last_good_pos, last_good_orn, last_good_gripper_width
    global executed_pos, executed_orn, executed_gripper_width
    global total_steps_logged, total_rejected

    target_pos = predicted_action[0:3]
    target_orn = predicted_action[3:7]
    target_gripper = predicted_action[7]

    print(f"\n[Step {sim_step} | chunk {chunk_id}, step {step_in_chunk}/{EXECUTE_HORIZON}] "
          f"RAW AI PREDICTION (denormalized, BEFORE frame correction):")
    print(f"  Pos: X={target_pos[0]:.3f}, Y={target_pos[1]:.3f}, Z={target_pos[2]:.3f}")
    print(f"  Orn: Qx={target_orn[0]:.3f}, Qy={target_orn[1]:.3f}, Qz={target_orn[2]:.3f}, Qw={target_orn[3]:.3f}")
    print(f"  Gripper raw: {target_gripper:.2f}")

    pos_z = (predicted_action[0:3] - action_mean[0:3]) / action_std[0:3]
    pos_out_of_distribution = np.any(np.abs(pos_z) > 4.0)
    quat_impossible = np.any(np.abs(target_orn) > 1.05)
    quat_norm = np.linalg.norm(target_orn)
    quat_norm_bad = (quat_norm < 0.7) or (quat_norm > 1.4)

    if pos_out_of_distribution or quat_impossible or quat_norm_bad:
        reason = []
        if pos_out_of_distribution:
            reason.append(f"position z-scores={pos_z}")
        if quat_impossible:
            reason.append(f"quaternion component out of valid range: {target_orn}")
        if quat_norm_bad:
            reason.append(f"quaternion norm={quat_norm:.3f} far from 1.0")
        print(f"  [REJECTED] {' ; '.join(reason)} -> falling back toward last good action")
        desired_pos = last_good_pos.copy()
        desired_orn = last_good_orn.copy()
        desired_gripper_width = last_good_gripper_width
        was_rejected = True
        total_rejected += 1
    else:
        desired_pos = np.clip(target_pos, [0.1, -0.5, 0.0], [0.8, 0.5, 0.6])
        desired_pos[2] = max(desired_pos[2], 0.02)

        orn_norm = np.linalg.norm(target_orn)
        if orn_norm > 1e-6:
            desired_orn = target_orn / orn_norm
        else:
            desired_orn = np.array([0.0, 0.0, 0.0, 1.0])

        desired_orn = quaternion_multiply(desired_orn, FRAME_CORRECTION_QUAT)
        desired_orn = desired_orn / (np.linalg.norm(desired_orn) + 1e-8)

        desired_gripper_width = (target_gripper / 110.0) * 0.04
        desired_gripper_width = max(0.0, min(0.04, desired_gripper_width))

        last_good_pos = desired_pos.copy()
        last_good_orn = desired_orn.copy()
        last_good_gripper_width = desired_gripper_width
        was_rejected = False

    total_steps_logged += 1

    # --------------------------------------------------------------
    # DEBUG TARGET MARKER -- move the yellow marker sphere to the
    # DESIRED target (pre-smoothing model intent) every cycle, and
    # print the numerical distance to the nearest real cube. This is
    # the direct, visual+numerical test of the "precision gap"
    # hypothesis: does the model's target actually land ON the cube
    # (distance ~1-2cm or less) or just NEAR it (5-20cm, too coarse
    # for the gripper to actually capture the cube when closing)?
    # --------------------------------------------------------------
    p.resetBasePositionAndOrientation(target_marker_id, desired_pos.tolist(), [0, 0, 0, 1])
    cube_world_positions = [p.getBasePositionAndOrientation(cid)[0] for cid in [cube1, cube2, cube3]]
    dists_to_cubes = [np.linalg.norm(np.array(desired_pos) - np.array(cp)) for cp in cube_world_positions]
    nearest_idx = int(np.argmin(dists_to_cubes))
    nearest_dist = dists_to_cubes[nearest_idx]
    precision_verdict = "TIGHT (likely graspable)" if nearest_dist < 0.02 else (
        "LOOSE (probably too far to grasp)" if nearest_dist > 0.05 else "BORDERLINE")
    print(f"  [MARKER] Desired target vs nearest cube (cube{nearest_idx+1}): "
          f"distance={nearest_dist*100:.1f}cm -> {precision_verdict}")

    gripper_is_closed = executed_gripper_width < GRIPPER_CLOSED_THRESHOLD
    max_pos_step = MAX_POS_STEP_CLOSED if gripper_is_closed else MAX_POS_STEP_OPEN
    max_rot_step = MAX_ROT_STEP_CLOSED if gripper_is_closed else MAX_ROT_STEP_OPEN

    pos_delta = desired_pos - executed_pos
    pos_delta_norm = np.linalg.norm(pos_delta)
    if pos_delta_norm > max_pos_step:
        target_pos = executed_pos + pos_delta / pos_delta_norm * max_pos_step
    else:
        target_pos = desired_pos

    target_orn = slerp(executed_orn, desired_orn, max_rot_step)

    MAX_GRIPPER_STEP = 0.01
    grip_delta = desired_gripper_width - executed_gripper_width
    if abs(grip_delta) > MAX_GRIPPER_STEP:
        target_gripper_width = executed_gripper_width + np.sign(grip_delta) * MAX_GRIPPER_STEP
    else:
        target_gripper_width = desired_gripper_width

    executed_pos = target_pos.copy()
    executed_orn = target_orn.copy()
    executed_gripper_width = target_gripper_width

    approach_dir = quat_to_approach_axis(target_orn)
    pointing = "DOWN (correct)" if approach_dir[2] < -0.3 else (
        "UP (wrong)" if approach_dir[2] > 0.3 else "SIDEWAYS/AMBIGUOUS")
    print(f"  -> ACTUAL orientation sent to IK (post-correction+smoothing): "
          f"Qx={target_orn[0]:.3f}, Qy={target_orn[1]:.3f}, Qz={target_orn[2]:.3f}, Qw={target_orn[3]:.3f}")
    print(f"     Approach axis world-Z component = {approach_dir[2]:+.3f} -> gripper is pointing {pointing}")

    gripper_state = "CLOSED (gripping)" if target_gripper_width < GRIPPER_CLOSED_THRESHOLD else (
        "OPEN" if target_gripper_width > 0.03 else "PARTIALLY CLOSED")
    print(f"     Gripper width sent: {target_gripper_width:.4f}m per finger "
          f"(~{target_gripper_width*2*1000:.1f}mm total gap) -> {gripper_state}")

    # --------------------------------------------------------------
    # COMPACT SUMMARY LINE -- everything above in one scannable line,
    # so spotting patterns (oscillation, stuck-at-one-spot, rejection
    # bursts) across many steps doesn't require re-reading the full
    # multi-line block for every single step.
    # --------------------------------------------------------------
    status = "REJ" if was_rejected else "OK "
    print(f"  [SUMMARY] {status} | pos=({target_pos[0]:.2f},{target_pos[1]:.2f},{target_pos[2]:.2f}) "
          f"| approach_z={approach_dir[2]:+.2f} ({pointing.split()[0]}) "
          f"| grip={target_gripper_width*1000:.0f}mm ({gripper_state.split()[0]}) "
          f"| nearest_cube={nearest_idx+1}@{nearest_dist*100:.1f}cm")

    # Periodic rejection-rate stats -- printed every 10 steps rather than
    # every step, so the running trend is visible without flooding the log.
    if total_steps_logged % 10 == 0:
        rejection_rate = 100.0 * total_rejected / total_steps_logged
        print(f"  [STATS] {total_steps_logged} steps so far | "
              f"rejection rate: {rejection_rate:.0f}% ({total_rejected}/{total_steps_logged})")

    end_effector_link_idx = 11
    ik_joint_poses = p.calculateInverseKinematics(robotId, end_effector_link_idx, target_pos, target_orn)

    for i, joint_idx in enumerate(arm_joint_indices):
        p.setJointMotorControl2(robotId, joint_idx, p.POSITION_CONTROL, targetPosition=ik_joint_poses[i])

    p.setJointMotorControl2(robotId, 9, p.POSITION_CONTROL, targetPosition=target_gripper_width)
    p.setJointMotorControl2(robotId, 10, p.POSITION_CONTROL, targetPosition=target_gripper_width)


# --------------------------------------------------------------------------
# RECEDING HORIZON EXECUTION
#
# Diagnosed from a real log: gripper width oscillated (0.02 -> 0.03 -> 0.02
# -> 0.01 -> 0.00 -> 0.00 -> 0.00 -> 0.01 -> ...) and raw predicted position
# jumped around a lot (Y swinging -0.241 to +0.170 between consecutive
# inference calls) even on ACCEPTED (non-rejected) predictions. Root cause:
# every single inference call starts from fresh random noise and only the
# CURRENT frame/video buffer is used -- there is no mechanism carrying
# forward "I already started closing the gripper, stay committed to that
# plan." Each call is an independent re-decision, not a continuation.
#
# Fix: each inference call produces a full SEQ_LENGTH=16-step chunk.
# Instead of using only chunk[0] and immediately resampling, execute
# EXECUTE_HORIZON consecutive steps from the SAME chunk before running
# inference again. This makes the robot commit to one sampled plan for a
# longer stretch, directly reducing the re-decision oscillation -- this is
# the standard "receding horizon" pattern used in published Diffusion
# Policy work, where only a fraction of the predicted horizon is executed
# per replanning cycle (full replanning every step, like the old code did,
# is the degenerate case of this with EXECUTE_HORIZON=1).
#
# Tuning: smaller EXECUTE_HORIZON = more responsive to new visual info but
# more prone to oscillation (closer to old behavior at EXECUTE_HORIZON=1).
# Larger = smoother, more committed, but slower to react if something
# unexpected happens mid-chunk (e.g. cube already grasped differently than
# planned). 6-8 out of 16 is a reasonable starting point.
# --------------------------------------------------------------------------
EXECUTE_HORIZON = 6  # out of SEQ_LENGTH=16 predicted steps, executed before resampling
INFERENCE_INTERVAL_SIM_STEPS = 24  # sim steps between EACH executed chunk-step (was: between inference calls)

chunk_step_counter = 0  # which step within the current chunk we're on (0..EXECUTE_HORIZON-1)
current_chunk_actions = None  # cached [EXECUTE_HORIZON, 8] denormalized actions from the last inference call

while True:
    p.stepSimulation()
    time.sleep(1. / 240.)
    step += 1

    if step % INFERENCE_INTERVAL_SIM_STEPS == 0:
        if current_chunk_actions is None or chunk_step_counter >= EXECUTE_HORIZON:
            # Time to run a fresh inference call and get a new chunk.
            img_np = get_camera_image()

            video_buffer.pop(0)
            video_buffer.append(img_np)
            video_seq = np.stack(video_buffer)

            img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
            video_tensor = torch.from_numpy(video_seq).permute(0, 3, 1, 2).float().unsqueeze(0).to(device) / 255.0

            x_0_pred_norm = run_diffusion_inference(img_tensor, video_tensor)  # [1, 16, 8], normalized space

            # Denormalize the FULL chunk (not just step 0), keep only the
            # first EXECUTE_HORIZON steps -- those are what we'll actually
            # commit to executing before resampling.
            chunk_norm = x_0_pred_norm[0, :EXECUTE_HORIZON, :].cpu().numpy()
            current_chunk_actions = chunk_norm * action_std + action_mean  # [EXECUTE_HORIZON, 8]
            chunk_step_counter = 0
            chunk_id += 1
            print(f"\n{'='*70}\n[NEW CHUNK {chunk_id}] Fresh inference call at sim step {step}\n{'='*70}")

        # Execute the next step from the current committed chunk.
        action_this_step = current_chunk_actions[chunk_step_counter]
        process_and_execute_action(action_this_step, step, chunk_id, chunk_step_counter + 1)
        chunk_step_counter += 1

p.disconnect()