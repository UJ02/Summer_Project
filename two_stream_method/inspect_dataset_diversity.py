"""
Run this standalone on your machine (same folder as rh20t_dataset.py and
your stacking_dataset/ directory).

PURPOSE: determine whether the training data actually has enough
positional diversity for the model to learn fine-grained localization
(precisely where THIS cube is, not just "approximately in this region").

Two distinct things this checks, because they answer different questions:

1. WITHIN-VIDEO position spread: for each individual demo video, does the
   robot's TCP position vary meaningfully across the trajectory (reach ->
   grasp -> lift -> place), or does each video only ever show the gripper
   near a narrow, similar region? If individual demos have low internal
   spread, the model never sees fine position-to-action mapping examples
   to learn from in the first place.

2. ACROSS-VIDEO position spread: do DIFFERENT videos show the cube/grasp
   point at genuinely different locations, or do most demos place the
   cube in roughly the same few spots? If across-video variety is low,
   the model has little incentive to learn "look at the CURRENT scene and
   find the cube precisely" -- it can get away with learning "go to one of
   these ~3-5 memorized regions," which would exactly explain the observed
   simulation behavior (locking onto a consistent-but-wrong target for long
   stretches, then jumping to a different consistent-but-wrong target,
   rather than precisely tracking the actual randomized cube each time).
"""

import numpy as np
from rh20t_dataset import RH20TStackingDataset

SEQ_LENGTH = 16

print("Loading dataset (this may take a minute for video discovery)...")
dataset = RH20TStackingDataset(root_dir='stacking_dataset', seq_length=SEQ_LENGTH)
print(f"Total windowed samples: {len(dataset)}")

if not hasattr(dataset, 'get_actions_only'):
    raise RuntimeError("This script needs the get_actions_only() fast-path method on the dataset.")

# Group samples back by source video, since multiple windowed samples come
# from the same video (sliding window with stride 5). We need the ORIGINAL
# per-video position spread, not the windowed-sample spread (which would
# just reflect how many windows happened to be cut from each video).
video_to_positions = {}  # video_path -> list of (x, y, z) positions seen

print("Extracting position data from every sample (fast path, no video decoding)...")
for i in range(len(dataset)):
    sample = dataset.samples[i]
    video_path = sample['video_path']
    actions = dataset.get_actions_only(i)  # [seq_length, 8]
    positions = actions[:, 0:3]  # X, Y, Z columns

    if video_path not in video_to_positions:
        video_to_positions[video_path] = []
    video_to_positions[video_path].extend(positions.tolist())

print(f"\nFound {len(video_to_positions)} unique source videos.\n")

# --------------------------------------------------------------------------
# 1. WITHIN-VIDEO spread: range of X/Y/Z covered inside EACH video
# --------------------------------------------------------------------------
print("=" * 70)
print("WITHIN-VIDEO POSITION SPREAD (range covered inside each single demo)")
print("=" * 70)
within_video_ranges = []
for video_path, positions in video_to_positions.items():
    positions = np.array(positions)
    x_range = positions[:, 0].max() - positions[:, 0].min()
    y_range = positions[:, 1].max() - positions[:, 1].min()
    z_range = positions[:, 2].max() - positions[:, 2].min()
    within_video_ranges.append((video_path, x_range, y_range, z_range))

within_video_ranges.sort(key=lambda r: -(r[1] + r[2]))  # sort by X+Y range, descending
for video_path, xr, yr, zr in within_video_ranges[:10]:
    short_name = video_path.split('/')[-3] if '/' in video_path else video_path
    print(f"  {short_name}: X range={xr*100:.1f}cm, Y range={yr*100:.1f}cm, Z range={zr*100:.1f}cm")
if len(within_video_ranges) > 10:
    print(f"  ... and {len(within_video_ranges) - 10} more videos")

avg_x_range = np.mean([r[1] for r in within_video_ranges]) * 100
avg_y_range = np.mean([r[2] for r in within_video_ranges]) * 100
print(f"\nAverage within-video X range: {avg_x_range:.1f}cm | Y range: {avg_y_range:.1f}cm")
print("(This should be at least several cm if each demo shows real reach-to-grasp motion;")
print(" near-zero would mean individual demos barely move, which is its own red flag.)")

# --------------------------------------------------------------------------
# 2. ACROSS-VIDEO spread: where does each video's grasp-point CLUSTER sit,
#    relative to other videos? Use the position with minimum Z within each
#    video as a rough proxy for "where the grasp/lowest point was" (often
#    close to the cube), since we don't have explicit cube-position labels.
# --------------------------------------------------------------------------
print()
print("=" * 70)
print("ACROSS-VIDEO GRASP-POINT SPREAD (lowest-Z point per video, proxy for cube location)")
print("=" * 70)
grasp_points = []
for video_path, positions in video_to_positions.items():
    positions = np.array(positions)
    min_z_idx = np.argmin(positions[:, 2])
    grasp_points.append(positions[min_z_idx])

grasp_points = np.array(grasp_points)
print(f"Number of distinct videos' grasp-points: {len(grasp_points)}")
print(f"Grasp-point X range across all videos: {(grasp_points[:,0].max()-grasp_points[:,0].min())*100:.1f}cm")
print(f"Grasp-point Y range across all videos: {(grasp_points[:,1].max()-grasp_points[:,1].min())*100:.1f}cm")
print(f"Grasp-point X std across all videos: {grasp_points[:,0].std()*100:.1f}cm")
print(f"Grasp-point Y std across all videos: {grasp_points[:,1].std()*100:.1f}cm")

# Cluster check: how many DISTINCT regions do grasp points fall into?
# Simple heuristic: round to nearest 5cm grid and count unique cells.
grid_size = 0.05  # 5cm
grid_cells = set()
for gp in grasp_points:
    cell = (round(gp[0] / grid_size), round(gp[1] / grid_size))
    grid_cells.add(cell)
print(f"\nNumber of distinct ~5cm grid cells occupied by grasp points: {len(grid_cells)} "
      f"(out of {len(grasp_points)} total videos)")
print()
if len(grid_cells) < len(grasp_points) * 0.3:
    print("INTERPRETATION: grasp points cluster into relatively FEW distinct regions")
    print("relative to the number of videos. This is consistent with the model learning")
    print("a small number of 'likely cube regions' rather than needing to precisely")
    print("localize a cube that could genuinely be anywhere -- which would explain why")
    print("simulation predictions lock onto a few consistent-but-wrong targets instead")
    print("of tracking the actual (randomized, never-seen-in-training) cube position.")
else:
    print("INTERPRETATION: grasp points are spread across many distinct regions relative")
    print("to the number of videos -- positional diversity looks reasonable. If fine")
    print("localization is still failing in simulation, the bottleneck is more likely")
    print("model capacity / training duration / domain gap (real demos vs sim rendering)")
    print("rather than a lack of positional diversity in the data itself.")