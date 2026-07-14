import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, ".")

from rh20t_loader import discover_scenes, load_tcp, get_primary_serial

scenes = discover_scenes(Path("stacking_dataset"), task_name_filter=["Pick_up_one_small_block"])
scene = scenes[0]
print("scene:", scene.name)

tcp = load_tcp(scene, base_frame=True)
serial = get_primary_serial(scene, tcp)
entries = tcp[serial]

quats = np.array([e["tcp"][3:7] for e in entries])
print(f"\nn_entries={len(quats)}")
print(f"\nFirst 10 quaternions (qx, qy, qz, qw):")
for q in quats[:10]:
    print(f"  {q.round(4)}")

print(f"\nLast 10 quaternions:")
for q in quats[-10:]:
    print(f"  {q.round(4)}")

print(f"\nPer-component stats across the whole episode:")
for i, name in enumerate(["qx", "qy", "qz", "qw"]):
    col = quats[:, i]
    print(f"  {name}: min={col.min():.4f}  max={col.max():.4f}  mean={col.mean():.4f}  std={col.std():.4f}")

# Check if quaternions are roughly constant (low variance) or genuinely varying
overall_std = quats.std(axis=0).mean()
print(f"\nMean std across all 4 components: {overall_std:.4f}")
print("(if this is very small, e.g. <0.01, orientation barely changes in this episode --")
print(" the model may have correctly learned to predict a near-constant value, just possibly the WRONG constant)")