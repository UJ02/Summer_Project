import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, ".")

from rh20t_loader import discover_scenes
from phase_segmentation import load_aligned_signal, _debounce_by_time

scenes = discover_scenes(Path("stacking_dataset"), task_name_filter=["vertical_line"])
scene = [s for s in scenes if s.name.startswith("video_0")][0]

signal = load_aligned_signal(scene, smoothing_window_s=0.5)
t_s = (signal.timestamps_ms - signal.timestamps_ms[0]) / 1000.0

force_threshold = float(np.percentile(signal.force_mag, 90))
print(f"force_threshold (p90) = {force_threshold:.2f}N")

is_high = signal.force_mag > force_threshold
is_high_debounced = _debounce_by_time(is_high, signal.timestamps_ms, 300)  # 0.3s min dwell

# find contiguous True regions and print their time spans + gaps between them
regions = []
n = len(is_high_debounced)
i = 0
while i < n:
    if is_high_debounced[i]:
        j = i
        while j < n and is_high_debounced[j]:
            j += 1
        regions.append((t_s[i], t_s[j-1]))
        i = j
    else:
        i += 1

print(f"\n{len(regions)} raw high-force regions (after debounce, BEFORE merge):")
for k, (start, end) in enumerate(regions):
    gap_to_next = regions[k+1][0] - end if k+1 < len(regions) else None
    gap_str = f"  gap_to_next={gap_to_next:.2f}s" if gap_to_next else ""
    print(f"  region {k}: t={start:.2f}-{end:.2f}s (dur={end-start:.2f}s){gap_str}")

# raw force stats specifically in the noisy 140-210s window vs rest of episode
mask_noisy = (t_s >= 140) & (t_s <= 210)
mask_rest = ~mask_noisy
print(f"\n=== force stats: noisy window (140-210s) vs rest of episode ===")
print(f"noisy window:  mean={signal.force_mag[mask_noisy].mean():.2f}  std={signal.force_mag[mask_noisy].std():.2f}  "
      f"p90={np.percentile(signal.force_mag[mask_noisy], 90):.2f}  max={signal.force_mag[mask_noisy].max():.2f}")
print(f"rest of ep:    mean={signal.force_mag[mask_rest].mean():.2f}  std={signal.force_mag[mask_rest].std():.2f}  "
      f"p90={np.percentile(signal.force_mag[mask_rest], 90):.2f}  max={signal.force_mag[mask_rest].max():.2f}")