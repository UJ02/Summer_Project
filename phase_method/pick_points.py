"""
Interactive point picker for SAM2 prompting.

Opens one image in a matplotlib window. Click on the object(s) you want SAM2
to track:
  - LEFT click  = positive point (this IS the object)
  - RIGHT click = negative point (this is NOT the object -- useful to exclude
                  a nearby distractor block, or the gripper if it's
                  overlapping the object you're trying to click)
Close the window when done (or press 'q'). Points are saved to a JSON file
that sam2_track_episode.py reads back in.

Supports multiple objects in one session: press 'n' to start a new object
(increments the object id), then keep clicking for that new object.

You can pick points on ANY frame in the sequence, not just the first one --
useful when a later (or earlier) frame shows the objects more clearly, e.g.
with the gripper out of the way. sam2_track_episode.py will seed SAM2 at
that exact frame and propagate BOTH forward and backward from it to cover
the whole sequence.

Usage:
    python pick_points.py --image sam2_frames/video_0_cycle1/00172.jpg --out_json points_video_0_cycle1.json

Output JSON format:
    {
      "image": "sam2_frames/video_0_cycle1/00172.jpg",
      "frame_idx": 172,
      "objects": [
        {"obj_id": 1, "points": [[320, 240]], "labels": [1]},
        {"obj_id": 2, "points": [[450, 200], [470, 230]], "labels": [1, 0]}
      ]
    }
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", type=str, required=True,
                     help="Path to the frame to click on, e.g. sam2_frames/video_0_cycle1/00172.jpg. "
                          "Can be ANY frame in the sequence, not just 00000.jpg -- useful when a later "
                          "frame shows the objects more clearly (e.g. gripper out of the way).")
    ap.add_argument("--out_json", type=str, required=True)
    ap.add_argument("--frame_idx", type=int, default=None,
                     help="The frame index this image corresponds to within its sequence "
                          "(0-indexed, matching the NNNNN in NNNNN.jpg). If omitted, this is "
                          "parsed automatically from the image filename.")
    args = ap.parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        print(f"Image not found: {image_path}")
        return

    # Resolve frame_idx: explicit flag takes priority, otherwise parse from filename
    # (e.g. "00172.jpg" -> 172). This is what tells sam2_track_episode.py WHERE in
    # the sequence to seed the click, since it's no longer always frame 0.
    if args.frame_idx is not None:
        frame_idx = args.frame_idx
    else:
        try:
            frame_idx = int(image_path.stem)
        except ValueError:
            print(f"Could not parse a frame index from filename '{image_path.name}' "
                  f"(expected something like '00172.jpg'). Pass --frame_idx explicitly.")
            return
    print(f"Using frame_idx={frame_idx} (the frame SAM2 will be prompted on)")

    img = np.array(Image.open(image_path).convert("RGB"))

    # state: list of objects, each {"obj_id": int, "points": [[x,y],...], "labels": [1/0,...]}
    objects = [{"obj_id": 1, "points": [], "labels": []}]

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(img)
    ax.set_title(
        "LEFT click = positive point | RIGHT click = negative point\n"
        "Press 'n' = new object | Press 'q' or close window = done"
    )

    scatter_artists = []

    def redraw_points():
        nonlocal scatter_artists
        for a in scatter_artists:
            a.remove()
        scatter_artists = []
        colors = plt.cm.tab10.colors
        for obj in objects:
            if not obj["points"]:
                continue
            pts = np.array(obj["points"])
            labels = np.array(obj["labels"])
            color = colors[(obj["obj_id"] - 1) % len(colors)]
            pos = pts[labels == 1]
            neg = pts[labels == 0]
            if len(pos) > 0:
                a = ax.scatter(pos[:, 0], pos[:, 1], c=[color], marker="*", s=200,
                                edgecolors="white", linewidths=1.5,
                                label=f"obj {obj['obj_id']} +")
                scatter_artists.append(a)
            if len(neg) > 0:
                a = ax.scatter(neg[:, 0], neg[:, 1], c=[color], marker="x", s=150,
                                linewidths=2, label=f"obj {obj['obj_id']} -")
                scatter_artists.append(a)
        fig.canvas.draw_idle()

    def on_click(event):
        if event.inaxes != ax or event.xdata is None or event.ydata is None:
            return
        x, y = float(event.xdata), float(event.ydata)
        current = objects[-1]
        if event.button == 1:  # left click = positive
            current["points"].append([x, y])
            current["labels"].append(1)
            print(f"  obj {current['obj_id']}: + point at ({x:.0f}, {y:.0f})")
        elif event.button == 3:  # right click = negative
            current["points"].append([x, y])
            current["labels"].append(0)
            print(f"  obj {current['obj_id']}: - point at ({x:.0f}, {y:.0f})")
        redraw_points()

    def on_key(event):
        if event.key == "n":
            new_id = objects[-1]["obj_id"] + 1
            objects.append({"obj_id": new_id, "points": [], "labels": []})
            print(f"--- started new object {new_id} ---")
        elif event.key == "q":
            plt.close(fig)

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)

    print(f"Click on {image_path.name}. Close the window or press 'q' when done.")
    plt.show()

    # drop any object that ended up with zero points (e.g. if 'n' was pressed but never clicked)
    objects = [o for o in objects if o["points"]]

    if not objects:
        print("No points were clicked -- nothing saved.")
        return

    out = {"image": str(image_path), "frame_idx": frame_idx, "objects": objects}
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print(f"\nSaved {sum(len(o['points']) for o in objects)} point(s) across "
          f"{len(objects)} object(s) to {out_path}")


if __name__ == "__main__":
    main()