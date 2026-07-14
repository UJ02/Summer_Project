import pickle
import os
import io
from PIL import Image
import imageio

data_path = "./rtx_stacking_data/my_10_shot_stacking_dataset.pkl"
print(f"Loading {data_path}...")

with open(data_path, "rb") as f:
    episodes = pickle.load(f)

save_dir = "./rtx_videos"
os.makedirs(save_dir, exist_ok=True)
print(f"Extracting {len(episodes)} videos to {save_dir} folder...\n")

for i, ep in enumerate(episodes):
    # Get the instruction to use as the file name
    instruction_bytes = ep['steps'][0]['observation']['natural_language_instruction']
    instruction = instruction_bytes.decode('utf-8', errors='ignore').lower()
    
    # Clean the string so it's safe for a file name
    safe_name = "".join([c if c.isalnum() else "_" for c in instruction])[:30]
    
    frames = []
    # Loop through every timestep in the video
    for step in ep['steps']:
        img_bytes = step['observation']['image']
        
        # Convert the raw bytes back into an image
        img = Image.open(io.BytesIO(img_bytes))
        frames.append(img)
        
    # Save the frames as an MP4 video (10 frames per second)
    out_path = f"{save_dir}/video_{i}_{safe_name}.mp4"
    imageio.mimsave(out_path, frames, fps=10)
    
    print(f"✅ Saved Video {i+1}: {out_path}")

print("\n🎉 All videos extracted! Open the 'rtx_videos' folder on your PC to watch them!")
