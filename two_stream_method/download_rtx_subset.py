import os
import pickle
import tarfile
from huggingface_hub import hf_hub_download

print("-------------------------------------------------------------------------")
print("Connecting to Open X-Embodiment Server...")
print("Because you requested a progress bar, we are downloading the exact 2GB")
print("chunk directly using the Hugging Face Downloader!")
print("-------------------------------------------------------------------------\n")

# 1. Download the specific 2GB data file with a beautiful progress bar!
tar_path = hf_hub_download(
    repo_id="jxu124/OpenX-Embodiment", 
    repo_type="dataset", 
    filename="fractal20220817_data/fractal20220817_data_00000.tar"
)

print(f"\n✅ Download complete! File located at: {tar_path}")
print("Unpacking the first 10 videos directly from the .tar file...")

stacking_episodes = []
target_number_of_videos = 10

# 2. Extract videos using standard Python (Bypasses all Windows webdataset bugs)
with tarfile.open(tar_path, 'r') as tar:
    for member in tar.getmembers():
        if not member.name.endswith('.pickle'):
            continue
            
        f = tar.extractfile(member)
        if f is None:
            continue
            
        # Unpack the binary python data
        data_dict = pickle.load(f)
        
        # Get the text instructions directly from the raw pickle structure
        instruction_bytes = data_dict['steps'][0]['observation']['natural_language_instruction']
        instruction = instruction_bytes.decode('utf-8', errors='ignore').lower()
        
        print(f"Unpacked video {len(stacking_episodes) + 1}/{target_number_of_videos}! Task: '{instruction}'")
        stacking_episodes.append(data_dict)
        
        if len(stacking_episodes) >= target_number_of_videos:
            break

# 3. Save locally
save_dir = "./rtx_stacking_data"
os.makedirs(save_dir, exist_ok=True)
save_path = os.path.join(save_dir, "my_10_shot_stacking_dataset.pkl")

with open(save_path, 'wb') as f:
    pickle.dump(stacking_episodes, f)

print(f"\n🎉 Success! Saved exactly {len(stacking_episodes)} RT-X videos to {save_path}.")
