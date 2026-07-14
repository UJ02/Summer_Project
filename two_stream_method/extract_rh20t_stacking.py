import os
import pickle
import shutil

metadata_path = 'rh20tp_cga_metadata_v1.0.pkl'
cfg3_path = 'RH20T_cfg3'
output_dir = 'stacking_dataset'

print("1. Loading the master RH20T metadata dictionary...")
with open(metadata_path, 'rb') as f:
    data = pickle.load(f)

print("2. Scanning the massive downloaded folder (This takes a few seconds)...")
# Map all downloaded folder names to their full paths so we can instantly find them
cfg3_folders = {}
for root, dirs, files in os.walk(cfg3_path):
    for d in dirs:
        cfg3_folders[d] = os.path.join(root, d)

print(f"   -> Found {len(cfg3_folders)} total robot videos on your hard drive.")

found_stacking_folders = []
for episode in data:
    desc = episode['task_description'].lower()
    # If the text label mentions "stack" or "block"
    if 'stack' in desc or 'block' in desc:
        folder_name = os.path.basename(episode['demo_folder'])
        
        # Check if this specific video folder is one of the ones you downloaded
        if folder_name in cfg3_folders:
            found_stacking_folders.append({
                'desc': episode['task_description'],
                'path': cfg3_folders[folder_name],
                'folder_name': folder_name
            })

print(f"\n3. Found exactly {len(found_stacking_folders)} 'Stacking Blocks' videos in your downloaded files!")

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

print("\n4. Isolating and copying those videos into a new clean folder...")
for idx, item in enumerate(found_stacking_folders):
    desc = item['desc']
    src = item['path']
    
    # Create a safe name for the new folder based on the text label
    safe_desc = "".join([c if c.isalnum() else "_" for c in desc])[:40]
    dst = os.path.join(output_dir, f"video_{idx}_{safe_desc}")
    
    if not os.path.exists(dst):
        shutil.copytree(src, dst)
        print(f"   -> Isolated: '{desc}'")
        
print(f"\n✅ All done! I have extracted all Stacking videos into the '{output_dir}' folder.")
