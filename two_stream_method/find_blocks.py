import pickle

file_path = "c:\\Users\\utkar\\Desktop\\Assignments\\Summer_Project\\rh20tp_cga_metadata_v1.0.pkl"
try:
    with open(file_path, 'rb') as f:
        data = pickle.load(f)
        
    print(f"Loaded {len(data)} tasks.")
    
    found_tasks = set()
    cfg_hints = set()
    
    keywords = ["block", "stack", "cube", "box", "pick"]
    
    for item in data:
        desc = item.get("task_description", "").lower()
        folder = item.get("demo_folder", "")
        
        if any(kw in desc for kw in keywords):
            found_tasks.add(desc)
            # Try to extract the cfg part if it exists
            parts = folder.split('_')
            for part in parts:
                if "cfg" in part.lower() or part.startswith("cfg"):
                    cfg_hints.add((desc, folder))
                    break

    print("\n--- Tasks matching 'block/stack/cube/box/pick' ---")
    for task in sorted(list(found_tasks)):
        print(f"- {task}")
        
    print("\n--- Associated Folders (to find the cfg number) ---")
    # Just print up to 10 to avoid spam
    for desc, folder in list(cfg_hints)[:10]:
        print(f"Task: '{desc}' -> Folder: {folder}")
        
except Exception as e:
    print(f"Error: {e}")
