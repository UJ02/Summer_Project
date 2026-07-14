import pickle
import json
import numpy as np

def default_converter(o):
    if isinstance(o, np.ndarray):
        if o.size > 20:
            return f"<numpy.ndarray shape {o.shape}>"
        return o.tolist()
    return str(o)

file_path = "c:\\Users\\utkar\\Desktop\\Assignments\\Summer_Project\\rh20tp_cga_metadata_v1.0.pkl"
try:
    with open(file_path, 'rb') as f:
        data = pickle.load(f)
    
    # Take only the first 2 items to keep it readable
    preview = data[:2]
    
    # Save to a JSON file so we can view it
    out_path = "c:\\Users\\utkar\\Desktop\\Assignments\\Summer_Project\\dataset_preview.json"
    with open(out_path, "w") as f:
        json.dump(preview, f, indent=4, default=default_converter)
        
    print(f"Successfully exported first 2 items to {out_path}")
except Exception as e:
    print(f"Error: {e}")
