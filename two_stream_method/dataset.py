from lerobot.datasets.lerobot_dataset import LeRobotDataset
import os

dataset_name = "lerobot/aloha_static_battery"
local_save_folder = os.path.join(os.getcwd(), "my_robot_data")

print(f"Downloading {dataset_name} to {local_save_folder}...")

dataset = LeRobotDataset(dataset_name, root=local_save_folder)

print("\nDataset Successfully Saved Locally!")
print(f"Check the folder: {local_save_folder}")
print(f"Total number of video frames: {dataset.num_frames}")