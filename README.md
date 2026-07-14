# Robotic Block Stacking with Imitation Learning

This repository contains multiple machine learning approaches for training a robotic arm (Franka Panda) to stack blocks using the RH20T dataset. We benchmark three distinct architectures to evaluate their efficacy in imitation learning and robotic manipulation.

## 📥 Datasets and Pre-trained Models

You do not need to download the massive datasets or train the models from scratch! We have uploaded the processed datasets and the final pre-trained checkpoints for all three architectures.

**[Download Models and Datasets from Google Drive](https://drive.google.com/drive/folders/1YZSlpGxHMDT4l51b9btRKiYbwfJABVw2?usp=drive_link)**

After downloading, place the model weights (`.pth`, `.pt`, `.ckpt`) into their respective method folders as outlined below.

---

## 🚀 Architectures & Training Instructions

### 1. Two-Stream Diffusion Transformer (DiT)
*Location: `two_stream_method/`*

This method uses a Two-Stream DiT architecture to learn robust robotic trajectories via denoising diffusion, using VideoMAE and Spatial ViT for vision.

**To Train:**
```bash
python two_stream_method/train.py
```
**To Simulate/Evaluate:**
Ensure `dit_checkpoint_best.pth` is in the `two_stream_method` folder.
```bash
python two_stream_method/simulation.py
```

### 2. ACT (Action Chunking with Transformers)
*Location: `act_method/`*

This leverages the state-of-the-art ACT framework to predict "chunks" of actions rather than single steps, reducing compounding errors in long-horizon tasks.

**To Prepare Data:**
```bash
python act_method/rh20t_to_act_hdf5.py
```
**To Train:**
```bash
python act_method/act/imitate_episodes.py --task_name stacking --batch_size 8 --num_epochs 2000
```
**To Simulate/Evaluate:**
Ensure `policy_epoch_1500_seed_0.ckpt` is placed inside `act_method/act_checkpoints/`.
```bash
python act_method/pybullet_act_eval.py
```

### 3. Phase-Based Method (SAM 2)
*Location: `phase_method/`*

This approach segments the robotic task into distinct semantic phases using Meta's SAM 2 (Segment Anything 2) and trains low-dimensional policies for individual phases.

**To Train:**
```bash
python phase_method/train_diffusion_policy.py
python phase_method/train_regression_policy.py
```
*(Both policies will save as `.pt` files in the `phase_method` directory).*

---

## 🛠️ Environment Setup

1. Install PyTorch (with CUDA support for Windows).
2. Install PyBullet for physics simulation:
   ```bash
   pip install pybullet
   ```
3. Install dependencies for the specific models (Transformers, Diffusers, etc.):
   ```bash
   pip install transformers diffusers h5py numpy opencv-python
   ```

## 📝 License
This project is for educational and research purposes.
