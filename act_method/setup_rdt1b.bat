@echo off
setlocal enabledelayedexpansion

echo ================================================================
echo  RDT-1B (RoboticsDiffusionTransformer) - Windows Setup Script
echo ================================================================
echo.
echo IMPORTANT WARNING:
echo   flash-attn and DeepSpeed (both required by this repo) have
echo   limited or no official support on native Windows. If this
echo   script fails at the flash-attn or deepspeed steps, install
echo   WSL2 + Ubuntu and re-run the equivalent commands there instead:
echo       https://learn.microsoft.com/en-us/windows/wsl/install
echo.
echo   This script assumes you already have:
echo     - Miniconda or Anaconda installed and in PATH
echo     - Git for Windows installed and in PATH
echo     - An NVIDIA GPU with CUDA drivers installed
echo.
pause

:: ---------------------------------------------------------------
:: Check prerequisites
:: ---------------------------------------------------------------
where conda >nul 2>nul
if %errorlevel% neq 0 (
    echo [ERROR] conda not found in PATH.
    echo Install Miniconda from: https://docs.conda.io/en/latest/miniconda.html
    pause
    exit /b 1
)

where git >nul 2>nul
if %errorlevel% neq 0 (
    echo [ERROR] git not found in PATH.
    echo Install Git for Windows from: https://git-scm.com/download/win
    pause
    exit /b 1
)

:: ---------------------------------------------------------------
:: 1. Clone repo
:: ---------------------------------------------------------------
echo.
echo [1/9] Cloning RoboticsDiffusionTransformer repo...
if not exist RoboticsDiffusionTransformer (
    git clone https://github.com/thu-ml/RoboticsDiffusionTransformer.git
    if !errorlevel! neq 0 (
        echo [ERROR] git clone failed. Check your internet connection / git install.
        pause
        exit /b 1
    )
) else (
    echo Repo folder already exists - skipping clone.
)
cd RoboticsDiffusionTransformer

:: ---------------------------------------------------------------
:: 2. Create conda environment
:: ---------------------------------------------------------------
echo.
echo [2/9] Creating conda environment "rdt" (Python 3.10.0)...
call conda create -y -n rdt python=3.10.0
if %errorlevel% neq 0 (
    echo [ERROR] Failed to create conda environment.
    pause
    exit /b 1
)

:: ---------------------------------------------------------------
:: 3. Activate environment
:: ---------------------------------------------------------------
echo.
echo [3/9] Activating environment "rdt"...
call conda activate rdt
if %errorlevel% neq 0 (
    echo [ERROR] Failed to activate conda environment.
    echo Try running "conda init cmd.exe" once, restart your terminal, then re-run this script.
    pause
    exit /b 1
)

:: ---------------------------------------------------------------
:: 4. Install PyTorch
:: ---------------------------------------------------------------
echo.
echo [4/9] Installing PyTorch 2.1.0 (CUDA 12.1 build)...
echo NOTE: If your GPU/driver uses a different CUDA version, edit this
echo       line manually. See: https://pytorch.org/get-started/previous-versions/
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121
if %errorlevel% neq 0 (
    echo [WARNING] PyTorch install failed or had issues. Check CUDA version compatibility.
)

:: ---------------------------------------------------------------
:: 5. Install packaging
:: ---------------------------------------------------------------
echo.
echo [5/9] Installing packaging==24.0...
pip install packaging==24.0

:: ---------------------------------------------------------------
:: 6. Install flash-attn (likely to fail on native Windows)
:: ---------------------------------------------------------------
echo.
echo [6/9] Installing flash-attn (this step commonly fails on native Windows)...
pip install flash-attn --no-build-isolation
if %errorlevel% neq 0 (
    echo.
    echo [WARNING] flash-attn failed to install.
    echo This is expected on native Windows - it needs a Linux build toolchain.
    echo Recommended fix: install WSL2 + Ubuntu, then re-run this setup there
    echo using the equivalent bash commands from the official README:
    echo   https://github.com/thu-ml/RoboticsDiffusionTransformer#installation
    echo.
    pause
)

:: ---------------------------------------------------------------
:: 7. Install remaining requirements
:: ---------------------------------------------------------------
echo.
echo [7/9] Installing remaining requirements.txt packages...
pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo [WARNING] Some packages in requirements.txt may have failed to install.
    echo Review the output above for details.
)

:: ---------------------------------------------------------------
:: 8. Create folder structure for encoders / datasets
:: ---------------------------------------------------------------
echo.
echo [8/9] Creating folders for multi-modal encoders and datasets...
if not exist google mkdir google
if not exist data\datasets mkdir data\datasets

:: ---------------------------------------------------------------
:: 9. Optional: install huggingface_hub for downloading weights/encoders
:: ---------------------------------------------------------------
echo.
echo [9/9] Installing huggingface_hub (for downloading model weights/encoders)...
pip install -U huggingface_hub

echo.
echo ================================================================
echo  Base environment setup complete.
echo ================================================================
echo.
echo REMAINING MANUAL STEPS (not automated - require large downloads
echo and your own dataset/robot-specific choices):
echo.
echo  1. Download the T5 text encoder:
echo       huggingface-cli download google/t5-v1_1-xxl --local-dir google\t5-v1_1-xxl
echo.
echo  2. Download the SigLIP vision encoder:
echo       huggingface-cli download google/siglip-so400m-patch14-384 --local-dir google\siglip-so400m-patch14-384
echo.
echo  3. (Optional) Pre-download the RDT-1B checkpoint locally:
echo       huggingface-cli download robotics-diffusion-transformer/rdt-1b --local-dir rdt-1b
echo     Otherwise you can just pass the model id "robotics-diffusion-transformer/rdt-1b"
echo     directly to --pretrained_model_name_or_path when fine-tuning.
echo.
echo  4. Prepare your fine-tuning dataset (e.g. your own demos) and place/link
echo     it under: data\datasets\my_cool_dataset
echo.
echo  5. Register your dataset in these two files:
echo       configs\dataset_control_freq.json
echo       configs\finetune_datasets.json
echo       configs\finetune_sample_weights.json
echo.
echo  6. Implement your dataset loader in:
echo       data\hdf5_vla_dataset.py
echo     (see README section "Fine-Tuning on Your Own Dataset" for details)
echo.
echo  7. Edit finetune.sh with your paths (model id, encoder paths, output dir).
echo.
echo  8. Run fine-tuning. This requires bash - use WSL2, Git Bash, or Cygwin:
echo       bash finetune.sh
echo.
echo Full reference: https://github.com/thu-ml/RoboticsDiffusionTransformer
echo.
pause