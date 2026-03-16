#!/bin/bash
# SAM 3D Body - Environment Setup Script
# This script prepares your environment for running SAM 3D Body on RTSP streams

set -e

echo "=================================================="
echo "SAM 3D Body - Environment Setup"
echo "=================================================="

# Check if conda is available
if ! command -v conda &> /dev/null; then
    echo "Error: conda is not installed or not in PATH"
    echo "Please install Anaconda or Miniconda first"
    exit 1
fi

# Create conda environment
ENV_NAME="sam_3d_body"
PYTHON_VERSION="3.11"

echo ""
echo "Step 1: Creating conda environment '$ENV_NAME' with Python $PYTHON_VERSION..."
if conda env list | grep -q "^$ENV_NAME "; then
    echo "Environment '$ENV_NAME' already exists. Skipping creation."
    echo "To recreate, run: conda env remove -n $ENV_NAME"
else
    conda create -n $ENV_NAME python=$PYTHON_VERSION -y
    echo "Environment created successfully!"
fi

echo ""
echo "Step 2: Activating environment..."
# Note: These commands show what the user should run
echo "Please run the following command to activate the environment:"
echo "  conda activate $ENV_NAME"
echo ""
echo "Then, run this script again to continue installation."
echo ""

# Check if we're in the correct environment
if [[ "$CONDA_DEFAULT_ENV" != "$ENV_NAME" ]]; then
    echo "Please activate the environment first:"
    echo "  conda activate $ENV_NAME"
    echo "Then run: bash setup_environment.sh"
    exit 0
fi

echo "Environment is active. Continuing installation..."

# Step 3: Install PyTorch
echo ""
echo "Step 3: Installing PyTorch..."
echo "Please ensure you install the correct PyTorch version for your system."
echo "Visit: https://pytorch.org/get-started/locally/"
echo ""
echo "For CUDA 11.8 (recommended for most systems):"
echo "  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118"
echo ""
echo "For CUDA 12.1:"
echo "  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121"
echo ""
echo "For CPU only:"
echo "  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu"
echo ""
read -p "Press Enter after you have installed PyTorch, or Ctrl+C to exit and install it manually..."

# Step 4: Install Python dependencies
echo ""
echo "Step 4: Installing Python dependencies..."
pip install pytorch-lightning pyrender opencv-python yacs scikit-image einops timm dill \
    pandas rich hydra-core hydra-submitit-launcher hydra-colorlog pyrootutils webdataset \
    chump networkx==3.2.1 roma joblib seaborn wandb appdirs appnope ffmpeg cython jsonlines \
    pytest xtcocotools loguru optree fvcore black pycocotools tensorboard huggingface_hub

echo "Python dependencies installed successfully!"

# Step 5: Install Detectron2
echo ""
echo "Step 5: Installing Detectron2..."
pip install 'git+https://github.com/facebookresearch/detectron2.git@a1ce2f9' --no-build-isolation --no-deps

echo "Detectron2 installed successfully!"

# Step 6: Install MoGe (optional but recommended for FOV estimation)
echo ""
echo "Step 6: Installing MoGe (optional, for FOV estimation)..."
read -p "Install MoGe? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    pip install git+https://github.com/microsoft/MoGe.git
    echo "MoGe installed successfully!"
else
    echo "Skipping MoGe installation."
fi

echo ""
echo "=================================================="
echo "Environment setup complete!"
echo "=================================================="
echo ""
echo "Next steps:"
echo "1. Request access to checkpoints at:"
echo "   - https://huggingface.co/facebook/sam-3d-body-dinov3"
echo "   - https://huggingface.co/facebook/sam-3d-body-vith"
echo ""
echo "2. Once approved, authenticate with HuggingFace:"
echo "   huggingface-cli login"
echo ""
echo "3. Download checkpoints:"
echo "   huggingface-cli download facebook/sam-3d-body-dinov3 --local-dir checkpoints/sam-3d-body-dinov3"
echo ""
echo "4. Test your installation:"
echo "   python demo_rtsp.py --rtsp_url <your_rtsp_url> \\"
echo "     --checkpoint_path ./checkpoints/sam-3d-body-dinov3/model.ckpt \\"
echo "     --mhr_path ./checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt"
echo ""
