#!/bin/bash
# SAM 3D Body - Environment Setup Script with UV
# This script prepares your environment for running SAM 3D Body on RTSP streams using UV

set -e

echo "=================================================="
echo "SAM 3D Body - Environment Setup (using UV)"
echo "=================================================="

# Check if uv is installed
if ! command -v uv &> /dev/null; then
    echo "UV is not installed. Installing UV..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    echo ""
    echo "UV installed! Please restart your shell or run:"
    echo "  source \$HOME/.cargo/env"
    echo "Then run this script again."
    exit 0
fi

echo "UV version: $(uv --version)"
echo ""

# Create virtual environment
VENV_NAME=".venv"

if [ -d "$VENV_NAME" ]; then
    echo "Virtual environment already exists at $VENV_NAME"
    read -p "Do you want to recreate it? (y/n) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        echo "Removing existing virtual environment..."
        rm -rf "$VENV_NAME"
    fi
fi

if [ ! -d "$VENV_NAME" ]; then
    echo "Step 1: Creating virtual environment with Python 3.10..."
    uv venv --python 3.10
    echo "Virtual environment created!"
fi

echo ""
echo "Step 2: Activating virtual environment..."
source .venv/bin/activate

echo ""
echo "Step 3: Installing PyTorch..."
echo "Please select your PyTorch installation:"
echo "  1) CUDA 11.8 (recommended for most systems)"
echo "  2) CUDA 12.1"
echo "  3) CUDA 12.4"
echo "  4) CPU only"
read -p "Enter choice (1-4): " choice

case $choice in
    1)
        echo "Installing PyTorch with CUDA 11.8..."
        uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
        ;;
    2)
        echo "Installing PyTorch with CUDA 12.1..."
        uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
        ;;
    3)
        echo "Installing PyTorch with CUDA 12.4..."
        uv pip install torch torchvision torchaudio
        ;;
    4)
        echo "Installing PyTorch (CPU only)..."
        uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
        ;;
    *)
        echo "Invalid choice. Please run the script again."
        exit 1
        ;;
esac

echo ""
echo "Step 4: Installing project dependencies..."
uv pip install -e .

echo ""
echo "Step 5: Installing Detectron2..."
# Detectron2 requires special handling
uv pip install 'git+https://github.com/facebookresearch/detectron2.git@a1ce2f9' --no-build-isolation --no-deps

echo ""
echo "Step 6: Installing MoGe (optional, for FOV estimation)..."
read -p "Install MoGe? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    uv pip install 'git+https://github.com/microsoft/MoGe.git'
    echo "MoGe installed successfully!"
else
    echo "Skipping MoGe installation."
fi

echo ""
echo "=================================================="
echo "Environment setup complete!"
echo "=================================================="
echo ""
echo "Virtual environment is activated at: $VENV_NAME"
echo ""
echo "To activate it in the future, run:"
echo "  source .venv/bin/activate"
echo ""
echo "Next steps:"
echo "1. Request access to checkpoints at:"
echo "   - https://huggingface.co/facebook/sam-3d-body-dinov3"
echo "   - https://huggingface.co/facebook/sam-3d-body-vith"
echo ""
echo "2. Once approved, authenticate with HuggingFace:"
echo "   uv pip install huggingface-hub[cli]"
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

# Test PyTorch installation
echo "Testing PyTorch installation..."
python -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda if torch.cuda.is_available() else \"N/A\"}')"
echo ""
