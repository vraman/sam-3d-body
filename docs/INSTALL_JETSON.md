# SAM 3D Body - Jetson Orin Setup Guide

Complete setup guide for running SAM 3D Body on NVIDIA Jetson Orin AGX with JetPack 6.0.

## Prerequisites

### Hardware
- NVIDIA Jetson Orin AGX (64GB recommended)
- Sufficient cooling (runs hot during inference)

### Software (Pre-installed with JetPack 6.0)
- JetPack 6.0 (R36.3)
- CUDA 12.2
- cuDNN 8.9
- TensorRT 8.6

Verify JetPack installation:
```bash
# Check JetPack version
cat /etc/nv_tegra_release

# Check CUDA
nvcc --version

# Should show: Cuda compilation tools, release 12.2
```

## First Time Setup

### Step 1: Clone Repository

```bash
git clone https://github.com/facebookresearch/sam-3d-body.git
cd sam-3d-body
```

### Step 2: Create Virtual Environment

```bash
# Create venv with system site-packages (needed for some Jetson libs)
python3 -m venv .venv --system-site-packages
source .venv/bin/activate
```

### Step 3: Install PyTorch 2.3.0 (Jetson-specific)

**IMPORTANT:** Standard PyPI wheels do NOT work on Jetson. Use NVIDIA's Jetson PyPI index:

```bash
pip install --extra-index-url https://pypi.jetson-ai-lab.dev/jp60/cu124 torch==2.3.0
```

Verify:
```bash
python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
# Should output: PyTorch 2.3.0, CUDA: True
```

### Step 4: Install TorchVision 0.18.0 (Jetson-specific)

TorchVision must match PyTorch version. Download from NVIDIA Box:

```bash
# Download the wheel
wget -O /tmp/torchvision-0.18.0a0-cp310-cp310-linux_aarch64.whl \
  "https://nvidia.box.com/shared/static/xpr06qe6ql3l6rj22cu3c45tz1wzi36p.whl"

# Install
pip install /tmp/torchvision-0.18.0a0-cp310-cp310-linux_aarch64.whl
```

Verify:
```bash
python -c "import torchvision; print(f'TorchVision {torchvision.__version__}')"
python -c "from torchvision.ops import nms; print('TorchVision ops OK')"
```

### Step 5: Install SAM 3D Body

```bash
pip install -e .
```

### Step 6: Install Additional Dependencies

```bash
# For webapp
pip install fastapi uvicorn websockets

# For RTSP demos
pip install pyrender trimesh
```

### Step 7: Download Model Checkpoints

Request access at https://huggingface.co/facebook/sam-3d-body-vith (approval usually takes a few hours)

```bash
pip install huggingface_hub
huggingface-cli login
huggingface-cli download facebook/sam-3d-body-vith --local-dir checkpoints/sam-3d-body-vith
```

### Step 8: Verify Installation

```bash
python -c "
import torch
import torchvision
from torchvision.ops import nms

print(f'PyTorch: {torch.__version__}')
print(f'TorchVision: {torchvision.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
print(f'CUDA version: {torch.version.cuda}')

# Test NMS
boxes = torch.tensor([[0, 0, 10, 10], [1, 1, 11, 11]], dtype=torch.float32)
scores = torch.tensor([0.9, 0.8])
result = nms(boxes, scores, 0.5)
print(f'NMS test: PASSED')

from sam_3d_body import load_sam_3d_body
print('SAM 3D Body import: PASSED')
"
```

## PyTorch / TorchVision Version Compatibility

| PyTorch | TorchVision | CUDA | Status |
|---------|-------------|------|--------|
| 2.3.0   | 0.18.0      | 12.2 | Tested, Working |
| 2.5.0   | 0.20.0      | 12.4 | Available, Not Tested |

### NVIDIA Wheel Sources

- **PyTorch**: https://pypi.jetson-ai-lab.dev/jp60/cu124
- **TorchVision**: https://nvidia.box.com/shared/static/xpr06qe6ql3l6rj22cu3c45tz1wzi36p.whl

## Running the Applications

### Web Viewer (Recommended)

Real-time 3D mesh visualization in browser:

```bash
source .venv/bin/activate
export PYOPENGL_PLATFORM=egl

python webapp.py \
  --rtsp_url "rtsp://user:pass@ip:port/stream" \
  --checkpoint_path ./checkpoints/sam-3d-body-vith/model.ckpt \
  --mhr_path ./checkpoints/sam-3d-body-vith/assets/mhr_model.pt \
  --port 8000
```

Access from browser: `http://<jetson-ip>:8000`

Features:
- Real-time 3D mesh visualization with Three.js
- Orbit controls (drag to rotate, scroll to zoom)
- FPS and latency display
- Wireframe toggle
- Multi-person support

### RTSP Demo (2D Overlay)

```bash
source .venv/bin/activate
export PYOPENGL_PLATFORM=egl

python demo_rtsp.py \
  --rtsp_url "rtsp://user:pass@ip:port/stream" \
  --checkpoint_path ./checkpoints/sam-3d-body-vith/model.ckpt \
  --mhr_path ./checkpoints/sam-3d-body-vith/assets/mhr_model.pt \
  --fov_name "" \
  --no_display \
  --output_folder ./rtsp_output
```

## Performance

### Expected Performance (Jetson Orin AGX)

| Component | Time |
|-----------|------|
| ViTDet detection | ~3000ms |
| SAM 3D Body mesh | ~500ms |
| Total per frame | ~3500ms |
| Effective FPS | ~0.3 |

### Optimization Tips

1. Run `sudo jetson_clocks` to maximize GPU/CPU clocks
2. Use `inference_type="body"` (skips hand refinement)
3. Lower `--bbox_thresh` if humans aren't detected
4. The webapp uses frame dropping to minimize latency
5. Monitor with `tegrastats`

## Common Issues

### "Couldn't load custom C++ ops"
TorchVision version mismatch. Must use TorchVision 0.18.x with PyTorch 2.3.0.

**Fix:**
```bash
pip uninstall torchvision
wget -O /tmp/tv.whl "https://nvidia.box.com/shared/static/xpr06qe6ql3l6rj22cu3c45tz1wzi36p.whl"
pip install /tmp/tv.whl
```

### Standard PyPI torchvision fails
Standard wheels are built for x86_64, not ARM64.

**Fix:** Always use NVIDIA wheels for Jetson.

### CUDA not available
```bash
python -c "import torch; print(torch.cuda.is_available())"
# Returns False
```

**Fix:** Ensure JetPack is properly installed. Check with `nvcc --version`.

### Wrong PyTorch version after pip install
Some packages pull in wrong PyTorch version as dependency.

**Fix:**
```bash
pip uninstall torch
pip install --extra-index-url https://pypi.jetson-ai-lab.dev/jp60/cu124 torch==2.3.0
```

### RTSP Connection Issues

Test connectivity:
```bash
python test_rtsp_connection.py --rtsp_url "rtsp://your-url"
ffprobe -v error -show_entries stream=codec_name,width,height "rtsp://your-url"
```

## Files

```
webapp.py                 # Web-based 3D viewer (FastAPI + Three.js)
demo_rtsp.py              # RTSP stream processing with 2D visualization
demo_rtsp_3d.py           # RTSP with rotating 3D visualization
test_rtsp_connection.py   # Test RTSP connectivity
SETUP.md                  # This file
RTSP_README.md            # RTSP demo documentation
```

## Quick Reference

```bash
# Activate environment
source .venv/bin/activate
export PYOPENGL_PLATFORM=egl

# Start web viewer
python webapp.py --rtsp_url "rtsp://..." --checkpoint_path ./checkpoints/sam-3d-body-vith/model.ckpt --mhr_path ./checkpoints/sam-3d-body-vith/assets/mhr_model.pt

# Check PyTorch/CUDA
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```
