# SAM 3D Body - RTSP Examples

Real-time 3D human mesh recovery from RTSP video streams.

## Quick Start

```bash
# Install with RTSP dependencies
pip install -e ".[rtsp]"

# Get checkpoints (request access first at huggingface.co/facebook/sam-3d-body-vith)
huggingface-cli login
huggingface-cli download facebook/sam-3d-body-vith --local-dir checkpoints/sam-3d-body-vith

# Run web viewer
python webapp.py rtsp://camera-ip:554/stream \
  --checkpoint_path ../checkpoints/sam-3d-body-vith/model.ckpt \
  --mhr_path ../checkpoints/sam-3d-body-vith/assets/mhr_model.pt

# Open http://localhost:8000
```

## Examples Overview

| File | Description |
|------|-------------|
| `webapp.py` | Web-based 3D viewer (FastAPI + Three.js) |
| `demo_rtsp.py` | RTSP processing with 2D skeleton overlay |
| `demo_rtsp_3d.py` | RTSP with rotating 3D mesh visualization |
| `test_rtsp_connection.py` | Test RTSP connectivity |

## Web Viewer (`webapp.py`)

Real-time 3D mesh visualization in browser:

```bash
python webapp.py rtsp://user:pass@ip:554/stream \
  --checkpoint_path ../checkpoints/sam-3d-body-vith/model.ckpt \
  --mhr_path ../checkpoints/sam-3d-body-vith/assets/mhr_model.pt \
  --port 8000
```

Features:
- Real-time 3D mesh with Three.js
- Orbit controls (drag to rotate, scroll to zoom)
- FPS and latency display
- Wireframe toggle
- Multi-person support

## CLI Demo (`demo_rtsp.py`)

2D skeleton and mesh overlay on video:

```bash
python demo_rtsp.py \
  --rtsp_url rtsp://camera/stream \
  --checkpoint_path ../checkpoints/sam-3d-body-vith/model.ckpt \
  --mhr_path ../checkpoints/sam-3d-body-vith/assets/mhr_model.pt \
  --detector_name vitdet
```

## 3D Demo (`demo_rtsp_3d.py`)

Rotating 3D mesh visualization:

```bash
python demo_rtsp_3d.py \
  --rtsp_url rtsp://camera/stream \
  --checkpoint_path ../checkpoints/sam-3d-body-vith/model.ckpt \
  --mhr_path ../checkpoints/sam-3d-body-vith/assets/mhr_model.pt \
  --detector_name vitdet
```

Features:
- Live rotating 3D meshes
- Multi-view mode: Front, rotating, side, top (2x2 grid)
- Single view mode: Full-screen rotation
- Press 'v' to toggle views

## Detector Options

| Detector | Speed | Accuracy | Flag |
|----------|-------|----------|------|
| ViTDet | Slow (~3s) | High | `--detector_name vitdet` |
| YOLOv8 | Fast (~50ms) | Good | `--detector_name yolov8` |

YOLOv8 is recommended for real-time applications.

## Keyboard Controls

| Key | Action |
|-----|--------|
| **q** | Quit |
| **s** | Save current frame |
| **v** | Toggle multi-view / single view (3D demo) |

## Common Options

```bash
# Performance
--skip_frames 2          # Process every 3rd frame
--max_fps 5              # Limit FPS
--render_size 384        # Smaller 3D render

# Detection
--bbox_thresh 0.8        # Detection threshold
--use_mask               # Enable mask conditioning

# Output
--output_folder ./out    # Save frames
--no_display             # Headless mode
```

## Common RTSP URL Formats

| Camera Brand | URL Format |
|--------------|------------|
| Generic | `rtsp://ip:554/stream` |
| Hikvision | `rtsp://user:pass@ip:554/Streaming/Channels/101` |
| Dahua/Amcrest | `rtsp://user:pass@ip:554/cam/realmonitor?channel=1&subtype=0` |
| Reolink | `rtsp://user:pass@ip:554/h264Preview_01_main` |

## No RTSP Camera?

Stream from webcam:
```bash
# Install MediaMTX
wget https://github.com/bluenviron/mediamtx/releases/download/v1.5.0/mediamtx_v1.5.0_linux_arm64v8.tar.gz
tar -xzf mediamtx*.tar.gz && ./mediamtx &

# Stream webcam
ffmpeg -f v4l2 -i /dev/video0 -c:v libx264 -preset ultrafast -f rtsp rtsp://localhost:8554/webcam
```

## Performance (Jetson Orin AGX)

| Configuration | Expected FPS |
|--------------|-------------|
| webapp.py, YOLOv8 | 2-4 FPS |
| demo_rtsp.py, ViTDet | 0.3 FPS |
| demo_rtsp_3d.py, optimized | 1-3 FPS |

Tips:
- Run `sudo jetson_clocks` before processing
- Use YOLOv8 instead of ViTDet for real-time
- Use `--skip_frames 2` for smoother experience

## Troubleshooting

**"Failed to connect to RTSP stream"**
```bash
python test_rtsp_connection.py --rtsp_url YOUR_URL
```

**"No humans detected"**
- Lower threshold: `--bbox_thresh 0.5`

**Out of memory**
- Use `--skip_frames 5`
- Don't use `--use_mask`

## Platform Support

See [docs/INSTALL_JETSON.md](../docs/INSTALL_JETSON.md) for NVIDIA Jetson setup.
