# SAM 3D Body - RTSP Stream Processing

Real-time 3D human mesh recovery from RTSP video streams with **live rotating 3D visualization**.

## Quick Start

### 1. Setup Environment

```bash
# Install dependencies with UV
bash setup_with_uv.sh
```

### 2. Get Checkpoints

Request access at https://huggingface.co/facebook/sam-3d-body-vith (approval usually takes hours)

```bash
source .venv/bin/activate
huggingface-cli login
huggingface-cli download facebook/sam-3d-body-vith --local-dir checkpoints/sam-3d-body-vith
```

### 3. Test RTSP Stream

```bash
python test_rtsp_connection.py --rtsp_url rtsp://YOUR_CAMERA_IP:8554/stream
```

### 4. Run Processing

**Standard (2D overlay):**
```bash
python demo_rtsp.py \
  --rtsp_url rtsp://YOUR_CAMERA/stream \
  --checkpoint_path ./checkpoints/sam-3d-body-vith/model.ckpt \
  --mhr_path ./checkpoints/sam-3d-body-vith/assets/mhr_model.pt \
  --detector_name vitdet
```

**3D Rotating Visualization:**
```bash
python demo_rtsp_3d.py \
  --rtsp_url rtsp://YOUR_CAMERA/stream \
  --checkpoint_path ./checkpoints/sam-3d-body-vith/model.ckpt \
  --mhr_path ./checkpoints/sam-3d-body-vith/assets/mhr_model.pt \
  --detector_name vitdet
```

## Features

### `demo_rtsp.py` - Standard Processing
- Real-time 3D mesh recovery
- 2D visualization with skeleton and mesh overlay
- Performance monitoring
- Frame saving

### `demo_rtsp_3d.py` - 3D Visualization 🎥
- **Live rotating 3D meshes** (continuously spinning)
- **Multi-view mode**: Front, rotating, side, top (2x2 grid)
- **Single view mode**: Full-screen rotation
- **Interactive**: Press 'v' to toggle views, 's' to save, 'q' to quit
- **Multiple people**: All rendered together in 3D with different colors

## Keyboard Controls

| Key | Action |
|-----|--------|
| **q** | Quit |
| **s** | Save current frame |
| **v** | Toggle multi-view / single view (3D demo only) |

## Common Options

```bash
# Performance options
--skip_frames 2          # Process every 3rd frame
--max_fps 5              # Limit to 5 FPS
--render_size 384        # Smaller 3D render (faster)

# Detection
--bbox_thresh 0.8        # Detection threshold
--use_mask               # Enable mask conditioning (slower, better quality)

# 3D visualization
--rotation_speed 3.0     # Faster rotation
--single_view            # Single rotating view instead of multi-view

# Output
--output_folder ./out    # Save processed frames
--save_interval 60       # Save every 60 frames
--no_display             # Headless mode
```

## Jetson Orin Recommended Settings

**Standard demo:**
```bash
python demo_rtsp.py \
  --rtsp_url rtsp://camera/stream \
  --checkpoint_path ./checkpoints/sam-3d-body-vith/model.ckpt \
  --mhr_path ./checkpoints/sam-3d-body-vith/assets/mhr_model.pt \
  --detector_name vitdet \
  --skip_frames 2 \
  --max_fps 5
```

**3D demo (optimized):**
```bash
python demo_rtsp_3d.py \
  --rtsp_url rtsp://camera/stream \
  --checkpoint_path ./checkpoints/sam-3d-body-vith/model.ckpt \
  --mhr_path ./checkpoints/sam-3d-body-vith/assets/mhr_model.pt \
  --detector_name vitdet \
  --render_size 384 \
  --rotation_speed 2.0 \
  --single_view \
  --skip_frames 2 \
  --max_fps 5
```

## Performance Expectations (Jetson Orin AGX)

| Configuration | Expected FPS |
|--------------|-------------|
| demo_rtsp.py, ViT-H, with detector | 4-6 FPS |
| demo_rtsp_3d.py, single view, optimized | 2-4 FPS |
| demo_rtsp_3d.py, multi-view | 1-3 FPS |

**Tips for Jetson:**
- Run `sudo jetson_clocks` before processing
- Use ViT-H model (not DINOv3) for better FPS
- Monitor with `tegrastats`

## Common RTSP URLs

```bash
# IP Camera with auth
rtsp://username:password@192.168.1.100:554/stream

# IP Camera without auth
rtsp://192.168.1.100:8554/stream

# Local RTSP server
rtsp://localhost:8554/mystream

# Hikvision
rtsp://admin:password@192.168.1.100:554/Streaming/Channels/101

# Dahua
rtsp://admin:password@192.168.1.100:554/cam/realmonitor?channel=1&subtype=0
```

## No RTSP Camera?

### Stream from webcam:
```bash
# Install MediaMTX
wget https://github.com/bluenviron/mediamtx/releases/download/v1.5.0/mediamtx_v1.5.0_linux_arm64v8.tar.gz
tar -xzf mediamtx_v1.5.0_linux_arm64v8.tar.gz
./mediamtx &

# Stream webcam
ffmpeg -f v4l2 -i /dev/video0 -c:v libx264 -preset ultrafast -f rtsp rtsp://localhost:8554/webcam
```

### Stream from video file:
```bash
ffmpeg -re -stream_loop -1 -i video.mp4 -c copy -f rtsp rtsp://localhost:8554/video
```

## Troubleshooting

**"Failed to connect to RTSP stream"**
- Test with: `python test_rtsp_connection.py --rtsp_url YOUR_URL`
- Try VLC: `vlc YOUR_RTSP_URL`
- Check firewall and network connectivity

**"No humans detected"**
- Lower threshold: `--bbox_thresh 0.5`
- Verify humans are visible in stream

**Low FPS / Slow**
- Use `--skip_frames 2` (process every 3rd frame)
- Use `--max_fps 5`
- Smaller render: `--render_size 384`
- Use `--single_view` (3D demo)
- Disable optional components

**Out of memory**
- Skip more frames: `--skip_frames 5`
- Don't use `--use_mask`
- Use ViT-H instead of DINOv3

## 3D Visualization Details

**Multi-view layout:**
```
┌─────────────┬─────────────┐
│   Front     │  Rotating   │  ← Spins continuously
│   (static)  │  (animated) │
├─────────────┼─────────────┤
│   Side      │    Top      │
└─────────────┴─────────────┘
```

**Multiple people:**
- Each person gets a unique color (blue, orange, yellow, purple, green, cyan)
- All rendered together in shared 3D space
- Spatial relationships preserved

**Rendering:**
- PyRender with professional Raymond lighting
- Smooth rotation (configurable speed)
- High-quality mesh materials
- EGL support for headless rendering

## Files Created

```
demo_rtsp.py              # Standard RTSP processing
demo_rtsp_3d.py           # 3D rotating visualization
test_rtsp_connection.py   # Test RTSP connectivity
setup_with_uv.sh          # Environment setup
pyproject.toml            # Dependencies
RTSP_README.md            # This file
```

## Environment Variables (Optional)

```bash
export SAM3D_MHR_PATH=./checkpoints/sam-3d-body-vith/assets/mhr_model.pt
export SAM3D_DETECTOR_PATH=./checkpoints/detector
export SAM3D_FOV_PATH=./checkpoints/fov

# Then run without specifying paths
python demo_rtsp.py --rtsp_url rtsp://camera/stream --checkpoint_path ./checkpoints/model.ckpt
```

## System Requirements

- **Python**: 3.10 or 3.11
- **GPU**: CUDA-capable (Jetson Orin, RTX series, etc.)
- **RAM**: 8GB+ recommended
- **Storage**: ~5GB for checkpoints

## Support

- **Main README**: See `README.md` for model details
- **Issues**: https://github.com/facebookresearch/sam-3d-body/issues
- **HuggingFace**: https://huggingface.co/facebook/sam-3d-body-vith

---

**Quick reference:** `demo_rtsp.py` = fast 2D overlay, `demo_rtsp_3d.py` = awesome rotating 3D meshes 🎥
