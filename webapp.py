# Copyright (c) Meta Platforms, Inc. and affiliates.
"""
SAM 3D Body - Web Application
Real-time 3D human mesh visualization via WebSocket
Uses ViTDet for detection + SAM 3D Body for mesh
"""

import asyncio
import os
import threading
import time
from collections import deque
from typing import Optional

import cv2
import numpy as np
import pyrootutils
import torch

root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", "pyproject.toml", ".sl"],
    pythonpath=True,
    dotenv=True,
)

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
import uvicorn

from sam_3d_body import load_sam_3d_body, SAM3DBodyEstimator


# Global state
estimator: Optional[SAM3DBodyEstimator] = None
human_detector = None
faces: Optional[list] = None
rtsp_url: str = ""


class FrameGrabber:
    """Separate thread to grab frames, always keeping only the latest"""

    def __init__(self, rtsp_url: str):
        self.rtsp_url = rtsp_url
        self.frame = None
        self.lock = threading.Lock()
        self.running = False
        self.thread = None

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._grab_loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=2)

    def _grab_loop(self):
        cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        while self.running:
            ret, frame = cap.read()
            if ret:
                with self.lock:
                    self.frame = frame
            else:
                time.sleep(0.01)

        cap.release()

    def get_latest_frame(self):
        with self.lock:
            frame = self.frame
            self.frame = None
            return frame


app = FastAPI(title="SAM 3D Body Viewer")


def init_model(checkpoint_path: str, mhr_path: str):
    """Initialize ViTDet + SAM 3D Body"""
    global estimator, faces, human_detector

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    # Load ViTDet (stable detector)
    print("Loading ViTDet detector...")
    from tools.build_detector import HumanDetector
    human_detector = HumanDetector(name="vitdet", device=device, path="")
    print("ViTDet loaded!")

    # Load SAM 3D Body
    print(f"Loading SAM 3D Body on {device}...")
    model, model_cfg = load_sam_3d_body(checkpoint_path, device=device, mhr_path=mhr_path)

    estimator = SAM3DBodyEstimator(
        sam_3d_body_model=model,
        model_cfg=model_cfg,
        human_detector=None,  # We control detection manually
        human_segmentor=None,
        fov_estimator=None,
    )

    faces = estimator.faces.tolist()
    print("Models ready!")


async def process_stream(websocket: WebSocket):
    """Process RTSP with ViTDet + SAM 3D Body mesh"""
    grabber = FrameGrabber(rtsp_url)
    grabber.start()

    fps_buffer = deque(maxlen=10)
    faces_sent = False
    last_meshes = []

    print(f"Processing: {rtsp_url}")

    try:
        while True:
            loop_start = time.time()

            frame = grabber.get_latest_frame()
            if frame is None:
                await asyncio.sleep(0.01)
                continue

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_bgr = frame

            try:
                # Run ViTDet detection
                detect_start = time.time()
                boxes = human_detector.run_human_detection(
                    frame_bgr, bbox_thr=0.5, nms_thr=0.3
                )
                detect_time = time.time() - detect_start
                print(f"ViTDet: {len(boxes)} humans, {detect_time*1000:.0f}ms")

                meshes = []
                mesh_time = 0

                if len(boxes) > 0:
                    mesh_start = time.time()
                    outputs = estimator.process_one_image(
                        frame_rgb,
                        bboxes=boxes,
                        use_mask=False,
                        inference_type="body",
                    )
                    mesh_time = time.time() - mesh_start

                    for out in outputs:
                        meshes.append({
                            "vertices": out["pred_vertices"].tolist(),
                            "camera_t": out["pred_cam_t"].tolist(),
                        })
                    last_meshes = meshes
                else:
                    meshes = last_meshes

                loop_time = time.time() - loop_start
                fps = 1.0 / loop_time if loop_time > 0 else 0
                fps_buffer.append(fps)

                message = {
                    "type": "frame",
                    "meshes": meshes,
                    "faces": faces if not faces_sent else None,
                    "fps": round(float(np.mean(fps_buffer)), 1),
                    "detect_ms": round(detect_time * 1000),
                    "mesh_ms": round(mesh_time * 1000),
                    "num_humans": len(boxes),
                }
                faces_sent = True

                try:
                    await websocket.send_json(message)
                except:
                    break

            except Exception as e:
                print(f"Error: {e}")
                import traceback
                traceback.print_exc()

            await asyncio.sleep(0.001)

    finally:
        grabber.stop()


@app.get("/")
async def index():
    return HTMLResponse(content=HTML_TEMPLATE)


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("Client connected")
    try:
        await websocket.send_json({"type": "config", "message": "ViTDet + SAM 3D Body"})
        await process_stream(websocket)
    except WebSocketDisconnect:
        print("Client disconnected")


HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>SAM 3D Body Viewer</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { font-family: system-ui; background: #1a1a2e; color: #eee; overflow: hidden; }
        #container { width: 100vw; height: 100vh; }
        #stats {
            position: fixed; top: 10px; left: 10px;
            background: rgba(0,0,0,0.85); padding: 15px 20px;
            border-radius: 8px; font-size: 13px; min-width: 180px;
        }
        #stats div { margin: 6px 0; }
        .label { color: #888; }
        .value { color: #4ade80; font-weight: bold; font-size: 15px; }
        #status {
            position: fixed; top: 10px; right: 10px;
            padding: 10px 20px; border-radius: 20px; font-size: 12px; font-weight: bold;
        }
        .connected { background: #22c55e; color: #000; }
        .disconnected { background: #ef4444; color: #fff; }
        #controls {
            position: fixed; bottom: 20px; left: 50%; transform: translateX(-50%);
            display: flex; gap: 10px;
        }
        button {
            padding: 10px 20px; border: none; border-radius: 5px;
            cursor: pointer; font-size: 14px; background: #3b82f6; color: #fff;
        }
        button:hover { background: #2563eb; }
    </style>
</head>
<body>
    <div id="container"></div>
    <div id="stats">
        <div><span class="label">FPS:</span> <span class="value" id="fps">0</span></div>
        <div><span class="label">Detect:</span> <span class="value" id="detect">0</span><span class="label"> ms</span></div>
        <div><span class="label">Mesh:</span> <span class="value" id="mesh">0</span><span class="label"> ms</span></div>
        <div><span class="label">Humans:</span> <span class="value" id="humans">0</span></div>
    </div>
    <div id="status" class="disconnected">Disconnected</div>
    <div id="controls">
        <button onclick="resetCamera()">Reset View</button>
        <button onclick="toggleWireframe()">Wireframe</button>
        <button onclick="toggleAutoRotate()">Auto Rotate</button>
    </div>

    <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
    <script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
    <script>
        let scene, camera, renderer, controls, meshes = [], faces = null, wireframe = false;

        function init() {
            scene = new THREE.Scene();
            scene.background = new THREE.Color(0x1a1a2e);
            camera = new THREE.PerspectiveCamera(60, innerWidth/innerHeight, 0.1, 1000);
            camera.position.set(0, 0, 3);
            renderer = new THREE.WebGLRenderer({antialias: true});
            renderer.setSize(innerWidth, innerHeight);
            document.getElementById('container').appendChild(renderer.domElement);
            controls = new THREE.OrbitControls(camera, renderer.domElement);
            controls.enableDamping = true;
            scene.add(new THREE.AmbientLight(0xffffff, 0.6));
            const light = new THREE.DirectionalLight(0xffffff, 0.8);
            light.position.set(5, 5, 5);
            scene.add(light);
            const grid = new THREE.GridHelper(10, 20, 0x444444, 0x222222);
            grid.rotation.x = Math.PI / 2;
            scene.add(grid);
            addEventListener('resize', () => {
                camera.aspect = innerWidth/innerHeight;
                camera.updateProjectionMatrix();
                renderer.setSize(innerWidth, innerHeight);
            });
            connectWS();
            animate();
        }

        function connectWS() {
            const ws = new WebSocket(`ws://${location.host}/ws`);
            ws.onopen = () => {
                document.getElementById('status').className = 'connected';
                document.getElementById('status').textContent = 'Connected';
            };
            ws.onclose = () => {
                document.getElementById('status').className = 'disconnected';
                document.getElementById('status').textContent = 'Reconnecting...';
                setTimeout(connectWS, 1000);
            };
            ws.onmessage = (e) => {
                const d = JSON.parse(e.data);
                if (d.type === 'frame') {
                    if (d.faces) faces = d.faces;
                    document.getElementById('fps').textContent = d.fps || 0;
                    document.getElementById('detect').textContent = d.detect_ms || 0;
                    document.getElementById('mesh').textContent = d.mesh_ms || 0;
                    document.getElementById('humans').textContent = d.num_humans || 0;
                    if (d.meshes?.length > 0) updateMeshes(d.meshes);
                }
            };
        }

        function updateMeshes(newMeshes) {
            meshes.forEach(m => { scene.remove(m); m.geometry.dispose(); m.material.dispose(); });
            meshes = [];
            if (!faces) return;
            newMeshes.forEach(md => {
                const geo = new THREE.BufferGeometry();
                geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(md.vertices.flat()), 3));
                geo.setIndex(new THREE.BufferAttribute(new Uint32Array(faces.flat()), 1));
                geo.computeVertexNormals();
                const mat = new THREE.MeshPhongMaterial({color: 0x4a90d9, side: THREE.DoubleSide, wireframe});
                const mesh = new THREE.Mesh(geo, mat);
                if (md.camera_t) mesh.position.set(md.camera_t[0], -md.camera_t[1], -md.camera_t[2]);
                mesh.rotation.x = Math.PI;
                scene.add(mesh);
                meshes.push(mesh);
            });
        }

        function resetCamera() { camera.position.set(0,0,3); controls.reset(); }
        function toggleWireframe() { wireframe = !wireframe; meshes.forEach(m => m.material.wireframe = wireframe); }
        function toggleAutoRotate() { controls.autoRotate = !controls.autoRotate; }
        function animate() { requestAnimationFrame(animate); controls.update(); renderer.render(scene, camera); }
        init();
    </script>
</body>
</html>
"""


def main():
    import argparse
    parser = argparse.ArgumentParser(description="SAM 3D Body Web Viewer")
    parser.add_argument("--rtsp_url", required=True)
    parser.add_argument("--checkpoint_path", required=True)
    parser.add_argument("--mhr_path", required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", default=8000, type=int)
    args = parser.parse_args()

    global rtsp_url
    rtsp_url = args.rtsp_url
    init_model(args.checkpoint_path, args.mhr_path)

    print(f"\n{'='*50}")
    print(f"ViTDet + SAM 3D Body")
    print(f"Supports multiple people")
    print(f"http://10.0.0.226:{args.port}")
    print(f"{'='*50}\n")

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
