# Copyright (c) Meta Platforms, Inc. and affiliates.
"""
SAM 3D Body - RTSP Stream Demo with 3D Rotating Scene
Process real-time RTSP video streams with live rotating 3D mesh visualization
"""

import argparse
import os
import time
from collections import deque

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

from sam_3d_body import load_sam_3d_body, SAM3DBodyEstimator
from sam_3d_body.visualization.renderer import Renderer


class Rotating3DVisualization:
    """Create rotating 3D visualizations of mesh outputs"""

    def __init__(
        self,
        faces,
        focal_length=1000,
        render_size=(512, 512),
        rotation_speed=2.0,
        multi_view=True,
    ):
        """
        Args:
            faces: Mesh face indices
            focal_length: Camera focal length
            render_size: Size of rendered output (width, height)
            rotation_speed: Rotation speed in degrees per frame
            multi_view: Show multiple views (front, rotating, top, side)
        """
        self.faces = faces
        self.focal_length = focal_length
        self.render_size = render_size
        self.rotation_speed = rotation_speed
        self.multi_view = multi_view
        self.rotation_angle = 0

        self.renderer = Renderer(focal_length=focal_length, faces=faces)

    def render_rotating_view(self, vertices, cam_t, mesh_color=(0.65, 0.74, 0.86)):
        """Render a single rotating view"""
        # Increment rotation angle
        self.rotation_angle = (self.rotation_angle + self.rotation_speed) % 360

        # Render with current rotation
        img = self.renderer.render_rgba(
            vertices,
            cam_t=cam_t,
            rot_angle=self.rotation_angle,
            rot_axis=[0, 1, 0],  # Rotate around Y axis
            mesh_base_color=mesh_color,
            scene_bg_color=(0.95, 0.95, 0.95),
            render_res=self.render_size,
        )

        # Convert to uint8 for display
        img = (img * 255).astype(np.uint8)
        return img

    def render_multi_view(self, vertices, cam_t, mesh_color=(0.65, 0.74, 0.86)):
        """Render multiple views: front, rotating, side, top"""
        views = []

        # Front view
        front = self.renderer.render_rgba(
            vertices,
            cam_t=cam_t,
            rot_angle=0,
            rot_axis=[0, 1, 0],
            mesh_base_color=mesh_color,
            scene_bg_color=(0.95, 0.95, 0.95),
            render_res=self.render_size,
        )
        views.append(front)

        # Rotating view
        self.rotation_angle = (self.rotation_angle + self.rotation_speed) % 360
        rotating = self.renderer.render_rgba(
            vertices,
            cam_t=cam_t,
            rot_angle=self.rotation_angle,
            rot_axis=[0, 1, 0],
            mesh_base_color=mesh_color,
            scene_bg_color=(0.95, 0.95, 0.95),
            render_res=self.render_size,
        )
        views.append(rotating)

        # Side view
        side = self.renderer.render_rgba(
            vertices,
            cam_t=cam_t,
            rot_angle=90,
            rot_axis=[0, 1, 0],
            mesh_base_color=mesh_color,
            scene_bg_color=(0.95, 0.95, 0.95),
            render_res=self.render_size,
        )
        views.append(side)

        # Top view
        top = self.renderer.render_rgba(
            vertices,
            cam_t=cam_t,
            rot_angle=90,
            rot_axis=[1, 0, 0],
            mesh_base_color=mesh_color,
            scene_bg_color=(0.95, 0.95, 0.95),
            render_res=self.render_size,
        )
        views.append(top)

        # Convert all to uint8
        views = [(v * 255).astype(np.uint8) for v in views]

        # Combine into 2x2 grid
        top_row = np.hstack([views[0], views[1]])
        bottom_row = np.hstack([views[2], views[3]])
        combined = np.vstack([top_row, bottom_row])

        # Add labels
        cv2.putText(combined, "Front", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        cv2.putText(combined, "Rotating", (self.render_size[0] + 10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        cv2.putText(combined, "Side", (10, self.render_size[1] + 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        cv2.putText(combined, "Top", (self.render_size[0] + 10, self.render_size[1] + 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

        return combined

    def render_multiple_people(self, outputs, mesh_colors=None):
        """Render multiple people in a single rotating scene"""
        if len(outputs) == 0:
            return None

        if mesh_colors is None:
            # Default colors for multiple people
            COLORS = [
                [0.000, 0.447, 0.741],
                [0.850, 0.325, 0.098],
                [0.929, 0.694, 0.125],
                [0.494, 0.184, 0.556],
                [0.466, 0.674, 0.188],
                [0.301, 0.745, 0.933],
            ]
            mesh_colors = [COLORS[i % len(COLORS)] for i in range(len(outputs))]

        # Extract all vertices and camera translations
        all_vertices = [out["pred_vertices"] for out in outputs]
        all_cam_t = [out["pred_cam_t"] for out in outputs]

        # Increment rotation angle
        self.rotation_angle = (self.rotation_angle + self.rotation_speed) % 360

        # Render all people together with rotation
        views = []

        # Rotating view
        img = self.renderer.render_rgba_multiple(
            all_vertices,
            all_cam_t,
            rot_angle=self.rotation_angle,
            rot_axis=[0, 1, 0],
            mesh_base_color=mesh_colors[0],
            scene_bg_color=(0.95, 0.95, 0.95),
            render_res=self.render_size,
        )
        views.append(img)

        # Side view
        img_side = self.renderer.render_rgba_multiple(
            all_vertices,
            all_cam_t,
            rot_angle=90,
            rot_axis=[0, 1, 0],
            mesh_base_color=mesh_colors[0],
            scene_bg_color=(0.95, 0.95, 0.95),
            render_res=self.render_size,
        )
        views.append(img_side)

        # Convert to uint8
        views = [(v * 255).astype(np.uint8) for v in views]

        # Combine side by side
        combined = np.hstack(views)

        # Add labels
        cv2.putText(combined, "Rotating", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        cv2.putText(combined, "Side View", (self.render_size[0] + 10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

        return combined


class RTSPStreamProcessor3D:
    def __init__(
        self,
        rtsp_url,
        estimator,
        render_size=(512, 512),
        rotation_speed=2.0,
        output_folder=None,
        save_interval=30,
        display=True,
        skip_frames=0,
        max_fps=None,
        multi_view=True,
    ):
        """
        Process RTSP stream with 3D rotating visualization

        Args:
            rtsp_url: RTSP stream URL
            estimator: SAM3DBodyEstimator instance
            render_size: Size of 3D render window
            rotation_speed: Rotation speed in degrees per frame
            output_folder: Optional folder to save processed frames
            save_interval: Save every N frames
            display: Show live visualization window
            skip_frames: Process every N frames
            max_fps: Limit processing to max FPS
            multi_view: Show multiple 3D views
        """
        self.rtsp_url = rtsp_url
        self.estimator = estimator
        self.output_folder = output_folder
        self.save_interval = save_interval
        self.display = display
        self.skip_frames = skip_frames
        self.max_fps = max_fps
        self.multi_view = multi_view

        # Performance tracking
        self.fps_buffer = deque(maxlen=30)
        self.frame_count = 0
        self.processed_count = 0

        # 3D visualization
        self.viz_3d = Rotating3DVisualization(
            faces=estimator.faces,
            focal_length=1000,
            render_size=render_size,
            rotation_speed=rotation_speed,
            multi_view=multi_view,
        )

        if output_folder:
            os.makedirs(output_folder, exist_ok=True)

    def connect_stream(self):
        """Connect to RTSP stream"""
        print(f"Connecting to RTSP stream: {self.rtsp_url}")
        cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not cap.isOpened():
            raise ConnectionError(f"Failed to connect to RTSP stream: {self.rtsp_url}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)

        print(f"Stream connected: {width}x{height} @ {fps:.1f} FPS")
        return cap

    def process_stream(self, bbox_thr=0.8, use_mask=False):
        """Main processing loop with 3D visualization"""
        cap = self.connect_stream()

        print("\n" + "="*60)
        print("Starting RTSP stream processing with 3D visualization...")
        print("Press 'q' to quit, 's' to save, 'v' to toggle view mode")
        print("="*60 + "\n")

        min_frame_time = 1.0 / self.max_fps if self.max_fps else 0
        current_view_mode = "multi" if self.multi_view else "single"

        try:
            while True:
                loop_start = time.time()

                # Read frame
                ret, frame = cap.read()
                if not ret:
                    print("Failed to read frame, attempting to reconnect...")
                    cap.release()
                    time.sleep(1)
                    cap = self.connect_stream()
                    continue

                self.frame_count += 1

                # Skip frames if configured
                if self.skip_frames > 0 and self.frame_count % (self.skip_frames + 1) != 0:
                    continue

                # Convert BGR to RGB for processing
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                # Process frame
                inference_start = time.time()
                try:
                    outputs = self.estimator.process_one_image(
                        frame_rgb,
                        bbox_thr=bbox_thr,
                        use_mask=use_mask,
                    )
                    inference_time = time.time() - inference_start

                    # Create visualizations
                    if len(outputs) > 0:
                        # Resize input frame for display
                        display_frame = cv2.resize(frame, (512, 512))

                        if len(outputs) == 1:
                            # Single person - show multi-view or rotating
                            if current_view_mode == "multi":
                                render_3d = self.viz_3d.render_multi_view(
                                    outputs[0]["pred_vertices"],
                                    outputs[0]["pred_cam_t"],
                                )
                            else:
                                render_3d = self.viz_3d.render_rotating_view(
                                    outputs[0]["pred_vertices"],
                                    outputs[0]["pred_cam_t"],
                                )
                        else:
                            # Multiple people - show all in rotating scene
                            render_3d = self.viz_3d.render_multiple_people(outputs)

                        # Combine input and 3D render
                        if render_3d is not None:
                            # Match heights
                            if render_3d.shape[0] != display_frame.shape[0]:
                                scale = display_frame.shape[0] / render_3d.shape[0]
                                new_w = int(render_3d.shape[1] * scale)
                                new_h = display_frame.shape[0]
                                render_3d = cv2.resize(render_3d, (new_w, new_h))

                            vis_frame = np.hstack([display_frame, render_3d])
                        else:
                            vis_frame = display_frame
                    else:
                        # No humans detected
                        vis_frame = frame.copy()
                        cv2.putText(
                            vis_frame,
                            "No humans detected",
                            (20, 50),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1.0,
                            (0, 0, 255),
                            2,
                        )

                    self.processed_count += 1

                except Exception as e:
                    print(f"Error processing frame {self.frame_count}: {e}")
                    vis_frame = frame.copy()
                    cv2.putText(
                        vis_frame,
                        f"Error: {str(e)[:50]}",
                        (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 0, 255),
                        2,
                    )
                    inference_time = 0

                # Calculate FPS
                loop_time = time.time() - loop_start
                current_fps = 1.0 / loop_time if loop_time > 0 else 0
                self.fps_buffer.append(current_fps)
                avg_fps = np.mean(self.fps_buffer)

                # Add performance overlay
                vis_frame = self._add_info_overlay(
                    vis_frame, avg_fps, inference_time,
                    len(outputs) if 'outputs' in locals() else 0,
                    current_view_mode
                )

                # Display
                if self.display:
                    cv2.imshow('SAM 3D Body - RTSP Stream (3D View)', vis_frame)

                # Save frame if configured
                if self.output_folder and self.processed_count % self.save_interval == 0:
                    output_path = os.path.join(
                        self.output_folder,
                        f"frame_{self.processed_count:06d}.jpg"
                    )
                    cv2.imwrite(output_path, vis_frame)

                # Handle keyboard input
                if self.display:
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        print("\nQuitting...")
                        break
                    elif key == ord('s'):
                        output_path = os.path.join(
                            self.output_folder or ".",
                            f"manual_frame_{self.frame_count:06d}.jpg"
                        )
                        cv2.imwrite(output_path, vis_frame)
                        print(f"Saved: {output_path}")
                    elif key == ord('v'):
                        # Toggle view mode
                        current_view_mode = "single" if current_view_mode == "multi" else "multi"
                        print(f"View mode: {current_view_mode}")

                # FPS limiting
                elapsed = time.time() - loop_start
                if min_frame_time > 0 and elapsed < min_frame_time:
                    time.sleep(min_frame_time - elapsed)

        except KeyboardInterrupt:
            print("\nInterrupted by user")
        finally:
            cap.release()
            if self.display:
                cv2.destroyAllWindows()

            print(f"\nProcessing complete:")
            print(f"  Total frames: {self.frame_count}")
            print(f"  Processed: {self.processed_count}")
            print(f"  Average FPS: {np.mean(self.fps_buffer):.2f}")

    def _add_info_overlay(self, frame, fps, inference_time, num_humans, view_mode):
        """Add performance information overlay"""
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (450, 140), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.3, frame, 0.7, 0)

        y_offset = 35
        cv2.putText(frame, f"FPS: {fps:.1f}", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        y_offset += 30
        cv2.putText(frame, f"Inference: {inference_time*1000:.0f}ms", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        y_offset += 30
        cv2.putText(frame, f"Humans: {num_humans}", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        y_offset += 30
        cv2.putText(frame, f"View: {view_mode}", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        return frame


def main(args):
    # Use command-line args or environment variables
    mhr_path = args.mhr_path or os.environ.get("SAM3D_MHR_PATH", "")
    detector_path = args.detector_path or os.environ.get("SAM3D_DETECTOR_PATH", "")
    segmentor_path = args.segmentor_path or os.environ.get("SAM3D_SEGMENTOR_PATH", "")
    fov_path = args.fov_path or os.environ.get("SAM3D_FOV_PATH", "")

    # Initialize model
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    print(f"Using device: {device}")

    model, model_cfg = load_sam_3d_body(
        args.checkpoint_path, device=device, mhr_path=mhr_path
    )

    # Initialize optional modules
    human_detector, human_segmentor, fov_estimator = None, None, None

    if args.detector_name:
        from tools.build_detector import HumanDetector
        human_detector = HumanDetector(
            name=args.detector_name, device=device, path=detector_path
        )

    if len(segmentor_path):
        from tools.build_sam import HumanSegmentor
        human_segmentor = HumanSegmentor(
            name=args.segmentor_name, device=device, path=segmentor_path
        )

    if args.fov_name:
        from tools.build_fov_estimator import FOVEstimator
        fov_estimator = FOVEstimator(name=args.fov_name, device=device, path=fov_path)

    # Create estimator
    estimator = SAM3DBodyEstimator(
        sam_3d_body_model=model,
        model_cfg=model_cfg,
        human_detector=human_detector,
        human_segmentor=human_segmentor,
        fov_estimator=fov_estimator,
    )

    # Create and run stream processor
    processor = RTSPStreamProcessor3D(
        rtsp_url=args.rtsp_url,
        estimator=estimator,
        render_size=(args.render_size, args.render_size),
        rotation_speed=args.rotation_speed,
        output_folder=args.output_folder if args.output_folder else None,
        save_interval=args.save_interval,
        display=not args.no_display,
        skip_frames=args.skip_frames,
        max_fps=args.max_fps,
        multi_view=not args.single_view,
    )

    processor.process_stream(
        bbox_thr=args.bbox_thresh,
        use_mask=args.use_mask,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="SAM 3D Body RTSP Demo with 3D Rotating Visualization",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Multi-view 3D visualization
  python demo_rtsp_3d.py \\
    --rtsp_url rtsp://192.168.1.100:8554/stream \\
    --checkpoint_path ./checkpoints/sam-3d-body-dinov3/model.ckpt \\
    --mhr_path ./checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt

  # Single rotating view with fast rotation
  python demo_rtsp_3d.py \\
    --rtsp_url rtsp://camera/stream \\
    --checkpoint_path ./checkpoints/model.ckpt \\
    --mhr_path ./checkpoints/mhr_model.pt \\
    --single_view \\
    --rotation_speed 5.0

  # Performance optimized for Jetson
  python demo_rtsp_3d.py \\
    --rtsp_url rtsp://camera/stream \\
    --checkpoint_path ./checkpoints/model.ckpt \\
    --mhr_path ./checkpoints/mhr_model.pt \\
    --render_size 384 \\
    --skip_frames 2 \\
    --max_fps 5

Keyboard Controls:
  q: Quit
  s: Save current frame
  v: Toggle between multi-view and single rotating view
        """
    )

    # Required arguments
    parser.add_argument("--rtsp_url", required=True, type=str, help="RTSP stream URL")
    parser.add_argument("--checkpoint_path", required=True, type=str, help="Model checkpoint path")

    # Optional model components
    parser.add_argument("--detector_name", default="vitdet", type=str)
    parser.add_argument("--segmentor_name", default="sam2", type=str)
    parser.add_argument("--fov_name", default="moge2", type=str)
    parser.add_argument("--detector_path", default="", type=str)
    parser.add_argument("--segmentor_path", default="", type=str)
    parser.add_argument("--fov_path", default="", type=str)
    parser.add_argument("--mhr_path", default="", type=str)

    # Processing options
    parser.add_argument("--bbox_thresh", default=0.8, type=float)
    parser.add_argument("--use_mask", action="store_true", default=False)

    # 3D visualization options
    parser.add_argument("--render_size", default=512, type=int,
                       help="Size of 3D render (default: 512)")
    parser.add_argument("--rotation_speed", default=2.0, type=float,
                       help="Rotation speed in degrees/frame (default: 2.0)")
    parser.add_argument("--single_view", action="store_true", default=False,
                       help="Show single rotating view instead of multi-view")

    # Output options
    parser.add_argument("--output_folder", default="", type=str)
    parser.add_argument("--save_interval", default=30, type=int)
    parser.add_argument("--no_display", action="store_true", default=False)

    # Performance options
    parser.add_argument("--skip_frames", default=0, type=int)
    parser.add_argument("--max_fps", default=None, type=float)

    args = parser.parse_args()
    main(args)
