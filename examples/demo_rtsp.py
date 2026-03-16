# Copyright (c) Meta Platforms, Inc. and affiliates.
"""
SAM 3D Body - RTSP Stream Demo
Process real-time RTSP video streams for 3D human mesh recovery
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
from tools.vis_utils import visualize_sample_together


class RTSPStreamProcessor:
    def __init__(
        self,
        rtsp_url,
        estimator,
        output_folder=None,
        save_interval=30,
        display=True,
        skip_frames=0,
        max_fps=None,
    ):
        """
        Process RTSP stream for 3D human mesh recovery

        Args:
            rtsp_url: RTSP stream URL
            estimator: SAM3DBodyEstimator instance
            output_folder: Optional folder to save processed frames
            save_interval: Save every N frames (default: 30)
            display: Show live visualization window
            skip_frames: Process every N frames (0 = process all)
            max_fps: Limit processing to max FPS (None = no limit)
        """
        self.rtsp_url = rtsp_url
        self.estimator = estimator
        self.output_folder = output_folder
        self.save_interval = save_interval
        self.display = display
        self.skip_frames = skip_frames
        self.max_fps = max_fps

        # Performance tracking
        self.fps_buffer = deque(maxlen=30)
        self.frame_count = 0
        self.processed_count = 0

        if output_folder:
            os.makedirs(output_folder, exist_ok=True)

    def connect_stream(self):
        """Connect to RTSP stream with retry logic"""
        print(f"Connecting to RTSP stream: {self.rtsp_url}")

        # OpenCV VideoCapture with RTSP
        cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)

        # Set buffer size to reduce latency
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        # Optional: Set specific codec or transport protocol
        # cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'H264'))

        if not cap.isOpened():
            raise ConnectionError(f"Failed to connect to RTSP stream: {self.rtsp_url}")

        # Get stream properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)

        print(f"Stream connected: {width}x{height} @ {fps:.1f} FPS")

        return cap

    def process_stream(self, bbox_thr=0.8, use_mask=False):
        """Main processing loop"""
        cap = self.connect_stream()

        print("\n" + "="*60)
        print("Starting RTSP stream processing...")
        print("Press 'q' to quit, 's' to save current frame")
        print("="*60 + "\n")

        min_frame_time = 1.0 / self.max_fps if self.max_fps else 0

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

                    # Visualize results
                    if len(outputs) > 0:
                        vis_frame = visualize_sample_together(
                            frame, outputs, self.estimator.faces
                        )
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
                        f"Processing Error: {str(e)[:50]}",
                        (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 0, 255),
                        2,
                    )
                    inference_time = 0

                # Calculate and display FPS
                loop_time = time.time() - loop_start
                current_fps = 1.0 / loop_time if loop_time > 0 else 0
                self.fps_buffer.append(current_fps)
                avg_fps = np.mean(self.fps_buffer)

                # Add performance overlay
                vis_frame = self._add_info_overlay(
                    vis_frame, avg_fps, inference_time, len(outputs) if 'outputs' in locals() else 0
                )

                # Display
                if self.display:
                    # Resize for display if too large
                    display_frame = vis_frame
                    if vis_frame.shape[1] > 1920:
                        scale = 1920 / vis_frame.shape[1]
                        new_width = 1920
                        new_height = int(vis_frame.shape[0] * scale)
                        display_frame = cv2.resize(vis_frame, (new_width, new_height))

                    cv2.imshow('SAM 3D Body - RTSP Stream', display_frame)

                # Save frame if configured
                if self.output_folder and self.processed_count % self.save_interval == 0:
                    output_path = os.path.join(
                        self.output_folder,
                        f"frame_{self.processed_count:06d}.jpg"
                    )
                    cv2.imwrite(output_path, vis_frame.astype(np.uint8))
                    print(f"Saved frame: {output_path}")

                # Handle keyboard input
                if self.display:
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        print("\nQuitting...")
                        break
                    elif key == ord('s'):
                        # Manual save
                        output_path = os.path.join(
                            self.output_folder or ".",
                            f"manual_frame_{self.frame_count:06d}.jpg"
                        )
                        cv2.imwrite(output_path, vis_frame.astype(np.uint8))
                        print(f"Manually saved: {output_path}")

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

    def _add_info_overlay(self, frame, fps, inference_time, num_humans):
        """Add performance information overlay to frame"""
        overlay = frame.copy()

        # Semi-transparent background for text
        cv2.rectangle(overlay, (10, 10), (400, 120), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.3, frame, 0.7, 0)

        # Add text
        y_offset = 35
        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (20, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )

        y_offset += 30
        cv2.putText(
            frame,
            f"Inference: {inference_time*1000:.0f}ms",
            (20, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )

        y_offset += 30
        cv2.putText(
            frame,
            f"Humans detected: {num_humans}",
            (20, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )

        return frame


def main(args):
    # Use command-line args or environment variables
    mhr_path = args.mhr_path or os.environ.get("SAM3D_MHR_PATH", "")
    detector_path = args.detector_path or os.environ.get("SAM3D_DETECTOR_PATH", "")
    segmentor_path = args.segmentor_path or os.environ.get("SAM3D_SEGMENTOR_PATH", "")
    fov_path = args.fov_path or os.environ.get("SAM3D_FOV_PATH", "")

    # Initialize sam-3d-body model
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
    processor = RTSPStreamProcessor(
        rtsp_url=args.rtsp_url,
        estimator=estimator,
        output_folder=args.output_folder if args.output_folder else None,
        save_interval=args.save_interval,
        display=not args.no_display,
        skip_frames=args.skip_frames,
        max_fps=args.max_fps,
    )

    processor.process_stream(
        bbox_thr=args.bbox_thresh,
        use_mask=args.use_mask,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="SAM 3D Body RTSP Stream Demo - Real-time Human Mesh Recovery",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage with RTSP stream
  python demo_rtsp.py \\
    --rtsp_url rtsp://192.168.1.100:8554/stream \\
    --checkpoint_path ./checkpoints/sam-3d-body-dinov3/model.ckpt \\
    --mhr_path ./checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt

  # With all optional components and output saving
  python demo_rtsp.py \\
    --rtsp_url rtsp://camera.local/live \\
    --checkpoint_path ./checkpoints/sam-3d-body-dinov3/model.ckpt \\
    --mhr_path ./checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt \\
    --detector_name vitdet \\
    --fov_name moge2 \\
    --output_folder ./rtsp_output \\
    --save_interval 60

  # Performance optimization: skip frames and limit FPS
  python demo_rtsp.py \\
    --rtsp_url rtsp://192.168.1.100:8554/stream \\
    --checkpoint_path ./checkpoints/sam-3d-body-dinov3/model.ckpt \\
    --skip_frames 2 \\
    --max_fps 10

Environment Variables:
  SAM3D_MHR_PATH: Path to MHR asset
  SAM3D_DETECTOR_PATH: Path to human detection model folder
  SAM3D_SEGMENTOR_PATH: Path to human segmentation model folder
  SAM3D_FOV_PATH: Path to FOV estimation model folder
        """,
    )

    # Required arguments
    parser.add_argument(
        "--rtsp_url",
        required=True,
        type=str,
        help="RTSP stream URL (e.g., rtsp://192.168.1.100:8554/stream)",
    )
    parser.add_argument(
        "--checkpoint_path",
        required=True,
        type=str,
        help="Path to SAM 3D Body model checkpoint",
    )

    # Optional model components
    parser.add_argument(
        "--detector_name",
        default="vitdet",
        type=str,
        help="Human detection model (default: vitdet)",
    )
    parser.add_argument(
        "--segmentor_name",
        default="sam2",
        type=str,
        help="Human segmentation model (default: sam2)",
    )
    parser.add_argument(
        "--fov_name",
        default="moge2",
        type=str,
        help="FOV estimation model (default: moge2)",
    )
    parser.add_argument(
        "--detector_path",
        default="",
        type=str,
        help="Path to human detection model folder",
    )
    parser.add_argument(
        "--segmentor_path",
        default="",
        type=str,
        help="Path to human segmentation model folder",
    )
    parser.add_argument(
        "--fov_path",
        default="",
        type=str,
        help="Path to FOV estimation model folder",
    )
    parser.add_argument(
        "--mhr_path",
        default="",
        type=str,
        help="Path to MHR asset file",
    )

    # Processing options
    parser.add_argument(
        "--bbox_thresh",
        default=0.8,
        type=float,
        help="Bounding box detection threshold (default: 0.8)",
    )
    parser.add_argument(
        "--use_mask",
        action="store_true",
        default=False,
        help="Use mask-conditioned prediction",
    )

    # Output options
    parser.add_argument(
        "--output_folder",
        default="",
        type=str,
        help="Save processed frames to this folder (optional)",
    )
    parser.add_argument(
        "--save_interval",
        default=30,
        type=int,
        help="Save every N processed frames (default: 30)",
    )
    parser.add_argument(
        "--no_display",
        action="store_true",
        default=False,
        help="Disable live display window",
    )

    # Performance options
    parser.add_argument(
        "--skip_frames",
        default=0,
        type=int,
        help="Process every N frames (0 = process all, 1 = every other frame, etc.)",
    )
    parser.add_argument(
        "--max_fps",
        default=None,
        type=float,
        help="Limit processing to maximum FPS (default: no limit)",
    )

    args = parser.parse_args()
    main(args)
