#!/usr/bin/env python3
"""
Test RTSP Stream Connection
Simple script to verify RTSP stream connectivity before running SAM 3D Body
"""

import argparse
import sys
import time

import cv2
import numpy as np


def test_rtsp_connection(rtsp_url, duration=10, save_frame=None):
    """
    Test RTSP stream connection and display basic info

    Args:
        rtsp_url: RTSP stream URL
        duration: How long to test in seconds
        save_frame: Optional path to save a test frame
    """
    print("="*60)
    print("RTSP Stream Connection Test")
    print("="*60)
    print(f"\nStream URL: {rtsp_url}")
    print("Attempting to connect...")

    # Try to connect
    cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        print("\n❌ FAILED to connect to RTSP stream!")
        print("\nTroubleshooting tips:")
        print("  1. Verify the RTSP URL is correct")
        print("  2. Check network connectivity to the camera/server")
        print("  3. Ensure the RTSP server is running")
        print("  4. Check firewall settings")
        print("  5. Try with VLC: vlc", rtsp_url)
        print("  6. Try with FFplay: ffplay", rtsp_url)
        return False

    # Get stream properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    codec = int(cap.get(cv2.CAP_PROP_FOURCC))
    codec_str = "".join([chr((codec >> 8 * i) & 0xFF) for i in range(4)])

    print("\n✅ Successfully connected to RTSP stream!")
    print("\nStream Properties:")
    print(f"  Resolution: {width}x{height}")
    print(f"  FPS: {fps:.1f}" if fps > 0 else "  FPS: Unknown")
    print(f"  Codec: {codec_str}")

    # Test frame reading
    print(f"\nTesting stream for {duration} seconds...")
    print("Press 'q' to quit early\n")

    frame_count = 0
    error_count = 0
    start_time = time.time()
    last_fps_time = start_time
    fps_frames = 0

    try:
        while True:
            ret, frame = cap.read()

            if not ret:
                error_count += 1
                print(f"⚠️  Failed to read frame (errors: {error_count})")
                if error_count > 10:
                    print("\n❌ Too many consecutive errors. Stream may be unstable.")
                    break
                time.sleep(0.1)
                continue

            error_count = 0  # Reset error count on successful read
            frame_count += 1
            fps_frames += 1

            # Calculate actual FPS
            current_time = time.time()
            if current_time - last_fps_time >= 1.0:
                actual_fps = fps_frames / (current_time - last_fps_time)
                print(f"Frames received: {frame_count} | Actual FPS: {actual_fps:.1f} | "
                      f"Resolution: {frame.shape[1]}x{frame.shape[0]}")
                fps_frames = 0
                last_fps_time = current_time

            # Save first frame if requested
            if save_frame and frame_count == 1:
                cv2.imwrite(save_frame, frame)
                print(f"\n✅ Saved test frame to: {save_frame}")

            # Display frame
            display_frame = frame.copy()
            cv2.putText(
                display_frame,
                f"Frame: {frame_count}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
            cv2.imshow('RTSP Stream Test', display_frame)

            # Check for quit
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("\nUser quit.")
                break

            # Check duration
            if current_time - start_time >= duration:
                print(f"\nTest duration ({duration}s) completed.")
                break

    except KeyboardInterrupt:
        print("\n\nInterrupted by user.")
    finally:
        cap.release()
        cv2.destroyAllWindows()

    # Summary
    elapsed = time.time() - start_time
    avg_fps = frame_count / elapsed if elapsed > 0 else 0

    print("\n" + "="*60)
    print("Test Summary:")
    print(f"  Duration: {elapsed:.1f}s")
    print(f"  Frames received: {frame_count}")
    print(f"  Average FPS: {avg_fps:.1f}")
    print(f"  Errors: {error_count}")

    if frame_count > 0:
        print("\n✅ Stream is working and ready for SAM 3D Body processing!")
        return True
    else:
        print("\n❌ Stream test failed - no frames received.")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Test RTSP stream connection before running SAM 3D Body",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic test
  python test_rtsp_connection.py --rtsp_url rtsp://192.168.1.100:8554/stream

  # Test for 30 seconds and save a frame
  python test_rtsp_connection.py \\
    --rtsp_url rtsp://192.168.1.100:8554/stream \\
    --duration 30 \\
    --save_frame test_frame.jpg

Common RTSP URLs:
  - IP Camera: rtsp://username:password@192.168.1.100:554/stream
  - Local server: rtsp://localhost:8554/stream
  - MediaMTX: rtsp://localhost:8554/mystream
        """
    )

    parser.add_argument(
        "--rtsp_url",
        required=True,
        type=str,
        help="RTSP stream URL to test"
    )
    parser.add_argument(
        "--duration",
        default=10,
        type=int,
        help="Test duration in seconds (default: 10)"
    )
    parser.add_argument(
        "--save_frame",
        default=None,
        type=str,
        help="Save a test frame to this path (optional)"
    )

    args = parser.parse_args()

    success = test_rtsp_connection(
        args.rtsp_url,
        duration=args.duration,
        save_frame=args.save_frame
    )

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
