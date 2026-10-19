"""Capture timestamped camera frames and basic flight metadata for later labeling."""

import cv2
import os
import time
import argparse
from datetime import datetime


def capture_optical_flow_dataset(
    camera_port=0,
    output_dir="dataset",
    resolution=(64, 64),
    height_m=1.0,
    velocity_ms=1.0,
    num_frames=500,
    fps_target=30
):
    """
    Capture frames from a camera for optical flow training data.

    Args:
        camera_port   : Camera index (0 = default, 1 = USB cam, etc.)
        output_dir    : Root directory to save images
        resolution    : Target resolution as (width, height) tuple
        height_m      : Current drone height in meters (for labeling)
        velocity_ms   : Current drone velocity in m/s (for labeling)
        num_frames    : Number of frames to capture per session
        fps_target    : Target capture rate in Hz
    """

    # Keep each capture session in its own folder with its flight settings in the name.
    session_tag = f"h{height_m:.2f}m_v{velocity_ms:.2f}ms"
    session_dir = os.path.join(output_dir, session_tag)
    os.makedirs(session_dir, exist_ok=True)

    print(f"[INFO] Output directory : {session_dir}")
    print(f"[INFO] Resolution       : {resolution[0]}x{resolution[1]}")
    print(f"[INFO] Height           : {height_m} m")
    print(f"[INFO] Velocity         : {velocity_ms} m/s")
    print(f"[INFO] Target frames    : {num_frames}")

    # Open the camera before starting the timed capture loop.
    cap = cv2.VideoCapture(camera_port)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera on port {camera_port}")

    # Request native resolution from camera (downscale handled manually)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    frame_interval = 1.0 / fps_target
    frame_count    = 0
    timestamp_log  = []

    print(f"[INFO] Starting capture — press 'q' to stop early.\n")

    while frame_count < num_frames:
        # Read, timestamp, resize, and save one frame before waiting for the next.
        loop_start = time.time()

        ret, frame = cap.read()
        if not ret:
            print("[WARN] Missed frame, retrying...")
            continue

        # Convert to grayscale (optical flow only needs intensity)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Resize to target resolution
        resized = cv2.resize(gray, resolution, interpolation=cv2.INTER_AREA)

        # Timestamp in microseconds for Kalman filter sync
        ts_us = int(time.time() * 1_000_000)

        # Meaningful filename: session info + frame index + timestamp
        filename = (
            f"frame_{frame_count:05d}"
            f"_h{height_m:.2f}m"
            f"_v{velocity_ms:.2f}ms"
            f"_t{ts_us}.png"
        )
        filepath = os.path.join(session_dir, filename)
        cv2.imwrite(filepath, resized)

        timestamp_log.append({
            "frame":      frame_count,
            "timestamp":  ts_us,
            "height_m":   height_m,
            "velocity_ms": velocity_ms,
            "filename":   filename
        })

        frame_count += 1

        # Live preview (optional — comment out on headless Pi)
        display = cv2.resize(resized, (256, 256), interpolation=cv2.INTER_NEAREST)
        cv2.imshow("Capture Preview", display)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("[INFO] Early stop requested.")
            break

        # Throttle to target FPS
        elapsed = time.time() - loop_start
        sleep_time = frame_interval - elapsed
        if sleep_time > 0:
            time.sleep(sleep_time)

    cap.release()
    cv2.destroyAllWindows()

    # Store the frame timestamps and labels beside the captured images.
    csv_path = os.path.join(session_dir, "metadata.csv")
    with open(csv_path, "w") as f:
        f.write("frame,timestamp_us,height_m,velocity_ms,filename\n")
        for row in timestamp_log:
            f.write(
                f"{row['frame']},"
                f"{row['timestamp']},"
                f"{row['height_m']},"
                f"{row['velocity_ms']},"
                f"{row['filename']}\n"
            )

    print(f"\n[DONE] Captured {frame_count} frames.")
    print(f"[DONE] Metadata saved to {csv_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Optical flow dataset capture")
    parser.add_argument("--port",       type=int,   default=0,    help="Camera port index")
    parser.add_argument("--output",     type=str,   default="dataset")
    parser.add_argument("--width",      type=int,   default=64)
    parser.add_argument("--height",     type=int,   default=64)
    parser.add_argument("--drone-h",    type=float, default=1.0,  help="Drone height in meters")
    parser.add_argument("--drone-v",    type=float, default=1.0,  help="Drone velocity in m/s")
    parser.add_argument("--frames",     type=int,   default=500)
    parser.add_argument("--fps",        type=int,   default=30)
    args = parser.parse_args()

    capture_optical_flow_dataset(
        camera_port=args.port,
        output_dir=args.output,
        resolution=(args.width, args.height),
        height_m=args.drone_h,
        velocity_ms=args.drone_v,
        num_frames=args.frames,
        fps_target=args.fps
    )


# Example: python capture.py --drone-h 1.0 --drone-v 3.0 --frames 500 --fps 30
