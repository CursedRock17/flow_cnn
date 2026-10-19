"""Record camera frames and Vicon VRPN poses on the Jetson clock for NPZ conversion."""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import threading
import time

from PIL import Image

from flow_cnn.preprocess import square_crop_resize


def record(device, body, scene_group, output, seconds):
    # Import camera and ROS libraries here so `--help` works on any machine.
    import cv2
    import rclpy
    from geometry_msgs.msg import PoseStamped
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.signals import SignalHandlerOptions

    # Create a fresh folder so a recording cannot overwrite an earlier flight.
    (output / "frames").mkdir(parents=True, exist_ok=False)
    camera = cv2.VideoCapture(device)
    if not camera.isOpened():
        raise RuntimeError(f"Could not open camera device {device}")
    ok, frame = camera.read()
    if not ok:
        raise RuntimeError("Camera returned no frames")
    (output / "session.json").write_text(
        json.dumps(
            {
                "scene_group": scene_group,
                "vicon_body": body,
                "camera_device": device,
                "source_width": frame.shape[1],
                "source_height": frame.shape[0],
            },
            indent=2,
        )
        + "\n"
    )

    # Keep Ctrl+C for this script so the files are closed cleanly.
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("flow_cnn_recorder")
    vicon_file = (output / "vicon.csv").open("w", newline="")
    vicon = csv.writer(vicon_file)
    vicon.writerow(["stamp_ns", "received_ns", "x_m", "y_m", "z_m", "qx", "qy", "qz", "qw"])
    pose_count = 0

    def on_pose(msg):
        # vrpn_mocap stamps poses with the Jetson clock unless use_vrpn_timestamps is set.
        nonlocal pose_count
        received = time.time_ns()
        stamp = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        p, q = msg.pose.position, msg.pose.orientation
        vicon.writerow([stamp, received, p.x, p.y, p.z, q.x, q.y, q.z, q.w])
        pose_count += 1

    # Best-effort QoS accepts both reliable and best-effort publishers.
    node.create_subscription(
        PoseStamped, f"/vrpn_mocap/{body}/pose", on_pose, qos_profile_sensor_data
    )
    stop = threading.Event()

    def spin():
        # Only this thread touches vicon.csv until it is joined below.
        while not stop.is_set():
            rclpy.spin_once(node, timeout_sec=0.1)

    spinner = threading.Thread(target=spin)
    spinner.start()

    frame_count = 0
    start = time.monotonic()
    try:
        with (output / "camera.csv").open("w", newline="") as camera_file:
            frames = csv.writer(camera_file)
            frames.writerow(["frame", "host_time_ns", "file"])
            while time.monotonic() - start < seconds:
                ok, frame = camera.read()
                # Stamp on the same clock as rclpy, straight after the frame arrives.
                received = time.time_ns()
                if not ok:
                    raise RuntimeError(f"Camera stopped after {frame_count} frames")
                gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                name = f"frame_{frame_count:05d}.png"
                Image.fromarray(square_crop_resize(gray)).save(output / "frames" / name)
                frames.writerow([frame_count, received, name])
                frame_count += 1
    except KeyboardInterrupt:
        print("Stopped early")
    finally:
        # Stop the ROS thread before closing the file it writes to.
        stop.set()
        spinner.join()
        camera.release()
        node.destroy_node()
        rclpy.shutdown()
        vicon_file.close()

    # Report the achieved rates so a bad camera mode or missing Vicon stream shows up now.
    elapsed = time.monotonic() - start
    print(
        f"Saved {frame_count} frames ({frame_count / elapsed:.1f} Hz) "
        f"and {pose_count} Vicon poses to {output}"
    )
    if pose_count == 0:
        print(f"No poses arrived on /vrpn_mocap/{body}/pose; check vrpn_mocap and the body name")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--body", required=True, help="Vicon rigid-body name published by vrpn_mocap")
    parser.add_argument(
        "--scene-group",
        type=int,
        required=True,
        help="same number for flights that must stay in one split, e.g. one floor and lighting setup",
    )
    parser.add_argument("--seconds", type=float, required=True, help="recording length")
    parser.add_argument("--device", type=int, default=4, help="OpenCV camera index")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error("--seconds must be positive")

    # Use a timestamped default path to keep repeated recordings separate.
    output = args.output or Path("recordings") / datetime.now().strftime("flight_%Y%m%d_%H%M%S")
    record(args.device, args.body, args.scene_group, output, args.seconds)


if __name__ == "__main__":
    main()
