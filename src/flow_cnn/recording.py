"""Turn one recorded session (camera frames + Vicon poses, one clock) into a training NPZ."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from flow_cnn.data import flight_pairs
from flow_cnn.preprocess import IMAGE_SIZE

POSE_COLUMNS = ("x_m", "y_m", "z_m", "qx", "qy", "qz", "qw")


def read_rows(path):
    # Read a CSV file into a list of dictionaries keyed by its header.
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def rotate_yaw(poses, degrees):
    """Turn each body frame about its own up axis by `degrees`, counter-clockwise."""
    # Right-multiplying by a z-axis quaternion turns Vicon body X onto camera forward.
    half = np.radians(degrees) / 2
    s, c = np.sin(half), np.cos(half)
    x, y, z, w = poses[:, 3:].T
    out = poses.copy()
    out[:, 3:] = np.stack(
        [x * c + y * s, y * c - x * s, z * c + w * s, w * c - z * s], axis=1
    )
    return out


def convert(session, output, camera_latency, yaw_offset_deg=0.0):
    """Write `output` and return how many image pairs pass the training filters."""
    # Refuse paths numpy would rename, and never replace an earlier result.
    session, output = Path(session), Path(output)
    if output.suffix != ".npz":
        raise ValueError(f"{output}: output must end in .npz")
    if output.exists():
        raise FileExistsError(f"{output} already exists; recordings are never overwritten")
    info = json.loads((session / "session.json").read_text())
    camera = read_rows(session / "camera.csv")
    vicon = read_rows(session / "vicon.csv")
    if not camera or not vicon:
        raise ValueError(f"{session}: camera.csv and vicon.csv both need rows")

    # Camera times come from the recorder loop and must only move forward.
    camera_ns = np.array([int(r["host_time_ns"]) for r in camera], dtype=np.int64)
    if np.any(np.diff(camera_ns) <= 0):
        raise ValueError(f"{session}: camera times must strictly increase")

    # Both streams must use the Jetson clock; Vicon PC stamps would be seconds away.
    stamp_ns = np.array([int(r["stamp_ns"]) for r in vicon], dtype=np.int64)
    received_ns = np.array([int(r["received_ns"]) for r in vicon], dtype=np.int64)
    if np.median(np.abs(received_ns - stamp_ns)) > 500_000_000:
        raise ValueError(
            f"{session}: Vicon stamps are not on the Jetson clock; "
            "launch vrpn_mocap with use_vrpn_timestamps:=false"
        )

    # Drop non-finite or non-unit poses, then keep the first pose at each stamp, in time order.
    poses = np.array([[float(r[k]) for k in POSE_COLUMNS] for r in vicon])
    norm = np.linalg.norm(poses[:, 3:], axis=1)
    good = np.isfinite(poses).all(axis=1) & (np.abs(norm - 1) < 0.01)
    stamp_ns, poses = stamp_ns[good], poses[good]
    stamp_ns, first = np.unique(stamp_ns, return_index=True)
    poses = poses[first]
    if not len(poses):
        raise ValueError(f"{session}: no usable Vicon poses")
    if np.median(np.abs(poses[:, 2])) > 20:
        raise ValueError(f"{session}: Vicon heights look like millimetres; stream metres")
    poses[:, 3:] /= np.linalg.norm(poses[:, 3:], axis=1, keepdims=True)
    poses = rotate_yaw(poses, yaw_offset_deg)

    # Every frame must already be the shared 64x64 grayscale crop.
    images = []
    for r in camera:
        with Image.open(session / "frames" / r["file"]) as frame:
            image = np.asarray(frame)
        if image.shape != (IMAGE_SIZE, IMAGE_SIZE) or image.dtype != np.uint8:
            raise ValueError(f"{r['file']}: expected a 64x64 grayscale frame")
        images.append(image)

    # Store seconds from the first frame; latency moves frames back to exposure time.
    origin = camera_ns[0]
    np.savez_compressed(
        output,
        images=np.stack(images),
        image_times=(camera_ns - origin) / 1e9 - camera_latency,
        truth_times=(stamp_ns - origin) / 1e9,
        poses=poses,
        seed=np.int64(info["scene_group"]),
        predictions=np.zeros((0, 5), dtype=np.float32),
    )
    # Report how much of the flight the current training filters will use.
    try:
        return len(flight_pairs(output)[0])
    except ValueError:
        return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path, help="folder written by vicon_recorder.py")
    parser.add_argument("output", type=Path, help="new .npz file to create")
    parser.add_argument(
        "--camera-latency",
        type=float,
        required=True,
        help="seconds from exposure to host timestamp; pass 0 if not yet measured",
    )
    parser.add_argument(
        "--yaw-offset-deg",
        type=float,
        default=0.0,
        help="camera forward relative to Vicon body X, counter-clockwise about up",
    )
    args = parser.parse_args()
    pairs = convert(args.session, args.output, args.camera_latency, args.yaw_offset_deg)
    print(f"Wrote {args.output}: {pairs} image pairs pass the current training filters")


if __name__ == "__main__":
    main()
