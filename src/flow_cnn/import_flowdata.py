"""Turn one FlowData image folder plus its laptop Vicon CSV into a training NPZ.

Both files carry Unix-time nanosecond stamps (Jetson and laptop clocks, each
NTP-synced), so poses are matched to frames by wall-clock time.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

from flow_cnn.data import flight_pairs
from flow_cnn.preprocess import IMAGE_SIZE
from flow_cnn.recording import rotate_yaw

POSE_COLUMNS = ("x_mm", "y_mm", "z_mm", "qx", "qy", "qz", "qw")


def convert(frames_dir, vicon_csv, output, seed, clock_offset=0.0, yaw_offset_deg=0.0):
    """Write `output`; return eligible pairs at 0.3–5.2 m. clock_offset is camera minus Vicon, s."""
    frames_dir, output = Path(frames_dir), Path(output)
    if output.exists():
        raise FileExistsError(f"{output} already exists; recordings are never overwritten")
    with open(frames_dir / "frames.csv", newline="") as f:
        frames = list(csv.DictReader(f))
    with open(vicon_csv, newline="") as f:
        vicon = [
            r for r in csv.DictReader(f)
            if r["pose_occluded"] == "0" and r["pose_valid"] == "1"
        ]
    camera_ns = np.array([int(r["host_receive_time_unix_ns"]) for r in frames])
    if np.any(np.diff(camera_ns) <= 0):
        raise ValueError(f"{frames_dir}: frame times must strictly increase")

    # Keep visible, unit-quaternion poses in millimetres → metres, one per stamp.
    stamp_ns = np.array([int(r["host_receive_unix_ns"]) for r in vicon])
    poses = np.array([[float(r[k]) for k in POSE_COLUMNS] for r in vicon])
    good = np.abs(np.linalg.norm(poses[:, 3:], axis=1) - 1) < 0.01
    stamp_ns, first = np.unique(stamp_ns[good], return_index=True)
    poses = poses[good][first]
    poses[:, :3] /= 1000
    poses[:, 3:] /= np.linalg.norm(poses[:, 3:], axis=1, keepdims=True)
    poses = rotate_yaw(poses, yaw_offset_deg)

    images = []
    for r in frames:
        with Image.open(frames_dir / r["file"]) as frame:
            image = np.asarray(frame)
        if image.shape != (IMAGE_SIZE, IMAGE_SIZE) or image.dtype != np.uint8:
            raise ValueError(f"{r['file']}: expected a 64x64 grayscale frame")
        images.append(image)

    # Seconds from the first frame; the offset moves frames onto the Vicon clock.
    origin = camera_ns[0]
    # live_eval.py also logs shadow-mode predictions for `evaluate --live`.
    predictions = np.zeros((0, 5))
    if (frames_dir / "predictions.csv").exists():
        with open(frames_dir / "predictions.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        if rows:
            first = np.array([int(r["first_time_unix_ns"]) for r in rows])
            second = np.array([int(r["second_time_unix_ns"]) for r in rows])
            predictions = np.column_stack(
                [
                    (first - origin) / 1e9 - clock_offset,
                    (second - origin) / 1e9 - clock_offset,
                    [[float(r[k]) for k in ("forward_mps", "right_mps", "model_ms")] for r in rows],
                ]
            )
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        images=np.stack(images),
        image_times=(camera_ns - origin) / 1e9 - clock_offset,
        truth_times=(stamp_ns - origin) / 1e9,
        poses=poses,
        seed=np.int64(seed),
        predictions=predictions,
    )
    return len(flight_pairs(output, height_range=(0.3, 5.2), allow_empty=True)[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames_dir", type=Path, help="FlowData folder with frames.csv")
    parser.add_argument("vicon_csv", type=Path)
    parser.add_argument("output", type=Path, help="new .npz file to create")
    parser.add_argument("--seed", type=int, required=True, help="scene-group id; unique per split")
    parser.add_argument("--clock-offset", type=float, default=0.0)
    parser.add_argument("--yaw-offset-deg", type=float, default=0.0)
    args = parser.parse_args()
    pairs = convert(
        args.frames_dir, args.vicon_csv, args.output, args.seed,
        args.clock_offset, args.yaw_offset_deg,
    )
    print(f"Wrote {args.output}: {pairs} pairs pass the filters at 0.3–5.2 m")


if __name__ == "__main__":
    main()
