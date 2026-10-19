# Camera + Vicon NPZ Adapter Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Record camera frames and Vicon poses on one Jetson clock, and convert each recording into the training NPZ that `flow_cnn.train` already reads.

**Architecture:** A shared preprocessing function (`flow_cnn.preprocess.square_crop_resize`) fixes the 64×64 square crop. A pure-Python converter (`flow_cnn.recording`) reads a session folder (frames + two CSVs + `session.json`) and writes the NPZ, refusing data on the wrong clock or in the wrong units. A hardware-only recorder script (`vicon_recorder.py`) runs on the Jetson, reads the camera with OpenCV and subscribes to `vrpn_mocap` poses with `rclpy`, and writes that session folder.

**Tech Stack:** Python ≥3.10, numpy, Pillow (already dependencies); OpenCV and ROS 2 Humble `rclpy` + `vrpn_mocap` on the Jetson only; pytest.

**Spec:** `docs/superpowers/specs/2026-10-12-camera-vicon-npz-adapter-design.md`

## Global Constraints

- Do not add package dependencies to `pyproject.toml`. `cv2` and `rclpy` are imported only inside `vicon_recorder.record()`, so `--help` and the tests run without them.
- Do not change `src/flow_cnn/data.py`, `model.py`, `train.py`, `evaluate.py`, or the eligibility filters.
- NPZ output fields, exactly: `images` (N×64×64 uint8), `image_times` (N float64 seconds), `truth_times` (M float64 seconds, same clock), `poses` (M×7 float64: x, y, z metres, qx, qy, qz, qw), `seed` (int64 = scene group), `predictions` (0×5 float32).
- Session folder format, exactly (Task 3 writes it, Task 2 reads it):
  - `session.json`: `{"scene_group": int, "vicon_body": str, "camera_device": int, "source_width": int, "source_height": int}` (the converter reads only `scene_group`)
  - `camera.csv`: header `frame,host_time_ns,file`; `host_time_ns` is `time.time_ns()` (Unix ns, Jetson clock)
  - `frames/<file>`: 64×64 grayscale (mode `L`) PNG, named `frame_00000.png`, …
  - `vicon.csv`: header `stamp_ns,received_ns,x_m,y_m,z_m,qx,qy,qz,qw`; `stamp_ns` from `PoseStamped.header.stamp`, `received_ns` is `time.time_ns()` in the subscription callback
- Times in the NPZ are seconds from the first camera frame: `(ns - camera_ns[0]) / 1e9`, with `camera_latency` subtracted from image times only.
- Never overwrite an existing output (recorder folder or NPZ).
- Every frame goes through `flow_cnn.preprocess.square_crop_resize`. No other crop or resize code.
- Match the repo style: module docstring, a short one-line comment above each logical block, no type annotations.
- Run tests with `.venv/bin/python -m pytest`.

## Review Focus

1. **VRPN streams millimetres.** A median height above 20 must raise `ValueError` mentioning "millimetres". Otherwise every pair fails the 1.2–2.0 m filter without any explanation. Tested in Task 2.
2. **`vrpn_mocap` launched with `use_vrpn_timestamps:=true`.** Pose stamps would then come from the Vicon PC clock, seconds away from the camera times. A median `|received_ns - stamp_ns|` above 0.5 s must raise `ValueError` mentioning `use_vrpn_timestamps`. Tested in Task 2.
3. **Repeated, NaN, or zero-quaternion Vicon rows.** These come from VRPN repeats or tracking glitches. They must be dropped, keeping the first copy of a repeated stamp, so they don't corrupt nearby labels. Tested in Task 2.
4. **A recording where nothing passes the filters** (drone on the ground, or a frame rate with no frames 0.1 ± 0.008 s apart). The NPZ must still be written and the converter must return or print 0 usable pairs, not a traceback. Tested in Task 2.
5. **Re-running conversion onto an existing file, or an output path without `.npz`.** `np.savez_compressed` silently appends `.npz`, which would dodge the existence check. Both must raise and leave the existing file untouched. Tested in Task 2.

---

### Task 1: Shared square-crop preprocessing

**Files:**
- Create: `src/flow_cnn/preprocess.py`
- Test: `tests/test_preprocess.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `flow_cnn.preprocess.IMAGE_SIZE = 64` and `square_crop_resize(gray) -> np.ndarray`. It takes a 2-D uint8 array of any shape and returns a (64, 64) uint8 array. It raises `ValueError` for anything that isn't 2-D uint8.

- [ ] **Step 1: Install the test dependencies**

Run: `.venv/bin/python -m pip install -e '.[test]'`
Expected: ends with `Successfully installed ...` (or "Requirement already satisfied"); then `.venv/bin/python -m pytest -q` shows the existing tests passing.

- [ ] **Step 2: Write the failing tests**

Create `tests/test_preprocess.py`:

```python
"""Checks that every frame is cropped and shrunk the same way for training and inference."""

import numpy as np
import pytest

from flow_cnn.preprocess import square_crop_resize


def test_wide_frame_keeps_only_the_centre_square():
    # An 800x600 frame loses 100 columns on each side; bright edges must not leak in.
    frame = np.zeros((600, 800), dtype=np.uint8)
    frame[:, :100] = 255
    frame[:, 700:] = 255
    out = square_crop_resize(frame)
    assert out.shape == (64, 64) and out.dtype == np.uint8
    assert out.max() == 0


def test_tall_frame_is_cropped_top_and_bottom():
    # A portrait frame is cropped the same way along its long side.
    frame = np.zeros((800, 600), dtype=np.uint8)
    frame[:100] = 255
    frame[700:] = 255
    assert square_crop_resize(frame).max() == 0


def test_resize_averages_pixel_blocks():
    # Each 2x2 block of a 128x128 frame becomes exactly one output pixel.
    small = (np.arange(64 * 64) % 256).astype(np.uint8).reshape(64, 64)
    frame = np.repeat(np.repeat(small, 2, axis=0), 2, axis=1)
    np.testing.assert_array_equal(square_crop_resize(frame), small)


def test_colour_or_float_frames_are_rejected():
    # The caller must convert to 8-bit grayscale first.
    with pytest.raises(ValueError):
        square_crop_resize(np.zeros((600, 800, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        square_crop_resize(np.zeros((600, 800), dtype=np.float32))
```

- [ ] **Step 3: Run the tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_preprocess.py -v`
Expected: collection error `ModuleNotFoundError: No module named 'flow_cnn.preprocess'`

- [ ] **Step 4: Write the implementation**

Create `src/flow_cnn/preprocess.py`:

```python
"""Shared camera preprocessing: centre square crop, then 64x64 area resize."""

import numpy as np
from PIL import Image

IMAGE_SIZE = 64


def square_crop_resize(gray):
    """Crop an 8-bit grayscale frame to its centre square and shrink it to 64x64."""
    # Cropping before resizing keeps x and y pixel motion on the same scale.
    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError("expected a 2-D uint8 grayscale frame")
    height, width = gray.shape
    side = min(height, width)
    top, left = (height - side) // 2, (width - side) // 2
    square = np.ascontiguousarray(gray[top : top + side, left : left + side])
    # Box filtering averages whole pixel areas, like OpenCV's INTER_AREA.
    return np.asarray(Image.fromarray(square).resize((IMAGE_SIZE, IMAGE_SIZE), Image.BOX))
```

- [ ] **Step 5: Run the tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_preprocess.py -v`
Expected: 4 passed

- [ ] **Step 6: Commit**

```bash
git add src/flow_cnn/preprocess.py tests/test_preprocess.py
git commit -m "feat: add shared square-crop 64x64 preprocessing"
```

---

### Task 2: Session-to-NPZ converter

**Files:**
- Create: `src/flow_cnn/recording.py`
- Test: `tests/test_recording.py`

**Interfaces:**
- Consumes: `flow_cnn.preprocess.IMAGE_SIZE` (Task 1); `flow_cnn.data.flight_pairs(path)` (existing; returns `(images, labels, ends, indices)` and raises `ValueError` when no pair passes the filters); the session folder format in Global Constraints.
- Produces:
  - `flow_cnn.recording.convert(session, output, camera_latency, yaw_offset_deg=0.0) -> int`: writes the NPZ and returns the number of image pairs that pass the training filters.
  - `flow_cnn.recording.rotate_yaw(poses, degrees) -> np.ndarray`.
  - CLI: `python -m flow_cnn.recording SESSION OUTPUT.npz --camera-latency SECONDS [--yaw-offset-deg DEG]`.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_recording.py`:

```python
"""Checks that recorded camera and Vicon streams become a valid training NPZ."""

import csv
import json

import numpy as np
from PIL import Image
import pytest

from flow_cnn.data import flight_pairs
from flow_cnn.recording import convert

START_NS = 1_791_320_457_000_000_000  # a realistic Unix time in nanoseconds


def write_session(path, *, z=1.5, stamp_offset_ns=0, extra_vicon_rows=()):
    # Build a fake 2 s flight: 30 Hz camera, 100 Hz Vicon, facing +x and moving +x at 1 m/s.
    rng = np.random.default_rng(0)
    (path / "frames").mkdir(parents=True)
    (path / "session.json").write_text(json.dumps({"scene_group": 3, "vicon_body": "Drone"}))
    with (path / "camera.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "host_time_ns", "file"])
        for i in range(60):
            name = f"frame_{i:05d}.png"
            texture = rng.integers(0, 256, (64, 64), dtype=np.uint8)
            Image.fromarray(texture).save(path / "frames" / name)
            writer.writerow([i, START_NS + round(i * 1e9 / 30), name])
    with (path / "vicon.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["stamp_ns", "received_ns", "x_m", "y_m", "z_m", "qx", "qy", "qz", "qw"])
        for k in range(-50, 250):  # -0.5 s to 2.49 s around the camera frames
            stamp = START_NS + k * 10_000_000
            writer.writerow([stamp + stamp_offset_ns, stamp + 2_000_000, k / 100, 0, z, 0, 0, 0, 1])
        writer.writerows(extra_vicon_rows)
    return path


def test_converted_session_has_the_training_fields_and_correct_labels(tmp_path):
    # Every NPZ field matches the README contract, and labels match the true motion.
    session = write_session(tmp_path / "flight")
    out = tmp_path / "flight.npz"
    assert convert(session, out, camera_latency=0.0) == 57
    with np.load(out) as r:
        assert r["images"].shape == (60, 64, 64) and r["images"].dtype == np.uint8
        assert r["poses"].shape == (300, 7)
        assert int(r["seed"]) == 3
        assert r["predictions"].shape == (0, 5)
        np.testing.assert_allclose(r["image_times"][:2], [0, 1 / 30], atol=1e-9)
    _, labels, _, _ = flight_pairs(out)
    np.testing.assert_allclose(labels, [[1, 0]] * len(labels), atol=1e-4)


def test_camera_latency_moves_image_times_earlier(tmp_path):
    # Latency shifts frames back toward exposure time and leaves Vicon times alone.
    session = write_session(tmp_path / "flight")
    convert(session, tmp_path / "a.npz", camera_latency=0.0)
    convert(session, tmp_path / "b.npz", camera_latency=0.03)
    with np.load(tmp_path / "a.npz") as a, np.load(tmp_path / "b.npz") as b:
        np.testing.assert_allclose(a["image_times"] - b["image_times"], 0.03)
        np.testing.assert_array_equal(a["truth_times"], b["truth_times"])


def test_yaw_offset_turns_vicon_body_axes_to_camera_axes(tmp_path):
    # If camera forward is 90 degrees left of body X, +x motion is to the camera's right.
    session = write_session(tmp_path / "flight")
    out = tmp_path / "flight.npz"
    convert(session, out, camera_latency=0.0, yaw_offset_deg=90)
    _, labels, _, _ = flight_pairs(out)
    np.testing.assert_allclose(labels, [[0, 1]] * len(labels), atol=1e-4)


def test_millimetre_positions_are_refused(tmp_path):
    # Heights in millimetres would fail every filter without an explanation.
    session = write_session(tmp_path / "flight", z=1500.0)
    with pytest.raises(ValueError, match="millimetres"):
        convert(session, tmp_path / "flight.npz", camera_latency=0.0)


def test_vicon_stamps_from_another_clock_are_refused(tmp_path):
    # use_vrpn_timestamps:=true would stamp poses with the Vicon PC clock.
    session = write_session(tmp_path / "flight", stamp_offset_ns=3_000_000_000)
    with pytest.raises(ValueError, match="use_vrpn_timestamps"):
        convert(session, tmp_path / "flight.npz", camera_latency=0.0)


def test_bad_and_repeated_vicon_rows_are_dropped(tmp_path):
    # A repeated stamp keeps its first copy; NaN and zero-quaternion rows are discarded.
    t = START_NS + 50 * 10_000_000  # 0.5 s, already in the file
    rows = [
        [t, t, 99, 99, 1.5, 0, 0, 0, 1],
        [t + 1, t + 1, "nan", 0, 1.5, 0, 0, 0, 1],
        [t + 2, t + 2, 0, 0, 1.5, 0, 0, 0, 0],
    ]
    session = write_session(tmp_path / "flight", extra_vicon_rows=rows)
    out = tmp_path / "flight.npz"
    convert(session, out, camera_latency=0.0)
    with np.load(out) as r:
        assert r["poses"].shape == (300, 7)
    _, labels, _, _ = flight_pairs(out)
    np.testing.assert_allclose(labels, [[1, 0]] * len(labels), atol=1e-4)


def test_session_with_no_usable_pairs_is_still_written(tmp_path):
    # A drone sitting on the floor fails the height filter; keep the file and report zero.
    session = write_session(tmp_path / "flight", z=0.1)
    out = tmp_path / "flight.npz"
    assert convert(session, out, camera_latency=0.0) == 0
    assert out.exists()


def test_existing_output_is_never_overwritten(tmp_path):
    # Conversion must not replace an earlier result.
    session = write_session(tmp_path / "flight")
    out = tmp_path / "flight.npz"
    out.write_bytes(b"keep me")
    with pytest.raises(FileExistsError):
        convert(session, out, camera_latency=0.0)
    assert out.read_bytes() == b"keep me"


def test_output_must_be_an_npz_path(tmp_path):
    # numpy would silently append .npz and dodge the existence check.
    session = write_session(tmp_path / "flight")
    with pytest.raises(ValueError, match=".npz"):
        convert(session, tmp_path / "flight_out", camera_latency=0.0)


def test_frames_of_the_wrong_size_are_refused(tmp_path):
    # Frames must already be the shared 64x64 crop; name the bad file.
    session = write_session(tmp_path / "flight")
    Image.fromarray(np.zeros((32, 32), np.uint8)).save(session / "frames" / "frame_00007.png")
    with pytest.raises(ValueError, match="frame_00007.png"):
        convert(session, tmp_path / "flight.npz", camera_latency=0.0)
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_recording.py -v`
Expected: collection error `ModuleNotFoundError: No module named 'flow_cnn.recording'`

- [ ] **Step 3: Write the implementation**

Create `src/flow_cnn/recording.py`:

```python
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
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_recording.py -v`
Expected: 10 passed

- [ ] **Step 5: Check the CLI and the full suite**

Run: `.venv/bin/python -m flow_cnn.recording --help && .venv/bin/python -m pytest -q`
Expected: usage text listing `--camera-latency` and `--yaw-offset-deg`; then all tests pass.

- [ ] **Step 6: Commit**

```bash
git add src/flow_cnn/recording.py tests/test_recording.py
git commit -m "feat: convert recorded camera and Vicon sessions to training NPZ"
```

---

### Task 3: Jetson recorder script and README

**Files:**
- Create: `vicon_recorder.py` (repository root, beside `arducam_capture.py`)
- Modify: `README.md` (workflow step 1, the Arducam paragraph, the inference example, the "For real camera and Vicon data" paragraph; a new section is added after "Install and use")

**Interfaces:**
- Consumes: `flow_cnn.preprocess.square_crop_resize` (Task 1); the session folder format in Global Constraints, which Task 2's converter reads.
- Produces: `vicon_recorder.py --body NAME --scene-group N --seconds S [--device 4] [--output DIR]`.

This task has no unit tests. It needs a camera and ROS 2, and the logic that can be tested lives in Tasks 1–2. Verification is a syntax check plus `--help` on the dev machine, followed by the hardware checklist in Step 5, which the person runs on the Jetson.

- [ ] **Step 1: Write the recorder**

Create `vicon_recorder.py`:

```python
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
```

- [ ] **Step 2: Check it compiles and `--help` runs without ROS or OpenCV**

Run: `.venv/bin/python -m py_compile vicon_recorder.py && .venv/bin/python vicon_recorder.py --help`
Expected: usage text listing `--body`, `--scene-group`, `--seconds`, `--device`, `--output`; no `ImportError`.

- [ ] **Step 3: Update the README**

In `README.md`, make these exact edits.

(a) Replace workflow step 1:

```
1. Record camera images and synchronized reference poses, then save each flight
   in the NPZ format described below. The current capture scripts do not create
   this training format; a camera and pose-data adapter must prepare it.
```

with:

```
1. Record a flight on the Jetson with `vicon_recorder.py`, then convert it with
   `python -m flow_cnn.recording` into the NPZ format described below (see
   "Recording a flight with Vicon").
```

(b) In the paragraph starting `For a camera-only sample,`, replace `It does not record Vicon poses or create a training
NPZ, so its output is useful for checking the camera rather than training the CNN.` with `It does not record Vicon poses or create a training
NPZ; use `vicon_recorder.py` for training flights.`

(c) Insert this new section right before `## Recording contract and current limitations`:

````
## Recording a flight with Vicon

Recording runs on the Jetson Orin Nano (JetPack 6, ROS 2 Humble). Vicon poses
arrive over VRPN through `vrpn_mocap`; camera frames and poses are both stamped
with the Jetson clock, so no clock sync between machines is needed.

Set up once on the Jetson. The virtual environment must see the system `rclpy`
and OpenCV:

```bash
sudo apt install ros-humble-vrpn-mocap
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install --no-deps -e .
```

For each flight, start the VRPN client in one terminal (leave
`use_vrpn_timestamps` at its default `false`):

```bash
source /opt/ros/humble/setup.bash
ros2 launch vrpn_mocap client.launch.yaml server:=<vicon-pc-ip> port:=3883
```

and record in another:

```bash
source /opt/ros/humble/setup.bash && source .venv/bin/activate
python3 vicon_recorder.py --body <vicon-body-name> --scene-group 1 \
  --seconds 120 --output recordings/flight_001
```

Use the same `--scene-group` number for flights that share a floor and lighting
setup; `check_splits` then keeps them out of each other's splits. The recorder
crops each frame to a centred square and stores it at 64×64, prints the frame
rate it achieved, and warns if no Vicon poses arrived.

Convert the session on any machine with this package installed:

```bash
python -m flow_cnn.recording recordings/flight_001 recordings/flight_001.npz \
  --camera-latency 0
```

`--camera-latency` is the delay in seconds from exposure to the frame's host
timestamp; 0 means it has not been measured yet. `--yaw-offset-deg` gives the
camera's forward direction relative to the Vicon body's X axis (counter-clockwise),
for example from the hand-eye calibration. The converter refuses Vicon data in
millimetres or stamped on another clock, and prints how many image pairs pass the
training filters.
````

(d) In the inference example, replace the line `two-frame, 64×64 grayscale input used during training:` with `two-frame, 64×64 grayscale input used during training, built with
`flow_cnn.preprocess.square_crop_resize`:`

(e) Replace the paragraph starting `For real camera and Vicon data, an adapter must provide` (through `are.`) with:

```
`vicon_recorder.py` and `flow_cnn.recording` provide synchronized timestamps and
the shared camera preprocessing, but the camera latency and the camera-to-body
yaw offset still have to be measured and passed to the converter. The older
capture scripts do not produce the training format. The eligibility filters are
unchanged and were set for the original experiment.
```

- [ ] **Step 4: Run the full suite**

Run: `.venv/bin/python -m pytest -q`
Expected: all tests pass (README edits change no code).

- [ ] **Step 5: Hardware checklist (run by the person on the Jetson, not automated)**

1. `ros2 topic hz /vrpn_mocap/<body>/pose` shows about the Vicon rate (≥ 100 Hz).
2. `ros2 topic echo --once /vrpn_mocap/<body>/pose` shows `position.z` in metres (e.g. about 0.1 with the drone on the floor) and `header.stamp` within a second of `date +%s`.
3. Record 10 s with the drone held still: the recorder reports about 30 Hz and a nonzero pose count, and `frames/` holds square 64×64 crops.
4. Convert it: the converter writes the NPZ without errors. A still drone near the floor reports 0 usable pairs, which is expected.
5. Record a short hover flight between 1.2 and 2.0 m and convert it: usable pairs > 0.

- [ ] **Step 6: Commit**

```bash
git add vicon_recorder.py README.md
git commit -m "feat: add Jetson camera + Vicon VRPN recorder and document recording"
```
