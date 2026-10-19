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
