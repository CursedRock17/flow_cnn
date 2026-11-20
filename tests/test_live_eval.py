"""Shadow-mode logs must line up with the pairs training and evaluation use."""

import csv
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import torch

from flow_cnn.import_flowdata import convert
from flow_cnn.model import VelocityCNN

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location("live_eval", ROOT / "live_eval.py")
live_eval = importlib.util.module_from_spec(spec)
spec.loader.exec_module(live_eval)


def test_pairer_matches_training_pair_rule():
    pairer = live_eval.Pairer()
    image = np.zeros((64, 64), dtype=np.uint8)
    times = [int(t * 1e9) for t in np.arange(10) * 0.0333]
    pairs = [pairer.add(t, image) for t in times]
    assert pairs[:3] == [None, None, None]
    assert pairs[3][0] == times[0]  # 0.0999 s earlier, within the 8 ms tolerance
    assert pairs[3][1].shape == (2, 64, 64)


def test_live_log_scores_with_evaluate(tmp_path):
    # A FlowData-style folder plus predictions.csv converts and scores against Vicon.
    folder, frames_ns = tmp_path / "live", 1_800_000_000_000_000_000 + np.arange(12) * 50_000_000
    folder.mkdir()
    with open(folder / "frames.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "host_receive_time_unix_ns", "source_width", "source_height", "file"])
        for i, t in enumerate(frames_ns):
            image = np.roll(np.indices((64, 64)).sum(0) % 2 * 255, i, axis=0).astype(np.uint8)
            Image.fromarray(image).save(folder / f"frame_{i:05d}.png")
            w.writerow([i, t, 640, 480, f"frame_{i:05d}.png"])
    with open(folder / "predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["first_time_unix_ns", "second_time_unix_ns", "forward_mps", "right_mps", "model_ms"])
        for a, b in zip(frames_ns, frames_ns[2:]):
            w.writerow([a, b, 0.9, 0.0, 1.5])
    vicon_ns = frames_ns[0] - 100_000_000 + np.arange(80) * 10_000_000
    with open(tmp_path / "vicon.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["host_receive_unix_ns", "x_mm", "y_mm", "z_mm", "qx", "qy", "qz", "qw", "pose_occluded", "pose_valid"])
        for t in vicon_ns:
            w.writerow([t, (t - vicon_ns[0]) / 1e6, 0, 1500, 0, 0, 0, 1, 0, 1])
    npz = tmp_path / "live.npz"
    assert convert(folder, tmp_path / "vicon.csv", npz, seed=99) == 10
    model = tmp_path / "model.pt"
    torch.save(
        {"state_dict": VelocityCNN().state_dict(), "pair_dt": 0.1, "image_size": 64,
         "train_seeds": [1], "val_seeds": [2], "training_mean": [0.0, 0.0]},
        model,
    )
    subprocess.run(
        [sys.executable, "-m", "flow_cnn.evaluate", str(model), str(npz), str(tmp_path / "eval"), "--live"],
        check=True, capture_output=True,
    )
    report = json.loads((tmp_path / "eval" / "report.json").read_text())
    assert report["evaluated_pairs"] == 10 and report["live_coverage"] == 1
    np.testing.assert_allclose(report["cnn"]["mae_xy_mps"], [0.1, 0.0], atol=1e-6)
