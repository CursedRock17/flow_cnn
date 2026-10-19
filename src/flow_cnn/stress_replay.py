"""Frozen-model image stress tests on one recorded flight, not new physics flights."""

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageFilter
import numpy as np
import torch

from flow_cnn.data import flight_pairs, metrics
from flow_cnn.model import load_model


def main(args):
    # Test one frozen model on altered copies of a recorded flight.
    torch.set_num_threads(2)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    pairs, truth, times, _ = flight_pairs(args.flight)
    model = load_model(args.checkpoint)
    rng = np.random.default_rng(2026)
    cases = [
        "clean",
        "quarter_brightness",
        "quarter_brightness_noise8",
        "blur_sigma1_5",
        "exposure_change_half",
        "center_occlusion25pct",
        "frozen_pair",
        "blackout",
    ]
    # Keep the source flight, model identity, and baseline score with each result.
    report = {
        "source_flight": args.flight,
        "checkpoint_sha256": hashlib.sha256(
            Path(args.checkpoint).read_bytes()
        ).hexdigest(),
        "pairs": len(pairs),
        "method": "Offline synthetic image perturbations on the same baseline-eligible pairs; no post-perturbation rejection or retraining.",
        "zero_baseline": metrics(np.zeros_like(truth), truth),
        "conditions": {},
    }
    for case in cases:
        # Perturb only pixels; preserve the recorded timestamps and motion labels.
        x = pairs.copy()
        if case.startswith("quarter_brightness"):
            x = x.astype(np.float32) * 0.25
            if case.endswith("noise8"):
                x += rng.normal(0, 8, x.shape)
        elif case == "blur_sigma1_5":
            x = np.stack(
                [
                    [
                        np.asarray(
                            Image.fromarray(frame).filter(ImageFilter.GaussianBlur(1.5))
                        )
                        for frame in pair
                    ]
                    for pair in x
                ]
            )
        elif case == "exposure_change_half":
            x[:, 1] = x[:, 1] // 2
        elif case == "center_occlusion25pct":
            x[:, :, 16:48, 16:48] = 0
        elif case == "frozen_pair":
            x[:, 1] = x[:, 0]
        elif case == "blackout":
            x[:] = 0
        x = np.clip(x, 0, 255).astype(np.uint8)
        # Predict in batches so long recordings fit comfortably in memory.
        with torch.inference_mode():
            prediction = np.concatenate(
                [
                    model(torch.from_numpy(b.astype(np.float32) / 255)).numpy()
                    for b in np.array_split(x, max(1, (len(x) + 127) // 128))
                ]
            )
        report["conditions"][case] = metrics(prediction, truth)
        print(case, report["conditions"][case], flush=True)
        np.savez_compressed(
            out / f"{case}.npz", prediction=prediction, truth=truth, times=times
        )
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("flight")
    p.add_argument("output")
    main(p.parse_args())
