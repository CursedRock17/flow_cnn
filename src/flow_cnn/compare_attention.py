"""Compare frozen variants on recorded flights; never update model weights."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from flow_cnn.data import flight_pairs, metrics
from flow_cnn.model import load_model


def main(args):
    # Evaluate both saved architectures on the same flights and image changes.
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    scripts = Path(__file__).resolve().parent
    torch.set_num_threads(2)
    report = {
        "scope": "Offline comparison on previously examined flights, not a new blind test or live flight",
        "training": "Same train11/12/13 and val21 split, 30 epochs, seed 7, independent equal batch-order generator; validation selects checkpoints",
        "shadow_method": "Image-space diagonal sigmoid masks, 25% transmission, 2-pixel transition; fixed boundary 38, moving boundary 34 to 42; no rejection after perturbation",
        "latency_method": "CPU, 2 threads, batch 1, 20 warmups then 200 timed calls; model only, no acquisition/preprocessing/ROS; alternate variants",
        "environment": {
            "torch": torch.__version__,
            "numpy": np.__version__,
            "python": sys.version,
            "cpu_threads": 2,
        },
        "source_sha256": {
            name: hashlib.sha256((scripts / name).read_bytes()).hexdigest()
            for name in ("model.py", "train.py", "data.py", "stress_replay.py")
        },
        "models": {},
    }
    models = {}
    for name, path in (("baseline", args.baseline), ("attention", args.attention)):
        # Run the standard evaluation and stress tools for each checkpoint.
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model = load_model(path)
        models[name] = model
        for script, flight, dest in (
            ("evaluate.py", args.test, out / f"{name}-test"),
            ("evaluate.py", args.replay, out / f"{name}-replay"),
            ("stress_replay.py", args.replay, out / f"{name}-stress"),
        ):
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "flow_cnn." + Path(script).stem,
                    path,
                    flight,
                    str(dest),
                ],
                check=True,
            )
        report["models"][name] = {
            "checkpoint": path,
            "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            "epoch": checkpoint["epoch"],
            "architecture": checkpoint.get("architecture", "baseline"),
            "parameters": sum(p.numel() for p in model.parameters()),
            "test": json.loads((out / f"{name}-test/report.json").read_text()),
            "replay": json.loads((out / f"{name}-replay/report.json").read_text()),
            "stress": json.loads((out / f"{name}-stress/report.json").read_text()),
            "shadows": {},
        }
    pairs, truth, times, _ = flight_pairs(args.replay)
    # Create repeatable diagonal shadow masks directly in image space.
    yy, xx = np.mgrid[:64, :64]

    def mask(offset):
        return 0.25 + 0.75 / (1 + np.exp(-(xx + 0.35 * yy - offset) / 2.0))

    for case, masks in (
        ("fixed", mask(38)[None]),
        ("moving", np.stack([mask(34), mask(42)])),
    ):
        for name, model in models.items():
            predictions = []
            with torch.inference_mode():
                for start in range(0, len(pairs), 128):
                    pixels = (pairs[start : start + 128] * masks).astype(np.uint8)
                    x = torch.from_numpy(pixels.astype(np.float32) / 255)
                    predictions.append(model(x).numpy())
            prediction = np.concatenate(predictions)
            report["models"][name]["shadows"][case] = metrics(prediction, truth)
            np.savez_compressed(
                out / f"{name}-shadow-{case}.npz",
                prediction=prediction,
                truth=truth,
                times=times,
            )
    samples = torch.from_numpy(pairs[:220].astype(np.float32) / 255)
    # Alternate model order so one architecture does not always run first.
    latency = {name: [] for name in models}
    with torch.inference_mode():
        for i, sample in enumerate(samples):
            for name in list(models) if i % 2 == 0 else list(reversed(models)):
                start = time.perf_counter()
                models[name](sample[None])
                elapsed = (time.perf_counter() - start) * 1000
                if i >= 20:
                    latency[name].append(elapsed)
    for name, values in latency.items():
        report["models"][name]["model_latency_ms"] = {
            "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95)),
            "calls": len(values),
        }
    (out / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline")
    parser.add_argument("attention")
    parser.add_argument("output")
    parser.add_argument("--test", required=True)
    parser.add_argument("--replay", required=True)
    main(parser.parse_args())
