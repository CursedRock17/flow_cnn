"""Evaluate a frozen checkpoint on a new flight, or recorded live predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from flow_cnn.data import flight_pairs, metrics
from flow_cnn.model import load_model
from flow_cnn.train import dataset, predict


def evaluate(args):
    # Compare a frozen checkpoint with ground truth from a held-out flight.
    torch.set_num_threads(2)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    with np.load(args.flight) as raw:
        seed = int(raw["seed"])
        predictions = raw["predictions"].copy()
    if seed in ckpt["train_seeds"] + ckpt["val_seeds"]:
        raise ValueError("Evaluation requires a new floor seed and flight")
    # Reuse the training data rules so labels and model inputs match training.
    height_range = tuple(ckpt.get("height_range_m", (1.2, 2.0)))
    pairs, truth, times, _ = flight_pairs(args.flight, height_range=height_range)
    if args.live:
        # Match actual published predictions to the same eligible image pairs.
        by_time = {float(row[1]): row for row in predictions}
        keep = [i for i, t in enumerate(times) if float(t) in by_time]
        rows = np.array([by_time[float(times[i])] for i in keep])
        if not len(rows):
            raise ValueError("No live predictions align with eligible image pairs")
        truth, times, prediction = truth[keep], times[keep], rows[:, 2:4]
        latency = rows[:, 4]
    else:
        # Otherwise, run the checkpoint on the held-out images offline.
        prediction = predict(
            load_model(args.checkpoint),
            dataset([args.flight], height_range=height_range),
        )
        latency = None
    report = {
        "seed": seed,
        "eligible_pairs": len(pairs),
        "evaluated_pairs": len(truth),
        "cnn": metrics(prediction, truth),
        "zero": metrics(np.zeros_like(truth), truth),
    }
    report["training_mean"] = metrics(
        np.broadcast_to(ckpt["training_mean"], truth.shape), truth
    )
    if latency is not None:
        # Live recordings also let us measure model speed and coverage.
        report["model_latency_ms"] = {
            "median": float(np.median(latency)),
            "p95": float(np.percentile(latency, 95)),
        }
        report["live_coverage"] = len(truth) / len(pairs)
    out = Path(args.output)
    # Save a readable score summary and the arrays used to calculate it.
    out.mkdir(parents=True, exist_ok=False)
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(
        out / "predictions.npz", times=times, truth=truth, prediction=prediction
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("flight")
    p.add_argument("output")
    p.add_argument("--live", action="store_true")
    evaluate(p.parse_args())
