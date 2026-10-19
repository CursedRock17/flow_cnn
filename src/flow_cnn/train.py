"""Train on whole flights, select on validation flights, then evaluate once."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info
from torch.utils.tensorboard import SummaryWriter

from flow_cnn.data import check_splits, flight_pairs, metrics
from flow_cnn.model import VelocityCNN


class FlightDataset(IterableDataset):
    """Keep one flight of uint8 pairs in memory; convert only yielded samples."""

    def __init__(self, paths, height_range=(1.2, 2.0), shuffle=False):
        self.paths = [str(Path(p)) for p in paths]
        self.height_range = tuple(height_range)
        self.shuffle = shuffle
        self.epoch = 0
        self.flight_counts = {}
        total = np.zeros(2, dtype=np.float64)
        for path in self.paths:
            pairs, labels, _, _ = flight_pairs(
                path, height_range=self.height_range, allow_empty=True
            )
            self.flight_counts[path] = len(labels)
            total += labels.sum(axis=0, dtype=np.float64)
            del pairs, labels
        if not len(self):
            raise ValueError(
                "No eligible pairs in this split; inspect height and quality filters"
            )
        self.mean_label = (total / len(self)).tolist()

    def __len__(self):
        return sum(self.flight_counts.values())

    def __iter__(self):
        # Single-process loading avoids duplicating flights across worker processes.
        if get_worker_info() is not None:
            raise RuntimeError("FlightDataset requires DataLoader num_workers=0")
        rng = np.random.default_rng(7 + self.epoch)
        paths = list(self.paths)
        if self.shuffle:
            rng.shuffle(paths)
        for path in paths:
            if not self.flight_counts[path]:
                continue
            images, labels, _, _ = flight_pairs(path, height_range=self.height_range)
            order = rng.permutation(len(labels)) if self.shuffle else range(len(labels))
            for i in order:
                yield (
                    torch.from_numpy(images[i].astype(np.float32) / 255),
                    torch.from_numpy(labels[i]),
                )
            del images, labels


def dataset(paths, height_range=(1.2, 2.0), shuffle=False):
    return FlightDataset(paths, height_range=height_range, shuffle=shuffle)


def predict(model, data, *, return_truth=False):
    # Keep only small prediction/label arrays, not all normalized camera images.
    predictions, labels = [], []
    with torch.inference_mode():
        for x, y in DataLoader(data, batch_size=128):
            predictions.append(model(x).numpy())
            labels.append(y.numpy())
    prediction = np.concatenate(predictions)
    return (prediction, np.concatenate(labels)) if return_truth else prediction


def main(args):
    # Prepare fixed-seed training and validation data in a new output folder.
    if args.epochs < 1:
        raise ValueError("epochs must be positive")
    torch.set_num_threads(4)
    torch.manual_seed(7)
    np.random.seed(7)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    check_splits(args.train, args.val, [])
    height_range = (getattr(args, "min_height", 1.2), getattr(args, "max_height", 2.0))
    training = dataset(args.train, height_range, shuffle=True)
    validation = dataset(args.val, height_range)
    (out / "selection.json").write_text(
        json.dumps(
            {
                "height_range_m": list(height_range),
                "train": training.flight_counts,
                "validation": validation.flight_counts,
                "note": "Counts after synchronization, height, vertical-speed, tilt and contrast filters",
            },
            indent=2,
        )
        + "\n"
    )
    model = VelocityCNN(attention=args.architecture == "attention")
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    # Shuffle flights and pairs reproducibly without holding every flight in RAM.
    loader = DataLoader(
        training,
        batch_size=128,
        num_workers=0,
    )
    # Store one event log inside the run folder so TensorBoard can read this run.
    writer = SummaryWriter(log_dir=str(out / "tensorboard"))
    best, history, start = float("inf"), [], time.monotonic()
    print(
        f"Train: {len(training)}; validation: {len(validation)}; parameters: {sum(p.numel() for p in model.parameters())}",
        flush=True,
    )
    # Only training batches update the weights; validation chooses a checkpoint.
    for epoch in range(args.epochs):
        # Update weights from training batches, then score the separate validation set.
        model.train()
        training.epoch = epoch
        loss_sum = sample_count = 0
        for x, y in loader:
            opt.zero_grad()
            loss = torch.nn.functional.mse_loss(model(x), y)
            loss.backward()
            opt.step()
            loss_sum += float(loss.detach()) * len(y)
            sample_count += len(y)
        # Score a whole separate flight without gradients or shuffled frames.
        model.eval()
        predicted, truth = predict(model, validation, return_truth=True)
        score = metrics(predicted, truth)
        train_mse = loss_sum / sample_count
        history.append({"epoch": epoch + 1, "train_mse": train_mse, **score})
        # Track training loss and held-out error once per epoch.
        writer.add_scalar("loss/train_mse", train_mse, epoch + 1)
        writer.add_scalar(
            "error/validation_vector_rmse_mps", score["rmse_vector_mps"], epoch + 1
        )
        if score["rmse_vector_mps"] < best:
            # Keep the checkpoint from the epoch with the lowest validation error.
            best = score["rmse_vector_mps"]
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "architecture": args.architecture,
                    "pair_dt": 0.1,
                    "image_size": 64,
                    "epoch": epoch + 1,
                    "train_paths": args.train,
                    "val_paths": args.val,
                    "train_seeds": [int(np.load(p)["seed"]) for p in args.train],
                    "val_seeds": [int(np.load(p)["seed"]) for p in args.val],
                    "output_frame": "heading_forward_right",
                    "height_range_m": list(height_range),
                    "training_mean": training.mean_label,
                },
                out / "model.pt",
            )
        print(
            f"Epoch {epoch + 1}: train MSE {train_mse:.5f}, validation vector RMSE {score['rmse_vector_mps']:.4f} m/s",
            flush=True,
        )
        # Save the learning curve so it can be plotted after training.
        (out / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    report = {
        "train_pairs": len(training),
        "validation_pairs": len(validation),
        "best_validation_rmse_mps": best,
        "training_seconds": time.monotonic() - start,
        "parameters": sum(p.numel() for p in model.parameters()),
        "architecture": args.architecture,
        "completed_epochs": len(history),
        "training_seed": 7,
        "height_range_m": list(height_range),
        "sampling": "shuffle flights, then pairs within each flight; one flight in memory",
    }
    # Record the run summary alongside the best model checkpoint.
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    writer.close()
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output")
    p.add_argument("--train", nargs="+", required=True)
    p.add_argument("--val", nargs="+", required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--min-height", type=float, default=1.2)
    p.add_argument("--max-height", type=float, default=2.0)
    p.add_argument(
        "--architecture", choices=("baseline", "attention"), default="baseline"
    )
    main(p.parse_args())
