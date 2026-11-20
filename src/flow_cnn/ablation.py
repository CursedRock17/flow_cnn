"""Train every ablation variant on sim and real flights, then test each on both."""

import argparse
import csv
import json
from pathlib import Path
import shutil
import statistics
import time
from types import SimpleNamespace

import numpy as np
import torch

from flow_cnn.data import check_splits, metrics
from flow_cnn.model import load_model
from flow_cnn.train import main as train, predict, preloaded

# Each variant changes one thing about the reference attention model.
VARIANTS = {
    "reference": ("attention", {}),
    "no_attention": ("baseline", {}),
    "no_input_norm": ("attention", {"input_norm": False}),
    "heads_4": ("attention", {"heads": 4}),
    "positional": ("attention", {"positional": True}),
    "depth_3": ("attention", {"widths": [24, 32, 48]}),  # 16×16 final map
    "depth_5": ("attention", {"widths": [24, 32, 48, 64, 96]}),  # 4×4 final map
    "width_half": ("attention", {"widths": [12, 16, 24, 32]}),
    "width_double": ("attention", {"widths": [48, 64, 96, 128]}),
    "kernel_3": ("attention", {"first_kernel": 3}),
    "kernel_7": ("attention", {"first_kernel": 7}),
}
# Sim-pretrained models fine-tuned on real flights, for the transfer comparison.
TRANSFER_VARIANTS = ("reference", "no_attention")
# Photometric augmentation, compared against the same models trained without it.
AUGMENT_VARIANTS = ("reference", "no_attention")
SEEDS = (0, 1, 2)
DOMAINS = ("sim", "real")


def splits(root, limit=None):
    # Each domain stores whole flights in train/validation/test folders.
    found = {
        name: sorted(map(str, (Path(root) / name).glob("*.npz")))[:limit]
        for name in ("train", "validation", "test")
    }
    return found if all(found.values()) else None


def plan(data, seeds):
    # Same-domain runs for every variant, sim-to-real fine-tuning, then augmentation.
    # Each job: (folder, training data domain, variant, seed, init folder, augment).
    jobs = []
    for domain in DOMAINS:
        if domain in data:
            for variant in VARIANTS:
                for seed in seeds:
                    jobs.append((f"{domain}/{variant}/seed{seed}", domain, variant, seed, None, False))
    if {"sim", "real"} <= data.keys():
        for variant in TRANSFER_VARIANTS:
            for seed in seeds:
                init = f"sim/{variant}/seed{seed}"
                jobs.append((f"sim_to_real/{variant}/seed{seed}", "real", variant, seed, init, False))
    for domain in DOMAINS:
        if domain in data:
            for variant in AUGMENT_VARIANTS:
                for seed in seeds:
                    jobs.append((f"{domain}_aug/{variant}/seed{seed}", domain, variant, seed, None, True))
    return jobs


def run(out, job, data, heights, epochs, device):
    name, domain, variant, seed, init, augmenting = job
    folder = out / name
    if (folder / "result.json").exists():
        # Trained in an earlier invocation; only score test domains added since.
        result = json.loads((folder / "result.json").read_text())
        test_all(folder, result, data, heights, device)
        return result
    shutil.rmtree(folder, ignore_errors=True)  # discard an interrupted attempt
    architecture, config = VARIANTS[variant]
    split = data[domain]
    train(
        SimpleNamespace(
            output=str(folder / "train"),
            train=split["train"],
            val=split["validation"],
            epochs=epochs,
            min_height=heights[domain][0],
            max_height=heights[domain][1],
            architecture=architecture,
            device=device,
            seed=seed,
            init=str(out / init / "train" / "model.pt") if init else None,
            model_config=config,
            augment=augmenting,
        )
    )
    report = json.loads((folder / "train" / "report.json").read_text())
    history = json.loads((folder / "train" / "history.json").read_text())
    result = {
        "job": name,
        "train_domain": "sim_to_real" if init else domain + ("_aug" if augmenting else ""),
        "variant": variant,
        "seed": seed,
        "parameters": report["parameters"],
        "epochs": epochs,
        "best_epoch": min(history, key=lambda h: h["rmse_vector_mps"])["epoch"],
        "best_validation_rmse_mps": report["best_validation_rmse_mps"],
        "training_seconds": report["training_seconds"],
        "test": {},
    }
    test_all(folder, result, data, heights, device)
    return result


def test_all(folder, result, data, heights, device):
    # Score the selected checkpoint on every domain's untouched test flights.
    missing = [d for d in data if d not in result["test"]]
    if not missing:
        return
    model = load_model(folder / "train" / "model.pt").to(device)
    for test_domain in missing:
        test_split = data[test_domain]
        test = preloaded(tuple(test_split["test"]), heights[test_domain])
        prediction, truth = predict(model, test, return_truth=True)
        np.savez_compressed(
            folder / f"test_{test_domain}.npz", truth=truth, prediction=prediction
        )
        result["test"][test_domain] = {
            "pairs": len(truth),
            "cnn": metrics(prediction, truth),
            "zero": metrics(np.zeros_like(truth), truth),
        }
    (folder / "result.json").write_text(json.dumps(result, indent=2) + "\n")


def wandb_mode():
    # Upload when logged in; otherwise keep runs locally for a later `wandb sync`.
    import wandb

    return "online" if wandb.Api().api_key else "offline"


def log_wandb(out, folder, result, project):
    # One W&B run per trained model: config, learning curve, test scores, plots.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import wandb

    if (folder / "wandb.json").exists():
        return
    report = json.loads((folder / "train" / "report.json").read_text())
    history = json.loads((folder / "train" / "history.json").read_text())
    run = wandb.init(
        project=project,
        group=out.name,
        job_type=result["train_domain"],
        name=result["job"],
        dir=str(folder),
        mode=wandb_mode(),
        config={
            **{k: v for k, v in result.items() if k != "test"},
            "architecture": report["architecture"],
            "model_config": report.get("model_config", {}),
            "augment": report.get("augment", False),
            "init_checkpoint": report.get("init_checkpoint"),
            "height_range_m": report["height_range_m"],
        },
    )
    for h in history:
        run.log(
            {
                "epoch": h["epoch"],
                "train/mse": h["train_mse"],
                "val/rmse_vector_mps": h["rmse_vector_mps"],
                "val/p95_vector_error_mps": h["p95_vector_error_mps"],
            },
            step=h["epoch"],
        )
    for domain, t in result["test"].items():
        run.summary[f"test_{domain}/rmse_vector_mps"] = t["cnn"]["rmse_vector_mps"]
        run.summary[f"test_{domain}/p95_vector_error_mps"] = t["cnn"]["p95_vector_error_mps"]
        run.summary[f"test_{domain}/zero_rmse_vector_mps"] = t["zero"]["rmse_vector_mps"]
        # Predicted vs true forward/right velocity along the test flights.
        with np.load(folder / f"test_{domain}.npz") as r:
            truth, prediction = r["truth"], r["prediction"]
        fig, axes = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
        for axis, k, label in zip(axes, (0, 1), ("forward", "right")):
            axis.plot(truth[:, k], lw=0.8, label="Vicon / sim truth")
            axis.plot(prediction[:, k], lw=0.8, alpha=0.8, label="model")
            axis.set_ylabel(f"{label} m/s")
        axes[0].legend(loc="upper right")
        axes[1].set_xlabel("test pair (flights in order)")
        fig.suptitle(f"{result['job']} on {domain} test")
        fig.tight_layout()
        run.log({f"test_{domain}/prediction_plot": wandb.Image(fig)})
        plt.close(fig)
    run.finish()
    (folder / "wandb.json").write_text(
        json.dumps({"id": run.id, "mode": wandb_mode(), "dir": str(folder / "wandb")}) + "\n"
    )


def summarize(out):
    # One row per trained model, plus mean ± std over seeds per variant.
    rows = []
    for path in sorted(out.glob("*/*/seed*/result.json")):
        r = json.loads(path.read_text())
        row = {k: r[k] for k in r if k != "test"}
        for domain, t in r["test"].items():
            row[f"{domain}_test_rmse_mps"] = t["cnn"]["rmse_vector_mps"]
            row[f"{domain}_test_p95_mps"] = t["cnn"]["p95_vector_error_mps"]
            row[f"{domain}_test_zero_rmse_mps"] = t["zero"]["rmse_vector_mps"]
        rows.append(row)
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with open(out / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)
    groups = {}
    for row in rows:
        groups.setdefault((row["train_domain"], row["variant"]), []).append(row)
    scores = [k for k in fields if k.endswith("rmse_mps") and "zero" not in k]
    with open(out / "summary_by_variant.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["train_domain", "variant", "seeds", "parameters"]
            + [f"{k}_{s}" for k in scores for s in ("mean", "std")]
        )
        for (domain, variant), group in groups.items():
            line = [domain, variant, len(group), group[0]["parameters"]]
            for k in scores:
                values = [row[k] for row in group if k in row]
                line += [
                    statistics.mean(values) if values else "",
                    statistics.stdev(values) if len(values) > 1 else "",
                ]
            writer.writerow(line)


def main(args):
    torch.backends.cudnn.benchmark = True
    out = Path(args.output)
    limit = 3 if args.dry_run else None
    roots = {"sim": args.sim_root, "real": args.real_root}
    heights = {"sim": tuple(args.sim_heights), "real": tuple(args.real_heights)}
    data = {}
    for domain in args.domains:
        found = splits(roots[domain], limit)
        if found is None:
            print(f"Skipping {domain}: no train/validation/test NPZ in {roots[domain]}")
            continue
        check_splits(found["train"], found["validation"], found["test"])
        data[domain] = found
    if not data:
        raise SystemExit("No domain has data")
    epochs = 1 if args.dry_run else args.epochs
    jobs = plan(data, SEEDS[:1] if args.dry_run else SEEDS)
    out.mkdir(parents=True, exist_ok=True)
    (out / "study.json").write_text(
        json.dumps(
            {
                "variants": VARIANTS,
                "transfer_variants": TRANSFER_VARIANTS,
                "augment_variants": AUGMENT_VARIANTS,
                "seeds": SEEDS[:1] if args.dry_run else SEEDS,
                "epochs": epochs,
                "dry_run": args.dry_run,
                "device": args.device,
                "heights_m": heights,
                "splits": data,
            },
            indent=2,
        )
        + "\n"
    )
    start = time.monotonic()
    for i, job in enumerate(jobs, 1):
        print(f"[{i}/{len(jobs)}] {job[0]} ({time.monotonic() - start:.0f} s)", flush=True)
        result = run(out, job, data, heights, epochs, args.device)
        summarize(out)
        if args.wandb_project:
            log_wandb(out, out / job[0], result, args.wandb_project)
    print(f"Done: {len(jobs)} jobs in {time.monotonic() - start:.0f} s; see {out / 'summary_by_variant.csv'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output")
    p.add_argument("--domains", nargs="+", choices=DOMAINS, default=list(DOMAINS))
    p.add_argument("--sim-root", default="data/sim-250")
    p.add_argument("--real-root", default="data/real-npz")
    p.add_argument("--sim-heights", nargs=2, type=float, default=(0.3, 5.2))
    p.add_argument("--real-heights", nargs=2, type=float, default=(0.3, 5.2))
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dry-run", action="store_true", help="1 epoch, 3 flights/split, 1 seed")
    p.add_argument(
        "--wandb-project",
        default="flow-cnn-ablation",
        help="W&B project ('' to disable); offline unless logged in",
    )
    main(p.parse_args())
