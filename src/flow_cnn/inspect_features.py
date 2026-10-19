"""Inspect a frozen velocity CNN; all disturbances are offline pixel probes."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from flow_cnn.data import flight_pairs, metrics
from flow_cnn.model import load_model
from torch import nn


def conditions(pair):
    """Deterministic probes, not physically rendered or calibrated shadows."""
    # Make repeatable image changes so every run checks the same cases.
    rng = np.random.default_rng(2026)
    yy, xx = np.mgrid[:64, :64]

    # A soft diagonal boundary, with 25% light transmission in the dark region.
    def mask(offset):
        return 0.25 + 0.75 / (1 + np.exp(-(xx + 0.35 * yy - offset) / 2.0))

    exposure = pair.copy()
    exposure[1] //= 2
    return {
        "clean": pair.copy(),
        "exposure_half": exposure,
        "noise_sigma8": np.clip(
            pair.astype(float) + rng.normal(0, 8, pair.shape), 0, 255
        ).astype(np.uint8),
        "shadow_fixed_image": (pair * mask(38)[None]).astype(np.uint8),
        "shadow_moving_image": (pair * np.stack([mask(34), mask(42)])).astype(np.uint8),
    }


def predict(model, images):
    # Convert byte-valued pixels to model inputs and run without gradients.
    with torch.inference_mode():
        return model(torch.from_numpy(images.astype(np.float32) / 255)).numpy()


def capture(model, pair):
    # Temporarily record each layer's activations, then remove the recording hooks.
    maps, handles = {}, []
    for layer in model.layers:
        if isinstance(layer, nn.ReLU):
            stage_key = f"stage{len(handles) + 1}"

            def hook(module, inputs, output, key=stage_key):
                maps[key] = output[0].detach().numpy().copy()

            handles.append(layer.register_forward_hook(hook))
    try:
        result = predict(model, pair[None])[0]
    finally:
        for handle in handles:
            handle.remove()
    return result, maps


def save(fig, path):
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def inspect_case(model, pair, truth, folder):
    # Compare clean and altered image pairs, their activations, and patch sensitivity.
    variants = conditions(pair)
    captured = {name: capture(model, image) for name, image in variants.items()}
    names = list(variants)
    fig, axes = plt.subplots(len(names), 2, figsize=(8, 12))
    results = {}
    for row, name in enumerate(names):
        prediction, _maps = captured[name]
        error = float(np.linalg.norm(prediction - truth))
        results[name] = {
            "prediction_mps": prediction.tolist(),
            "vector_error_mps": error,
        }
        for col in range(2):
            axes[row, col].imshow(variants[name][col], cmap="gray", vmin=0, vmax=255)
            axes[row, col].axis("off")
        axes[row, 0].set_title(f"{name}: first frame")
        axes[row, 1].set_title(
            f"second; pred {prediction.round(3)}\nerror {error:.3f} m/s"
        )
    fig.suptitle(f"Offline pixel probes | truth forward/right {truth.round(3)} m/s")
    fig.tight_layout()
    save(fig, folder / "inputs.png")
    # Show the same strongest clean-input channels for every image condition.
    saved_maps = {}
    for stage, clean in captured["clean"][1].items():
        # Channel identities selected once on clean input, held across conditions.
        channels = np.argsort(-clean.mean(axis=(1, 2)), kind="stable")[:4]
        vmax = max(float(captured[n][1][stage][channels].max()) for n in names) or 1
        dmax = (
            max(
                float(np.abs(captured[n][1][stage][channels] - clean[channels]).max())
                for n in names
            )
            or 1
        )
        fig, axes = plt.subplots(len(names), 8, figsize=(18, 11))
        for row, name in enumerate(names):
            activation = captured[name][1][stage]
            saved_maps[f"{name}_{stage}"] = activation
            for col, ch in enumerate(channels):
                axes[row, col].imshow(activation[ch], vmin=0, vmax=vmax, cmap="viridis")
                axes[row, col + 4].imshow(
                    activation[ch] - clean[ch], vmin=-dmax, vmax=dmax, cmap="coolwarm"
                )
                axes[row, col].set_title(f"ch {ch}")
                axes[row, col + 4].set_title(f"delta ch {ch}")
            for ax in axes[row]:
                ax.set_xticks([])
                ax.set_yticks([])
            axes[row, 0].set_ylabel(name)
        fig.suptitle(
            f"{stage}: post-ReLU {clean.shape} | left activation [0,{vmax:.3g}] | right change +/-{dmax:.3g}\nSame channels and scales across conditions; top four clean mean activations, not semantic labels"
        )
        fig.tight_layout()
        save(fig, folder / f"{stage}.png")
        results["channels_" + stage] = channels.tolist()
    np.savez_compressed(folder / "activations.npz", **saved_maps)
    # Occlude both frames at identical image coordinates with their joint patch mean.
    # Whole-pair normalization remains active, so influence need not be local.
    fig, axes = plt.subplots(len(names), 2, figsize=(8, 12))
    occlusions = {}
    for name, pair_image in variants.items():
        batch = np.repeat(pair_image[None], 64, axis=0)
        for index in range(64):
            y, x = (index // 8) * 8, (index % 8) * 8
            batch[index, :, y : y + 8, x : x + 8] = round(
                float(pair_image[:, y : y + 8, x : x + 8].mean())
            )
        pred = predict(model, batch)
        base = captured[name][0]
        shift = np.linalg.norm(pred - base, axis=1).reshape(8, 8)
        error_delta = (
            np.linalg.norm(pred - truth, axis=1) - np.linalg.norm(base - truth)
        ).reshape(8, 8)
        occlusions[name] = (shift, error_delta)
    vmax = max(float(s.max()) for s, d in occlusions.values()) or 1
    dmax = max(float(np.abs(d).max()) for s, d in occlusions.values()) or 1
    for row, (name, (shift, delta)) in enumerate(occlusions.items()):
        a = axes[row, 0].imshow(shift, vmin=0, vmax=vmax)
        b = axes[row, 1].imshow(delta, vmin=-dmax, vmax=dmax, cmap="coolwarm")
        axes[row, 0].set_ylabel(name)
        fig.colorbar(a, ax=axes[row, 0], label="prediction shift m/s")
        fig.colorbar(b, ax=axes[row, 1], label="error change m/s")
    fig.suptitle(
        "8x8 patch occlusion in both frames | shared scales\nPositive error change = worse; probe is out-of-distribution, not causal proof"
    )
    fig.tight_layout()
    save(fig, folder / "occlusion.png")
    np.savez_compressed(
        folder / "occlusion.npz",
        **{
            f"{n}_{k}": v
            for n, values in occlusions.items()
            for k, v in zip(("shift", "error_delta"), values)
        },
    )
    return results


def main(args):
    # Inspect one saved model, select example frames, and write plots plus a report.
    torch.set_num_threads(2)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    model = load_model(args.checkpoint)
    pairs, truth, times, indices = flight_pairs(args.flight)
    clean, exposure = [], []
    for start in range(0, len(pairs), 128):
        batch = pairs[start : start + 128]
        clean.append(predict(model, batch))
        changed = batch.copy()
        changed[:, 1] //= 2
        exposure.append(predict(model, changed))
    clean, exposure = np.concatenate(clean), np.concatenate(exposure)
    clean_error = np.linalg.norm(clean - truth, axis=1)
    exposure_error = np.linalg.norm(exposure - truth, axis=1)
    moving = np.flatnonzero(np.linalg.norm(truth, axis=1) > 0.2)
    if not len(moving):
        raise ValueError("No moving examples above 0.2 m/s")
    ordered = moving[np.argsort(clean_error[moving])]
    selected = {
        "representative_motion": int(ordered[len(ordered) // 2]),
        "largest_exposure_degradation": int(
            moving[np.argmax((exposure_error - clean_error)[moving])]
        ),
    }
    weights = model.layers[0].weight.detach().numpy()
    limit = float(np.abs(weights).max())
    fig, axes = plt.subplots(6, 8, figsize=(14, 10))
    for channel in range(24):
        for frame in range(2):
            ax = axes[channel // 4, 2 * (channel % 4) + frame]
            ax.imshow(weights[channel, frame], cmap="coolwarm", vmin=-limit, vmax=limit)
            ax.set_title(f"filter {channel}, t{frame}")
            ax.axis("off")
    fig.suptitle(
        f"First-layer learned weights, shared scale +/-{limit:.3g}\nTwo temporal channel slices per filter; not automatically motion detectors"
    )
    fig.tight_layout()
    save(fig, out / "filters.png")
    report = {
        "checkpoint_sha256": hashlib.sha256(
            Path(args.checkpoint).read_bytes()
        ).hexdigest(),
        "flight": str(Path(args.flight).resolve()),
        "pairs": len(pairs),
        "clean": metrics(clean, truth),
        "exposure_half": metrics(exposure, truth),
        "examples": {},
    }
    links = [
        "# Frozen CNN feature inspection",
        "Offline diagnostics only; no retraining, new flights, or control integration.",
        "![First-layer filters](filters.png)",
    ]
    for name, index in selected.items():
        folder = out / name
        folder.mkdir()
        result = inspect_case(model, pairs[index], truth[index], folder)
        report["examples"][name] = {
            "eligible_pair_index": index,
            "second_frame_index": int(indices[index]),
            "second_frame_time": float(times[index]),
            "truth_mps": truth[index].tolist(),
            "results": result,
        }
        links += [
            f"## {name}",
            f"Eligible pair {index}; second frame {indices[index]}; simulation time {times[index]:.6f} s",
            *[
                f"![{plot}]({name}/{plot}.png)"
                for plot in (
                    "inputs",
                    "stage1",
                    "stage2",
                    "stage3",
                    "stage4",
                    "occlusion",
                )
            ],
        ]
    links += [
        "## Interpretation limits",
        "Representative example: median clean error among moving pairs (>0.2 m/s); failure example: largest exposure-induced error increase among moving pairs, deliberately selected, not representative performance.",
        "Shadow masks are synthetic image-space soft boundaries (25% transmission, 2-pixel sigmoid scale); fixed mask is camera-fixed, moving mask shifts 8 pixels between frames, neither is a physically rendered floor or drone shadow. No claim of real-shadow robustness.",
        "Noise uses fixed seed 2026 and independent Gaussian sigma 8 in uint8 units. Exposure halves frame two. Labels stay unchanged. All channels are saved in activations.npz; plotted channels are the four strongest clean mean activations per stage, held fixed across conditions.",
        "Normalization uses both complete frames; a local perturbation can change activations globally. Occlusion replaces both-frame 8x8 patches with their joint mean, may introduce unfamiliar edges, and measures sensitivity rather than causal importance. These plots show convolution activations, not attention weights.",
    ]
    (out / "README.md").write_text("\n\n".join(links) + "\n")
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "output": str(out),
                "clean": report["clean"],
                "exposure_half": report["exposure_half"],
                "selected": selected,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("flight")
    parser.add_argument("output")
    main(parser.parse_args())
