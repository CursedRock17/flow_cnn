"""Make a compact plot and GIF from recorded images and evaluated predictions."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def render(args):
    # Plot training history and velocity predictions, then animate the matching frames.
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    history = json.loads(Path(args.history).read_text())
    with np.load(args.predictions) as r:
        times, truth, prediction = r["times"], r["truth"], r["prediction"]
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), layout="constrained")
    axes[0].plot([h["epoch"] for h in history], [h["rmse_vector_mps"] for h in history])
    axes[0].set(
        xlabel="Training epoch",
        ylabel="Validation RMSE (m/s)",
        title="64×64 image-pair CNN — separate validation flight",
    )
    for axis, name in enumerate(["Forward", "Right"]):
        ax = axes[axis + 1]
        ax.plot(
            times - times[0], truth[:, axis], label="Gazebo pose label", linewidth=1.5
        )
        ax.plot(
            times - times[0],
            prediction[:, axis],
            label="Live CNN",
            linewidth=0.8,
            alpha=0.8,
        )
        ax.set(xlabel="Seconds from first eligible pair", ylabel=f"{name} (m/s)")
        ax.grid(alpha=0.2)
        ax.legend(loc="upper right")
    # Save the plots before building the frame-by-frame prediction animation.
    fig.savefig(out / "learning-and-live.png", dpi=130)
    plt.close(fig)

    with np.load(args.flight) as raw:
        images, image_times = raw["images"], raw["image_times"]
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
    frames = []
    for k in np.linspace(0, len(times) - 1, 96).astype(int):
        j = int(np.argmin(abs(image_times - times[k])))
        canvas = Image.new("RGB", (480, 350), "#14202b")
        view = (
            Image.fromarray(images[j])
            .resize((256, 256), Image.Resampling.NEAREST)
            .convert("RGB")
        )
        canvas.paste(view, (112, 0))
        draw = ImageDraw.Draw(canvas)
        draw.text(
            (12, 261),
            f"Sim camera 64×64, enlarged | t={times[k] - times[0]:.1f}s",
            font=font,
            fill="white",
        )
        draw.text(
            (12, 283),
            f"Truth F/R: {truth[k, 0]:+.2f} / {truth[k, 1]:+.2f} m/s",
            font=font,
            fill="#74db96",
        )
        draw.text(
            (12, 305),
            f"CNN   F/R: {prediction[k, 0]:+.2f} / {prediction[k, 1]:+.2f} m/s",
            font=font,
            fill="#f4c773",
        )
        draw.text((12, 327), "Time compressed · observer only", font=font, fill="white")
        frames.append(canvas)
    frames[0].save(
        out / "camera-and-cnn.gif",
        save_all=True,
        append_images=frames[1:],
        duration=100,
        loop=0,
        optimize=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("flight")
    p.add_argument("predictions")
    p.add_argument("history")
    p.add_argument("output")
    render(p.parse_args())
