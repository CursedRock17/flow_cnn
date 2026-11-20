"""Run a velocity checkpoint on the live camera during a mission, in shadow mode.

Predictions are logged only; nothing is sent to the flight controller. The
output folder has the same frames.csv layout as arducam_capture.py plus
predictions.csv, so `python -m flow_cnn.import_flowdata` can pair it with a
Vicon CSV and `python -m flow_cnn.evaluate --live` can score it.
"""

import argparse
from collections import deque
import csv
from datetime import datetime
from pathlib import Path
import time

import numpy as np
import torch

from flow_cnn.data import PAIR_DT, PAIR_TOL
from flow_cnn.model import load_model

DEFAULT_CHECKPOINT = Path(__file__).parent / "models" / "best.pt"


class Pairer:
    """Hold recent frames; pair each new frame with the one closest to 0.1 s earlier."""

    def __init__(self):
        self.recent = deque()

    def add(self, time_ns, image):
        # Same rule as flow_cnn.data.pair_indices, applied as frames arrive.
        self.recent.append((time_ns, image))
        while time_ns - self.recent[0][0] > (PAIR_DT + 2 * PAIR_TOL) * 1e9:
            self.recent.popleft()
        earlier = min(
            list(self.recent)[:-1],
            key=lambda r: abs((time_ns - r[0]) / 1e9 - PAIR_DT),
            default=None,
        )
        if earlier is None or abs((time_ns - earlier[0]) / 1e9 - PAIR_DT) > PAIR_TOL:
            return None
        return earlier[0], np.stack([earlier[1], image])


def run(checkpoint, camera_device, output, seconds, save_frames, device):
    import cv2  # camera-only dependency, as in arducam_capture.py

    from arducam_capture import open_camera, read_frame, training_frame

    model = load_model(checkpoint).to(device)
    output.mkdir(parents=True, exist_ok=False)
    (output / "checkpoint.txt").write_text(f"{Path(checkpoint).resolve()}\n")
    camera = open_camera(camera_device)
    pairer = Pairer()
    start, index, predicted, last_print = time.monotonic(), 0, 0, 0.0
    # Write every row immediately so an interrupted mission keeps its log.
    with (output / "frames.csv").open("w", newline="") as frames_file, (
        output / "predictions.csv"
    ).open("w", newline="") as predictions_file:
        frames = csv.writer(frames_file)
        frames.writerow(["frame", "host_receive_time_unix_ns", "source_width", "source_height", "file"])
        predictions = csv.writer(predictions_file)
        predictions.writerow(
            ["first_time_unix_ns", "second_time_unix_ns", "forward_mps", "right_mps", "model_ms"]
        )
        try:
            while seconds is None or time.monotonic() - start < seconds:
                frame = read_frame(camera)
                if frame is None:
                    raise RuntimeError(f"Camera stopped before frame {index}")
                received_ns = time.time_ns()
                image = training_frame(frame)
                name = f"frame_{index:05d}.png"
                if save_frames and not cv2.imwrite(str(output / name), image):
                    raise RuntimeError(f"Could not save {name}")
                frames.writerow((index, received_ns, frame.shape[1], frame.shape[0], name))
                index += 1
                pair = pairer.add(received_ns, image)
                if pair is None:
                    continue
                # Same input as training: earlier frame first, pixels scaled to 0–1.
                x = torch.from_numpy(pair[1][None].astype(np.float32) / 255).to(device)
                tick = time.perf_counter()
                with torch.inference_mode():
                    forward, right = model(x)[0].tolist()
                model_ms = (time.perf_counter() - tick) * 1000
                predictions.writerow((pair[0], received_ns, forward, right, model_ms))
                predicted += 1
                if time.monotonic() - last_print > 0.5:
                    last_print = time.monotonic()
                    print(
                        f"forward {forward:+.2f} m/s  right {right:+.2f} m/s  ({model_ms:.1f} ms)",
                        flush=True,
                    )
        except KeyboardInterrupt:
            print("Stopped")
        finally:
            camera.release()
    elapsed = time.monotonic() - start
    print(f"{index} frames ({index / elapsed:.1f} Hz), {predicted} predictions in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--camera", type=int, help="/dev/videoN number; default finds the Arducam by its stable name"
    )
    parser.add_argument("--seconds", type=float, help="stop after this long; default runs until Ctrl+C")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--no-frames", action="store_true", help="log predictions only; frames are needed to re-score other models"
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    output = args.output or Path("recordings") / datetime.now().strftime("live_%Y%m%d_%H%M%S")
    run(args.checkpoint, args.camera, output, args.seconds, not args.no_frames, args.device)


if __name__ == "__main__":
    main()
