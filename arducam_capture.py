"""Save a short camera-only sample; no flight or Vicon labels are recorded."""

import argparse
import csv
from datetime import datetime
from pathlib import Path
import time

import cv2


def capture(device, output, frame_count):
    # Create a fresh folder so this capture cannot overwrite earlier frames.
    output.mkdir(parents=True, exist_ok=False)
    camera = cv2.VideoCapture(device)
    if not camera.isOpened():
        raise RuntimeError(f"Could not open camera device {device}")

    rows = []
    try:
        # Save each returned frame as a 64x64 grayscale image with its receive time.
        for index in range(frame_count):
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError(f"Camera stopped before frame {index}")
            received_ns = time.time_ns()
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
            filename = f"frame_{index:05d}.png"
            if not cv2.imwrite(str(output / filename), small):
                raise RuntimeError(f"Could not save {filename}")
            rows.append((index, received_ns, frame.shape[1], frame.shape[0], filename))
    finally:
        camera.release()

    # Keep the camera receive times and source dimensions beside the images.
    with (output / "frames.csv").open("w", newline="") as manifest:
        writer = csv.writer(manifest)
        writer.writerow(
            ["frame", "host_receive_time_unix_ns", "source_width", "source_height", "file"]
        )
        writer.writerows(rows)
    print(f"Saved {len(rows)} frames and frames.csv to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=4, help="OpenCV camera index")
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("--frames must be positive")

    # Use a timestamped default path to keep repeated captures separate.
    output = args.output or Path("captures") / datetime.now().strftime(
        "arducam_%Y%m%d_%H%M%S"
    )
    capture(args.device, output, args.frames)


if __name__ == "__main__":
    main()
