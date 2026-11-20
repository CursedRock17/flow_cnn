"""Save a short camera-only sample; no flight or Vicon labels are recorded."""

import argparse
import csv
from datetime import datetime
import glob
from pathlib import Path
import time

import cv2


# udev's stable name for the Arducam's capture node. /dev/videoN numbers move
# between reboots (the Arducam has been both video0 and video6 on the drone,
# with the RealSense taking the others), but this name does not.
ARDUCAM_GLOB = "/dev/v4l/by-id/*Arducam*-video-index0"


def camera_path(device=None):
    # No device given: find the Arducam by name. An integer N still selects /dev/videoN.
    if device is not None:
        return f"/dev/video{device}"
    matches = sorted(glob.glob(ARDUCAM_GLOB))
    if not matches:
        raise RuntimeError(
            f"No Arducam found at {ARDUCAM_GLOB}; check its USB cable "
            "(sudo dmesg | grep -i arducam) or pass a /dev/videoN number"
        )
    return matches[0]


def open_camera(device=None, width=640, height=480, fourcc="MJPG"):
    # Force V4L2 by device path; OpenCV's default GStreamer backend fails to
    # open this camera by bare index on this machine.
    path = camera_path(device)
    camera = cv2.VideoCapture(path, cv2.CAP_V4L2)
    if not camera.isOpened():
        raise RuntimeError(f"Could not open camera {path}")
    # MJPG by default: on the drone this camera shares a USB 2.0 hub with a
    # streaming RealSense, and uncompressed YUYV then never delivers a frame
    # (read() blocks with a select() timeout). MJPG ran 3000 frames cleanly
    # there. YUYV remains an option for a camera alone on its bus.
    camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    # The driver otherwise defaults to the camera's largest mode (e.g. 1280x800).
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    # OpenCV's default multi-buffer mmap queue deadlocks this camera after
    # exactly 4 frames (uvcvideo logs "Non-zero status (-71)" and every read
    # times out from then on); a single-buffer queue streams indefinitely.
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return camera


def _read_once(camera):
    # A USB transfer error (kernel: uvcvideo "-71") can hand OpenCV an empty MJPG
    # buffer, and this OpenCV build raises instead of returning ok=False. Treat
    # that as a dropped frame so the retry loop handles it.
    try:
        return camera.read()
    except cv2.error:
        return False, None


def read_frame(camera):
    # A handheld camera cable can flex and drop a frame or two; retry briefly
    # before giving up, instead of losing the whole recording to one glitch.
    ok, frame = _read_once(camera)
    retries = 0
    while not ok and retries < 10:
        time.sleep(0.05)
        ok, frame = _read_once(camera)
        retries += 1
    return frame if ok else None


def training_frame(frame):
    # The 64x64 grayscale frame the real training data was recorded with.
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)


def capture(
    device, output, frame_count=None, seconds=None, raw=False, width=640, height=480, fourcc="MJPG"
):
    # Create a fresh folder so this capture cannot overwrite earlier frames.
    output.mkdir(parents=True, exist_ok=False)
    camera = open_camera(device, width, height, fourcc)

    start = time.monotonic()
    index = 0
    # Write each row immediately so Ctrl+C or a camera dropout still leaves a
    # valid, timestamped manifest for whatever frames were actually saved.
    with (output / "frames.csv").open("w", newline="") as manifest:
        writer = csv.writer(manifest)
        writer.writerow(
            ["frame", "host_receive_time_unix_ns", "source_width", "source_height", "file"]
        )
        try:
            # Loop for a duration when --seconds is given, otherwise for a fixed frame count.
            while seconds is not None or index < frame_count:
                if seconds is not None and time.monotonic() - start >= seconds:
                    break
                frame = read_frame(camera)
                if frame is None:
                    raise RuntimeError(f"Camera stopped before frame {index}")
                received_ns = time.time_ns()
                # --raw keeps the full-size colour frame; otherwise shrink to the training crop.
                to_save = frame if raw else training_frame(frame)
                filename = f"frame_{index:05d}.png"
                if not cv2.imwrite(str(output / filename), to_save):
                    raise RuntimeError(f"Could not save {filename}")
                writer.writerow((index, received_ns, frame.shape[1], frame.shape[0], filename))
                manifest.flush()
                index += 1
        finally:
            camera.release()
    print(f"Saved {index} frames and frames.csv to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device", type=int, help="/dev/videoN number; default finds the Arducam by its stable name"
    )
    parser.add_argument("--frames", type=int, default=30, help="ignored when --seconds is given")
    parser.add_argument("--seconds", type=float, help="record for a duration instead of a fixed frame count")
    parser.add_argument(
        "--raw", action="store_true", help="save full-size colour frames instead of the 64x64 grayscale crop"
    )
    parser.add_argument("--width", type=int, default=640, help="requested camera capture width")
    parser.add_argument("--height", type=int, default=480, help="requested camera capture height")
    parser.add_argument(
        "--fourcc",
        default="MJPG",
        choices=["YUYV", "MJPG"],
        help="camera pixel format; MJPG fits beside the drone's streaming RealSense, YUYV does not",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("--frames must be positive")
    if args.seconds is not None and args.seconds <= 0:
        parser.error("--seconds must be positive")

    # Use a timestamped default path to keep repeated captures separate.
    output = args.output or Path("captures") / datetime.now().strftime(
        "arducam_%Y%m%d_%H%M%S"
    )
    capture(
        args.device,
        output,
        frame_count=args.frames,
        seconds=args.seconds,
        raw=args.raw,
        width=args.width,
        height=args.height,
        fourcc=args.fourcc,
    )


if __name__ == "__main__":
    main()
