# flow_cnn

flow_cnn estimates a drone's forward and right velocity directly from a pair of
downward-facing grayscale images taken 0.1 s apart. Classical optical flow breaks
down under poor lighting, low-texture floors and the drone's own moving shadow,
and dense learned flow networks are too heavy for a small quadrotor's onboard
computer. This package trains a 66,650-parameter CNN with a self-attention head
that skips the flow field and predicts only the two velocities a flight
controller needs.

![Flow-CNN reference architecture: four convolutions, self-attention on 8x8 tokens, global average pool, linear output](resources/architecture_reference.webp)

Four convolutional layers (24→32→48→64 channels) reduce the jointly normalized
2×64×64 input to an 8×8 feature map. The map's 64 locations attend to one
another before global average pooling and a linear layer output velocity in m/s.
Models are trained on simulated PX4/Gazebo flights and on real flights in the
UMD MATRIX Lab OASIS. There, Vicon motion capture logged on a laptop provides
ground truth, and chrony syncs the Jetson camera's clock to the laptop.

## Installation

### Prerequisites

- Python 3.10 or newer, and a PyTorch build that matches your machine
- For recording only:
  - an Ubuntu 22.04 laptop with `g++`, `chrony` and the Vicon DataStream SDK 1.12 for Linux64
  - a Jetson with the system OpenCV and an Arducam OV9281 on `/dev/video0`

### Full Install

**From source with pip** (training machine and laptop):

```bash
git clone https://github.com/CursedRock17/flow_cnn.git && cd flow_cnn
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python3 -m pytest
```

**On the Jetson**, create the venv with `--system-site-packages` so it uses
the system OpenCV and PyTorch, and leave out the `camera` extra. That extra
installs pip's `opencv-python-headless`, which would shadow the system OpenCV:

```bash
git clone https://github.com/CursedRock17/flow_cnn.git && cd flow_cnn
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
```

**Vicon logger on the laptop:** download the Linux64 **DataStream SDK 1.12** zip
from [Vicon's DataStream SDK page](https://www.vicon.com/software/datastream-sdk/)
(Vicon asks you to register first; pick 1.12, not the newest). Unzip it outside
the repo, then build from the repo root:

```bash
export VICON_SDK=/path/to/unzipped/sdk/Release/Linux64   # folder holding libViconDataStreamSDK_CPP.so
mkdir -p build
g++ -std=c++11 -O2 -I"$VICON_SDK" vicon/vicon_pose_logger.cpp \
  -L"$VICON_SDK" -lViconDataStreamSDK_CPP -Wl,-rpath,"$VICON_SDK" \
  -o build/vicon_pose_logger
```

Why it's SDK 1.12, how to check the Vicon link, and the chrony setup are covered
in [docs/recording.md](docs/recording.md).

## Getting Started

The simplest example trains a model on the simulation flights and asks it for
the velocity between two frames. Train for one epoch with the height filter
widened to the simulation range:

```bash
python3 -m flow_cnn.train runs/quickstart --architecture attention --epochs 1 \
  --min-height 0.3 --max-height 5.2 \
  --train data/sim-250/train/*.npz --val data/sim-250/validation/*.npz
```

Then load the checkpoint and run it on a pair of frames 0.1 s apart:

```python
import numpy as np
import torch
from flow_cnn.model import load_model

model = load_model("runs/quickstart/model.pt")
flight = np.load("data/sim-250/test/flight-180.npz")
images, times = flight["images"], flight["image_times"]
second = np.abs(times - (times[0] + 0.1)).argmin()   # frame closest to 0.1 s later
pair = np.stack([images[0], images[second]]) / 255.0

with torch.inference_mode():
    forward, right = model(torch.tensor(pair, dtype=torch.float32)[None])[0]
print(f"forward {forward:.2f} m/s, right {right:.2f} m/s")
```

- **More examples:** training, evaluation, plots and the NPZ format are in
  [docs/training.md](docs/training.md).
- **Using it with your own data:** recording camera frames with Vicon ground
  truth is in [docs/recording.md](docs/recording.md).

## Repository Layout

| Path | What it is |
|---|---|
| [`src/flow_cnn/`](src/flow_cnn/) | The package: [`model`](src/flow_cnn/model.py), [`train`](src/flow_cnn/train.py), [`evaluate`](src/flow_cnn/evaluate.py), [`visualize`](src/flow_cnn/visualize.py), [`data`](src/flow_cnn/data.py), [`preprocess`](src/flow_cnn/preprocess.py), [`recording`](src/flow_cnn/recording.py), [`inspect_features`](src/flow_cnn/inspect_features.py), [`stress_replay`](src/flow_cnn/stress_replay.py), [`compare_attention`](src/flow_cnn/compare_attention.py), [`render_architecture`](src/flow_cnn/render_architecture.py) |
| [`src/flow_cnn/temp/`](src/flow_cnn/temp/) | Scratch scripts (e.g. a live camera viewer) |
| [`tests/`](tests/) | Unit tests (`python3 -m pytest`) |
| [`arducam_capture.py`](arducam_capture.py) | Jetson camera capture: PNG frames + `frames.csv` with wall-clock receive times |
| [`camera_calibration.py`](camera_calibration.py) | Checkerboard (10×6 inner corners) intrinsic calibration |
| [`calibrated_ov9281.npz`](calibrated_ov9281.npz) | Calibration output: `camera_matrix`, `dist_coeffs`, `rms_reprojection_error`, `image_size` |
| [`vicon/vicon_pose_logger.cpp`](vicon/vicon_pose_logger.cpp) | Laptop Vicon logger (C++, Vicon DataStream SDK 1.12): one CSV row per received frame |
| [`vicon/vicon_trajectory_qa.py`](vicon/vicon_trajectory_qa.py) | Offline check of a logger CSV: rate, frame gaps, latency, flagged jumps, trajectory plot |
| [`vicon_recorder.py`](vicon_recorder.py) | Older all-on-Jetson recorder (camera + ROS 2 `vrpn_mocap`); see [docs/recording.md](docs/recording.md#legacy-all-on-jetson-recording-vicon_recorderpy) |
| [`image_capture.py`](image_capture.py) | Early capture script; not part of the current workflow |
| [`data/sim-250/`](data/sim-250/) | Simulation flights, split into train/validation/test (read-only inputs) |
| [`runs/`](runs/) | Training outputs |
| [`docs/recording.md`](docs/recording.md) | Recording setup and procedure: Vicon logger, chrony, camera, CSV columns |
| [`docs/training.md`](docs/training.md) | Training, evaluation, checkpoints, NPZ format |
| [`docs/superpowers/`](docs/superpowers/) | Design spec and plan for the camera + Vicon NPZ adapter |
| [`resources/`](resources/) | Experiment background ([`experiment_info.md`](resources/experiment_info.md)), the [architecture figure](resources/architecture_reference.webp) and the older [`nn.svg`](resources/nn.svg) diagram |
| `captures/`, `build/` | Created locally and git-ignored: camera captures and the compiled Vicon logger |
