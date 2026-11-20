# CNN drone velocity

This repository contains the Convolutional Neural Network (CNN) Architecture through PyTorch, data processing, training, evaluation, feature
inspection, and plotting code for estimating drone velocity from image pairs. This repository will allow you to capture and analyze your datasets, then save those `.pt` models.

## Workflow

1. Record a flight on the Jetson with `vicon_recorder.py`, then convert it with
   `python -m flow_cnn.recording` into the NPZ format described below (see
   "Recording a flight with Vicon").
2. Train a baseline or attention model with separate training and validation
   flights. The trainer saves the best checkpoint as `model.pt`.
3. Review `history.json` and `report.json`, or evaluate the checkpoint on a
   separate test flight and make plots.
4. Load `model.pt` in the drone's runtime or another application. The checkpoint
   stores PyTorch weights and metadata; the application also needs this package's
   model definition and the same image preprocessing.

For a camera-only sample, `arducam_capture.py` saves resized grayscale PNGs and
a CSV with host receive times. It does not record Vicon poses or create a training
NPZ; use `vicon_recorder.py` for training flights.
It requires OpenCV in the Python environment; install it with the `camera` extra
(`python -m pip install -e '.[camera]'`), then run:

```bash
python3 arducam_capture.py --device 4 --frames 30 \
  --output captures/arducam_sample
```

## Install and use

Create and activate a virtual environment, then install this package and its
test dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python3 -m pytest
python3 -m flow_cnn.train --help
python3 -m flow_cnn.evaluate --help
```

Use the PyTorch build that matches your machine. Activate `.venv` whenever you
work with this repository. Training and evaluation take explicit input and
output paths; they do not move or overwrite datasets.

```bash
python3 -m flow_cnn.train /path/to/new-training-run \
  --architecture attention --epochs 30 \
  --train /path/to/train-flight.npz --val /path/to/validation-flight.npz
python3 -m flow_cnn.evaluate /path/to/new-training-run/model.pt \
  /path/to/test-flight.npz /path/to/new-evaluation
```

Set `--architecture baseline` to use the original CNN. Both models take the same
inputs and return signed forward and right velocities. Checkpoints without
architecture metadata load as baseline models.

Each training run creates a new output directory. It contains `model.pt` from
the epoch with the best validation vector RMSE, `history.json` with the training
and validation metrics for every epoch, and `report.json` with a run summary.
The trainer prints progress to the console and writes JSON files plus TensorBoard
events for training MSE and validation vector RMSE. It does not send metrics to
W&B. Start TensorBoard with:

```bash
tensorboard --logdir /path/to/new-training-run/tensorboard
```

Open the local address printed by TensorBoard to view the training curves.

To evaluate a checkpoint on a held-out flight and plot its predictions alongside
the training curve, run:

```bash
python -m flow_cnn.evaluate /path/to/run/model.pt \
  /path/to/test-flight.npz /path/to/evaluation
python -m flow_cnn.visualize /path/to/test-flight.npz \
  /path/to/evaluation/predictions.npz /path/to/run/history.json \
  /path/to/visualization
```

The `.pt` file is a PyTorch checkpoint, not a standalone program. A separate
inference app can load it with `flow_cnn.model.load_model`, then pass in the same
two-frame, 64×64 grayscale input used during training, built with
`flow_cnn.preprocess.square_crop_resize`:

```python
import torch
from flow_cnn.model import load_model

model = load_model("/path/to/run/model.pt")

def predict_velocity(image_pair):
    # image_pair has shape (1, 2, 64, 64) and pixel values scaled to 0–1.
    with torch.inference_mode():
        return model(image_pair)
```

## Shadow-mode evaluation during a mission

`live_eval.py` runs a checkpoint on the live camera and logs its predictions; it
sends nothing to the flight controller. It defaults to `models/best.pt` (see
`models/best.json` for how it was chosen); pass `--checkpoint` for any other.

```bash
python3 live_eval.py --camera 4 --output recordings/live_001   # Ctrl+C to stop
python3 live_eval.py --checkpoint runs/<study>/<job>/train/model.pt --seconds 300
```

The output folder holds frames and `frames.csv` in the `arducam_capture.py`
layout, plus `predictions.csv`. Pair it with the Vicon CSV logged during the
same flight, then score the logged predictions or re-score any other model:

```bash
python -m flow_cnn.import_flowdata recordings/live_001 vicon_live_001.csv \
  recordings/live_001.npz --seed 101
python -m flow_cnn.evaluate models/best.pt recordings/live_001.npz \
  evaluations/live_001 --live
```

Use a seed not used for training. The model's run time per pair is logged in
`model_ms`; the frame rate it achieved is printed at the end.

## Recording a flight with Vicon

Recording runs on the Jetson Orin Nano (JetPack 6, ROS 2 Humble). Vicon poses
arrive over VRPN through `vrpn_mocap`; camera frames and poses are both stamped
with the Jetson clock, so no clock sync between machines is needed.

Set up once on the Jetson. The virtual environment must see the system `rclpy`
and OpenCV:

```bash
sudo apt install ros-humble-vrpn-mocap
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install --no-deps -e .
```

For each flight, start the VRPN client in one terminal (leave
`use_vrpn_timestamps` at its default `false`):

```bash
source /opt/ros/humble/setup.bash
ros2 launch vrpn_mocap client.launch.yaml server:=<vicon-pc-ip> port:=3883
```

and record in another:

```bash
source /opt/ros/humble/setup.bash && source .venv/bin/activate
python3 vicon_recorder.py --body <vicon-body-name> --scene-group 1 \
  --seconds 120 --output recordings/flight_001
```

Use the same `--scene-group` number for flights that share a floor and lighting
setup; `check_splits` then keeps them out of each other's splits. The recorder
crops each frame to a centred square and stores it at 64×64, prints the frame
rate it achieved, and warns if no Vicon poses arrived.

Convert the session on any machine with this package installed:

```bash
python -m flow_cnn.recording recordings/flight_001 recordings/flight_001.npz \
  --camera-latency 0
```

`--camera-latency` is the delay in seconds from exposure to the frame's host
timestamp; 0 means it has not been measured yet. `--yaw-offset-deg` gives the
camera's forward direction relative to the Vicon body's X axis (counter-clockwise),
for example from the hand-eye calibration. The converter refuses Vicon data in
millimetres or stamped on another clock, and prints how many image pairs pass the
training filters.

## Recording contract and current limitations

NPZ recordings use these fields:

| Field | Meaning |
|---|---|
| `images` | N × 64 × 64 grayscale uint8 images |
| `image_times` | N capture timestamps, seconds |
| `truth_times` | M reference-pose timestamps on the same clock |
| `poses` | M × 7: x, y, z in metres, then quaternion x, y, z, w |
| `seed` | Integer scene-group identifier, checked for split overlap |
| `predictions` | K × 5: first/second image time, forward/right m/s, model-call milliseconds; empty (0,5) when absent |

Pose coordinates use the ENU convention. The vehicle heading rotates the
average velocity over each frame interval into forward/right axes. Frames in a
pair must be 0.1 seconds apart, with a tolerance of 0.008 seconds. The default
filters keep near-level flight with model-origin height from 1.2 to 2.0 m,
vertical speed below 0.12 m/s, roll and pitch below 0.12 radians, and enough
image contrast. These thresholds come from the original experiment setup and
may not suit real flights.

`vicon_recorder.py` and `flow_cnn.recording` provide synchronized timestamps and
the shared camera preprocessing, but the camera latency and the camera-to-body
yaw offset still have to be measured and passed to the converter. The older
capture scripts do not produce the training format. The eligibility filters are
unchanged and were set for the original experiment.

## Architecture diagram

To draw the historical baseline, provide any preprocessed pair of 64×64 grayscale
images captured 0.1 seconds apart:

```bash
python3 -m flow_cnn.render_architecture first.png second.png architecture.svg
inkscape architecture.svg --export-type=png --export-filename=architecture.png
```

The SVG contains both images. The renderer needs Pillow; convert it to PNG or PDF
with Inkscape.

The diagram shows the historical baseline and marks attention as a proposed
addition. It does not read a checkpoint or determine layer dimensions. Update it
manually when documenting a different architecture.

## Training the simulation campaign on CPU

The recordings in `data/sim-250` remain read-only inputs. Training processes one
flight at a time, keeps its pairs as uint8, and normalizes samples to 0–1 as they
enter a batch. This bounds image memory by the largest individual recording,
rather than the number of flights. It decompresses and selects each flight again
on each epoch; that trades CPU time for lower memory use. Flights and pairs within
each flight are shuffled reproducibly, not mixed in a single global shuffle.
The architecture, 64×64 grayscale input, 0.1-second pairing interval, and
forward/right velocity labels are unchanged.

Start with a one-epoch timing run from this project directory:

```bash
.venv/bin/python -m flow_cnn.train runs/sim250-attention-timing \
  --architecture attention --epochs 1 --min-height 0.3 --max-height 5.2 \
  --train data/sim-250/train/*.npz --val data/sim-250/validation/*.npz
```

For the full run, use a new output directory and `--epochs 30`. The existing CPU
settings are four PyTorch threads, batches of 128, Adam with learning rate 0.001,
and seed 7. Leave `data/sim-250/test` out of model selection. Training writes
TensorBoard events, the best checkpoint, history, and `selection.json` with the
accepted pair count for every training and validation recording. Zero-pair flights
are listed and skipped; a split with no usable pairs fails clearly.

The 0.3–5.2 m bounds include measured heights around the requested 0.5–5 m flight
conditions. These are data-selection bounds, not flight commands or safety limits.
The old 1.2–2.0 m bounds remain the default when no flags are given. Vertical-speed,
tilt, contrast, and timestamp checks remain unchanged, so some fast maneuvers or
dark images can still be excluded. The selection audit in
`data/sim-250-audit/selection.json` lists retained counts, and `sha256.json` records
the source files for integrity checks.

New checkpoints store `height_range_m`; `flow_cnn.evaluate` reads that range so
training and evaluation use the same selection rules. Older checkpoints retain
the original height selection. New checkpoints do not claim a fixed 1.5 m height.
Other inspection utilities still use their existing selection defaults.

These changes do not modify the NPZ recordings, real-camera capture, image
preprocessing, label units, or coordinate conventions. Real-camera use still
requires synchronized reference poses, a calibrated camera, and compatible frames.
Image motion alone does not uniquely identify speed across unknown heights: the
same apparent motion can correspond to different speeds and distances from the
floor. This image-only model remains an experiment; broader simulation training
is not evidence that its velocity estimates will transfer to the real drone.
