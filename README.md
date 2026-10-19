# CNN drone velocity

This repository contains the Convolutional Neural Network (CNN) Architecture through PyTorch, data processing, training, evaluation, feature
inspection, and plotting code for estimating drone velocity from image pairs. This repository will allow you to capture and analyze your datasets, then save those `.pt` models.

## Workflow

1. Record camera images and synchronized reference poses, then save each flight
   in the NPZ format described below. The current capture scripts do not create
   this training format; a camera and pose-data adapter must prepare it.
2. Train a baseline or attention model with separate training and validation
   flights. The trainer saves the best checkpoint as `model.pt`.
3. Review `history.json` and `report.json`, or evaluate the checkpoint on a
   separate test flight and make plots.
4. Load `model.pt` in the drone's runtime or another application. The checkpoint
   stores PyTorch weights and metadata; the application also needs this package's
   model definition and the same image preprocessing.

For a camera-only sample, `arducam_capture.py` saves resized grayscale PNGs and
a CSV with host receive times. It does not record Vicon poses or create a training
NPZ, so its output is useful for checking the camera rather than training the CNN.
It requires OpenCV in the Python environment; for the Arducam on this machine, run:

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
two-frame, 64×64 grayscale input used during training:

```python
import torch
from flow_cnn.model import load_model

model = load_model("/path/to/run/model.pt")

def predict_velocity(image_pair):
    # image_pair has shape (1, 2, 64, 64) and pixel values scaled to 0–1.
    with torch.inference_mode():
        return model(image_pair)
```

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

For real camera and Vicon data, an adapter must provide synchronized timestamps,
the same camera preprocessing, a calibrated body reference point, and compatible
coordinate frames. Real recordings also need flight or session IDs for splitting;
arbitrary numbers should not stand in for floor seeds. The older camera capture
scripts do not necessarily produce this format. This package does not implement
or validate the hardware adapter, and it leaves the eligibility filters as they
are.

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
