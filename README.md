# CNN drone velocity

PyTorch code for estimating a drone's forward/right velocity from pairs of
downward-facing camera images, plus the capture, conversion, training,
evaluation and inspection tools around it. Ground truth comes from the Vicon
system in the UMD MATRIX Lab Oasis (see `resources/experiment_info.md`).

## Status (November 2026)

| Piece | State |
|---|---|
| Model, training, evaluation, plots | Working; trained on the `data/sim-250` simulation campaign |
| Jetson camera capture (`arducam_capture.py`) | Working; 3000-frame / ~100 s captures with no dropped frames |
| Camera intrinsics (`camera_calibration.py`) | Done; result in `calibrated_ov9281.npz` |
| Vicon logging | Done on the laptop with `vicon_pose_logger`, clocks synced with chrony |
| Laptop Vicon CSV + Jetson frames → training NPZ | **Not implemented yet.** `flow_cnn.recording` only reads `vicon_recorder.py` sessions |
| Camera latency, camera-to-body yaw offset | Not measured yet |

## Repository layout

| Path | What it is |
|---|---|
| `arducam_capture.py` | Jetson camera capture: PNG frames + `frames.csv` with wall-clock receive times |
| `camera_calibration.py` | Checkerboard (10×6 inner corners) intrinsic calibration |
| `calibrated_ov9281.npz` | Calibration output: `camera_matrix`, `dist_coeffs`, `rms_reprojection_error`, `image_size` |
| `vicon_recorder.py` | Older all-on-Jetson recorder (camera + ROS 2 `vrpn_mocap`); see "Legacy" below |
| `image_capture.py` | Early capture script; not part of the current workflow |
| `src/flow_cnn/` | The package: `model`, `train`, `evaluate`, `visualize`, `data`, `preprocess`, `recording`, `inspect_features`, `stress_replay`, `compare_attention`, `render_architecture` |
| `src/flow_cnn/temp/` | Scratch scripts (e.g. a live camera viewer) |
| `captures/` | Camera captures (not training data) |
| `data/sim-250/` | Simulation flights, split into train/validation/test (read-only inputs) |
| `runs/` | Training outputs |
| `docs/superpowers/` | Design spec and plan for the camera + Vicon NPZ adapter |

## Install

```bash
python3 -m venv --system-site-packages .venv   # system OpenCV/PyTorch on the Jetson
source .venv/bin/activate
python -m pip install -e '.[test]'
python3 -m pytest
```

Use the PyTorch build that matches your machine. On the Jetson, keep the system
OpenCV. The `camera` extra installs pip's `opencv-python-headless`, which would
shadow it, so add `camera` only on a machine with no OpenCV.

## Capturing camera data on the Jetson

The camera is an Arducam OV9281 on `/dev/video0`. Plug it straight into the
Jetson, not through a shared hub.

```bash
python3 arducam_capture.py --device 0 --frames 1800 --output captures/<run-id>
python3 arducam_capture.py --device 0 --seconds 60  --output captures/<run-id>
```

- Frames are saved as 64×64 grayscale centre-square crops, the same
  preprocessing the model uses (`flow_cnn.preprocess.square_crop_resize`).
  Use `--raw` to keep full-size colour frames instead, for example for calibration.
- `frames.csv` holds `frame, host_receive_time_unix_ns, source_width,
  source_height, file`. Each row is written as soon as its frame is saved, so an
  interrupted capture keeps its timestamps.
- The output folder must not already exist, so captures are never overwritten.
  Without `--output`, the folder is `captures/arducam_<date>_<time>`.
- Defaults are MJPG at 640×480. On the drone the camera shares a USB 2.0 hub
  with the RealSense, which a cuVSLAM ROS node streams from boot. Uncompressed
  YUYV doesn't fit beside it and times out (`select() timeout`). `--fourcc YUYV`
  only works when the camera is alone on its bus.

Camera settings that matter on this Jetson, and why `arducam_capture.py` uses them:

- Open the camera through V4L2 by device path. OpenCV's default GStreamer
  backend hangs when it opens the camera by index.
- Use a single-buffer queue (`CAP_PROP_BUFFERSIZE=1`). The default queue
  deadlocks after 4 frames, with `uvcvideo ... Non-zero status (-71)` in `dmesg`.
- Use MJPG on the drone. YUYV needs too much USB bandwidth next to the RealSense.
- A dropped frame is retried up to 10 times before the capture stops.

## Recording a test with Vicon

The laptop receives Vicon poses and is the time server. The Jetson syncs its
clock to the laptop with chrony, so camera frames (Jetson clock) and poses
(laptop clock) share one time base. Pair the two datasets by timestamp. Folder
names only tell you which files belong together.

Give each test one run ID, made once on the laptop, in the form
`<YYYYmmdd_HHMMSS>_<label>`, for example `20261116_141500_motion_01`. Use it
both for the laptop experiment folder and for the Jetson `captures/` folder.

1. **Check sync.** `chronyc sources -v` on the Jetson must show the laptop line
   starting with `^*`. Save `date -Ins; chronyc tracking; chronyc sources -v`
   into the run folder on both machines before and after the run.
2. **Laptop:** start the Vicon logger first:
   ```bash
   ./vicon_pose_logger 192.168.100.10:801 <subject> <segment> "$EXP/vicon.csv"
   ```
3. **Jetson:** capture:
   ```bash
   python3 arducam_capture.py --device 0 --frames 1800 --output captures/<run-id>
   ```
4. **Laptop:** after the capture finishes, stop the logger with Ctrl+C, then copy
   the capture into the experiment folder:
   ```bash
   rsync -a jetson@10.42.0.1:~/Documents/flow_cnn/captures/<run-id>/ "$EXP/camera/"
   ```
5. Write a short `notes.txt` describing what happened, e.g. "still 20 s, two lifts".

The finished experiment folder holds `vicon.csv`, `camera/frames.csv` plus the
frames, the chrony snapshots from both machines, and `notes.txt`.

## Training and evaluation

Training and evaluation take explicit input and output paths, and never move or
overwrite datasets. Each training run creates a new output directory.

```bash
python3 -m flow_cnn.train runs/<new-run> \
  --architecture attention --epochs 30 \
  --train /path/to/train/*.npz --val /path/to/validation/*.npz
python3 -m flow_cnn.evaluate runs/<new-run>/model.pt /path/to/test.npz runs/<new-eval>
python3 -m flow_cnn.visualize /path/to/test.npz runs/<new-eval>/predictions.npz \
  runs/<new-run>/history.json runs/<new-viz>
tensorboard --logdir runs/<new-run>/tensorboard
```

- `--architecture baseline` gives the original CNN. Both architectures take the
  same input and return signed forward and right velocities. Checkpoints saved
  without an architecture field load as baseline.
- A run directory contains `model.pt` (the best validation vector RMSE),
  `history.json` (per-epoch metrics), `report.json`, `selection.json`
  (accepted pairs per flight) and TensorBoard events. Metrics are not sent to W&B.
- CPU defaults: 4 threads, batch size 128, Adam with learning rate 1e-3, seed 7.
  Flights stream one at a time as uint8, so memory use is bounded by the largest
  single flight.
- Height filter: the default is 1.2–2.0 m. For the sim campaign use
  `--min-height 0.3 --max-height 5.2`. New checkpoints store `height_range_m`,
  and `evaluate` reuses it.
- Keep `data/sim-250/test` out of model selection.

Offline analysis of a frozen model: `flow_cnn.inspect_features`,
`flow_cnn.stress_replay` and `flow_cnn.compare_attention` apply synthetic pixel
disturbances to recorded flights. They are not new flight tests.

### Using a checkpoint

`model.pt` holds PyTorch weights and metadata, not a standalone program. Feed it
the same two-frame 64×64 grayscale input used in training:

```python
import torch
from flow_cnn.model import load_model

model = load_model("runs/<run>/model.pt")
with torch.inference_mode():
    velocity = model(image_pair)   # image_pair: (1, 2, 64, 64), values 0–1
```

## NPZ training format

| Field | Meaning |
|---|---|
| `images` | N × 64 × 64 grayscale uint8 |
| `image_times` | N capture timestamps, seconds |
| `truth_times` | M pose timestamps on the same clock |
| `poses` | M × 7: x, y, z in metres, then quaternion x, y, z, w (ENU) |
| `seed` | Scene-group ID; flights sharing one are kept out of each other's splits |
| `predictions` | K × 5: first/second image time, forward/right m/s, model ms; empty `(0, 5)` when absent |

Labels average the Vicon velocity over each frame interval and rotate it into
forward/right axes by vehicle heading. A pair's frames must be 0.1 s apart
(±0.008 s). Default filters keep near-level flight: vertical speed below
0.12 m/s, roll and pitch below 0.12 rad, the height range above, and enough
image contrast. These thresholds come from the original experiment and may not
suit real flights.

## Legacy: all-on-Jetson recording (`vicon_recorder.py`)

`vicon_recorder.py` records the camera together with ROS 2 `vrpn_mocap` poses,
both stamped with the Jetson clock. `python -m flow_cnn.recording <session>
<out>.npz --camera-latency 0 [--yaw-offset-deg D]` converts its output to the
NPZ format. Today this is the only converter.

The recorder predates the camera fixes above. It opens the camera by bare index
and without the V4L2/YUYV/single-buffer settings, so expect the hangs described
in the capture section until it is updated. It also needs
`ros-humble-vrpn-mocap` and a sourced `/opt/ros/humble/setup.bash`.

## Architecture diagram

```bash
python3 -m flow_cnn.render_architecture first.png second.png architecture.svg
inkscape architecture.svg --export-type=png --export-filename=architecture.png
```

The diagram draws the historical baseline, with attention marked as a proposed
addition. It does not read a checkpoint. Update it by hand when the architecture
changes.

## Known limitations

- The laptop Vicon CSV and the Jetson `frames.csv` cannot be turned into a
  training NPZ yet. This converter is the next missing piece.
- Camera latency (exposure to host timestamp) and the camera-to-body yaw offset
  are unmeasured.
- From images alone, speed and height can't be separated: the same image motion
  can mean different speeds at different heights. Results from simulation
  training are not evidence that the model will work on the real drone.
