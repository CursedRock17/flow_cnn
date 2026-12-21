# Training, evaluation and using a checkpoint

**What this document answers**
- How to train, evaluate and plot a model
- What a run directory contains
- How to load a checkpoint and run it on an image pair
- What the NPZ training files contain and how labels are made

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

## Using a checkpoint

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

## Architecture diagram

```bash
python3 -m flow_cnn.render_architecture first.png second.png architecture.svg
inkscape architecture.svg --export-type=png --export-filename=architecture.png
```

The diagram draws the historical baseline, with attention marked as a proposed
addition. It does not read a checkpoint. Update it by hand when the architecture
changes.

## Known limitations

- From images alone, speed and height can't be separated: the same image motion
  can mean different speeds at different heights. Results from simulation
  training are not evidence that the model will work on the real drone.
