# Training, test error, and recorded-flight visuals

These figures describe the attention CNN selected at epoch 24 of the 30-epoch
simulation run. The model weights were frozen for every evaluation here. Training
error describes previously seen data; test error describes held-out flights and
scene seeds. Both use the same selection rules and two-axis vector RMSE.

## Training curves

![Training curves](tensorboard-training-curves.png)

These are exports of the actual TensorBoard event scalars, without smoothing,
not screenshots of its web interface. The left panel is mean squared component
error averaged over batches while weights were changing. The right panel is
validation vector RMSE after each epoch. The quantities have different units and
must not be compared directly. The dashed line marks the selected checkpoint.

## Frozen-model error

![Training and test error](training-and-test-error.png)

Training and test predictions were scored with the same frozen checkpoint.
Validation error is the recorded checkpoint-selection score. The cumulative
curve shows the fraction of accepted pairs below each velocity-error magnitude.
The training score is a fit diagnostic, not evidence of generalization.

![Test predictions](test-predicted-versus-reference.png)

Each panel compares a predicted velocity component with its pose-derived
reference. The diagonal is perfect agreement. Color counts pairs per bin on a
logarithmic scale; overlapping image pairs are not independent observations.

## Injected pixel noise and synthetic shadows

![Perturbation examples](injected-noise-and-shadow-examples.png)

![Perturbation errors](injected-noise-and-shadow-error.png)

The clean model was evaluated without retraining on the same 19,524 eligible
test pairs. Selection was performed before perturbation, so worsening an image
does not remove it from the comparison. Labels were unchanged.

Gaussian noise has zero mean and a standard deviation of 5 or 15 grayscale
levels on the 0–255 scale. It is drawn independently per pixel and frame, then
clipped to the valid image range. A deterministic seed of 7000 plus the sorted
flight index reproduces each flight; levels use the same underlying draws.
The example panel uses a separate seed of 7 to illustrate the appearance.

The shadow is a fixed diagonal band, defined by 35 < x + 0.45y < 65 in pixel
coordinates. It reduces brightness inside the band by 50% or 80%, using the same
mask in both frames. These masks do not simulate moving physical shadows,
exposure changes, optics, or calibrated sensor noise. They are controlled input
stress tests, not evidence of real-camera robustness or an attention-head
advantage. That claim would require a matched comparison without attention.

## Recorded camera and trajectory GIFs

The two GIFs use the upper-median and highest per-flight test RMSE, selected
mechanically across the 34 flights. They show representative and difficult
cases, rather than only a good-looking result. Their filenames and individual
velocity plots identify the selected flights.

### Median error: flight-197

![median flight replay](flight-197-camera-and-velocity.gif)

![median velocity curves](flight-197-velocity.png)

### Highest-error error: flight-183

![highest-error flight replay](flight-183-camera-and-velocity.gif)

![highest-error velocity curves](flight-183-velocity.png)

Each GIF contains the actual recorded 64×64 camera frames enlarged without
smoothing, a trajectory reconstructed from the reference poses, and synchronized
reference/CNN forward and right velocities. Trajectory axes are world east/north;
velocity components are heading forward/right. The overlay marks intervals with
no eligible pair instead of interpolating predictions across excluded frames.

Playback advances 0.5 simulation seconds per 0.1-second GIF frame (5× speed).
CNN inference was performed offline. These are not external-view Gazebo videos,
new flights, live inference demonstrations, or CNN-controlled flights.

## Scope and reproduction

Only 46.25% of raw timestamp-matched test pairs passed the existing selection
rules. Metrics do not describe excluded maneuvers or all recorded camera frames.
The parent report includes moving-only error and uncertainty estimates.
The test set has now been inspected: further tuning against these results
requires a fresh held-out set for a final performance claim.

PNG files are for viewing; SVG copies of static plots are available for a paper.
Raw figure metrics are in `../figure-metrics.json`; TensorBoard scalar exports
are in `../tensorboard-scalars.json`. Recreate the artifacts from the flow_cnn
project directory using:

```bash
.venv/bin/python runs/sim250-attention-30ep-20261014/test-evaluation/make_figures.py
```

This local reporting script does not train, change the checkpoint, edit source
recordings, or change flight software. The training-prediction cache is checked
against the checkpoint SHA-256 before reuse.

## Measured results

| Dataset / perturbation | Vector RMSE (m/s) |
|---|---:|
| Training, frozen checkpoint | 0.267 |
| Test: Clean | 0.317 |
| Test: Gaussian σ=5/255 | 0.395 |
| Test: Gaussian σ=15/255 | 0.857 |
| Test: 50% shadow | 0.544 |
| Test: 80% shadow | 0.589 |
