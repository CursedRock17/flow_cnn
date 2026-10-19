# Frozen-checkpoint test evaluation

The checkpoint selected by validation at epoch 24 was evaluated on the existing
held-out simulation test split without updating weights. Its SHA-256 is recorded
in report.json and was checked unchanged after evaluation. File and scene-seed
separation from training and validation was checked before inference.

| Measure | Result |
|---|---:|
| Test recordings | 34 |
| Distinct test scene-seed groups | 28 |
| Eligible image pairs | 19,524 / 42,211 (46.25%) |
| Two-axis vector RMSE | 0.31744 m/s |
| Forward / right MAE | 0.08766 / 0.11294 m/s |
| 95th percentile vector error | 0.60790 m/s |
| Moving pairs (reference speed >= 0.2 m/s) RMSE | 0.40693 m/s, 10,231 pairs |
| Equal-flight-weight RMSE | 0.36049 m/s |
| Always-zero velocity RMSE | 0.73261 m/s |
| Constant training-mean velocity RMSE | 0.65129 m/s |

Vector RMSE is sqrt(mean((predicted_forward-reference_forward)^2 +
(predicted_right-reference_right)^2)); it combines both velocity components.
It is not the average error magnitude or a guarantee that each prediction is
within that distance. The approximate 95% scene-group bootstrap interval is
0.242–0.398 m/s, using 2,000 resamples and seed 7. Whole scene-seed groups, including
repeated flights, were resampled together; overlapping pairs were not treated as
independent observations. This interval describes the sampled simulation groups,
not real-world transfer uncertainty.

The same checkpoint height range (0.3–5.2 m), synchronization, vertical-speed,
tilt and contrast rules were applied as during training. More than half of raw
timestamp-matched test pairs are excluded. These scores therefore describe only
accepted intervals and do not measure failure behavior on excluded maneuvers,
dark frames or unsynchronized data. Four failed campaign attempts were already
excluded from the exported dataset. Hover/slow pairs influence the overall score;
the moving-only figure makes this visible.

report.json contains per-flight metrics and breakdowns by commanded height and
lighting. Those groups contain different speeds and numbers of flights, so their
differences do not establish causal effects of height or lighting. For example,
the 0.5 m group has RMSE 0.547 m/s and the 1.5 m group 0.078 m/s, but these are not
controlled comparisons.

This is the first held-out evaluation of this frozen checkpoint. If its results
are used to change the model or select hyperparameters, this test set becomes
development feedback: use fresh held-out data for a final performance claim.
Real-drone accuracy requires separate real-camera recordings with synchronized
Vicon/reference labels, compatible coordinate frames and camera calibration.
No flight-control deployment or real-world safety claim follows from this test.

Each flight-*.npz contains prediction, truth, and image-pair end times. The exact
local evaluation script is evaluate_test.py; evaluation.log records its execution.
The original model and source recordings were not edited.

## Figures and flight replays

See the [visual guide](figures/README.md) for TensorBoard curve exports, frozen-checkpoint training/test errors, injected-noise and shadow stress tests, and recorded-camera GIFs with reference/CNN velocity overlays. Static plots include PNG and SVG versions.
