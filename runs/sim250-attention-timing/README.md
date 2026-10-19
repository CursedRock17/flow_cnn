# One-epoch CPU benchmark

Completed one attention-CNN epoch on 94,145 training pairs and 20,413 validation
pairs, selected from sim-250 using height bounds 0.3–5.2 m. The held-out test
split was not used. Architecture: 66,650 parameters, four CPU threads, batch 128,
Adam learning rate 0.001, seed 7.

- Total elapsed time including data selection: 5 min 6.97 s.
- Training plus validation: 282.18 s (4 min 42 s).
- Peak resident memory: 970,348 KiB (about 948 MiB / 0.93 GiB).
- Training MSE: 0.20308 (m/s)^2, averaged across the two output axes.
- Validation vector RMSE: 0.50439 m/s.
- Validation MAE: forward 0.17376 m/s; right 0.31164 m/s.
- Validation 95th-percentile vector error: 1.03533 m/s.

Exit status was zero. The saved checkpoint reloads and returns finite two-axis
predictions; TensorBoard contains one epoch of training and validation scalars.
This is a timing and pipeline check, not a converged accuracy result or a test
of real-drone transfer. A linear estimate for 30 epochs is about 2 h 21 min plus
initial data selection; allow roughly 2–3 hours depending on CPU load.

Files: model.pt (checkpoint), history.json (epoch metrics), report.json (summary),
selection.json (retained pairs per flight), provenance.json (versions and source
hashes), and tensorboard/ (event logs). The parent directory contains the console
log and resource measurements. No full 30-epoch run was started.
