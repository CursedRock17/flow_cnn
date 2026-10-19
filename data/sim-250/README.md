# Simulation flight dataset

Collected from 2026-10-13; exported 2026-10-14T15:47:01.

Generated with `python3 experiments/flow_cnn/campaign.py .superpowers/flow-cnn/campaign-250-20261013` under `setsid nohup systemd-inhibit --what=sleep:idle:handle-lid-switch`; the supervisor used successive `--limit` values to inspect each attempt. Export command from Jacob_Ladder:

```bash
python3 experiments/flow_cnn/export_dataset.py .superpowers/flow-cnn/campaign-250-20261013 /hdd/Documents/Electrical/Matrix_Lab/flow_cnn/data/sim-250
```

- train: 178 flights, 216337 frames, 215679 timestamp-matched pairs.
- validation: 34 flights, 42889 frames, 42763 timestamp-matched pairs.
- test: 34 flights, 42342 frames, 42211 timestamp-matched pairs.

Not exported:
- flight-001: takeoff: takeoff failed (did not reach takeoff height in time); takeoff: failed (takeoff failed: did not reach takeoff height in time); no on_fail -> hold, then land
- flight-004: Mission landed; recorder aborted during native shutdown after saving (exit 134). Original attempt retained and excluded.
- flight-186: {'id': 'flight-186', 'split': 'test', 'exit_code': 137, 'elapsed_seconds': 440.47413396835327, 'audit_exit': 1, 'audit_error': 'Traceback (most recent call last):\n  File "/hdd/Documents/Electrical/Matrix_Lab/jacob_drone_ws/src/Jacob_Ladder/experiments/flow_cnn/campaign_scene.py", line 119, in <module>\n    audit(a.output)\n  File "/hdd/Documents/Electrical/Matrix_Lab/jacob_drone_ws/src/Jacob_Ladder/experiments/flow_cnn/campaign_scene.py", line 83, in audit\n    with np.load(out / "flight.npz") as a:\n  File "/usr/local/lib/python3.10/dist-packages/numpy/lib/_npyio_impl.py", line 451, in load\n    fid = stack.enter_context(open(os.fspath(file), "rb"))\nFileNotFoundError: [Errno 2] No such file or directory: \'/hdd/Documents/Electrical/Matrix_Lab/jacob_drone_ws/src/Jacob_Ladder/.superpowers/flow-cnn/campaign-250-20261013/flight-186/flight.npz\'\n'}
- flight-206: {'id': 'flight-206', 'split': 'test', 'exit_code': 1, 'elapsed_seconds': 68.01918125152588, 'audit_exit': 0, 'data': {'frames': 934, 'poses': 1542, 'duration_s': 30.772, 'max_height_m': 0.44990018816499533, 'max_speed_mps': 1.6079236667699124, 'recorded_horizontal_path_m': 9.941462124032418, 'within_10m': True, 'mean_pixel': 110.64564504357936, 'mean_frame_std': 29.304507949087167}}

NPZ fields: `images` (N×64×64 uint8 grayscale); `image_times` (N capture times in seconds); `truth_times` (M reference-pose times on the same clock); `poses` (M×7, ENU x/y/z metres then quaternion x/y/z/w); `seed` (scene-group identifier); `predictions` (K×5: image-pair times, forward/right velocity in m/s, inference milliseconds; empty when no CNN observer runs); `source_size` ([800,600] before reduction). Frames are about 0.033 simulation seconds apart.

The camera reduction follows the real Arducam capture pipeline. Real-camera capture still needs synchronized Vicon poses to produce this training format. Gazebo supplies poses at 50 Hz, standing in for Vicon. Lighting is a renderer approximation, with no exposure or gain metadata. The vehicle is a stock x500 frame with real-drone controller gains. Horizontal FOV is 1.2 rad, a guess until the Arducam lens is known.

Pair counts precede training filters. The shared loader keeps heights only from 1.2 to 2.0 m, so most of this dataset is filtered out until the maintainer changes that filter. No filter was changed here.

Collection provenance: the first five attempts used wall-clock mission timing; later attempts use the Gazebo clock for mission nodes, correcting a slowdown-induced takeoff timeout. Flight-001 remains a failed takeoff attempt; flight-004 remains a recorder-shutdown failure; after the first eight attempts the recorder uses its validated shutdown workaround; diagnostic flights are stored separately and are not part of this dataset. These are 250 recorded attempts, not a claim of 250 successful flights.
