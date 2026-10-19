# Camera + Vicon NPZ adapter — design

Decided in conversation on 2026-10-11/12. This is the binding spec for
`docs/superpowers/plans/2026-10-12-camera-vicon-npz-adapter.md`.

## Problem

Training needs NPZ flights (README "Recording contract") with camera frames and
Vicon poses on one clock. Nothing in the repo produces them. The prior lab project
(`~/Downloads/OASIS Ranging Project`, Ryan Lowe) matched camera frames to Vicon by
loop order with no timestamps (`optimized2.m`, `Responses.docx` Q10). That is
acceptable for a slow cart but not for velocity labels, where a few milliseconds of
timing error between two frames 0.1 s apart is several percent of label error.

## Decisions

1. **Recording host:** NVIDIA Jetson Orin Nano (aarch64, assumed JetPack 6 /
   Ubuntu 22.04 / ROS 2 Humble). The Vicon DataStream SDK has no published aarch64
   build, so poses come over **VRPN** through the ROS 2 `vrpn_mocap` package
   (`ros-humble-vrpn-mocap`, topic `/vrpn_mocap/<body>/pose`, default port 3883).
2. **One clock:** camera frames and Vicon poses are both stamped with the Jetson's
   system clock. Camera: `time.time_ns()` straight after `cv2.VideoCapture.read()`
   returns. Vicon: the `PoseStamped.header.stamp` set by `vrpn_mocap`, which with its
   default `use_vrpn_timestamps:=false` is the Jetson ROS clock at receipt. The
   recorder also logs its own receipt time so the converter can detect stamps from
   another clock.
3. **Two parts:** a hardware recorder script (`vicon_recorder.py`, top level, beside
   `arducam_capture.py`) writes a session folder; a pure-Python converter
   (`flow_cnn.recording`) turns a session folder into the training NPZ. Only the
   converter is unit-tested; the recorder is checked on hardware.
4. **Preprocessing:** centre-crop each grayscale frame to a square, then area-resize
   to 64×64 (`flow_cnn.preprocess.square_crop_resize`). The recorder stores only the
   64×64 frames. Inference must use the same function.
5. **Camera latency:** the delay between exposure and host timestamp is unknown. The
   converter takes it as a required `--camera-latency` (seconds, subtracted from image
   times), so the choice is explicit, and 0 means "not measured yet".
6. **Body frame:** the converter takes an optional `--yaw-offset-deg` (camera forward
   relative to Vicon body X, counter-clockwise about up). Hand-eye calibration
   (`Cam_MOCAP_UMD.m` + `solveFixedTransforms.m` in the OASIS download) can measure it.
7. **Units:** VRPN must stream metres; the converter refuses data whose median height
   exceeds 20 (millimetres).
8. **Splits:** the NPZ `seed` is a user-chosen `--scene-group` integer. Flights that
   share a floor and lighting setup share a group, so `check_splits` keeps them in one
   split.
9. **Out of scope:** the eligibility filters in `data.py`, the model, and training
   (height input and rotation-rate compensation get their own plan later).
