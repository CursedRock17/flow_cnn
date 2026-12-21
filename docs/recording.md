# Recording camera frames with Vicon ground truth

**What this document answers**
- How to build the laptop Vicon logger and check the link to the Vicon PC
- How to set up chrony so the Jetson and laptop share one clock
- How to capture camera frames on the Jetson
- The step-by-step procedure for one recorded test
- What each column of the Vicon CSV means and which rows to trust

A recording uses three machines:

| Machine | Role | Needs |
|---|---|---|
| Vicon PC (Windows, Vicon Tracker 3.9) | Streams poses on `192.168.100.10:801` | Nothing from this repo |
| Ubuntu 22.04 laptop | Logs Vicon poses, serves time to the Jetson | Python package, [Vicon logger](#vicon-logger-laptop), [chrony](#clock-sync-with-chrony-laptop-and-jetson) |
| Jetson Orin NX 16 GB (on the drone) | Captures camera frames | Python package, [chrony](#clock-sync-with-chrony-laptop-and-jetson) |

Install the Python package on both the laptop and the Jetson as described in the
[README](../README.md#full-install).

## Vicon logger (laptop)

The logger links against the **Vicon DataStream SDK 1.12** for Linux64 (build
1.12.0.145507). Version 1.13 does not run on Ubuntu 22.04 because it needs a
newer GLIBC/libstdc++.

The SDK is not part of this repo, and you install it yourself:

1. Download the 1.12 release from
   [Vicon's DataStream SDK page](https://www.vicon.com/software/datastream-sdk/).
   Vicon asks you to register first.
2. Unzip it anywhere **outside** the `flow_cnn` clone.
3. Find the `Release/Linux64` folder inside it. That's the folder holding
   `libViconDataStreamSDK_CPP.so`.

Point `VICON_SDK` at that folder and build from the `flow_cnn` root:

```bash
export VICON_SDK=/path/to/unzipped/sdk/Release/Linux64
mkdir -p build
g++ -std=c++11 -O2 -I"$VICON_SDK" vicon/vicon_pose_logger.cpp \
  -L"$VICON_SDK" -lViconDataStreamSDK_CPP -Wl,-rpath,"$VICON_SDK" \
  -o build/vicon_pose_logger
./build/vicon_pose_logger   # prints the usage line if the build worked
```

The `-rpath` setting makes the binary load the SDK libraries (`libViconDataStreamSDK_CPP.so`
and the Boost `.so` files next to it) from `$VICON_SDK`. No `LD_LIBRARY_PATH`
is needed, but the binary stops working if that folder moves. Rebuild it if you
move the folder.

The laptop reaches the Vicon PC over a direct Ethernet cable (`enp109s0`,
static `192.168.100.20/24`, no gateway). To check the link and the stream,
run the SDK's own test client:

```bash
ping -c 5 192.168.100.10
LD_LIBRARY_PATH="$VICON_SDK" timeout 10s "$VICON_SDK/ViconDataStreamSDK_CPPTest" 192.168.100.10:801 | tail -n 40
```

## Clock sync with chrony (laptop and Jetson)

Camera frames carry Jetson clock times and poses carry laptop clock times. The
Jetson syncs to the laptop over the Jetson's Wi-Fi hotspot (`10.42.0.0/24`).

```bash
sudo apt install chrony        # both machines
```

- **Laptop** `/etc/chrony/chrony.conf`: add `allow 10.42.0.0/24` so it answers
  the Jetson, then `sudo systemctl restart chrony`.
- **Jetson** `/etc/chrony/chrony.conf`: add the laptop as preferred server, then
  `sudo systemctl restart chrony`:
  ```
  server <laptop-hotspot-ip> iburst prefer minpoll 3 maxpoll 4
  ```
  The laptop gets its hotspot address by DHCP (it was `10.42.0.137`), so check
  it with `ip -4 addr show wlp0s20f3` on the laptop before each session and
  update the Jetson line if it changed.

A good `chronyc sources -v` line shows that the clocks agree when it was
sampled. It doesn't show how well they agreed during a capture. The residual
offset for the real flights was measured at about 4 ms, and each run saves
chrony snapshots before and after (see
[Recording a test](#recording-a-test)).

## Capturing camera data on the Jetson

The camera is a downward-facing Arducam B0332 (monochrome global-shutter OV9281,
up to 100 frames/s) on `/dev/video0`, in a vibration-isolated mount under the
drone. Plug it straight into the Jetson, not through a shared hub. With the settings below, 3000-frame (~100 s)
captures have run with no dropped frames.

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

## Recording a test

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
2. **Laptop:** from the repo root, start the Vicon logger first. The drone's
   subject and segment in Tracker are both `chimera_next`:
   ```bash
   ./build/vicon_pose_logger 192.168.100.10:801 chimera_next chimera_next "$EXP/vicon.csv"
   ```
   The logger refuses to overwrite an existing file.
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
6. **Laptop:** check the Vicon log:
   ```bash
   python3 vicon/vicon_trajectory_qa.py "$EXP/vicon.csv"
   ```
   It prints the row rate, frame-number gaps and SDK latency, and writes
   `$EXP/qa/vicon_flagged.csv` and `$EXP/qa/trajectory.png`. It never changes
   `vicon.csv`. A `jump` flag usually means Tracker fitted `chimera_next` to the
   wrong three markers, often near the control panel.

The finished experiment folder holds `vicon.csv`, `camera/frames.csv` plus the
frames, the chrony snapshots from both machines, `notes.txt` and `qa/`.

## Vicon CSV columns

`host_receive_unix_ns, host_receive_monotonic_ns, vicon_frame_number,
hardware_frame_number, frame_rate_hz, vicon_latency_s, x_mm, y_mm, z_mm, qx, qy,
qz, qw, pose_occluded, pose_valid`

- Position is in millimetres in the Vicon world frame, and the quaternion is in `x, y, z, w`
  order. The axis mapping is X forward, Y left, Z up. The pose is the
  `chimera_next` rigid-body origin, which isn't the camera's optical centre.
- `pose_valid=1` only means the SDK calls succeeded. When the body is occluded
  the SDK still succeeds but returns an all-zero pose, so **keep only rows with
  `pose_occluded=0`**, then drop rows that `vicon_trajectory_qa.py` flags.
- `host_receive_unix_ns` is when the laptop received the frame, not when Vicon
  captured it. `vicon_latency_s` is the SDK's own estimate of the gap between the two. It
  hasn't been verified, so don't subtract it blindly.
- `hardware_frame_number` has been 0 in every log so far. Use `vicon_frame_number`.

## Known gaps

- Camera latency (exposure to host timestamp) and the camera-to-body yaw offset
  are unmeasured.

## Legacy: all-on-Jetson recording (`vicon_recorder.py`)

`vicon_recorder.py` records the camera together with ROS 2 `vrpn_mocap` poses,
both stamped with the Jetson clock. `python -m flow_cnn.recording <session>
<out>.npz --camera-latency 0 [--yaw-offset-deg D]` converts its output to the
[NPZ format](training.md#npz-training-format).

The recorder predates the camera fixes above. It opens the camera by bare index
and without the V4L2/YUYV/single-buffer settings, so expect the hangs described
in [Capturing camera data](#capturing-camera-data-on-the-jetson) until it is
updated. It also needs `ros-humble-vrpn-mocap` and a sourced
`/opt/ros/humble/setup.bash`.
