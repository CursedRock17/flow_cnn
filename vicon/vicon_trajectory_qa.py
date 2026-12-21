#!/usr/bin/env python3
"""Offline QA + trajectory plots for a vicon_pose_logger CSV. Never modifies the input.

Usage: python3 vicon/vicon_trajectory_qa.py EXPERIMENT_DIR/vicon.csv
Writes EXPERIMENT_DIR/qa/{vicon_flagged.csv,trajectory.png}.

Flags (body/rigid-body origin pose, Vicon world frame, mm):
  occluded   SDK Occluded flag (SDK returns a zero pose with Result=Success)
  jump       position implies > MAX_SPEED_MM_S from the last accepted sample;
             typically Tracker fitting chimera_next to the wrong 3 markers.
             If rejected samples stay self-consistent for RESET_FRAMES, the
             gate re-locks onto them (so genuine fast moves are not lost forever).
"""
import csv, math, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MAX_SPEED_MM_S = 5000.0   # hand-carried drone; generous
RESET_FRAMES = 50         # 0.5 s at 100 Hz

src = Path(sys.argv[1])
rows = list(csv.DictReader(open(src)))
out = src.parent / "qa"
out.mkdir(exist_ok=True)

t0 = int(rows[0]["host_receive_unix_ns"])
last = None          # (t_s, xyz) of last accepted sample
cand = []            # consecutive rejected-but-mutually-consistent samples
for r in rows:
    r["t_s"] = (int(r["host_receive_unix_ns"]) - t0) / 1e9
    if r["pose_occluded"] == "1":
        r["flag"] = "occluded"
        continue
    p = tuple(float(r[k]) for k in ("x_mm", "y_mm", "z_mm"))
    r["xyz"] = p
    ok = last is None or math.dist(p, last[1]) <= MAX_SPEED_MM_S * max(r["t_s"] - last[0], 0.01)
    if ok:
        r["flag"], last, cand = "ok", (r["t_s"], p), []
        continue
    r["flag"] = "jump"
    if cand and math.dist(p, cand[-1]["xyz"]) > MAX_SPEED_MM_S * max(r["t_s"] - cand[-1]["t_s"], 0.01):
        cand = []
    cand.append(r)
    if len(cand) >= RESET_FRAMES:   # re-lock: these were real motion after all
        for c in cand:
            c["flag"] = "ok"
        last, cand = (r["t_s"], p), []

fields = list(rows[0].keys())[:15] + ["t_s", "flag"]
with open(out / "vicon_flagged.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)

counts = {k: sum(r["flag"] == k for r in rows) for k in ("ok", "occluded", "jump")}
frames = [int(r["vicon_frame_number"]) for r in rows]
lat = sorted(float(r["vicon_latency_s"]) * 1e3 for r in rows)
dur = rows[-1]["t_s"]
print(f"{src}: {len(rows)} rows over {dur:.2f} s = {(len(rows) - 1) / dur:.2f} rows/s")
print(f"frame-number gaps (>1): {sum(b - a > 1 for a, b in zip(frames, frames[1:]))}, "
      f"repeats/backwards: {sum(b - a < 1 for a, b in zip(frames, frames[1:]))}")
print(f"SDK latency ms: min {lat[0]:.1f} median {lat[len(lat) // 2]:.1f} max {lat[-1]:.1f}")
print("flags:", counts)

ok = [r for r in rows if r["flag"] == "ok"]
bad = [r for r in rows if r["flag"] == "jump"]
fig, ax = plt.subplots(2, 2, figsize=(13, 9))
ax[0, 0].plot([r["xyz"][0] for r in ok], [r["xyz"][1] for r in ok], ".", ms=2, label="accepted")
ax[0, 0].plot([r["xyz"][0] for r in bad], [r["xyz"][1] for r in bad], "x", ms=4, color="tab:red", label="rejected jump")
ax[0, 0].plot(*ok[0]["xyz"][:2], "go", label="start")
ax[0, 0].plot(*ok[-1]["xyz"][:2], "ks", label="end")
ax[0, 0].set(xlabel="x [mm]", ylabel="y [mm]", title="Top view (Vicon world, rigid-body origin)", aspect="equal")
ax[0, 0].legend(fontsize=8)
for i, (k, a) in enumerate(zip("xyz", (ax[0, 1], ax[1, 0], ax[1, 1]))):
    a.plot([r["t_s"] for r in ok], [r["xyz"][i] for r in ok], ".", ms=2, label="accepted")
    a.plot([r["t_s"] for r in bad], [r["xyz"][i] for r in bad], "x", ms=4, color="tab:red", label="rejected jump")
    for r in rows:
        if r["flag"] == "occluded":
            a.axvline(r["t_s"], color="0.8", lw=0.5, zorder=0)
    a.set(xlabel="time since first row [s]", ylabel=f"{k} [mm]", title=f"{k} vs time (grey = occluded)")
fig.suptitle(f"{src.parent.name}/{src.name}  ok={counts['ok']} occluded={counts['occluded']} jump={counts['jump']}")
fig.tight_layout()
fig.savefig(out / "trajectory.png", dpi=120)
print("wrote", out / "trajectory.png", "and", out / "vicon_flagged.csv")
