"""Image pairs and pose-derived labels; no PX4 state or commands are labels."""

from pathlib import Path

import numpy as np

PAIR_DT = 0.1
PAIR_TOL = 0.008


def pair_indices(times):
    # For each frame, find the earlier frame closest to the target time gap.
    result = []
    for j, end in enumerate(times):
        k = np.searchsorted(times, end - PAIR_DT)
        choices = [i for i in (k - 1, k) if 0 <= i < j]
        if choices:
            i = min(choices, key=lambda i: abs(end - times[i] - PAIR_DT))
            if abs(end - times[i] - PAIR_DT) <= PAIR_TOL:
                result.append((i, j))
    return result


def pose_at(t, times, poses):
    # Use an exact pose when available; otherwise interpolate nearby poses.
    k = np.searchsorted(times, t)
    if k < len(times) and abs(times[k] - t) < 1e-7:
        return poses[k].copy()
    if k == 0 or k == len(times) or times[k] - times[k - 1] > 0.11:
        return None
    a, b = poses[k - 1].copy(), poses[k].copy()
    if np.dot(a[3:], b[3:]) < 0:
        b[3:] *= -1  # q and -q represent the same rotation
    p = a + (b - a) * ((t - times[k - 1]) / (times[k] - times[k - 1]))
    p[3:] /= np.linalg.norm(p[3:])
    return p


def label_pair(start, end, times, poses):
    """Average model velocity, rotated into midpoint heading: forward/right."""
    # Match both image times to poses so the label describes the full image interval.
    if end <= start:
        return None
    a, b = pose_at(start, times, poses), pose_at(end, times, poses)
    mid = pose_at((start + end) / 2, times, poses)
    if a is None or b is None or mid is None:
        return None
    # Use the midpoint heading to express world motion in the drone's axes.
    x, y, z, w = mid[3:]
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
    # Convert position change to average speed, then rotate it into forward/right.
    v = (b[:3] - a[:3]) / (end - start)
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array(
        [c * v[0] + s * v[1], s * v[0] - c * v[1]], dtype=np.float32
    ), np.array([mid[2], v[2], roll, pitch], dtype=np.float32)


def flight_pairs(path, *, height_range=(1.2, 2.0), allow_empty=False):
    # Build image pairs and labels, then discard intervals outside the experiment limits.
    low, high = height_range
    if not (np.isfinite([low, high]).all() and 0 <= low < high):
        raise ValueError("height range must be finite, nonnegative and increasing")
    with np.load(path) as r:
        # Decompress once, rather than reopening each array for every pair.
        r = {key: r[key] for key in ("images", "image_times", "truth_times", "poses")}
        images, labels, ends, indices = [], [], [], []
        for i, j in pair_indices(r["image_times"]):
            label = label_pair(
                r["image_times"][i], r["image_times"][j], r["truth_times"], r["poses"]
            )
            if label is None:
                continue
            xy, (height, vz, roll, pitch) = label
            # Select the requested heights while retaining the near-level motion limits.
            if not (
                low < height < high
                and abs(vz) < 0.12
                and max(abs(roll), abs(pitch)) < 0.12
            ):
                continue
            pair = r["images"][[i, j]]
            if pair.std() < 5 or not np.isfinite(xy).all():
                continue
            images.append(pair)
            labels.append(xy)
            ends.append(r["image_times"][j])
            indices.append(j)
        if not images:
            if allow_empty:
                return (
                    np.empty((0, 2, 64, 64), dtype=np.uint8),
                    np.empty((0, 2), dtype=np.float32),
                    np.empty(0),
                    np.empty(0, dtype=np.int64),
                )
            raise ValueError(f"{path}: no synchronized, textured flight pairs")
        return np.stack(images), np.stack(labels), np.array(ends), np.array(indices)


def check_splits(train, val, test):
    # Keep recordings and scene seeds separate to prevent data leaking between splits.
    seen_paths, seen_seeds = set(), set()
    for split in (train, val, test):
        paths = {str(Path(p).resolve()) for p in split}
        seeds = {int(np.load(p)["seed"]) for p in split}
        if seen_paths & paths or seen_seeds & seeds:
            raise ValueError(
                "Flights and floor texture seeds must be disjoint across splits"
            )
        seen_paths |= paths
        seen_seeds |= seeds


def metrics(pred, truth):
    # Summarize per-axis error and total two-dimensional velocity error.
    error = pred - truth
    return {
        "mae_xy_mps": np.abs(error).mean(axis=0).tolist(),
        "rmse_vector_mps": float(np.sqrt(np.mean(np.sum(error**2, axis=1)))),
        "p95_vector_error_mps": float(np.percentile(np.linalg.norm(error, axis=1), 95)),
    }
