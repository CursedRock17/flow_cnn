"""Checks that protect the meaning of the training labels."""

import math

import numpy as np
import pytest

from flow_cnn.data import label_pair, pair_indices, check_splits


def poses(yaw=0.0):
    # Make simple poses with steady world-X motion and a chosen heading.
    # World +X motion; Gazebo coordinates are ENU, body axes are forward/left/up.
    return np.array(
        [[t, 0, 1.5, 0, 0, math.sin(yaw / 2), math.cos(yaw / 2)] for t in [0, 0.1, 0.2]]
    )


def test_pose_interpolation_and_heading_right_sign():
    # Check that interpolation and heading rotation produce the expected signs.
    times = np.array([0, 0.1, 0.2])
    np.testing.assert_allclose(label_pair(0.05, 0.15, times, poses())[0], [1, 0])
    np.testing.assert_allclose(
        label_pair(0.05, 0.15, times, poses(math.pi / 2))[0], [0, 1], atol=1e-8
    )


def test_missing_or_widely_spaced_truth_is_not_used_as_a_label():
    # Refuse to invent labels when matching ground-truth poses are missing.
    for times in [np.array([0.1, 0.2, 0.3]), np.array([0, 1, 2])]:
        assert label_pair(0.05, 0.15, times, poses()) is None


def test_pairs_use_sensor_time_and_reject_dropped_frame_intervals():
    # Pair by timestamps rather than assuming every camera frame arrived on time.
    times = np.array([0, 0.05, 0.10, 0.15, 0.31])
    assert pair_indices(times) == [(0, 2), (1, 3)]


def test_texture_seeds_and_files_cannot_leak_between_splits(tmp_path):
    # Training, validation, and test sets must use distinct files and scene seeds.
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    np.savez(a, seed=4)
    np.savez(b, seed=4)
    with pytest.raises(ValueError):
        check_splits([a], [a], [])
    with pytest.raises(ValueError):
        check_splits([a], [b], [])
