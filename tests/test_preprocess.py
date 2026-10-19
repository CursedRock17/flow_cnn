"""Checks that every frame is cropped and shrunk the same way for training and inference."""

import numpy as np
import pytest

from flow_cnn.preprocess import square_crop_resize


def test_wide_frame_keeps_only_the_centre_square():
    # An 800x600 frame loses 100 columns on each side; bright edges must not leak in.
    frame = np.zeros((600, 800), dtype=np.uint8)
    frame[:, :100] = 255
    frame[:, 700:] = 255
    out = square_crop_resize(frame)
    assert out.shape == (64, 64) and out.dtype == np.uint8
    assert out.max() == 0


def test_tall_frame_is_cropped_top_and_bottom():
    # A portrait frame is cropped the same way along its long side.
    frame = np.zeros((800, 600), dtype=np.uint8)
    frame[:100] = 255
    frame[700:] = 255
    assert square_crop_resize(frame).max() == 0


def test_resize_averages_pixel_blocks():
    # Each 2x2 block of a 128x128 frame becomes exactly one output pixel.
    small = (np.arange(64 * 64) % 256).astype(np.uint8).reshape(64, 64)
    frame = np.repeat(np.repeat(small, 2, axis=0), 2, axis=1)
    np.testing.assert_array_equal(square_crop_resize(frame), small)


def test_colour_or_float_frames_are_rejected():
    # The caller must convert to 8-bit grayscale first.
    with pytest.raises(ValueError):
        square_crop_resize(np.zeros((600, 800, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        square_crop_resize(np.zeros((600, 800), dtype=np.float32))
