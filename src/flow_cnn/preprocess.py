"""Shared camera preprocessing: centre square crop, then 64x64 area resize."""

import numpy as np
from PIL import Image

IMAGE_SIZE = 64


def square_crop_resize(gray):
    """Crop an 8-bit grayscale frame to its centre square and shrink it to 64x64."""
    # Cropping before resizing keeps x and y pixel motion on the same scale.
    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError("expected a 2-D uint8 grayscale frame")
    height, width = gray.shape
    side = min(height, width)
    top, left = (height - side) // 2, (width - side) // 2
    square = np.ascontiguousarray(gray[top : top + side, left : left + side])
    # Box filtering averages whole pixel areas, like OpenCV's INTER_AREA.
    return np.asarray(Image.fromarray(square).resize((IMAGE_SIZE, IMAGE_SIZE), Image.BOX))
