"""Reading and writing image files."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def read_image(path: str | Path) -> np.ndarray:
    """Read an image as BGR. Transparent areas become white."""
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED) if data.size else None
    if image is None:
        raise ValueError(f"Cannot read image {path}")
    if image.ndim == 3 and image.shape[2] == 4 and image.dtype == np.uint8:
        alpha = image[:, :, 3:] / 255.0
        return (image[:, :, :3] * alpha + 255 * (1 - alpha)).round().astype(np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def write_image(path: str | Path, image: np.ndarray) -> None:
    """Save an image in the format given by the file extension."""
    ok, data = cv2.imencode(Path(path).suffix, image)
    if not ok:
        raise ValueError(f"Cannot write image {path}")
    data.tofile(str(path))
