"""Simple steps: grayscale conversion, resizing, noise removal and inversion."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ocredu.preprocess.base import STEPS, Step, ink_mask, to_gray
from ocredu.types import StepOutput


@STEPS.add
@dataclass
class Grayscale(Step):
    """Convert the image to grayscale."""

    name = "grayscale"

    def run(self, image: np.ndarray) -> np.ndarray:
        """Return the grayscale image."""
        return to_gray(image)


@STEPS.add
@dataclass
class Resize(Step):
    """Resize by a fixed scale, or so that characters get the requested height."""

    name = "resize"
    scale: float = 1.0
    char_height: float | None = None

    def run(self, image: np.ndarray) -> StepOutput:
        """Resize the image and report the scale that was used."""
        scale = self.scale
        info = {}
        if self.char_height is not None:
            measured = estimate_char_height(image)
            info["measured_char_height"] = measured
            if measured:
                scale = self.char_height / measured
        info["scale"] = scale
        if abs(scale - 1.0) < 1e-3:
            return StepOutput(image, info)
        interpolation = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
        return StepOutput(cv2.resize(image, None, fx=scale, fy=scale, interpolation=interpolation), info)


@STEPS.add
@dataclass
class Denoise(Step):
    """Remove noise with a median or gaussian filter."""

    name = "denoise"
    method: str = "median"
    ksize: int = 3

    def run(self, image: np.ndarray) -> np.ndarray:
        """Filter the image. An even ksize is increased by one."""
        ksize = self.ksize | 1
        if self.method == "median":
            return cv2.medianBlur(image, ksize)
        if self.method == "gaussian":
            return cv2.GaussianBlur(image, (ksize, ksize), 0)
        raise ValueError(f"denoise: unknown method {self.method!r}, use median or gaussian")


@STEPS.add
@dataclass
class Invert(Step):
    """Swap dark and light. With auto=True only images with a dark background are changed."""

    name = "invert"
    auto: bool = True

    def run(self, image: np.ndarray) -> StepOutput:
        """Invert the image if needed and report whether it was changed."""
        if self.auto and np.mean(to_gray(image)) >= 127:
            return StepOutput(image, {"inverted": False})
        return StepOutput(cv2.bitwise_not(image), {"inverted": True})


def estimate_char_height(image: np.ndarray) -> float | None:
    """Return the median height of connected ink regions that look like characters."""
    mask = ink_mask(image)
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    heights = stats[1:, cv2.CC_STAT_HEIGHT]
    widths = stats[1:, cv2.CC_STAT_WIDTH]
    keep = (heights >= 5) & (heights < mask.shape[0] * 0.2) & (widths < heights * 4)
    return float(np.median(heights[keep])) if keep.any() else None
