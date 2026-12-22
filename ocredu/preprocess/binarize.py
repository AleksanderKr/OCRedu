"""Binarization: turning a grayscale image into black text on a white background."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ocredu.preprocess.base import STEPS, Step, to_gray
from ocredu.types import StepOutput


@STEPS.add
@dataclass
class Binarize(Step):
    """Separate text from background with a fixed, otsu, adaptive or sauvola threshold."""

    name = "binarize"
    method: str = "otsu"
    threshold: int = 127
    block_size: int = 31
    c: float = 10
    k: float = 0.2
    r: float = 128

    def run(self, image: np.ndarray) -> StepOutput:
        """Binarize the image and report the share of black pixels."""
        gray = to_gray(image)
        block_size = max(3, self.block_size) | 1
        info = {}
        if self.method == "fixed":
            _, binary = cv2.threshold(gray, self.threshold, 255, cv2.THRESH_BINARY)
        elif self.method == "otsu":
            info["threshold"], binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        elif self.method == "adaptive":
            binary = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block_size, self.c
            )
        elif self.method == "sauvola":
            binary = sauvola(gray, block_size, self.k, self.r)
        else:
            raise ValueError(f"binarize: unknown method {self.method!r}, use fixed, otsu, adaptive or sauvola")
        info["black_ratio"] = float(np.mean(binary == 0))
        return StepOutput(binary, info)


def sauvola(gray: np.ndarray, block_size: int, k: float, r: float) -> np.ndarray:
    """Threshold every pixel using the mean and standard deviation of its neighborhood."""
    values = gray.astype(np.float32)
    window = (block_size, block_size)
    mean = cv2.boxFilter(values, -1, window, borderType=cv2.BORDER_REPLICATE)
    mean_of_squares = cv2.boxFilter(values * values, -1, window, borderType=cv2.BORDER_REPLICATE)
    std = np.sqrt(np.maximum(mean_of_squares - mean * mean, 0))
    threshold = mean * (1 + k * (std / r - 1))
    return np.where(values > threshold, 255, 0).astype(np.uint8)
