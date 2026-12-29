"""The base class for preprocessing steps and small image helpers."""

from __future__ import annotations

from typing import Any, Callable

import cv2
import numpy as np

from ocredu.registry import Component, Registry
from ocredu.types import StepOutput

STEPS = Registry("step")


class Step(Component):
    """A preprocessing step. Subclasses implement run()."""

    def run(self, image: np.ndarray) -> np.ndarray | StepOutput:
        """Process the image and return it, optionally with details in a StepOutput."""
        raise NotImplementedError

    def apply(self, image: np.ndarray) -> StepOutput:
        """Run the step and check that its input and output are valid images."""
        check_image(image, f"{self.name} input")
        result = self.run(image)
        if not isinstance(result, StepOutput):
            result = StepOutput(result)
        check_image(result.image, f"{self.name} output")
        return result


class FunctionStep(Step):
    """A step made from a plain function that takes and returns an image."""

    def __init__(self, function: Callable[[np.ndarray], np.ndarray]) -> None:
        self.function = function
        self.name = getattr(function, "__name__", "function")

    def run(self, image: np.ndarray) -> np.ndarray | StepOutput:
        """Call the wrapped function."""
        return self.function(image)


def check_image(image: Any, label: str) -> None:
    """Raise an error unless the image is a uint8 array in grayscale or BGR."""
    if not isinstance(image, np.ndarray):
        raise TypeError(f"{label} must be a numpy array, got {type(image).__name__}")
    if image.dtype != np.uint8:
        raise TypeError(f"{label} must be uint8, got {image.dtype}")
    if image.ndim != 2 and (image.ndim != 3 or image.shape[2] != 3):
        raise ValueError(f"{label} must have shape (H, W) or (H, W, 3), got {image.shape}")


def to_gray(image: np.ndarray) -> np.ndarray:
    """Convert a BGR image to grayscale. Grayscale images are returned unchanged."""
    return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def ink_mask(image: np.ndarray) -> np.ndarray:
    """Return a mask in which text is white (255) and background is black (0)."""
    _, mask = cv2.threshold(to_gray(image), 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    return cv2.bitwise_not(mask) if np.mean(mask) > 127 else mask
