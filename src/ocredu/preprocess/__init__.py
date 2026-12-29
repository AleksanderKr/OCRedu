"""Image preprocessing steps."""

from __future__ import annotations

from typing import Callable

import numpy as np

from ocredu.preprocess.base import STEPS, FunctionStep, Step, check_image, ink_mask, to_gray
from ocredu.preprocess.basic import Denoise, Grayscale, Invert, Resize
from ocredu.preprocess.binarize import Binarize
from ocredu.preprocess.geometry import Deskew, Perspective


def as_step(item: Step | str | Callable[[np.ndarray], np.ndarray]) -> Step:
    """Turn a text description or a plain function into a step."""
    if isinstance(item, Step):
        return item
    if isinstance(item, str):
        return STEPS.parse(item)
    if callable(item):
        return FunctionStep(item)
    raise TypeError(f"Cannot use {item!r} as a preprocessing step")


__all__ = [
    "STEPS",
    "Binarize",
    "Denoise",
    "Deskew",
    "FunctionStep",
    "Grayscale",
    "Invert",
    "Perspective",
    "Resize",
    "Step",
    "as_step",
    "check_image",
    "ink_mask",
    "to_gray",
]
