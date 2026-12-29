"""Random changes that make training characters more varied.

Every operation is a function that takes a character image and a random number generator
and returns a changed image. New operations can be written in the same way.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Callable, Sequence

import cv2
import numpy as np

from ocredu.edu.features import Glyph

Augmentation = Callable[[np.ndarray, np.random.Generator], np.ndarray]


def transform(image: np.ndarray, angle: float = 0, scale: float = 1, dx: float = 0, dy: float = 0) -> np.ndarray:
    """Rotate, scale and move a character inside its image."""
    h, w = image.shape
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    matrix[:, 2] += dx, dy
    return cv2.warpAffine(image, matrix, (w, h))


def rotate(image: np.ndarray, rng: np.random.Generator, max_angle: float = 10) -> np.ndarray:
    """Rotate by a random angle in degrees."""
    return transform(image, angle=rng.uniform(-max_angle, max_angle))


def shift(image: np.ndarray, rng: np.random.Generator, max_pixels: float = 2) -> np.ndarray:
    """Move by a random number of pixels."""
    dx, dy = rng.uniform(-max_pixels, max_pixels, size=2)
    return transform(image, dx=dx, dy=dy)


def rescale(image: np.ndarray, rng: np.random.Generator, low: float = 0.85, high: float = 1.1) -> np.ndarray:
    """Make the character smaller or larger."""
    return transform(image, scale=rng.uniform(low, high))


def thickness(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Make strokes thinner or thicker, or leave them unchanged."""
    kernel = np.ones((2, 2), np.uint8)
    change = rng.choice(["thinner", "same", "thicker"])
    if change == "thinner":
        return cv2.erode(image, kernel)
    if change == "thicker":
        return cv2.dilate(image, kernel)
    return image


def blur(image: np.ndarray, rng: np.random.Generator, max_sigma: float = 1) -> np.ndarray:
    """Blur with a random strength."""
    return cv2.GaussianBlur(image, (0, 0), rng.uniform(0.1, max_sigma))


def noise(image: np.ndarray, rng: np.random.Generator, max_std: float = 25) -> np.ndarray:
    """Add random noise to the brightness of every pixel."""
    noisy = image + rng.normal(0, rng.uniform(0, max_std), image.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


OPERATIONS: list[Augmentation] = [rotate, shift, rescale, thickness, blur, noise]


def augment(
    glyph: Glyph, rng: np.random.Generator, operations: Sequence[Augmentation] = OPERATIONS, probability: float = 0.5
) -> Glyph:
    """Return a copy of a character changed by each operation with the given probability."""
    image = glyph.image
    for operation in operations:
        if rng.random() < probability:
            image = operation(image, rng)
    return replace(glyph, image=image)


def augment_dataset(
    glyphs: Sequence[Glyph],
    labels: Sequence[str],
    copies: int = 5,
    operations: Sequence[Augmentation] = OPERATIONS,
    probability: float = 0.5,
    seed: int = 0,
) -> tuple[list[Glyph], list[str]]:
    """Return the original characters and changed copies of each. The same seed gives the same result."""
    rng = np.random.default_rng(seed)
    out_glyphs: list[Glyph] = []
    out_labels: list[str] = []
    for glyph, label in zip(glyphs, labels):
        out_glyphs += [glyph] + [augment(glyph, rng, operations, probability) for _ in range(copies)]
        out_labels += [label] * (copies + 1)
    return out_glyphs, out_labels
