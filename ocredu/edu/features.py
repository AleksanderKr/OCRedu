"""Turning character images into vectors of numbers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

from ocredu.edu.segment import LineBox
from ocredu.preprocess import ink_mask
from ocredu.types import Box


@dataclass
class Glyph:
    """A normalized character image, with its height and top position as shares of the line height."""

    image: np.ndarray
    height: float
    top: float


def make_glyph(mask: np.ndarray, char: Box, line: Box, size: int = 28) -> Glyph:
    """Cut a character out of an ink mask, normalize it and remember its size and position in the line."""
    x, y, w, h = char
    image = normalize_image(mask[y:y + h, x:x + w], size)
    return Glyph(image, height=h / line[3], top=(y - line[1]) / line[3])


def normalize_image(image: np.ndarray, size: int = 28, padding: int = 2) -> np.ndarray:
    """Scale a character to a common size and center it in a square image."""
    h, w = image.shape
    scale = (size - 2 * padding) / max(w, h)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    top, left = (size - new_h) // 2, (size - new_w) // 2
    result = np.zeros((size, size), np.uint8)
    result[top:top + new_h, left:left + new_w] = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return result


def glyphs_from_segments(image: np.ndarray, lines: list[LineBox], size: int = 28) -> list[Glyph]:
    """Cut out and normalize all characters found by segment()."""
    mask = ink_mask(image)
    return [
        make_glyph(mask, char, line.bbox, size)
        for line in lines
        for word in line.words
        for char in word.chars
    ]


def pixels(image: np.ndarray) -> np.ndarray:
    """Use the brightness of every pixel."""
    return image.astype(np.float32).ravel() / 255.0


def projections(image: np.ndarray) -> np.ndarray:
    """Use the amount of ink in every row and column."""
    ink = image.astype(np.float32) / 255.0
    rows = ink.sum(axis=1) / image.shape[1]
    cols = ink.sum(axis=0) / image.shape[0]
    return np.concatenate([rows, cols])


def zoning(image: np.ndarray, grid: int = 4) -> np.ndarray:
    """Use the average amount of ink in the cells of a grid."""
    ink = image.astype(np.float32) / 255.0
    h, w = ink.shape
    cells = [
        ink[i * h // grid:(i + 1) * h // grid, j * w // grid:(j + 1) * w // grid].mean()
        for i in range(grid)
        for j in range(grid)
    ]
    return np.array(cells, dtype=np.float32)


def hog(image: np.ndarray, cell: int = 7, bins: int = 9) -> np.ndarray:
    """Use histograms of edge directions (HOG), computed in overlapping blocks of 2 by 2 cells."""
    padded = np.pad(np.sqrt(image.astype(np.float32)), 1, mode="reflect")
    gx = padded[1:-1, 2:] - padded[1:-1, :-2]
    gy = padded[2:, 1:-1] - padded[:-2, 1:-1]
    magnitude = np.hypot(gx, gy)
    position = np.arctan2(gy, gx) % np.pi * bins / np.pi - 0.5
    lower = np.floor(position).astype(int)
    share = position - lower
    votes = np.zeros((*image.shape, bins), dtype=np.float32)
    rows, cols = np.indices(image.shape)
    votes[rows, cols, lower % bins] += magnitude * (1 - share)
    votes[rows, cols, (lower + 1) % bins] += magnitude * share

    side = 2 * cell
    offsets = np.arange(side)
    window = np.exp(-((offsets - cell) ** 2) / (2 * (side / 4) ** 2))
    center = (offsets + 0.5) / cell - 0.5
    weights = np.stack([np.clip(1 - np.abs(center - i), 0, 1) * window for i in range(2)])

    blocks = []
    for left in range(0, image.shape[1] - side + 1, cell):
        for top in range(0, image.shape[0] - side + 1, cell):
            block = votes[top:top + side, left:left + side]
            hist = np.einsum("cx,ry,yxb->crb", weights, weights, block).ravel()
            hist = np.minimum(hist / (np.sqrt(np.sum(hist**2)) + 0.1 * hist.size), 0.2)
            blocks.append(hist / (np.sqrt(np.sum(hist**2)) + 1e-3))
    return np.concatenate(blocks).astype(np.float32)


FEATURES: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "pixels": pixels,
    "projections": projections,
    "zoning": zoning,
    "hog": hog,
}


def extract(
    glyphs: list[Glyph], method: str | Callable[[np.ndarray], np.ndarray] = "hog", use_size: bool = False
) -> np.ndarray:
    """Compute a table with one row of features for every character.

    The method is a name from FEATURES or a function that turns an image into a vector.
    With use_size=True the height and top position of the character are added to its features.
    """
    function = FEATURES[method] if isinstance(method, str) else method
    table = np.stack([function(glyph.image) for glyph in glyphs])
    if use_size:
        table = np.hstack([table, [[glyph.height, glyph.top] for glyph in glyphs]])
    return table
