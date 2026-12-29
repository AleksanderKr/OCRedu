"""Grouping words into blocks and lines for engines that return only boxes."""

from __future__ import annotations

import cv2
import numpy as np

from ocredu.types import Word


def assign_layout(words: list[Word], shape: tuple[int, ...]) -> list[Word]:
    """Set the block and line number of every word based on its position."""
    if not words:
        return words
    unit = max(1, int(np.median([w.bbox[3] for w in words])))
    mask = np.zeros(shape[:2], dtype=np.uint8)
    for w in words:
        x, y, width, height = w.bbox
        cv2.rectangle(mask, (x, y), (x + width, y + height), 255, thickness=-1)
    _, labels = cv2.connectedComponents(cv2.dilate(mask, np.ones((unit + 1, 2 * unit + 1), np.uint8)))

    blocks: dict[int, list[Word]] = {}
    for w in words:
        x, y, width, height = w.bbox
        row = min(max(y + height // 2, 0), shape[0] - 1)
        column = min(max(x + width // 2, 0), shape[1] - 1)
        blocks.setdefault(int(labels[row, column]), []).append(w)

    ordered = sorted(blocks.values(), key=lambda block: min((w.bbox[1], w.bbox[0]) for w in block))
    for number, block in enumerate(ordered):
        for w in block:
            w.block = number
        assign_lines(block)
    return words


def assign_lines(words: list[Word]) -> None:
    """Start a new line whenever the center of a word lies below the current line."""
    line = -1
    bottom = float("-inf")
    for w in sorted(words, key=lambda w: w.bbox[1] + w.bbox[3] / 2):
        if w.bbox[1] + w.bbox[3] / 2 > bottom:
            line += 1
            bottom = w.bbox[1] + w.bbox[3]
        w.line = line
