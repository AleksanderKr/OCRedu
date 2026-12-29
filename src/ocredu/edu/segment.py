"""Splitting a page into lines, words and characters."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from ocredu.preprocess import ink_mask, to_gray
from ocredu.types import Box


@dataclass
class WordBox:
    """The position of a word and of its characters."""

    bbox: Box
    chars: list[Box] = field(default_factory=list)


@dataclass
class LineBox:
    """The position of a text line and its words."""

    bbox: Box
    words: list[WordBox] = field(default_factory=list)


def segment(image: np.ndarray, gap_ratio: float = 0.25) -> list[LineBox]:
    """Find lines, words and characters. A gap wider than gap_ratio of the line height separates words."""
    mask = ink_mask(image)
    lines = []
    for line in segment_lines(mask):
        words = [WordBox(word, segment_chars(mask, word)) for word in segment_words(mask, line, gap_ratio)]
        lines.append(LineBox(line, words))
    return lines


def find_runs(profile: np.ndarray, min_gap: int) -> list[tuple[int, int]]:
    """Find ranges with ink in a profile. Ranges separated by less than min_gap are joined."""
    active = np.concatenate([[0], profile > 0, [0]]).astype(int)
    edges = np.flatnonzero(np.diff(active)).tolist()
    runs: list[tuple[int, int]] = []
    for start, end in zip(edges[::2], edges[1::2]):
        if runs and start - runs[-1][1] < min_gap:
            runs[-1] = (runs[-1][0], end)
        else:
            runs.append((start, end))
    return runs


def segment_lines(mask: np.ndarray, min_height_ratio: float = 0.5) -> list[Box]:
    """Find lines as rows with ink. Lines much lower than the typical one are skipped."""
    lines = []
    for top, bottom in find_runs(mask.any(axis=1), min_gap=2):
        columns = np.flatnonzero(mask[top:bottom].any(axis=0))
        lines.append((int(columns[0]), top, int(columns[-1] - columns[0] + 1), bottom - top))
    typical = np.median([line[3] for line in lines]) if lines else 0
    return [line for line in lines if line[3] >= min_height_ratio * typical]


def segment_words(mask: np.ndarray, line: Box, gap_ratio: float = 0.25) -> list[Box]:
    """Find words as groups of columns with ink inside one line."""
    x, y, w, h = line
    region = mask[y:y + h, x:x + w]
    words = []
    for left, right in find_runs(region.any(axis=0), min_gap=max(2, int(h * gap_ratio))):
        rows = np.flatnonzero(region[:, left:right].any(axis=1))
        words.append((x + left, y + int(rows[0]), right - left, int(rows[-1] - rows[0] + 1)))
    return words


def segment_chars(mask: np.ndarray, word: Box, min_area: int = 4, max_aspect: float = 0.9) -> list[Box]:
    """Find characters as connected regions, join dots and accents, and cut touching letters."""
    x, y, w, h = word
    region = mask[y:y + h, x:x + w]
    _, _, stats, _ = cv2.connectedComponentsWithStats(region, connectivity=8)
    parts = sorted((tuple(row[:4].tolist()) for row in stats[1:] if row[4] >= min_area), key=lambda box: box[0])
    merged: list[Box] = []
    for part in parts:
        if merged and overlap(merged[-1], part) > 0.5 * min(merged[-1][2], part[2]):
            merged[-1] = join(merged[-1], part)
        else:
            merged.append(part)
    chars = [piece for box in merged for piece in cut_wide(region, box, max_aspect * h)]
    return [(x + bx, y + by, bw, bh) for bx, by, bw, bh in chars]


def overlap(a: Box, b: Box) -> int:
    """Return the width shared by two boxes. It is negative when there is a gap between them."""
    return min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])


def join(a: Box, b: Box) -> Box:
    """Return the smallest box that contains both boxes."""
    left, top = min(a[0], b[0]), min(a[1], b[1])
    right, bottom = max(a[0] + a[2], b[0] + b[2]), max(a[1] + a[3], b[1] + b[3])
    return left, top, right - left, bottom - top


def cut_wide(region: np.ndarray, box: Box, max_width: float) -> list[Box]:
    """Cut a box that is too wide for one letter where a column has the least ink."""
    x, y, w, h = box
    first, last = max(1, int(w * 0.25)), int(w * 0.75)
    if w <= max_width or first >= last:
        return [box]
    ink = np.count_nonzero(region[y:y + h, x:x + w], axis=0)
    cut = first + int(np.argmin(ink[first:last]))
    left, right = (x, y, cut, h), (x + cut, y, w - cut, h)
    return cut_wide(region, left, max_width) + cut_wide(region, right, max_width)


def draw_segments(image: np.ndarray, lines: list[LineBox]) -> np.ndarray:
    """Draw lines in blue, words in green and characters in red."""
    canvas = cv2.cvtColor(to_gray(image), cv2.COLOR_GRAY2BGR)

    def draw(box: Box, color: tuple[int, int, int]) -> None:
        x, y, w, h = box
        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 1)

    for line in lines:
        draw(line.bbox, (255, 0, 0))
        for word in line.words:
            draw(word.bbox, (0, 160, 0))
            for char in word.chars:
                draw(char, (0, 0, 255))
    return canvas