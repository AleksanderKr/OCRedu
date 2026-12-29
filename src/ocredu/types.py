"""Data structures shared by all parts of the package."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import groupby

import numpy as np

Box = tuple[int, int, int, int]


@dataclass
class Word:
    """One recognized word. The box is (x, y, width, height) in pixels."""

    text: str
    bbox: Box
    conf: float | None = None
    block: int = 0
    line: int = 0


@dataclass
class OcrResult:
    """All words found by an engine in one image."""

    words: list[Word]
    engine: str
    elapsed_s: float = 0.0

    def text(self) -> str:
        """Join the words into lines, with an empty line between blocks."""
        ordered = sorted(self.words, key=lambda w: (w.block, w.line, w.bbox[0]))
        blocks = []
        for _, block in groupby(ordered, key=lambda w: w.block):
            lines = [" ".join(w.text for w in line) for _, line in groupby(block, key=lambda w: w.line)]
            blocks.append("\n".join(lines))
        return "\n\n".join(blocks)

    def mean_confidence(self) -> float | None:
        """Return the average confidence, or None when no word has one."""
        values = [w.conf for w in self.words if w.conf is not None]
        return float(np.mean(values)) if values else None


@dataclass
class StepOutput:
    """An image produced by a preprocessing step and details about what was done."""

    image: np.ndarray
    info: dict = field(default_factory=dict)


@dataclass
class Reference:
    """The correct text of a document, split into named blocks."""

    blocks: dict[str, str]

    def full_text(self) -> str:
        """Return all blocks as one text."""
        return "\n\n".join(self.blocks.values())
