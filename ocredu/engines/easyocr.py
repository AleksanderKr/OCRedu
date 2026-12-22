"""The EasyOCR engine."""

from __future__ import annotations

import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Iterator

import numpy as np

from ocredu.engines.base import ENGINES, Engine, split_lang
from ocredu.engines.layout import assign_layout
from ocredu.types import Box, Word


@contextmanager
def quiet_torch() -> Iterator[None]:
    """Hide PyTorch warnings that do not affect the result."""
    with warnings.catch_warnings():
        for category in (UserWarning, FutureWarning):
            warnings.filterwarnings("ignore", category=category, module=r"torch\.")
        yield


@lru_cache(maxsize=None)
def load_reader(langs: tuple[str, ...], gpu: bool) -> Any:
    """Load the EasyOCR model once and reuse it for the same languages."""
    import easyocr

    with quiet_torch():
        return easyocr.Reader(list(langs), gpu=gpu, verbose=False)


@ENGINES.add
@dataclass
class EasyOcrEngine(Engine):
    """Read text with EasyOCR. With gpu="auto" a CUDA card is used when present."""

    name = "easyocr"
    gpu: bool | str = "auto"
    decoder: str = "greedy"

    def __post_init__(self) -> None:
        if self.gpu == "auto":
            import torch

            self.gpu = torch.cuda.is_available()
        self.reader = load_reader(tuple(split_lang(self.lang)), bool(self.gpu))

    @classmethod
    def available(cls) -> bool:
        """Tell whether the easyocr library is installed."""
        try:
            import easyocr
        except ImportError:
            return False
        return True

    def version(self) -> str:
        """Return the version of the easyocr library."""
        import easyocr

        return easyocr.__version__

    def run(self, image: np.ndarray) -> list[Word]:
        """Read text fragments, split them into words and group the words into lines."""
        with quiet_torch():
            fragments = self.reader.readtext(image, decoder=self.decoder)
        words = []
        for points, text, conf in fragments:
            xs, ys = zip(*points)
            x, y = int(min(xs)), int(min(ys))
            box = (x, y, int(max(xs)) - x, int(max(ys)) - y)
            words += [Word(part, part_box, float(conf)) for part, part_box in split_words(text, box)]
        return assign_layout(words, image.shape)


def split_words(text: str, box: Box) -> list[tuple[str, Box]]:
    """Split a text fragment into words and divide its box in proportion to their length."""
    x, y, width, height = box
    parts = text.split()
    total = len(" ".join(parts))
    result = []
    position = 0
    for part in parts:
        start = x + int(width * position / total)
        end = x + int(width * (position + len(part)) / total)
        result.append((part, (start, y, max(1, end - start), height)))
        position += len(part) + 1
    return result
